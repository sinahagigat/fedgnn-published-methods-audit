# FedGTA (Li et al., PVLDB 17(1), 2023), reimplemented from the paper and checked
# against github.com/xkLi-Allen/FedGTA (no licence, nothing copied). Tags: fedgta_gamlp
# (official model and optimiser), fedgta_transductive (label propagation on the whole
# client subgraph, as published; otherwise training-period nodes only), fedgta_cora
# (official Cora moments), fedgta_as_fedavg (plain FedAvg through this code, a sanity test).

from __future__ import annotations

import copy
import logging
import math
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.fed.server import FederatedServer, RoundRecord

logger = logging.getLogger("fedgnn.fed.fedgta")

DEFAULTS = {"lp_steps": 5, "lp_alpha": 0.5, "lp_r": 0.5, "temperature": 20.0,
            "moment_type": "origin", "num_moments": 13, "gm_alpha": 0.65}
CORA_SETTING = {"moment_type": "hybrid", "num_moments": 6, "gm_alpha": 0.5}
GAMLP = {"lr": 1e-2, "weight_decay": 5e-4, "dropout": 0.5, "hidden": 64, "layers": 3,
         "prop_steps": 3, "r": 0.5}


def settings_from_tags(tags):
    tags = set(tags or [])
    hp = dict(DEFAULTS)
    if "fedgta_cora" in tags:
        hp.update(CORA_SETTING)
    hp["transductive"] = "fedgta_transductive" in tags
    hp["gamlp"] = "fedgta_gamlp" in tags
    hp["as_fedavg"] = "fedgta_as_fedavg" in tags
    return hp


def normalised_adjacency(edge_index, n, r):
    ei = edge_index.cpu().numpy()
    a = sp.coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)) + sp.eye(n)
    deg = np.asarray(a.sum(1)).flatten()
    left = np.power(deg, r - 1.0)
    right = np.power(deg, -r)
    left[np.isinf(left)] = 0.0
    right[np.isinf(right)] = 0.0
    return (a.dot(sp.diags(left)).T.dot(sp.diags(right))).tocsr()


def propagate_labels(adj, base, labelled, steps, alpha):
    out = base
    for _ in range(steps):
        out = alpha * adj.dot(out) + (1 - alpha) * base
        out[labelled] += base[labelled]
    return out


def moments(x, k, kind):
    if kind == "hybrid":
        return torch.cat([moments(x, k, "origin"), moments(x, k, "mean")])
    if kind == "mean":
        x = x - x.mean(dim=0, keepdim=True)
    return torch.stack([torch.pow(x, p).mean(dim=0) for p in range(1, k + 1)])


def client_payload(edge_index, n, y, labelled, unlabelled, soft, n_classes, hp):
    onehot = F.one_hot(y.long().cpu(), n_classes).double().numpy()
    base = onehot.copy()
    lab = labelled.cpu().numpy()
    unl = unlabelled.cpu().numpy()
    if unl.any():
        base[unl] = soft.detach().cpu().double().numpy()[unl]
    adj = normalised_adjacency(edge_index, n, hp["lp_r"])
    raw = torch.from_numpy(propagate_labels(adj, base, lab, hp["lp_steps"], hp["lp_alpha"]))
    p = F.softmax(raw, dim=1)
    p_sharp = F.softmax(raw / hp["temperature"], dim=1)
    t = torch.from_numpy(onehot)
    p[lab] = t[lab]
    p_sharp[lab] = t[lab]

    deg = torch.from_numpy(np.bincount(edge_index[0].cpu().numpy(), minlength=n)).double()
    conf = deg.sum() * n_classes * math.exp(-1) + (deg * (p_sharp * torch.log(p_sharp + 1e-8)).sum(1)).sum()
    return moments(p, hp["num_moments"], hp["moment_type"]).flatten(), float(conf)


def personalised_weights(moment_list, conf, gm_alpha):
    m = torch.stack(moment_list)
    k = m.shape[0]
    w = torch.zeros(k, k, dtype=torch.float64)
    c = torch.tensor(conf, dtype=torch.float64)
    for i in range(k):
        sim = torch.stack([F.cosine_similarity(m[i], m[j], dim=0) for j in range(k)])
        keep = sim > gm_alpha
        w[i, keep] = c[keep] / c[keep].sum()
    return w


def combine(states, weights):
    out = {}
    for key in states[0]:
        out[key] = torch.stack([s[key].float() * float(w) for s, w in zip(states, weights) if w > 0]).sum(0)
        out[key] = out[key].to(states[0][key].dtype)
    return out


def payload_graph(d, transductive):
    if transductive:
        return d.edge_index, d.num_nodes, d.train_mask, d.val_mask | d.test_mask, None
    keep = d.train_mask
    idx = torch.where(keep)[0]
    pos = torch.full((d.num_nodes,), -1, dtype=torch.long)
    pos[idx] = torch.arange(idx.numel())
    m = keep[d.edge_index[0]] & keep[d.edge_index[1]]
    ei = pos[d.edge_index[:, m]]
    lab = torch.ones(idx.numel(), dtype=torch.bool)
    return ei, idx.numel(), lab, ~lab, idx


class GAMLPNet(nn.Module):
    def __init__(self, in_dim, n_classes, hp):
        super().__init__()
        s = hp["prop_steps"]
        self.hops = s + 1
        self.gate = nn.Linear(in_dim + self.hops * in_dim, 1)
        self.fcs = nn.ModuleList([nn.Linear(in_dim, hp["hidden"])]
                                 + [nn.Linear(hp["hidden"], hp["hidden"]) for _ in range(hp["layers"] - 2)]
                                 + [nn.Linear(hp["hidden"], n_classes)])
        self.unused = nn.Linear(2 * hp["hidden"], n_classes)
        self.act = nn.PReLU()
        self.drop = nn.Dropout(hp["dropout"])
        gain = nn.init.calculate_gain("relu")
        for fc in self.fcs:
            nn.init.xavier_uniform_(fc.weight, gain=gain)
            nn.init.zeros_(fc.bias)
        self.feats = None

    def preprocess(self, edge_index, n, x, r):
        adj = normalised_adjacency(edge_index, n, r)
        f = [x.cpu().numpy()]
        for _ in range(self.hops - 1):
            f.append(adj.dot(f[-1]))
        self.feats = [torch.as_tensor(v, dtype=torch.float32) for v in f]

    def forward(self, idx):
        f = [v[idx] for v in self.feats]
        ref = torch.hstack(f).repeat(self.hops, 1)
        # the official view(-1, hops) regroups rows across nodes; kept as published
        g = self.gate(torch.hstack((ref, torch.vstack(f)))).view(-1, self.hops)
        g = F.softmax(torch.sigmoid(g), dim=1)
        h = torch.bmm(torch.stack(f, dim=2), g.unsqueeze(2)).squeeze(2)
        for fc in self.fcs[:-1]:
            h = self.drop(self.act(fc(h)))
        return self.fcs[-1](h)


class GAMLPClient:
    def __init__(self, fcd, in_dim, n_classes, hp, init_state, local_steps, weighted, max_pos_weight, device):
        from src.fed.client import FederatedClient

        d = fcd.data.to(device)
        self.client_id = int(fcd.client_id)
        self.data = d
        self.model = GAMLPNet(in_dim, n_classes, GAMLP).to(device)
        self.model.load_state_dict(init_state)
        self.model.preprocess(d.edge_index, d.num_nodes, d.x, GAMLP["r"])
        self.opt = torch.optim.Adam(self.model.parameters(), lr=GAMLP["lr"], weight_decay=GAMLP["weight_decay"])
        self.steps = local_steps
        self.train_idx = torch.where(d.train_mask)[0]
        self.all_idx = torch.arange(d.num_nodes)
        self.weight = None
        if weighted:
            yt = d.y[d.train_mask]
            n_pos, n_neg = int((yt == 1).sum()), int((yt == 0).sum())
            self.weight = torch.tensor([1.0, 1.0 if n_pos == 0 else min(n_neg / n_pos, max_pos_weight)])
        holder = type("H", (), {})()
        holder.data, holder.client_id = d, self.client_id
        holder.VAL_SPLIT_SEED = FederatedClient.VAL_SPLIT_SEED
        _, self.val_select_mask = FederatedClient._split_validation_mask(holder)

    def local_train(self, state):
        self.model.load_state_dict(copy.deepcopy(state))
        loss = 0.0
        for _ in range(self.steps):
            self.model.train()
            out = self.model(self.train_idx)
            l = F.cross_entropy(out, self.data.y[self.train_idx], weight=self.weight)
            self.opt.zero_grad()
            l.backward()
            self.opt.step()
            loss = float(l.item())
        return loss

    def probs(self):
        self.model.eval()
        with torch.no_grad():
            return F.softmax(self.model(self.all_idx), dim=1)

    def state(self):
        return copy.deepcopy(self.model.state_dict())

    def num_train(self):
        return int(self.train_idx.numel())


def val_metrics(p, y, mask):
    from sklearn.metrics import average_precision_score, roc_auc_score

    yt = y[mask].cpu().numpy()
    ps = p[mask].cpu().numpy()
    if len(np.unique(yt)) < 2:
        return 0.0, 0.5
    return float(average_precision_score(yt, ps)), float(roc_auc_score(yt, ps))


class FedGTAServer(FederatedServer):
    def __init__(self, clients, initial_state_dict, fed_cfg, hp, n_classes):
        super().__init__(clients=clients, initial_state_dict=initial_state_dict, fed_cfg=fed_cfg)
        self.hp, self.n_classes = hp, n_classes
        self.personal = [copy.deepcopy(initial_state_dict) for _ in clients]
        self.best_state_dict = [copy.deepcopy(initial_state_dict) for _ in clients]
        self.last_weights = None

    def client_round(self, i, client, round_idx):
        if self.hp["gamlp"]:
            loss = client.local_train(self.personal[i])
            p = client.probs()
            ap, auc = val_metrics(p[:, 1], client.data.y, client.val_select_mask)
            return client.state(), client.num_train(), loss, ap, auc, p
        u = client.local_train(global_state_dict=self.personal[i], global_prototypes=None,
                               external_virtual_ref=None, round_idx=round_idx)
        client.model.eval()
        with torch.no_grad():
            p = F.softmax(client.model(client.data.x, client.data.edge_index, None)[1], dim=1)
        client.model.train()
        m = u.metrics
        return u.state_dict, u.num_train, m["train_loss"], m["val_ap"], m["val_auc"], p, u

    def run_round(self, round_idx):
        res = [self.client_round(i, c, round_idx) for i, c in enumerate(self.clients)]
        states = [r[0] for r in res]
        if self.hp["as_fedavg"]:
            from src.fed.aggregation import fedavg_aggregate
            avg = fedavg_aggregate([r[6] for r in res])
            self.personal = [copy.deepcopy(avg) for _ in self.clients]
        else:
            mom, conf = [], []
            for c, r in zip(self.clients, res):
                ei, n, lab, unl, idx = payload_graph(c.data, self.hp["transductive"])
                soft = r[5] if idx is None else r[5][idx]
                y = c.data.y if idx is None else c.data.y[idx]
                mv, cf = client_payload(ei, n, y, lab, unl, soft, self.n_classes, self.hp)
                mom.append(mv)
                conf.append(cf)
            w = personalised_weights(mom, conf, self.hp["gm_alpha"])
            self.last_weights = w
            self.personal = [combine(states, w[i].tolist()) for i in range(len(states))]

        vaps = [r[3] for r in res]
        record = RoundRecord(round_idx=round_idx, avg_train_loss=float(np.mean([r[2] for r in res])),
                             avg_val_ap=float(np.mean(vaps)), avg_val_auc=float(np.mean([r[4] for r in res])),
                             per_client_val_ap={int(c.client_id): float(a) for c, a in zip(self.clients, vaps)})
        self.history.append(record)
        if record.avg_val_ap > self.best_val_ap + self.fed_cfg.min_delta:
            self.best_val_ap = record.avg_val_ap
            self.best_state_dict = copy.deepcopy(self.personal)
            self.best_round_idx = round_idx
            self._rounds_without_improve = 0
        else:
            self._rounds_without_improve += 1
        if self._rounds_without_improve >= self.fed_cfg.patience:
            self.converged = True
            if self.es_state_dict is None:
                self.es_state_dict = copy.deepcopy(self.best_state_dict)
                self.es_best_round_idx = self.best_round_idx
                self.es_stop_round = round_idx
        logger.info(f"server | round {round_idx}/{self.fed_cfg.num_rounds} | train_loss={record.avg_train_loss:.4f} | "
                    f"val_ap={record.avg_val_ap:.4f} | best_val_ap={self.best_val_ap:.4f} @ round "
                    f"{self.best_round_idx} | patience={self._rounds_without_improve}/{self.fed_cfg.patience} | "
                    f"converged={self.converged}")
        return record


def run_fedgta(cfg, variant, seed, full_data, in_dim, client_datasets, t_start=None):
    from src.data.federated_dataset import build_global_test_split
    from src.evaluate import metrics_from_scores, predict_scores, tuned_metrics_from_scores
    from src.fed.client import FederatedClient
    from src.models.build import build_model
    from src.train import _first, _jsonable, _resolve_fed_cfg, _resolve_model_cfg

    device = cfg.experiment.device
    hp = settings_from_tags(getattr(variant, "tags", None))
    model_cfg = _resolve_model_cfg(cfg, variant)
    fed_cfg = _resolve_fed_cfg(cfg, variant).model_copy(update={"algorithm": "fedavg"})
    n_classes = 2

    if hp["gamlp"]:
        net = GAMLPNet(in_dim, n_classes, GAMLP).to(device)
        init_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        weighted = "fedgta_weighted_loss" in set(getattr(variant, "tags", None) or [])
        clients = [GAMLPClient(f, in_dim, n_classes, hp, init_state, int(fed_cfg.local_epochs), weighted,
                               float(fed_cfg.max_pos_weight), device) for f in client_datasets]
    else:
        net = build_model(in_dim=in_dim, model_cfg=model_cfg, virtual_cfg=None, use_virtual_nodes=False,
                          num_classes=n_classes, device=device)
        init_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        clients = [FederatedClient(client_id=int(f.client_id), fcd=f, in_dim=in_dim, model_cfg=model_cfg,
                                   virtual_cfg=None, fed_cfg=fed_cfg, use_virtual_nodes=False, device=device)
                   for f in client_datasets]

    server = FedGTAServer(clients, init_state, fed_cfg, hp, n_classes)
    res = server.run()
    train_time = time.time() - (t_start if t_start is not None else time.time())

    def pooled(states):
        out = np.full(int(full_data.num_nodes), np.nan)
        for c, f, s in zip(clients, client_datasets, states):
            d = f.data.to(device)
            if hp["gamlp"]:
                c.model.load_state_dict(s)
                p = c.probs()[:, 1].cpu().numpy()
            else:
                net.load_state_dict(s)
                p = predict_scores(net, d.x, d.edge_index, None)
            out[np.asarray(f.global_node_idx)] = p
        assert not np.isnan(out).any(), "per-client inference did not cover every node"
        return out

    gtest = _first(build_global_test_split(full_data, cfg=cfg.data, seed=seed))
    y = gtest.y.detach().cpu().numpy()
    vm = gtest.val_mask.detach().cpu().numpy()
    tm = gtest.test_mask.detach().cpu().numpy()
    p_loc = pooled(res["best_state_dict"])
    p_es = pooled(res["es_state_dict"]) if res["es_state_dict"] is not None else p_loc

    history = [{"round_idx": r.round_idx, "avg_train_loss": r.avg_train_loss, "avg_val_ap": r.avg_val_ap,
                "avg_val_auc": r.avg_val_auc, "per_client_val_ap": _jsonable(r.per_client_val_ap),
                "selection_scores": None} for r in res["history"]]
    w = server.last_weights
    out = {
        "algorithm": "fedgta",
        "inference": "per_client_only",
        "fedgta_settings": {k: v for k, v in hp.items()},
        "fedgta_last_weights": None if w is None else [[round(float(v), 6) for v in row] for row in w],
        "best_val_ap": float(res["best_val_ap"]),
        "best_round_idx": int(res["best_round_idx"]),
        "test_metrics": None,
        "test_metrics_es": None,
        "test_metrics_local": _jsonable(metrics_from_scores(y[tm], p_loc[tm])),
        "test_metrics_local_es": _jsonable(metrics_from_scores(y[tm], p_es[tm])),
        "es_best_round_idx": int(res["es_best_round_idx"] if res["es_state_dict"] is not None
                                 else res["best_round_idx"]),
        "es_stop_round": int(res["es_stop_round"]),
        "converged": bool(res["converged"]),
        "total_rounds_run": int(res["total_rounds_run"]),
        "train_time_sec": round(train_time, 2),
        "history": history if cfg.experiment.save_per_round_history else [],
    }
    if cfg.experiment.eval_tuned_threshold:
        out["test_metrics_local_tuned"] = _jsonable(tuned_metrics_from_scores(y[vm], p_loc[vm], y[tm], p_loc[tm]))
    out["_scores"] = {"y_val": y[vm].astype(np.int8), "y_test": y[tm].astype(np.int8),
                      "p_val_local": p_loc[vm].astype(np.float32), "p_test_local": p_loc[tm].astype(np.float32),
                      "p_test_local_es": p_es[tm].astype(np.float32)}
    return out
