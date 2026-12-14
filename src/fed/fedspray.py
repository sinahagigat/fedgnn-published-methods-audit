# FedSpray (Fu et al., KDD 2024), reimplemented from the paper and checked against
# github.com/xbfu/FedSpray (no licence, nothing copied). Official model and settings:
# SAGE with uniform init, proxy_dim 64, 5 local epochs, lr 3e-3, lambda_1 1, proxy lr 0.02.
# Tags: fedspray_transductive (pseudo-labels on the client's validation and test nodes,
# as published), fedspray_lr_1e-3, fedspray_lambda_5, fedspray_weighted_loss,
# fedspray_pyg_init (keeps the PyG default init of SAGE instead of the official uniform one).

from __future__ import annotations

import copy
import logging
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from src.fed.server import FederatedServer, RoundRecord

logger = logging.getLogger("fedgnn.fed.fedspray")

DEFAULTS = {"lr": 3e-3, "lambda_1": 1.0, "hidden": 64, "proxy_dim": 64, "epochs": 5,
            "proxy_lr": 0.02, "proxy_init": 0.1, "threshold": 0.7, "uniform_init": True}


def settings_from_tags(tags):
    tags = set(tags or [])
    hp = dict(DEFAULTS)
    if "fedspray_lr_1e-3" in tags:
        hp["lr"] = 1e-3
    if "fedspray_lambda_5" in tags:
        hp["lambda_1"] = 5.0
    hp["transductive"] = "fedspray_transductive" in tags
    hp["weighted"] = "fedspray_weighted_loss" in tags
    hp["uniform_init"] = "fedspray_pyg_init" not in tags
    return hp


class Dense(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_in, n_out))
        self.bias = nn.Parameter(torch.empty(n_out))
        b = 1.0 / math.sqrt(n_out)
        nn.init.uniform_(self.weight, -b, b)
        nn.init.uniform_(self.bias, -b, b)

    def forward(self, x):
        return x @ self.weight + self.bias


class Encoder(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.l1 = Dense(n_in, n_out)

    def forward(self, x):
        return F.relu(self.l1(x))


class Head(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.l2 = Dense(n_in, n_out)

    def forward(self, h, proxy=None):
        return self.l2(h if proxy is None else h + proxy)


class SAGE(nn.Module):
    def __init__(self, n_in, n_classes, hidden, uniform=True):
        super().__init__()
        self.l1 = SAGEConv(n_in, hidden)
        self.l2 = SAGEConv(hidden, n_classes)
        if uniform:
            for p in self.parameters():
                p.data.uniform_()

    def forward(self, x, edge_index):
        return self.l2(F.relu(self.l1(x, edge_index)), edge_index)


def new_heads(in_dim, n_classes, hp):
    return Encoder(in_dim, hp["proxy_dim"]), Head(hp["proxy_dim"], n_classes), Head(hp["proxy_dim"], n_classes)


class SprayModel(nn.Module):
    def __init__(self, in_dim, n_classes, n_nodes, hp):
        super().__init__()
        self.encoder, self.classifier, self.classifier2 = new_heads(in_dim, n_classes, hp)
        self.gnn = SAGE(in_dim, n_classes, hp["hidden"], hp.get("uniform_init", True))
        self.proxy = nn.Parameter(torch.full((n_nodes, hp["proxy_dim"]), hp["proxy_init"]))


def kl(student, teacher):
    return F.kl_div(student, teacher, reduction="batchmean", log_target=True)


class SprayClient:
    def __init__(self, client_id, x, edge_index, y, train_idx, unl_idx, n_classes, hp, weight=None,
                 model=None, device="cpu"):
        self.client_id = client_id
        self.x, self.edge_index, self.y = x.to(device), edge_index.to(device), y.to(device)
        self.train_idx, self.unl = train_idx.to(device), unl_idx.to(device)
        self.n_classes, self.hp, self.weight = n_classes, hp, weight
        self.model = model or SprayModel(x.shape[1], n_classes, x.shape[0], hp)
        self.model.to(device)
        m = self.model
        self.peer = copy.deepcopy(m.classifier2)
        self.opt = torch.optim.Adam(list(m.encoder.parameters()) + list(m.classifier.parameters())
                                    + list(m.classifier2.parameters()), lr=hp["lr"])
        self.opt_gnn = torch.optim.Adam(m.gnn.parameters(), lr=hp["lr"])
        self.opt_proxy = torch.optim.Adam([m.proxy], lr=hp["proxy_lr"])
        ty = self.y[self.train_idx]
        self.label_frac = [float((ty == c).sum()) / len(ty) for c in range(n_classes)]
        self.trace = {}

    def local_update(self, enc, cls, cls2, proxies):
        m, hp, tr = self.model, self.hp, self.train_idx
        m.encoder.load_state_dict(enc)
        m.classifier.load_state_dict(cls)
        # the official client copies the global classifier, not classifier2 (PLAN Section 7)
        m.classifier2.load_state_dict(cls)
        self.peer.load_state_dict(cls2)

        with torch.no_grad():
            h = m.encoder(self.x)
            q = F.softmax(self.peer(h), dim=1)
            conf = q[self.unl].max(dim=1).values
            reliable = torch.cat([tr, self.unl[conf > hp["threshold"]]])
            if self.unl.numel():
                mixed = sum(q[:, c][:, None] * proxies[c] for c in range(self.n_classes))
                m.proxy[self.unl] = mixed[self.unl]
            teacher = F.log_softmax(m.classifier(h, m.proxy), dim=1)

        kd_gnn = []
        m.gnn.train()
        for _ in range(hp["epochs"]):
            self.opt_gnn.zero_grad()
            out = m.gnn(self.x, self.edge_index)
            ce = F.cross_entropy(out[tr], self.y[tr], weight=self.weight)
            kd = kl(F.log_softmax(out[reliable], dim=1), teacher[reliable])
            (ce + hp["lambda_1"] * kd).backward()
            self.opt_gnn.step()
            kd_gnn.append(kd.item())

        with torch.no_grad():
            target = F.log_softmax(m.gnn(self.x, self.edge_index), dim=1)

        kd_mlp, ce_last = [], 0.0
        for _ in range(hp["epochs"]):
            self.opt_proxy.zero_grad()
            self.opt.zero_grad()
            h = m.encoder(self.x)
            out = m.classifier(h, m.proxy)
            out2 = m.classifier2(h)
            ce = F.cross_entropy(out2[tr], self.y[tr], weight=self.weight)
            kd = kl(F.log_softmax(out[tr], dim=1), target[tr])
            (ce + kd).backward()
            self.opt.step()
            self.opt_proxy.step()
            kd_mlp.append(kd.item())
            ce_last = ce.item()

        ty = self.y[tr]
        local = {}
        with torch.no_grad():
            for c in range(self.n_classes):
                rows = tr[ty == c]
                local[c] = m.proxy[rows].mean(0) if rows.numel() else torch.zeros_like(proxies[0])
        self.trace = {"reliable": reliable.cpu(), "kd_gnn": kd_gnn, "kd_mlp": kd_mlp, "ce_mlp": ce_last}
        return (copy.deepcopy(m.encoder.state_dict()), copy.deepcopy(m.classifier.state_dict()),
                copy.deepcopy(m.classifier2.state_dict()), local)

    def gnn_logits(self):
        self.model.gnn.eval()
        with torch.no_grad():
            return self.model.gnn(self.x, self.edge_index)


def weighted_sum(states, coef):
    out = {}
    for s, w in zip(states, coef):
        for k, v in s.items():
            out[k] = out[k] + w * v if k in out else w * v
    return out


def global_proxies(local, label_frac, n_classes):
    # weights are the clients' training label fractions, as in the official server
    res = []
    for c in range(n_classes):
        counts = [f[c] for f in label_frac]
        res.append(sum(p[c] * n for p, n in zip(local, counts)) / sum(counts))
    return res


class SprayAggregator:
    def __init__(self, clients, in_dim, n_classes, hp, device="cpu"):
        self.clients, self.n_classes = clients, n_classes
        n = [int(c.train_idx.numel()) for c in clients]
        self.coef = [v / sum(n) for v in n]
        heads = new_heads(in_dim, n_classes, hp)
        self.states = [copy.deepcopy(h.to(device).state_dict()) for h in heads]
        self.proxies = [0.01 * c * torch.ones(hp["proxy_dim"], device=device) for c in range(n_classes)]

    def round(self):
        res = [c.local_update(*[copy.deepcopy(s) for s in self.states], self.proxies) for c in self.clients]
        self.states = [weighted_sum([r[j] for r in res], self.coef) for j in range(3)]
        self.local = [r[3] for r in res]
        self.proxies = global_proxies(self.local, [c.label_frac for c in self.clients], self.n_classes)

    def snapshot(self):
        return [{k: v.clone() for k, v in s.items()} for s in self.states] + [{"proxies": torch.stack(self.proxies)}]


def val_metrics(p, y, mask):
    from sklearn.metrics import average_precision_score, roc_auc_score

    yt, ps = y[mask].cpu().numpy(), p[mask].cpu().numpy()
    if len(np.unique(yt)) < 2:
        return 0.0, 0.5
    return float(average_precision_score(yt, ps)), float(roc_auc_score(yt, ps))


class FedSprayServer(FederatedServer):
    def __init__(self, clients, agg, fed_cfg):
        init = [copy.deepcopy(c.model.gnn.state_dict()) for c in clients]
        super().__init__(clients=clients, initial_state_dict={}, fed_cfg=fed_cfg)
        self.agg = agg
        self.best_state_dict = init

    def snapshot(self):
        return self.agg.snapshot()

    def run_round(self, round_idx):
        self.agg.round()
        aps, aucs = [], []
        for c in self.clients:
            p = F.softmax(c.gnn_logits(), dim=1)[:, 1]
            ap, auc = val_metrics(p, c.y, c.val_select_mask)
            aps.append(ap)
            aucs.append(auc)
        record = RoundRecord(round_idx=round_idx, avg_train_loss=float(np.mean([c.trace["ce_mlp"] for c in self.clients])),
                             avg_val_ap=float(np.mean(aps)), avg_val_auc=float(np.mean(aucs)),
                             per_client_val_ap={int(c.client_id): float(a) for c, a in zip(self.clients, aps)})
        self.history.append(record)
        if record.avg_val_ap > self.best_val_ap + self.fed_cfg.min_delta:
            self.best_val_ap = record.avg_val_ap
            self.best_state_dict = [copy.deepcopy(c.model.gnn.state_dict()) for c in self.clients]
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


def client_from_fcd(fcd, n_classes, hp, max_pos_weight, device):
    from src.fed.client import FederatedClient

    d = fcd.data
    train_idx = torch.where(d.train_mask)[0]
    unl = torch.where(d.val_mask | d.test_mask)[0] if hp["transductive"] else train_idx[:0]
    weight = None
    if hp["weighted"]:
        yt = d.y[d.train_mask]
        n_pos, n_neg = int((yt == 1).sum()), int((yt == 0).sum())
        weight = torch.tensor([1.0, 1.0 if n_pos == 0 else min(n_neg / n_pos, max_pos_weight)], device=device)
    c = SprayClient(int(fcd.client_id), d.x, d.edge_index, d.y, train_idx, unl, n_classes, hp, weight, device=device)
    holder = type("H", (), {})()
    holder.data, holder.client_id = d, c.client_id
    holder.VAL_SPLIT_SEED = FederatedClient.VAL_SPLIT_SEED
    _, c.val_select_mask = FederatedClient._split_validation_mask(holder)
    c.val_select_mask = c.val_select_mask.to(device)
    c.unmasked = int((~(d.train_mask | d.val_mask | d.test_mask)).sum())
    return c


def run_fedspray(cfg, variant, seed, full_data, in_dim, client_datasets, t_start=None):
    from src.data.federated_dataset import build_global_test_split
    from src.evaluate import metrics_from_scores, tuned_metrics_from_scores
    from src.train import _first, _jsonable, _resolve_fed_cfg

    device = cfg.experiment.device
    hp = settings_from_tags(getattr(variant, "tags", None))
    fed_cfg = _resolve_fed_cfg(cfg, variant).model_copy(update={"algorithm": "fedavg"})
    n_classes = 2

    clients = [client_from_fcd(f, n_classes, hp, float(fed_cfg.max_pos_weight), device) for f in client_datasets]
    agg = SprayAggregator(clients, in_dim, n_classes, hp, device)
    server = FedSprayServer(clients, agg, fed_cfg)
    res = server.run()
    train_time = time.time() - (t_start if t_start is not None else time.time())

    def pooled(states):
        out = np.full(int(full_data.num_nodes), np.nan)
        for c, f, s in zip(clients, client_datasets, states):
            c.model.gnn.load_state_dict(s)
            out[np.asarray(f.global_node_idx)] = F.softmax(c.gnn_logits(), dim=1)[:, 1].cpu().numpy()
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
    out = {
        "algorithm": "fedspray",
        "inference": "per_client_only",
        "fedspray_settings": dict(hp),
        "unlabelled_nodes_used": int(sum(c.unl.numel() for c in clients)),
        "nodes_outside_masks": int(sum(c.unmasked for c in clients)),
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
