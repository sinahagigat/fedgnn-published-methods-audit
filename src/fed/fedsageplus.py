# FedSage+ (Zhang et al., NeurIPS 2021) following the OpenFGL implementation
# (github.com/xkLi-Allen/OpenFGL, commit 5483768, MIT licence: third_party/OpenFGL_LICENSE.txt).
# The node loops of greedy_loss and mend are vectorised and checked against OpenFGL in
# tools/fedsageplus_level1_check.py. Settings are the OpenFGL defaults; rounds and local
# epochs follow the protocol.
# Temporal mode (default): the hidden nodes and the neighbours taken from other clients come
# from the training period only. fedsageplus_transductive keeps OpenFGL, which hides
# validation nodes and samples any node of the other clients.
# A run saves its state after every round and continues from there when it is started again.

from __future__ import annotations

import copy
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

from src.fed.fedspray import val_metrics
from src.fed.server import FederatedServer, RoundRecord

logger = logging.getLogger("fedgnn.fed.fedsageplus")

DEFAULTS = {"hid_dim": 64, "lr": 1e-2, "weight_decay": 5e-4, "dropout": 0.5, "latent_dim": 128,
            "max_pred": 5, "gen_rounds": 10, "hidden_portion": 0.5,
            "num_missing_trade_off": 1, "missing_feat_trade_off": 1, "cls_trade_off": 1}


def settings_from_tags(tags):
    tags = set(tags or [])
    hp = dict(DEFAULTS)
    hp["transductive"] = "fedsageplus_transductive" in tags
    hp["weighted"] = "fedsageplus_weighted_loss" in tags
    return hp


class GraphSAGE(nn.Module):
    def __init__(self, input_dim, hid_dim, output_dim, num_layers=2, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.layers.append(SAGEConv(input_dim, hid_dim))
        for _ in range(num_layers - 2):
            self.layers.append(SAGEConv(hid_dim, hid_dim))
        self.layers.append(SAGEConv(hid_dim, output_dim))

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        for layer in self.layers[:-1]:
            x = F.relu(layer(x, edge_index))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x, self.layers[-1](x, edge_index)


class dGen(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.reg = nn.Linear(latent_dim, 1)

    def forward(self, x):
        return F.relu(self.reg(x))


class fGen(nn.Module):
    def __init__(self, latent_dim, max_pred, feat_shape, dropout):
        super().__init__()
        self.max_pred, self.feat_shape, self.dropout = max_pred, feat_shape, dropout
        self.fc1 = nn.Linear(latent_dim, 256)
        self.fc2 = nn.Linear(256, 2048)
        self.fc_flat = nn.Linear(2048, max_pred * feat_shape)

    def forward(self, x):
        x = x + torch.normal(0, 1, size=x.shape).to(x.device)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.dropout(x, self.dropout, training=self.training)
        x = torch.tanh(self.fc_flat(x))
        return x.view(-1, self.max_pred, self.feat_shape)


def generated_neighbours(pred_degree, pred_feat, max_pred, mask=None):
    k = torch._cast_Int(pred_degree.detach())
    keep = torch.arange(max_pred, device=k.device)[None, :] < k[:, None]
    if mask is not None:
        keep &= mask[:, None]
    return keep.nonzero()[:, 0], pred_feat[keep]


def attach(x, edge_index, y, owners, feats):
    if owners.numel() == 0:
        return torch.clone(x), torch.clone(edge_index), torch.clone(y)
    new = torch.arange(x.shape[0], x.shape[0] + owners.numel(), device=x.device)
    return (torch.vstack((x, feats)), torch.hstack((edge_index, torch.stack((owners, new)))),
            torch.hstack((y, torch.zeros(owners.numel(), dtype=torch.long, device=x.device))))


class NeighGen(nn.Module):
    def __init__(self, input_dim, hid_dim, latent_dim, max_pred, dropout):
        super().__init__()
        self.max_pred = max_pred
        self.encoder = GraphSAGE(input_dim, hid_dim, latent_dim, num_layers=2, dropout=dropout)
        self.dGen = dGen(latent_dim)
        self.fGen = fGen(latent_dim, max_pred, input_dim, dropout)

    def forward(self, data, mask=None):
        _, z = self.encoder(data)
        pred_degree = self.dGen(z).squeeze()
        pred_feat = self.fGen(z)
        owners, feats = generated_neighbours(pred_degree, pred_feat, self.max_pred, mask)
        x, ei, y = attach(data.x, data.edge_index, data.y, owners, feats)
        return pred_degree, pred_feat, Data(x=x, edge_index=ei, y=y)


class LocSAGEPlus(nn.Module):
    def __init__(self, input_dim, hid_dim, latent_dim, output_dim, max_pred, dropout):
        super().__init__()
        self.neighGen = NeighGen(input_dim, hid_dim, latent_dim, max_pred, dropout)
        self.classifier = GraphSAGE(input_dim, hid_dim, output_dim, num_layers=2, dropout=dropout)
        self.phase = 0

    def forward(self, data, mask=None):
        if self.phase == 0:
            self.output_pred_degree, self.output_pred_neig_feat, mended = self.neighGen(data, mask)
            return self.classifier(mended)
        return self.classifier(data)


def greedy_loss(pred_feats, true_feats, pred_missing, true_missing, max_pred):
    true_feats = true_feats[:pred_feats.shape[0]]
    tm = torch.clip(true_missing, 0, max_pred).long()
    pm = torch.clip(pred_missing, 0, max_pred).long()
    d = ((pred_feats[:, :, None, :].float() - true_feats[:, None, :, :].float()) ** 2).mean(-1)
    k = torch.arange(max_pred, device=d.device)
    best = d.masked_fill(k[None, None, :] >= tm[:, None, None], float("inf")).min(-1).values
    used = (k[None, :] < pm[:, None]) & (tm[:, None] > 0)
    if not used.any():
        # OpenFGL returns a constant here, so fGen gets no gradient and Adam leaves it alone
        return pred_feats.new_zeros(())
    return torch.where(used, best, torch.zeros_like(best)).mean()


def subgraph(x, edge_index, y, node_list):
    pos = torch.full((x.shape[0],), -1, dtype=torch.long)
    pos[torch.tensor(node_list, dtype=torch.long)] = torch.arange(len(node_list))
    src, dst = pos[edge_index[0].cpu()], pos[edge_index[1].cpu()]
    keep = (src >= 0) & (dst >= 0)
    sub = Data(x=x[node_list], edge_index=torch.stack((src[keep], dst[keep])).to(x.device), y=y[node_list])
    sub.global_map = dict(enumerate(node_list))
    return sub


class SageClient:
    def __init__(self, client_id, x, edge_index, y, train_mask, val_mask, test_mask, n_classes, hp,
                 weight=None, device="cpu"):
        self.client_id, self.hp, self.weight, self.device = client_id, hp, weight, device
        self.x, self.edge_index, self.y = x.to(device), edge_index.to(device), y.to(device)
        self.train_mask, self.val_mask, self.test_mask = train_mask.to(device), val_mask.to(device), test_mask.to(device)
        self.num_samples, self.num_feats = x.shape[0], x.shape[1]
        self.model = LocSAGEPlus(self.num_feats, hp["hid_dim"], hp["latent_dim"], n_classes, hp["max_pred"],
                                 hp["dropout"]).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        self.filled = self.filled_eval = None
        self.train_loss = 0.0
        self.impaired, self.num_missing, self.missing_feat, self.original_neighbors = self.impair()
        pool = self.train_mask if not hp["transductive"] else torch.ones_like(self.train_mask)
        # in temporal mode only training nodes are mended during training, so later features cannot
        # change how many nodes are generated and with it the dropout draws
        self.mend_mask = None if hp["transductive"] else self.impaired["train_mask"]
        self.pool = [int(i) for i in pool.nonzero().flatten() if self.original_neighbors[int(i)]]

    def impair(self):
        P, hp = self.hp["max_pred"], self.hp
        hide_from = self.val_mask if hp["transductive"] else self.train_mask
        hide_len = int(hp["hidden_portion"] * hide_from.sum())
        could_hide = hide_from.nonzero().squeeze().tolist()
        hide = np.random.choice(could_hide, hide_len, replace=False)
        remained = list(set(range(self.num_samples)) - set(hide))
        sub = subgraph(self.x, self.edge_index, self.y, remained)

        original = {i: set() for i in range(self.num_samples)}
        for s, t in self.edge_index.t().tolist():
            if s != t:
                original[s].add(t)
                original[t].add(s)
        local = {i: set() for i in range(sub.x.shape[0])}
        for s, t in sub.edge_index.t().tolist():
            if s != t:
                local[s].add(t)
                local[t].add(s)

        num_missing, missing_feat = [], []
        zeros = torch.zeros((P, self.num_feats), device=self.device)
        for i in range(sub.x.shape[0]):
            g = sub.global_map[i]
            missing = original[g] - {sub.global_map[j] for j in local[i]}
            n = len(original[g]) - len(local[i])
            num_missing.append(n)
            if n == 0:
                missing_feat.append(zeros)
            elif n <= P:
                pad = torch.zeros((max(0, P - n), self.num_feats), device=self.device)
                missing_feat.append(torch.vstack((self.x[list(missing)], pad)).view(P, self.num_feats))
            else:
                missing_feat.append(self.x[list(missing)[:P]].view(P, self.num_feats))

        idx = torch.tensor(remained, dtype=torch.long, device=self.device)
        impaired = {"data": sub, "train_mask": self.train_mask[idx], "val_mask": self.val_mask[idx],
                    "test_mask": self.test_mask[idx]}
        return (impaired, torch.tensor(num_missing).squeeze().float().to(self.device),
                torch.stack(missing_feat, 0), original)

    def targets_from(self, other, n):
        P = self.hp["max_pred"]
        if self.hp["transductive"]:
            draw = lambda size: np.random.choice(other.num_samples, size)
        else:
            draw = lambda size: np.asarray(other.pool)[np.random.choice(len(other.pool), size)]
        feats = []
        for node in draw(n):
            nb = other.original_neighbors[node]
            while len(nb) == 0:
                node = draw(1)[0]
                nb = other.original_neighbors[node]
            for j in np.random.choice(list(nb), P):
                feats.append(other.x[j])
        return torch.stack(feats, 0).view(-1, P, self.num_feats)

    def gen_loss(self, logits, clients):
        hp, m = self.hp, self.impaired["train_mask"]
        data = self.impaired["data"]
        pred_degree = self.model.output_pred_degree
        pred_feat = self.model.output_pred_neig_feat
        loss_missing = F.smooth_l1_loss(pred_degree[m], self.num_missing[m])
        loss_feat = greedy_loss(pred_feat[m], self.missing_feat[m], pred_degree[m], self.num_missing[m], hp["max_pred"])
        loss_label = F.cross_entropy(logits[:data.x.shape[0]][m], data.y[m], weight=self.weight)
        loss_other = 0
        n = int(self.train_mask.sum())
        for other in clients:
            if other is not self:
                loss_other += greedy_loss(pred_feat[m], self.targets_from(other, n), pred_degree[m],
                                          self.num_missing[m], hp["max_pred"])
        return (hp["num_missing_trade_off"] * loss_missing + hp["missing_feat_trade_off"] * loss_feat
                + hp["cls_trade_off"] * loss_label + hp["missing_feat_trade_off"] * loss_other) / len(clients)

    def train_gen(self, clients, epochs):
        self.model.phase = 0
        self.model.train()
        for _ in range(epochs):
            self.opt.zero_grad()
            _, logits = self.model(self.impaired["data"], self.mend_mask)
            loss = self.gen_loss(logits, clients)
            loss.backward()
            self.opt.step()
        self.train_loss = loss.item()

    def generate(self, mask):
        self.model.forward(self.impaired["data"], mask)
        gmap = self.impaired["data"].global_map
        local, feats = generated_neighbours(self.model.output_pred_degree, self.model.output_pred_neig_feat,
                                            self.hp["max_pred"], mask)
        return torch.tensor([gmap[int(i)] for i in local], dtype=torch.long, device=self.device), feats

    def fill(self):
        with torch.no_grad():
            owners, feats = self.generate(self.mend_mask)
            x, ei, y = attach(self.x, self.edge_index, self.y, owners, feats)
            self.filled = Data(x=x, edge_index=ei, y=y)
            if self.mend_mask is None:
                self.filled_eval = self.filled
            else:
                # the later nodes get their neighbours for inference only, outside the training RNG stream
                with torch.random.fork_rng():
                    o, f = self.generate(~self.mend_mask)
                x, ei, y = attach(self.x, self.edge_index, self.y, torch.cat((owners, o)), torch.cat((feats, f)))
                self.filled_eval = Data(x=x, edge_index=ei, y=y)
        self.model.phase = 1

    def train_cls(self, global_cls, epochs):
        self.model.classifier.load_state_dict(global_cls)
        self.model.phase = 1
        self.model.train()
        m = torch.zeros(self.filled.x.shape[0], dtype=torch.bool, device=self.device)
        m[:self.num_samples] = self.train_mask
        for _ in range(epochs):
            self.opt.zero_grad()
            _, logits = self.model(self.filled)
            loss = F.cross_entropy(logits[m], self.filled.y[m], weight=self.weight)
            loss.backward()
            self.opt.step()
        self.train_loss = loss.item()

    def scores(self, classifier_state=None, filled=None):
        model = self.model.classifier
        if classifier_state is not None:
            keep = copy.deepcopy(model.state_dict())
            model.load_state_dict(classifier_state)
        model.eval()
        if filled is None:
            filled = self.filled_eval if self.filled_eval is not None else Data(x=self.x, edge_index=self.edge_index)
        with torch.no_grad():
            p = F.softmax(model(filled)[1][:self.num_samples], dim=1)[:, 1]
        if classifier_state is not None:
            model.load_state_dict(keep)
        return p


def average_classifiers(clients):
    w = 1 / len(clients)
    out = {}
    for c in clients:
        for k, v in c.model.classifier.state_dict().items():
            out[k] = out[k] + w * v if k in out else w * v
    return out


def cls_ids(client):
    return [i for i, (name, _) in enumerate(client.model.named_parameters()) if name.startswith("classifier.")]


RESUME = True


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load_checkpoint(path):
    try:
        return torch.load(path, weights_only=False)
    except Exception as e:
        logger.warning(f"cannot read {path} ({e}), ignoring it")
        return None


class FedSagePlusServer(FederatedServer):
    def __init__(self, clients, hp, fed_cfg, ckpt=None):
        super().__init__(clients=clients, initial_state_dict={}, fed_cfg=fed_cfg)
        self.hp, self.ckpt, self.global_cls = hp, ckpt, None
        self.light = ckpt.with_suffix(".light.pt") if ckpt is not None else None
        self.base_round = None
        self.best_state_dict = [(copy.deepcopy(c.model.classifier.state_dict()), False) for c in clients]

    def snapshot(self):
        return [self.global_cls or {}]

    def run_round(self, round_idx):
        r, gen, E = round_idx - 1, self.hp["gen_rounds"], self.fed_cfg.local_epochs
        for c in self.clients:
            if r < gen:
                c.train_gen(self.clients, E)
            else:
                if c.filled is None:
                    c.fill()
                c.train_cls(self.global_cls, E)
        if r >= gen - 1:
            self.global_cls = average_classifiers(self.clients)
            if r == gen - 1:
                for c in self.clients:
                    c.model.phase = 1

        aps, aucs = [], []
        for c in self.clients:
            ap, auc = val_metrics(c.scores(), c.y[:c.num_samples], c.val_select_mask)
            aps.append(ap)
            aucs.append(auc)
        record = RoundRecord(round_idx=round_idx, avg_train_loss=float(np.mean([c.train_loss for c in self.clients])),
                             avg_val_ap=float(np.mean(aps)), avg_val_auc=float(np.mean(aucs)),
                             per_client_val_ap={int(c.client_id): float(a) for c, a in zip(self.clients, aps)})
        self.history.append(record)
        if record.avg_val_ap > self.best_val_ap + self.fed_cfg.min_delta:
            self.best_val_ap, self.best_round_idx = record.avg_val_ap, round_idx
            self.best_state_dict = [(copy.deepcopy(c.model.classifier.state_dict()), c.filled is not None)
                                    for c in self.clients]
            self._rounds_without_improve = 0
        else:
            self._rounds_without_improve += 1
        if self._rounds_without_improve >= self.fed_cfg.patience:
            self.converged = True
            if self.es_state_dict is None:
                self.es_state_dict = copy.deepcopy(self.best_state_dict)
                self.es_best_round_idx, self.es_stop_round = self.best_round_idx, round_idx
        logger.info(f"server | round {round_idx}/{self.fed_cfg.num_rounds} | train_loss={record.avg_train_loss:.4f} | "
                    f"val_ap={record.avg_val_ap:.4f} | best_val_ap={self.best_val_ap:.4f} @ round "
                    f"{self.best_round_idx} | patience={self._rounds_without_improve}/{self.fed_cfg.patience} | "
                    f"converged={self.converged}")
        return record

    def save(self, round_idx):
        if self.ckpt is None:
            return
        keys = ["history", "best_val_ap", "best_round_idx", "best_state_dict", "_rounds_without_improve",
                "converged", "es_state_dict", "es_best_round_idx", "es_stop_round", "global_cls"]
        server = {k: getattr(self, k) for k in keys}
        rng = (torch.get_rng_state(), np.random.get_state(), random.getstate())
        filled = all(c.filled is not None for c in self.clients)
        if filled and self.base_round is not None:
            # only the classifiers change after the generator phase
            clients = []
            for c in self.clients:
                opt = c.opt.state_dict()["state"]
                clients.append((c.model.classifier.state_dict(), {i: opt[i] for i in cls_ids(c) if i in opt},
                                c.train_loss))
            atomic_save({"round": round_idx, "server": server, "clients": clients, "rng": rng}, self.light)
            return
        state = {"round": round_idx, "server": server, "rng": rng,
                 "clients": [(c.model.state_dict(), c.opt.state_dict(), c.model.phase, c.train_loss)
                             for c in self.clients],
                 "filled": [(c.filled, c.filled_eval) for c in self.clients] if filled else None}
        atomic_save(state, self.ckpt)
        if filled:
            self.base_round = round_idx

    def restore(self):
        if self.ckpt is None or not self.ckpt.exists():
            return 0
        state = load_checkpoint(self.ckpt)
        if state is None:
            return 0
        self.apply(state)
        for c, (model, opt, phase, loss) in zip(self.clients, state["clients"]):
            c.model.load_state_dict(model)
            c.opt.load_state_dict(opt)
            c.model.phase, c.train_loss = phase, loss
        if state["filled"] is not None:
            for c, (f, fe) in zip(self.clients, state["filled"]):
                c.filled, c.filled_eval = f, fe
            self.base_round = state["round"]
        if self.base_round is not None and self.light.exists():
            light = load_checkpoint(self.light)
            if light is not None and light["round"] > state["round"]:
                self.apply(light)
                for c, (cls, opt, loss) in zip(self.clients, light["clients"]):
                    c.model.classifier.load_state_dict(cls)
                    full = c.opt.state_dict()
                    full["state"].update(opt)
                    c.opt.load_state_dict(full)
                    c.train_loss = loss
                state = light
        logger.info(f"resumed from {self.ckpt} after round {state['round']}")
        return state["round"]

    def apply(self, state):
        for k, v in state["server"].items():
            setattr(self, k, v)
        t, n, p = state["rng"]
        torch.set_rng_state(t)
        np.random.set_state(n)
        random.setstate(p)

    def run(self):
        start = self.restore()
        for round_idx in range(start + 1, self.fed_cfg.num_rounds + 1):
            self.run_round(round_idx)
            self.save(round_idx)
            if self.converged and self.fed_cfg.early_stop_enabled:
                break
        return {"best_state_dict": self.best_state_dict, "best_val_ap": self.best_val_ap,
                "best_round_idx": self.best_round_idx, "converged": self.converged,
                "total_rounds_run": len(self.history), "history": self.history,
                "es_state_dict": self.es_state_dict, "es_best_round_idx": self.es_best_round_idx,
                "es_stop_round": self.es_stop_round}

    def finish(self):
        if self.ckpt is not None:
            for p in (self.ckpt, self.light, self.ckpt.with_suffix(".tmp"), self.light.with_suffix(".tmp")):
                p.unlink(missing_ok=True)


def client_from_fcd(fcd, n_classes, hp, max_pos_weight, device):
    from src.fed.client import FederatedClient

    d = fcd.data
    weight = None
    if hp["weighted"]:
        yt = d.y[d.train_mask]
        n_pos, n_neg = int((yt == 1).sum()), int((yt == 0).sum())
        weight = torch.tensor([1.0, 1.0 if n_pos == 0 else min(n_neg / n_pos, max_pos_weight)], device=device)
    c = SageClient(int(fcd.client_id), d.x, d.edge_index, d.y, d.train_mask, d.val_mask, d.test_mask,
                   n_classes, hp, weight, device)
    holder = type("H", (), {})()
    holder.data, holder.client_id = d, c.client_id
    holder.VAL_SPLIT_SEED = FederatedClient.VAL_SPLIT_SEED
    _, c.val_select_mask = FederatedClient._split_validation_mask(holder)
    c.val_select_mask = c.val_select_mask.to(device)
    return c


def run_fedsageplus(cfg, variant, seed, full_data, in_dim, client_datasets, t_start=None):
    from src.data.federated_dataset import build_global_test_split
    from src.evaluate import metrics_from_scores, tuned_metrics_from_scores
    from src.train import _first, _jsonable, _resolve_fed_cfg

    device = cfg.experiment.device
    hp = settings_from_tags(getattr(variant, "tags", None))
    fed_cfg = _resolve_fed_cfg(cfg, variant).model_copy(update={"algorithm": "fedavg"})
    ckpt = None
    if RESUME:
        ckpt = Path("checkpoints") / f"{cfg.experiment.tag}_{cfg.partition.strategy}_{variant.name}_seed{seed}.pt"
        ckpt.parent.mkdir(exist_ok=True)

    clients = [client_from_fcd(f, 2, hp, float(fed_cfg.max_pos_weight), device) for f in client_datasets]
    server = FedSagePlusServer(clients, hp, fed_cfg, ckpt)
    res = server.run()
    train_time = time.time() - (t_start if t_start is not None else time.time())

    def pooled(states):
        out = np.full(int(full_data.num_nodes), np.nan)
        for c, f, (cls, filled) in zip(clients, client_datasets, states):
            data = c.filled_eval if filled else Data(x=c.x, edge_index=c.edge_index)
            out[np.asarray(f.global_node_idx)] = c.scores(cls, data).cpu().numpy()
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
        "algorithm": "fedsageplus",
        "inference": "per_client_only",
        "fedsageplus_settings": dict(hp),
        "generated_nodes": [int(c.filled_eval.x.shape[0] - c.num_samples) if c.filled is not None else 0 for c in clients],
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
    server.finish()
    return out
