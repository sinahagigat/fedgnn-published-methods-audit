# FedGTA gate 2, level 2 (PLAN Section 7): official code and port on the Cora and
# PubMed Louvain partitions shipped with the official repository, 10 paired seeds,
# official settings and evaluation (node-weighted mean client accuracy at the round
# with the best mean validation accuracy). The official training loop is repeated
# here only to also record the test scores, so that AP can be compared as well.
#
#   python tools/fedgta_level2_check.py --fedgta-src <FedGTA repository> --data <folder with Cora/ and PubMed/>
#       --dataset Cora --side official --seeds 0-9

import argparse
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fed import fedgta
from tools.fedgta_level1_check import load_official

SETTINGS = {"Cora": {"moment_type": "hybrid", "num_moments": 6, "gm_alpha": 0.5},
            "PubMed": {"moment_type": "origin", "num_moments": 13, "gm_alpha": 0.65}}


def official_args(name):
    s = SETTINGS[name]
    return types.SimpleNamespace(gnn_model="gamlp", gnn_lr=1e-2, gnn_weight_decay=5e-4, gnn_num_epochs=3,
                                 gnn_dropout=0.5, lp_prop=5, temperature=20, num_rounds=100,
                                 client_sample_ratio=1.0, **s)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def round_eval(outputs, subs, total):
    acc_val = acc_test = 0.0
    for out, sub in zip(outputs, subs):
        pred = out.argmax(1)
        w = sub.num_nodes / total
        acc_val += float((pred[sub.val_idx] == sub.y[sub.val_idx]).double().mean()) * w
        acc_test += float((pred[sub.test_idx] == sub.y[sub.test_idx]).double().mean()) * w
    return acc_val, acc_test


def macro_ap(outputs, subs, n_classes):
    y = torch.cat([s.y[s.test_idx] for s in subs]).numpy()
    p = torch.cat([F.softmax(o, 1)[s.test_idx] for o, s in zip(outputs, subs)]).numpy()
    return float(average_precision_score(np.eye(n_classes)[y], p, average="macro"))


def load_partitions(data, name):
    # the official FGLDataset no longer runs on current torch_geometric; this reads the
    # same ten shipped files and the numbers the official classes take from it
    subs = [torch.load(Path(data) / name / "Client10" / "Louvain" / f"data{i}.pt") for i in range(10)]
    n_classes = int(max(int(s.y.max()) for s in subs)) + 1
    glob = types.SimpleNamespace(num_nodes=sum(s.num_nodes for s in subs))
    return types.SimpleNamespace(subgraphs=subs, input_dim=subs[0].x.shape[1], output_dim=n_classes,
                                 global_data=glob)


def run_official(repo, data, name, seed):
    load_official(repo)
    from federated.fedgta.fedgta_client import FedGTAClient
    from federated.fedgta.fedgta_server import FedGTAServer

    seed_all(seed)
    args = official_args(name)
    ds = load_partitions(data, name)
    server = FedGTAServer(dataset=ds, args=args, device="cpu")
    clients = [FedGTAClient(client_id=i, dataset=ds, args=args, device="cpu") for i in range(10)]
    server.init_model()
    for c in clients:
        c.init_model(server.model.state_dict())
    best = (-1.0, None, None)
    for _ in range(args.num_rounds):
        order = list(range(10))
        random.shuffle(order)
        idx = sorted(order[:10])
        outs = [clients[i].client_execute(round_id=0) for i in idx]
        payload = {"num_local_nodes": [clients[i].num_nodes for i in idx]}
        for o in outs:
            for k, v in o.items():
                payload.setdefault(k, []).append(v)
        res = server.server_execute(server_input=payload)
        for i in idx:
            clients[i].update_local(client_input=res[i])
        evals = [c.task.eval()[2].detach() for c in clients]
        subs = [c.local_subgraph for c in clients]
        av, at = round_eval(evals, subs, server.num_nodes)
        if av > best[0]:
            best = (av, at, macro_ap(evals, subs, ds.output_dim))
    return best


class PortClient:
    def __init__(self, sub, in_dim, n_classes, init_state):
        coo = sub.adj.tocoo()
        self.sub = sub
        self.edge_index = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
        self.model = fedgta.GAMLPNet(in_dim, n_classes, fedgta.GAMLP)
        self.model.load_state_dict(init_state)
        self.model.preprocess(self.edge_index, sub.num_nodes, sub.x, fedgta.GAMLP["r"])
        self.opt = torch.optim.Adam(self.model.parameters(), lr=fedgta.GAMLP["lr"],
                                    weight_decay=fedgta.GAMLP["weight_decay"])
        self.train_idx = torch.where(sub.train_idx)[0]
        self.all_idx = torch.arange(sub.num_nodes)

    def train(self, epochs):
        out = None
        for _ in range(epochs):
            self.model.train()
            loss = F.cross_entropy(self.model(self.train_idx), self.sub.y[self.train_idx])
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            out = self.output()
        return out

    def output(self):
        self.model.eval()
        with torch.no_grad():
            return self.model(self.all_idx)


def run_port(repo, data, name, seed):
    load_official(repo)
    seed_all(seed)
    args = official_args(name)
    hp = dict(fedgta.DEFAULTS, **SETTINGS[name])
    ds = load_partitions(data, name)
    n_classes = ds.output_dim
    init = fedgta.GAMLPNet(ds.input_dim, n_classes, fedgta.GAMLP).state_dict()
    clients = [PortClient(ds.subgraphs[i], ds.input_dim, n_classes, init) for i in range(10)]
    best = (-1.0, None, None)
    for _ in range(args.num_rounds):
        order = list(range(10))
        random.shuffle(order)
        mom, conf, states = [], [], []
        for c in clients:
            soft = F.softmax(c.train(args.gnn_num_epochs), dim=1)
            s = c.sub
            m, cf = fedgta.client_payload(c.edge_index, s.num_nodes, s.y, s.train_idx, s.val_idx | s.test_idx,
                                          soft, n_classes, hp)
            mom.append(m)
            conf.append(cf)
            states.append({k: v.clone() for k, v in c.model.state_dict().items()})
        w = fedgta.personalised_weights(mom, conf, hp["gm_alpha"])
        for i, c in enumerate(clients):
            c.model.load_state_dict(fedgta.combine(states, w[i].tolist()))
        evals = [c.output() for c in clients]
        subs = [c.sub for c in clients]
        av, at = round_eval(evals, subs, ds.global_data.num_nodes)
        if av > best[0]:
            best = (av, at, macro_ap(evals, subs, n_classes))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fedgta-src", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", choices=sorted(SETTINGS), required=True)
    ap.add_argument("--side", choices=["official", "port"], required=True)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    a, _, b = args.seeds.partition("-")
    rows = []
    for seed in range(int(a), int(b or a) + 1):
        fn = run_official if args.side == "official" else run_port
        val, acc, ap_ = fn(args.fedgta_src, args.data, args.dataset, seed)
        rows.append({"seed": seed, "val_acc": val, "test_acc": acc, "test_ap": ap_})
        print(json.dumps(rows[-1]), flush=True)
    out = Path(args.out or ROOT / "checks" / f"fedgta_level2_{args.dataset}_{args.side}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
