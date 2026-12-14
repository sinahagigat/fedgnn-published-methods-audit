# FedSpray gate 2, level 2 (PLAN Section 7): official code and port on the official
# PubMed partitions, 10 paired seeds, official settings and evaluation (test accuracy at
# the round with the lowest validation loss, 500 rounds). The official run is left as it
# is; its client statistics are only recorded so that macro AP can be compared too.
#
#   python tools/fedspray_level2_check.py --fedspray-src ../ext_FedSpray --side official --seeds 0-9

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch_geometric.utils import subgraph

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fed import fedspray
from tools.fedspray_level1_check import OFFICIAL, load_official

ROUNDS = 500


def macro_ap(probs, labels, n_classes):
    p = torch.cat(probs).numpy()
    y = torch.cat(labels).numpy()
    return float(average_precision_score(np.eye(n_classes)[y], p, average="macro"))


def pick(rounds, n_classes):
    best, out = 1e6, None
    for r in rounds:
        val_loss = sum(x["val_loss"] for x in r) / sum(x["n_val"] for x in r)
        if val_loss < best:
            best = val_loss
            acc = sum(x["correct_test"] for x in r) / sum(x["n_test"] for x in r)
            out = (val_loss, acc, macro_ap([x["p"] for x in r], [x["y"] for x in r], n_classes))
    return out


def splits(src, seed):
    _, odata, _ = load_official(src)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return odata.load_data("PubMed", "./data/", sorted(os.listdir("./partition/")))


def run_official(src, seed):
    oclient, _, oserver = load_official(src)
    ds, k, tr, va, te = splits(src, seed)
    o = OFFICIAL
    clients = [oclient.Client(i, ds, tr[i], va[i], te[i], o["lr"], o["epochs"], o["hidden"], o["lambda_1"],
                              o["proxy_dim"], torch.device("cpu")) for i in range(k)]
    srv = oserver.Server(clients, list(range(k)), tr, ds, o["hidden"], torch.device("cpu"), o["proxy_dim"])
    seen = []
    keep = oclient.Client.stats

    def stats(self):
        r = keep(self)
        with torch.no_grad():
            p = F.softmax(self.gnn(self.features, self.edge_index)[0], dim=1)[self.testIdx]
        seen.append({"val_loss": r[1], "n_val": r[2], "n_test": r[3], "correct_test": r[6],
                     "p": p, "y": self.labels[self.testIdx]})
        return r

    oclient.Client.stats = stats
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            acc, _ = srv.train(rounds=ROUNDS)
    finally:
        oclient.Client.stats = keep
    res = pick([seen[i:i + k] for i in range(0, len(seen), k)], ds.num_classes)
    assert abs(res[1] - acc) < 1e-12, "recorded accuracy differs from the official one"
    return res


def run_port(src, seed):
    ds, k, tr, va, te = splits(src, seed)
    g = ds[0]
    hp = dict(fedspray.DEFAULTS, transductive=True, weighted=False)
    clients = []
    for i in range(k):
        nodes = torch.tensor(tr[i] + va[i] + te[i], dtype=torch.long)
        ei, _ = subgraph(nodes, g.edge_index, relabel_nodes=True, num_nodes=g.num_nodes)
        c = fedspray.SprayClient(i, g.x[nodes], ei, g.y[nodes], torch.arange(len(tr[i])),
                                 torch.arange(len(tr[i]), len(nodes)), ds.num_classes, hp)
        c.val_idx = torch.arange(len(tr[i]), len(tr[i]) + len(va[i]))
        c.test_idx = torch.arange(len(tr[i]) + len(va[i]), len(nodes))
        clients.append(c)
    agg = fedspray.SprayAggregator(clients, ds.num_node_features, ds.num_classes, hp)
    rounds = []
    for _ in range(ROUNDS):
        agg.round()
        r = []
        for c in clients:
            out = c.gnn_logits()
            r.append({"val_loss": F.cross_entropy(out[c.val_idx], c.y[c.val_idx]).item() * len(c.val_idx),
                      "n_val": len(c.val_idx), "n_test": len(c.test_idx),
                      "correct_test": int((out.argmax(1)[c.test_idx] == c.y[c.test_idx]).sum()),
                      "p": F.softmax(out, dim=1)[c.test_idx], "y": c.y[c.test_idx]})
        rounds.append(r)
    return pick(rounds, ds.num_classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fedspray-src", required=True)
    ap.add_argument("--side", choices=["official", "port"], required=True)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or ROOT / "checks" / f"fedspray_level2_PubMed_{args.side}.json").resolve()
    torch.set_num_threads(1)
    a, _, b = args.seeds.partition("-")
    rows = []
    for seed in range(int(a), int(b or a) + 1):
        fn = run_official if args.side == "official" else run_port
        val_loss, acc, ap_ = fn(args.fedspray_src, seed)
        rows.append({"seed": seed, "val_loss": val_loss, "test_acc": acc, "test_ap": ap_})
        print(json.dumps(rows[-1]), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
