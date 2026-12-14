# FedSpray gate 2, level 1 (PLAN Section 7): one round from identical weights on the
# official PubMed partitions; reliable nodes, weighted proxies, local and global class
# proxies, both distillation losses, classifier2 and all weights must match to 1e-6.
#
#   python tools/fedspray_level1_check.py --fedspray-src ../ext_FedSpray --clients 3

import argparse
import contextlib
import copy
import io
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fed import fedspray

TOL = 1e-6
OFFICIAL = {"lr": 0.003, "epochs": 5, "hidden": 64, "lambda_1": 1.0, "proxy_dim": 64}


def load_official(src):
    src = str(Path(src).resolve())
    os.chdir(src)
    if src not in sys.path:
        sys.path.insert(0, src)
    import client, data, server
    return client, data, server


def official_clients(src, seed, k):
    oclient, odata, oserver = load_official(src)
    np.random.seed(seed)
    torch.manual_seed(seed)
    names = sorted(os.listdir("./partition/"))
    ds, n, tr, va, te = odata.load_data("PubMed", "./data/", names)
    k = min(k, n)
    o = OFFICIAL
    clients = [oclient.Client(i, ds, tr[i], va[i], te[i], o["lr"], o["epochs"], o["hidden"], o["lambda_1"],
                              o["proxy_dim"], torch.device("cpu")) for i in range(k)]
    srv = oserver.Server(clients, list(range(k)), tr[:k], ds, o["hidden"], torch.device("cpu"), o["proxy_dim"])
    return ds, clients, srv


def port_from(ds, clients, srv, hp):
    ported = []
    for oc in clients:
        n = len(oc.node_list)
        pc = fedspray.SprayClient(oc.client_id, oc.features, oc.edge_index, oc.labels,
                                  torch.tensor(oc.trainIdx), torch.arange(len(oc.trainIdx), n), ds.num_classes, hp)
        m = pc.model
        m.encoder.load_state_dict(oc.encoder.state_dict())
        m.classifier.load_state_dict(oc.classifier.state_dict())
        m.classifier2.load_state_dict(oc.classifier2.state_dict())
        m.gnn.load_state_dict(oc.gnn.state_dict())
        ported.append(pc)
    agg = fedspray.SprayAggregator(ported, ds.num_node_features, ds.num_classes, hp)
    agg.states = [copy.deepcopy(h.state_dict()) for h in (srv.encoder, srv.classifier, srv.classifier2)]
    return ported, agg


def run_official_round(oclient, oserver, srv):
    log, seen = [], {}

    class Recorder(nn.KLDivLoss):
        def forward(self, a, b):
            out = super().forward(a, b)
            log.append((int(a.shape[0]), float(out.detach())))
            return out

    keep_kl, keep_gp = nn.KLDivLoss, oserver.get_global_proxy

    def gp(*args):
        seen["local"] = args[0]
        seen["global"] = keep_gp(*args)
        return seen["global"]

    nn.KLDivLoss, oserver.get_global_proxy = Recorder, gp
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            srv.train(rounds=1)
    finally:
        nn.KLDivLoss, oserver.get_global_proxy = keep_kl, keep_gp
    return log, seen


def diff(a, b):
    if isinstance(a, dict):
        return max(diff(a[k], b[k]) for k in a)
    return float((torch.as_tensor(a).double() - torch.as_tensor(b).double()).abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fedspray-src", required=True)
    ap.add_argument("--clients", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or ROOT / "checks" / "fedspray_level1.txt").resolve()
    torch.set_num_threads(1)

    oclient, _, oserver = load_official(args.fedspray_src)
    ds, clients, srv = official_clients(args.fedspray_src, args.seed, args.clients)
    hp = dict(fedspray.DEFAULTS, transductive=True, weighted=False)
    ported, agg = port_from(ds, clients, srv, hp)

    log, seen = run_official_round(oclient, oserver, srv)
    agg.round()

    lines, worst = [], 0.0
    e = OFFICIAL["epochs"]
    for i, (oc, pc) in enumerate(zip(clients, ported)):
        part = log[i * 2 * e:(i + 1) * 2 * e]
        rows = {
            "reliable nodes": abs(part[0][0] - len(pc.trace["reliable"])),
            "weighted proxies (validation and test rows)": diff(oc.proxy[len(oc.trainIdx):], pc.model.proxy[pc.unl]),
            "GNN distillation loss": max(abs(a[1] - b) for a, b in zip(part[:e], pc.trace["kd_gnn"])),
            "MLP distillation loss": max(abs(a[1] - b) for a, b in zip(part[e:], pc.trace["kd_mlp"])),
            "local class proxies": diff(seen["local"][i], agg.local[i]),
            "all node proxies": diff(oc.proxy, pc.model.proxy),
            "classifier2": diff(oc.classifier2.state_dict(), pc.model.classifier2.state_dict()),
            "encoder, classifier": max(diff(oc.encoder.state_dict(), pc.model.encoder.state_dict()),
                                       diff(oc.classifier.state_dict(), pc.model.classifier.state_dict())),
            "GNN": diff(oc.gnn.state_dict(), pc.model.gnn.state_dict()),
        }
        lines.append(f"client {i}: {len(pc.trace['reliable'])} reliable of {len(oc.node_list)} nodes")
        for k, v in rows.items():
            lines.append(f"  {k}: {v:.3g}")
            worst = max(worst, v)
    server = {"global encoder, classifier, classifier2": max(diff(srv.encoder.state_dict(), agg.states[0]),
                                                           diff(srv.classifier.state_dict(), agg.states[1]),
                                                           diff(srv.classifier2.state_dict(), agg.states[2])),
              "global class proxies": max(diff(a, b) for a, b in zip(seen["global"], agg.proxies))}
    for k, v in server.items():
        lines.append(f"server {k}: {v:.3g}")
        worst = max(worst, v)

    commit = os.popen("git rev-parse HEAD").read().strip()
    head = [f"FedSpray level 1, official commit {commit}, PubMed, seed {args.seed}, {len(clients)} clients, "
            f"torch {torch.__version__}",
            "The official client loads the server classifier into its local classifier2; the port does the same."]
    tail = [f"largest difference {worst:.3g}, tolerance {TOL}", "RESULT: " + ("PASS" if worst <= TOL else "FAIL")]
    text = "\n".join(head + lines + tail)
    print(text)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    return 0 if worst <= TOL else 1


if __name__ == "__main__":
    sys.exit(main())
