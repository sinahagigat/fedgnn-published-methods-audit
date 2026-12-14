# FedGCN gate 2, level 1 (PLAN Section 7).
# Part 1: the port against the official get_in_comm_indexes on a 30-node graph.
# Part 2: official subgraph-local normalisation against the full-graph
# normalisation of the paper's protocol, at every client's own nodes.
#
#   python tools/fedgcn_level1_check.py --fedgcn-src <FedGCN>/src [--data-dir data/elliptic]

import argparse
import importlib
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import to_undirected

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fed.fedgcn import build_lhop_client

TOL = 1e-6


def load_official(src_dir):
    # torch_sparse only wraps the edge lists there; a stand-in is enough if it is missing
    sys.path.insert(0, str(src_dir))
    try:
        import torch_sparse
        stub = False
    except ImportError:
        class SparseTensor:
            def __init__(self, row, col, sparse_sizes):
                self.row, self.col = row, col
        sys.modules["torch_sparse"] = types.SimpleNamespace(SparseTensor=SparseTensor)
        stub = True
    return importlib.import_module("utils"), stub


def official_edges(sp):
    if hasattr(sp, "storage"):
        row, col, _ = sp.coo()
        return torch.stack([row, col])
    return torch.stack([sp.row, sp.col])


@dataclass
class Client:
    client_id: int
    data: Data
    global_node_idx: np.ndarray
    num_nodes: int = 0
    num_edges: int = 0


def lhop(full, assign, k, hops):
    own = np.where(assign == k)[0]
    return build_lhop_client(full, Client(k, Data(), own), hops)


def toy_graph(seed=0, n=30, p=0.12, n_feat=8):
    g = torch.Generator().manual_seed(seed)
    a = torch.triu(torch.rand(n, n, generator=g) < p, 1)
    d = Data(x=torch.randn(n, n_feat, generator=g, dtype=torch.float64),
             y=torch.randint(0, 2, (n,), generator=g),
             edge_index=to_undirected(a.nonzero().t(), num_nodes=n))
    d.train_mask = torch.zeros(n, dtype=torch.bool)
    d.train_mask[torch.randperm(n, generator=g)[:18]] = True
    d.val_mask = torch.zeros(n, dtype=torch.bool)
    d.test_mask = ~d.train_mask
    d.time_step = torch.zeros(n, dtype=torch.long)
    return d, torch.randint(0, 3, (n,), generator=g).numpy()


def norm_entries(edge_index, n, glob):
    ei, w = gcn_norm(edge_index, None, n, False, True, dtype=torch.float64)
    return {(int(glob[a]), int(glob[b])): float(v) for a, b, v in zip(ei[0], ei[1], w)}


def part1(official, report):
    data, assign = toy_graph()
    split = [torch.tensor(np.where(assign == k)[0]) for k in range(3)]
    idx_train = torch.where(data.train_mask)[0]
    idx_test = torch.where(data.test_mask)[0]
    torch.manual_seed(0)
    conv = GCNConv(data.x.shape[1], 4).double()
    ok = True
    for hops in (0, 1, 2):
        comm, train_idx, _, edges = official.get_in_comm_indexes(
            data.edge_index, split, 3, hops, idx_train, idx_test)
        for k in range(3):
            new, _, pg = lhop(data, assign, k, hops)
            og, oe = comm[k], official_edges(edges[k])
            same_nodes = sorted(pg.tolist()) == sorted(og.tolist())
            pe = {(int(pg[a]), int(pg[b])) for a, b in new.data.edge_index.t()}
            same_edges = pe == {(int(og[a]), int(og[b])) for a, b in oe.t()}
            same_train = sorted(pg[new.data.train_mask].tolist()) == sorted(og[train_idx[k]].tolist())
            pn, on = norm_entries(new.data.edge_index, len(pg), pg), norm_entries(oe, len(og), og)
            dn = max(abs(pn[e] - on[e]) for e in pn) if pn.keys() == on.keys() else float("inf")
            pos = {int(g): i for i, g in enumerate(og)}
            hp = conv(new.data.x, new.data.edge_index).detach()
            ho = conv(data.x[og], oe).detach()[[pos[int(g)] for g in pg]]
            dh = (hp - ho).abs().max().item()
            good = same_nodes and same_edges and same_train and dn <= TOL and dh <= TOL
            ok &= good
            report.append(f"  L={hops} client {k}: {len(pg)} nodes, same={same_nodes}; {len(pe)} arcs, "
                          f"same={same_edges}; training nodes same={same_train}; max |norm diff| {dn:.1e}; "
                          f"max |first-layer diff| {dh:.1e}; {'ok' if good else 'MISMATCH'}")
    return ok


def gcn2(x, ei, w, n, params):
    w1, b1, w2, b2 = params
    a = torch.sparse_coo_tensor(torch.stack([ei[1], ei[0]]), w, (n, n)).coalesce()
    h = torch.relu(torch.sparse.mm(a, x @ w1) + b1)
    return torch.sparse.mm(a, h @ w2) + b2


def part2(full, assign, report, label, hops=2):
    g = torch.Generator().manual_seed(1)
    f = full.x.shape[1]
    params = (torch.randn(f, 16, generator=g, dtype=torch.float64), torch.randn(16, generator=g, dtype=torch.float64),
              torch.randn(16, 2, generator=g, dtype=torch.float64), torch.randn(2, generator=g, dtype=torch.float64))
    x = full.x.double()
    n = full.num_nodes
    ei_g, w_g = gcn_norm(full.edge_index, None, n, False, True, dtype=torch.float64)
    worst, bad, total, touched = 0.0, 0, 0, 0
    for k in range(int(assign.max()) + 1):
        new, n_own, order = lhop(full, assign, k, hops)
        ei_l, w_l = gcn_norm(new.data.edge_index, None, len(order), False, True, dtype=torch.float64)
        local = gcn2(x[order], ei_l, w_l, len(order), params)[:n_own]
        keep = torch.zeros(n, dtype=torch.bool)
        keep[order] = True
        m = keep[ei_g[0]] & keep[ei_g[1]]
        pos = torch.full((n,), -1, dtype=torch.long)
        pos[order] = torch.arange(len(order))
        proto = gcn2(x[order], pos[ei_g[:, m]], w_g[m], len(order), params)[:n_own]
        d = (local - proto).abs().max(dim=1).values
        worst = max(worst, float(d.max()))
        bad += int((d > TOL).sum())
        total += n_own
        touched += int(order.numel()) - n_own
    ok = bad == 0
    report.append(f"  {label}: {total} own nodes, {touched} received nodes in all; own nodes whose output "
                  f"differs by more than {TOL:g}: {bad} ({100 * bad / total:.2f}%), max |diff| {worst:.3e}; "
                  f"{'pass' if ok else 'FAIL'}")
    return ok


def elliptic_partitions(data_dir):
    from src.compat import install_config_compat
    import src.config as cfgmod
    install_config_compat(cfgmod)
    from src.data.elliptic import load_elliptic_raw, preprocess_elliptic
    from src.data.partition import partition_graph_federated
    from src.train import _first
    cfg = cfgmod.load_config(str(ROOT / "configs" / "e4_A_fedgcn_L0.yaml"))
    cfg.data.raw_dir = str(Path(data_dir))
    cfg.data.cache_dir = str(Path(data_dir) / "cache")
    full = _first(preprocess_elliptic(load_elliptic_raw(cfg.data), cfg.data))
    for scheme, label in (("louvain", "Elliptic, protocol A/N partition, seed 42"),
                          ("random_node", "Elliptic, protocol R partition, seed 42")):
        pc = cfg.partition.model_copy(update={"scheme": scheme})
        assign, _ = partition_graph_federated(full, pc, 42)
        yield full, np.asarray(assign), label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fedgcn-src", required=True, help="src folder of the official FedGCN repository")
    ap.add_argument("--data-dir", default=None, help="Elliptic data folder; adds the real partitions to part 2")
    ap.add_argument("--out", default=str(ROOT / "checks" / "fedgcn_level1.txt"))
    args = ap.parse_args()
    official, stub = load_official(args.fedgcn_src)
    report = ["FedGCN gate 2, level 1", f"official code: {args.fedgcn_src}",
              "torch_sparse: " + ("not installed; a stand-in holding row and col was used" if stub else "installed"),
              f"torch {torch.__version__}", "",
              "Part 1, port against the official get_in_comm_indexes (30-node graph, 3 clients):"]
    ok1 = part1(official, report)
    report += [f"Part 1: {'PASS' if ok1 else 'FAIL'}", "",
               "Part 2, official subgraph-local normalisation against the protocol's full-graph normalisation, L = 2:"]
    data, assign = toy_graph()
    ok2 = [part2(data, assign, report, "30-node graph, 3 clients")]
    if args.data_dir:
        ok2 += [part2(full, a, report, label) for full, a, label in elliptic_partitions(args.data_dir)]
    report.append(f"Part 2: {'PASS' if all(ok2) else 'FAIL'}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
