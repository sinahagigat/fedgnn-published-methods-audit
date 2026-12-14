# FedGTA gate 2, level 1 (PLAN Section 7). With the same model outputs as input, the
# port and the official code (github.com/xkLi-Allen/FedGTA) must give the same label
# propagation, moments, confidences, accepted clients and aggregated models, and the
# reimplemented GAMLP the same outputs for the same weights, all to 1e-6.
# The official code multiplies sparse matrices with a float32 C routine on Linux (its
# scipy path for other systems fails on current torch); the routine is replaced here
# by the same product in float32 with scipy.
#
#   python tools/fedgta_level1_check.py --fedgta-src <FedGTA repository>

import argparse
import platform
import sys
import types
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch_geometric.utils import to_undirected

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fed import fedgta

TOL = 1e-6


def load_official(repo):
    # modules the official code imports but never uses on these paths
    for name in ("torchviz", "torch_sparse", "torch_scatter", "ogb", "ogb.nodeproppred"):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                sys.modules[name] = types.SimpleNamespace(make_dot=None, coalesce=None, scatter_add=None,
                                                          PygNodePropPredDataset=None)
    # the shipped partitions are pickled graphs; allow exactly the classes they contain
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:
        from numpy.core.multiarray import _reconstruct
    from scipy.sparse import csr_matrix
    from torch_geometric.data import Data
    from torch_geometric.data.storage import GlobalStorage
    torch.serialization.add_safe_globals([(_reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray,
                                          np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType,
                                          np.dtypes.Int64DType, np.dtypes.Int32DType, np.dtypes.BoolDType,
                                          csr_matrix, Data, GlobalStorage])
    platform.system = lambda: "Linux"
    sys.path.insert(0, str(repo))
    import gnn_model.label_propagation as lp
    import operators.base_operator as bo

    def matmul32(adj, x):
        return adj.astype(np.float32).dot(np.asarray(x, dtype=np.float32))

    lp.csr_sparse_dense_matmul = matmul32
    bo.csr_sparse_dense_matmul = matmul32
    import gnn_model.gm as gm
    import federated.fedgta.fedgta_client as fc
    import federated.fedgta.fedgta_server as fs
    from gnn_model.scalable.sim_gamlp import SimGAMLP
    return lp, gm, fc, fs, SimGAMLP


def random_client(seed, n=40, c=3, p=0.1, f=6):
    g = torch.Generator().manual_seed(seed)
    a = torch.triu(torch.rand(n, n, generator=g) < p, 1)
    ei = to_undirected(a.nonzero().t(), num_nodes=n)
    y = torch.randint(0, c, (n,), generator=g)
    order = torch.randperm(n, generator=g)
    train = torch.zeros(n, dtype=torch.bool)
    val = torch.zeros(n, dtype=torch.bool)
    train[order[: n // 2]] = True
    val[order[n // 2: 3 * n // 4]] = True
    test = ~(train | val)
    soft = F.softmax(torch.randn(n, c, generator=g, dtype=torch.float64), dim=1)
    x = torch.randn(n, f, generator=g)
    adj = sp.coo_matrix((np.ones(ei.shape[1]), (ei[0].numpy(), ei[1].numpy())), shape=(n, n)).tocsr()
    sub = types.SimpleNamespace(y=y, train_idx=train, val_idx=val, test_idx=test, adj=adj, num_nodes=n,
                                to=lambda device: sub)
    return sub, ei, x, soft


def official_payload(lp, gm, fc, sub, soft, c, hp):
    prop = lp.NonParaLP(prop_steps=hp["lp_steps"], num_class=c, subgraph=sub, device="cpu")
    prop.preprocess(soft_label=soft.float())
    raw, dis = prop.propagate()
    num_neig = torch.from_numpy(np.asarray(sub.adj.sum(1)).flatten()).float()
    mom = gm.compute_moment(x=raw, num_moments=hp["num_moments"], dim="v", moment_type=hp["moment_type"])
    return mom.view(-1), float(fc.info_entropy_rev(dis, num_neig))


def check_payloads(lp, gm, fc, fs, report):
    ok = True
    c = 3
    # the last setting raises gm_alpha so that some clients are rejected
    for setting in ({}, fedgta.CORA_SETTING, {"gm_alpha": 0.999}):
        hp = dict(fedgta.DEFAULTS, **setting)
        clients = [random_client(s) for s in range(4)]
        om, oc, pm, pc = [], [], [], []
        for sub, ei, _, soft in clients:
            m, cf = official_payload(lp, gm, fc, sub, soft, c, hp)
            om.append(m.double())
            oc.append(cf)
            m2, cf2 = fedgta.client_payload(ei, sub.num_nodes, sub.y, sub.train_idx, sub.val_idx | sub.test_idx,
                                            soft, c, hp)
            pm.append(m2)
            pc.append(cf2)
        dm = max(float((a - b).abs().max()) for a, b in zip(om, pm))
        dc = max(abs(a - b) / max(1.0, abs(a)) for a, b in zip(oc, pc))

        states = [{"w": torch.randn(5, 3, generator=torch.Generator().manual_seed(10 + i))} for i in range(4)]
        models = [types.SimpleNamespace(state_dict=lambda s=s: s) for s in states]
        server = fs.FedGTAServer.__new__(fs.FedGTAServer)
        server.args = types.SimpleNamespace(gm_alpha=hp["gm_alpha"])
        server.device, server.round_id = "cpu", 0
        out = server.server_execute({"local_models": models, "lp_moment_v": om, "agg_w": oc})
        w = fedgta.personalised_weights(pm, pc, hp["gm_alpha"])
        da = max(float((o["aggregated_model"]["w"] - fedgta.combine(states, w[i].tolist())["w"]).abs().max())
                 for i, o in enumerate(out))
        accepted = [int((w[i] > 0).sum()) for i in range(4)]
        good = dm <= TOL and dc <= TOL and da <= TOL
        ok &= good
        report.append(f"  {hp['moment_type']}/{hp['num_moments']}/{hp['gm_alpha']}: max |moment diff| {dm:.1e}, "
                      f"max rel. confidence diff {dc:.1e}, max |aggregated weight diff| {da:.1e}, "
                      f"clients accepted per receiver {accepted}; {'ok' if good else 'MISMATCH'}")
    return ok


def check_gamlp(SimGAMLP, report):
    sub, ei, x, _ = random_client(7, f=6)
    torch.manual_seed(0)
    off = SimGAMLP(prop_steps=3, r=0.5, feat_dim=6, output_dim=3, hidden_dim=64, num_layers=3, dropout=0.5)
    off.preprocess(sub.adj, x.numpy())
    port = fedgta.GAMLPNet(6, 3, fedgta.GAMLP)
    port.preprocess(ei, sub.num_nodes, x, 0.5)
    so = off.state_dict()
    mapped = {"gate.weight": so["pre_msg_op.learnable_weight.weight"], "gate.bias": so["pre_msg_op.learnable_weight.bias"],
              "unused.weight": so["base_model.linear.weight"], "unused.bias": so["base_model.linear.bias"],
              "act.weight": so["base_model.prelu.weight"]}
    for i in range(3):
        mapped[f"fcs.{i}.weight"] = so[f"base_model.fcs_node_edge.{i}.weight"]
        mapped[f"fcs.{i}.bias"] = so[f"base_model.fcs_node_edge.{i}.bias"]
    port.load_state_dict(mapped)
    off.eval()
    port.eval()
    ok = True
    for label, idx in (("all nodes", torch.arange(sub.num_nodes)), ("training nodes", torch.where(sub.train_idx)[0])):
        with torch.no_grad():
            d = float((off.model_forward(idx, "cpu") - port(idx)).abs().max())
        ok &= d <= TOL
        report.append(f"  GAMLP forward on {label}: max |diff| {d:.1e}; {'ok' if d <= TOL else 'MISMATCH'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fedgta-src", required=True)
    ap.add_argument("--out", default=str(ROOT / "checks" / "fedgta_level1.txt"))
    args = ap.parse_args()
    lp, gm, fc, fs, SimGAMLP = load_official(args.fedgta_src)
    report = ["FedGTA gate 2, level 1", f"official code: {args.fedgta_src}", f"torch {torch.__version__}", "",
              "Label propagation, moments, confidence and personalised aggregation (4 random clients):"]
    ok1 = check_payloads(lp, gm, fc, fs, report)
    report.append("GAMLP with the same weights:")
    ok2 = check_gamlp(SimGAMLP, report)
    report.append(f"RESULT: {'PASS' if ok1 and ok2 else 'FAIL'}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
