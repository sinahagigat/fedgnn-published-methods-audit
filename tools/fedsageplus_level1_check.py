# FedSage+ check against OpenFGL on Cora split over three clients (OpenFGL's transductive
# setting): impaired graphs, missing-neighbour targets, the filled graphs and the averaged
# classifier must be equal, and in every NeighGen and classifier epoch the loss and the
# gradients must agree to 1e-5 from the same weights and random state. Weights are synced
# after each step, because Adam turns float noise in near-zero gradients into lr-sized steps.
#
#   python tools/fedsageplus_level1_check.py --openfgl-src ../ext_OpenFGL --data ../ext_OpenFGL/cora

import argparse
import ast
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fed import fedsageplus as port

TOL = 1e-5


def load_openfgl(src):
    src = Path(src).resolve() / "openfgl"

    def module(name, path=None, **attrs):
        m = types.ModuleType(name)
        m.__path__ = []
        if path is not None:
            spec = importlib.util.spec_from_file_location(name, path)
            m = importlib.util.module_from_spec(spec)
            sys.modules[name] = m
            spec.loader.exec_module(m)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    for name in ["openfgl", "openfgl.flcore", "openfgl.data", "openfgl.utils", "openfgl.model",
                 "openfgl.flcore.fedsage_plus"]:
        module(name)
    module("openfgl.flcore.base", BaseClient=object, BaseServer=object)
    module("openfgl.utils.metrics", compute_supervised_metrics=lambda **k: {})

    tree = ast.parse((src / "data" / "simulation.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_subgraph_pyg_data")
    ns = {"torch": torch, "Data": Data, "tqdm": lambda x, **k: x}
    exec(compile(ast.Module([fn], []), "simulation.py", "exec"), ns)
    module("openfgl.data.simulation", get_subgraph_pyg_data=ns["get_subgraph_pyg_data"])

    module("openfgl.model.graphsage", src / "model" / "graphsage.py")
    base = src / "flcore" / "fedsage_plus"
    cfg = module("openfgl.flcore.fedsage_plus.fedsage_plus_config", base / "fedsage_plus_config.py")
    module("openfgl.flcore.fedsage_plus._utils", base / "_utils.py")
    loc = module("openfgl.flcore.fedsage_plus.locsage_plus", base / "locsage_plus.py")
    cli = module("openfgl.flcore.fedsage_plus.client", base / "client.py")
    return cfg.config, loc.LocSAGEPlus, cli.FedSagePlusClient


def cora_clients(root, n_clients, seed):
    g = Planetoid(root, "Cora")[0]
    rng = np.random.default_rng(seed)
    owner = rng.integers(0, n_clients, g.num_nodes)
    out = []
    for c in range(n_clients):
        nodes = torch.tensor(np.flatnonzero(owner == c))
        sub = port.subgraph(g.x, g.edge_index, g.y, nodes.tolist())
        n = len(nodes)
        split = rng.permutation(n)
        masks = [torch.zeros(n, dtype=torch.bool) for _ in range(3)]
        masks[0][split[: int(0.4 * n)]] = True
        masks[1][split[int(0.4 * n): int(0.7 * n)]] = True
        masks[2][split[int(0.7 * n):]] = True
        out.append((sub, *masks))
    return out, int(g.y.max()) + 1


class Fake:
    pass


def diff(a, b):
    if isinstance(a, dict):
        return max(diff(a[k], b[k]) for k in a)
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    if a.shape != b.shape:
        return float("inf")
    return float((a.double() - b.double()).abs().max()) if a.numel() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openfgl-src", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--clients", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "checks" / "fedsageplus_level1.txt"))
    args = ap.parse_args()
    torch.set_num_threads(1)

    config, OfLocSAGEPlus, OfClient = load_openfgl(args.openfgl_src)
    hp = dict(port.DEFAULTS, transductive=True, weighted=False)
    for k in ["hidden_portion", "latent_dim", "max_pred", "gen_rounds"]:
        assert hp[k] == config[k], k
    data, n_classes = cora_clients(args.data, args.clients, args.seed)

    lines, worst = [], 0.0

    def report(name, value):
        nonlocal worst
        worst = max(worst, value)
        lines.append(f"  {name}: {value:.3g}")

    fakes, ports = [], []
    for i, (sub, tr, va, te) in enumerate(data):
        f = Fake()
        f.client_id, f.device = i, torch.device("cpu")
        sub.num_global_classes = n_classes
        f.task = types.SimpleNamespace(data=sub, train_mask=tr, val_mask=va, test_mask=te, num_samples=sub.x.shape[0],
                                       num_feats=sub.x.shape[1], device=f.device)
        np.random.seed(args.seed + i)
        (f.splitted_impaired_data, f.num_missing, f.missing_feat,
         f.original_neighbors, f.impaired_neighbors) = OfClient.get_impaired_subgraph(f)
        np.random.seed(args.seed + i)
        c = port.SageClient(i, sub.x, sub.edge_index, sub.y, tr, va, te, n_classes, hp)

        torch.manual_seed(args.seed + 10 + i)
        f.task.model = OfLocSAGEPlus(input_dim=sub.x.shape[1], hid_dim=hp["hid_dim"], latent_dim=hp["latent_dim"],
                                     output_dim=n_classes, max_pred=hp["max_pred"], dropout=hp["dropout"])
        c.model.load_state_dict(f.task.model.state_dict())
        f.task.optim = torch.optim.Adam(f.task.model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])

        fi, pi = f.splitted_impaired_data, c.impaired
        lines.append(f"client {i}: {sub.x.shape[0]} nodes, {pi['data'].x.shape[0]} after hiding")
        report("impaired graph", max(diff(fi["data"].x, pi["data"].x), diff(fi["data"].edge_index, pi["data"].edge_index),
                                     float(fi["data"].global_map != pi["data"].global_map)))
        report("impaired masks", max(diff(fi[k], pi[k]) for k in ["train_mask", "val_mask", "test_mask"]))
        report("missing-neighbour counts and features", max(diff(f.num_missing, c.num_missing),
                                                           diff(f.missing_feat, c.missing_feat)))
        fakes.append(f)
        ports.append(c)

    pool = {"sampled_clients": list(range(len(fakes)))}
    for f in fakes:
        pool[f"client_{f.client_id}"] = {"num_samples": f.task.num_samples, "feat": f.task.data.x,
                                         "original_neighbors": f.original_neighbors}
    for f in fakes:
        f.message_pool, f.phase = pool, 0

    def grads(model):
        return {n: (p.grad if p.grad is not None else torch.zeros_like(p)) for n, p in model.named_parameters()}

    def sync(f, c):
        c.model.load_state_dict(f.task.model.state_dict())
        c.opt.load_state_dict(f.task.optim.state_dict())

    for f, c in zip(fakes, ports):
        lines.append(f"client {c.client_id}, {args.epochs} NeighGen epochs, each from the same weights")
        f.task.model.train()
        loss_gap, grad_gap, generated = 0.0, 0.0, 0
        for e in range(args.epochs):
            np.random.seed(args.seed + 100 * (e + 1) + f.client_id)
            torch.manual_seed(args.seed + 100 * (e + 1) + f.client_id)
            f.task.optim.zero_grad()
            _, logits = f.task.model.forward(f.splitted_impaired_data["data"])
            loss = OfClient.get_custom_loss_fn(f)(None, logits, f.splitted_impaired_data["data"].y,
                                                  f.splitted_impaired_data["train_mask"])
            loss.backward()
            np.random.seed(args.seed + 100 * (e + 1) + c.client_id)
            torch.manual_seed(args.seed + 100 * (e + 1) + c.client_id)
            c.train_gen(ports, 1)
            generated = max(generated, int((torch._cast_Int(c.model.output_pred_degree) > 0).sum()))
            loss_gap = max(loss_gap, abs(loss.item() - c.train_loss))
            grad_gap = max(grad_gap, diff(grads(f.task.model), grads(c.model)))
            f.task.optim.step()
            sync(f, c)
        lines.append(f"  most nodes with generated neighbours in an epoch: {generated}")
        report("loss", loss_gap)
        report("gradients", grad_gap)

    for f, c in zip(fakes, ports):
        torch.manual_seed(args.seed + 200 + f.client_id)
        filled = OfClient.get_filled_subgraph(f)
        torch.manual_seed(args.seed + 200 + c.client_id)
        c.fill()
        lines.append(f"client {c.client_id} filled graph: {c.filled.x.shape[0] - c.num_samples} generated nodes")
        report("filled graph", max(diff(filled["data"].x, c.filled.x), diff(filled["data"].edge_index, c.filled.edge_index)))
        f.filled = filled

    of_avg = port.average_classifiers([types.SimpleNamespace(model=f.task.model) for f in fakes])
    global_cls = port.average_classifiers(ports)
    lines.append("server")
    report("averaged classifier", diff(of_avg, global_cls))

    for f, c in zip(fakes, ports):
        with torch.no_grad():
            for name, p in f.task.model.named_parameters():
                if "classifier" in name:
                    p.copy_(of_avg[name.removeprefix("classifier.")])
        f.task.model.phase = 1
        f.task.model.train()
        m = f.filled["train_mask"]
        lines.append(f"client {c.client_id}, {args.epochs} classifier epochs, each from the same weights")
        loss_gap, grad_gap = 0.0, 0.0
        for e in range(args.epochs):
            torch.manual_seed(args.seed + 1000 * (e + 1) + f.client_id)
            f.task.optim.zero_grad()
            _, logits = f.task.model.forward(f.filled["data"])
            loss = F.cross_entropy(logits[m], f.filled["data"].y[m])
            loss.backward()
            torch.manual_seed(args.seed + 1000 * (e + 1) + c.client_id)
            c.train_cls(global_cls if e == 0 else c.model.classifier.state_dict(), 1)
            loss_gap = max(loss_gap, abs(loss.item() - c.train_loss))
            grad_gap = max(grad_gap, diff(grads(f.task.model), grads(c.model)))
            f.task.optim.step()
            sync(f, c)
        report("loss", loss_gap)
        report("gradients", grad_gap)

    ok = worst <= TOL
    text = "\n".join([f"FedSage+ against OpenFGL ({args.openfgl_src}), Cora, {len(fakes)} clients, seed {args.seed}, "
                      f"torch {torch.__version__}"] + lines +
                     [f"largest difference {worst:.3g}, tolerance {TOL}", "RESULT: " + ("PASS" if ok else "FAIL")])
    print(text)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
