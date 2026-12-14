# Gate 1 (PLAN Section 6) for methods that use the framework's FedAvg client and
# server. Validation- and test-period features are replaced by noise and their
# labels permuted; after every round all weights must be bit-identical.
# --control puts the noise on training-period nodes instead, and must fail.
#
#   python tools/gate1_leakage.py --config configs/e4_gate1.yaml --variant FedGCN_L2_GCN
#       --protocol N --data-dir data/elliptic --threads 4

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.compat import install_config_compat
import src.config as cfgmod
install_config_compat(cfgmod)
from src.data.elliptic import load_elliptic_raw, preprocess_elliptic
from src.fed.fedgta import FedGTAServer
from src.fed.fedspray import FedSprayServer
from src.fed import fedsageplus
from src.fed.fedsageplus import FedSagePlusServer
from src.fed.server import FederatedServer
from src.train import _first, run_single_experiment

SCHEMES = {"N": "louvain", "R": "random_node"}


def perturbed(full, control=False, seed=12345):
    d = copy.copy(full)
    g = torch.Generator().manual_seed(seed)
    later = full.train_mask if control else (full.val_mask | full.test_mask)
    x = full.x.clone()
    x[later] = torch.randn(int(later.sum()), x.shape[1], generator=g, dtype=x.dtype)
    y = full.y.clone()
    idx = torch.where(later)[0]
    y[idx] = full.y[idx[torch.randperm(idx.numel(), generator=g)]]
    d.x, d.y = x, y
    return d


def record(cfg, variant, full, in_dim, seed):
    snaps = []
    classes = [FederatedServer, FedGTAServer, FedSprayServer, FedSagePlusServer]
    originals = {c: c.__dict__["run_round"] for c in classes}

    def hook(original):
        def run_round(self, round_idx):
            out = original(self, round_idx)
            if hasattr(self, "snapshot"):
                server = self.snapshot()
            else:
                server = getattr(self, "personal", None) or [self.global_state_dict]
            snaps.append({"server": [{k: v.clone() for k, v in s.items()} for s in server],
                          "clients": [{k: v.clone() for k, v in c.model.state_dict().items()} for c in self.clients]})
            return out
        return run_round

    for c, f in originals.items():
        c.run_round = hook(f)
    try:
        run_single_experiment(cfg, variant, seed, {"full_data": full, "in_dim": in_dim})
    finally:
        for c, f in originals.items():
            c.run_round = f
    return snaps


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--protocol", choices=sorted(SCHEMES), required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--control", action="store_true",
                    help="perturb training-period nodes instead (must fail)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg = cfgmod.load_config(args.config)
    cfg.data.raw_dir = str(Path(args.data_dir))
    cfg.data.cache_dir = str(Path(args.data_dir) / "cache")
    cfg.partition.scheme = SCHEMES[args.protocol]
    cfg.fed.num_rounds, cfg.fed.local_epochs, cfg.fed.early_stop_enabled = 20, 5, False
    cfg.experiment.save_predictions = False
    # both runs share a seed, so a resumed checkpoint could mix them up
    fedsageplus.RESUME = False
    variant = [v for v in cfg.experiment.variants if v.name == args.variant]
    assert len(variant) == 1, f"variant {args.variant} not in {args.config}"
    variant = variant[0]

    full = _first(preprocess_elliptic(load_elliptic_raw(cfg.data), cfg.data))
    in_dim = int(full.x.shape[1])
    a = record(cfg, variant, full, in_dim, args.seed)
    b = record(cfg, variant, perturbed(full, args.control), in_dim, args.seed)

    rounds = []
    for r, (sa, sb) in enumerate(zip(a, b), 1):
        clients = [same(x, y) for x, y in zip(sa["clients"], sb["clients"])]
        server = all(same(x, y) for x, y in zip(sa["server"], sb["server"]))
        rounds.append({"round": r, "server": server, "clients": clients})
    ok = len(a) == len(b) == 20 and all(x["server"] and all(x["clients"]) for x in rounds)
    first_bad = next((x["round"] for x in rounds if not (x["server"] and all(x["clients"]))), None)
    result = {"variant": args.variant, "protocol": args.protocol, "seed": args.seed,
              "perturbed": "training-period nodes (control)" if args.control else "validation- and test-period nodes",
              "rounds_compared": len(rounds),
              "clients": len(a[0]["clients"]) if a else 0, "identical": ok, "first_differing_round": first_bad,
              "result": ("PASS" if ok != args.control else "FAIL")
              + (" (control: a difference was expected)" if args.control else ""),
              "torch": torch.__version__, "threads": args.threads}
    print(json.dumps(result, indent=1))
    tag = "_control" if args.control else ""
    out = Path(args.out or ROOT / "checks" / f"gate1_{args.variant}_{args.protocol}_seed{args.seed}{tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**result, "per_round": rounds}, indent=1), encoding="utf-8")
    return 0 if ok != args.control else 1


if __name__ == "__main__":
    sys.exit(main())
