# Bit-for-bit comparison of two sets of run records (identity checks, and the
# FedGCN L = 0 test). Outputs that only one code version writes are listed, not compared.
#
#   python tools/compare_runs.py --a results/FGL0 --variant-a FedGCN_L0_GCN
#       --b ../../results/A1 --variant-b FedAvg_GCN --seeds 42-46

import argparse
import json
import sys
from pathlib import Path

import numpy as np

FIELDS = ("best_round_idx", "best_val_ap", "total_rounds_run", "es_best_round_idx", "es_stop_round")
METRICS = ("test_metrics", "test_metrics_es", "test_metrics_local", "test_metrics_tuned", "test_metrics_local_tuned")


def seeds(text):
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def load(folders, variant, seed):
    for d in folders:
        art = Path(d) / "artifacts.json"
        if not art.is_file():
            continue
        run = json.loads(art.read_text(encoding="utf-8"))["runs"].get(f"{variant}__seed{seed}")
        if run and run.get("status") == "completed":
            return run, np.load(Path(d) / "predictions" / run["predictions_file"])
    raise FileNotFoundError(f"{variant} seed {seed} not found in {folders}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--variant-a", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--variant-b", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    lines, all_ok = [], True
    for s in seeds(args.seeds):
        ra, pa = load(args.a, args.variant_a, s)
        rb, pb = load(args.b, args.variant_b, s)
        diffs, skipped = [], []
        for k in sorted(set(pa.files) | set(pb.files)):
            if k not in pa.files or k not in pb.files:
                skipped.append(k)
            elif not np.array_equal(pa[k], pb[k]):
                diffs.append(f"{k} differs (max |diff| {np.abs(pa[k].astype(float) - pb[k].astype(float)).max():.3e})")
        for f in FIELDS:
            if ra.get(f) is None or rb.get(f) is None:
                skipped.append(f)
            elif ra[f] != rb[f]:
                diffs.append(f"{f}: {ra[f]} vs {rb[f]}")
        for m in METRICS:
            if not ra.get(m) or not rb.get(m):
                skipped.append(m)
            elif ra[m] != rb[m]:
                keys = [k for k in ra[m] if ra[m].get(k) != rb[m].get(k)]
                diffs.append(f"{m} differs in {keys}")
        ok = not diffs
        all_ok &= ok
        shared = sorted(set(pa.files) & set(pb.files))
        lines.append(f"seed {s}: {'identical' if ok else 'DIFFERENT'}; arrays compared {shared}; "
                     f"per-client test AP a={ra['test_metrics_local']['ap']!r} b={rb['test_metrics_local']['ap']!r}"
                     + (f"; not in both records, not compared: {skipped}" if skipped else "")
                     + ("".join(f"\n    {d}" for d in diffs)))
    lines.append(f"RESULT: {'PASS, identical bit for bit' if all_ok else 'FAIL'}")
    text = f"{args.variant_a} in {args.a}\n  against {args.variant_b} in {args.b}\n" + "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
