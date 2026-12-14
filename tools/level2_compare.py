# Gate 2, level 2 decision (PLAN Section 7): paired port-minus-official differences
# over the seeds; the port passes if the 95% t interval of the mean difference lies
# within 1.0 percentage point for accuracy and within 0.01 for AP.
#
#   python tools/level2_compare.py --official checks/fedgta_level2_Cora_official.json
#       --port checks/fedgta_level2_Cora_port.json

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

LIMITS = {"test_acc": 0.01, "test_ap": 0.01}


def interval(d):
    m = float(np.mean(d))
    h = float(stats.t.ppf(0.975, len(d) - 1) * np.std(d, ddof=1) / np.sqrt(len(d)))
    return m, m - h, m + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    off = {r["seed"]: r for r in json.loads(Path(args.official).read_text())}
    port = {r["seed"]: r for r in json.loads(Path(args.port).read_text())}
    seeds = sorted(set(off) & set(port))
    lines = [f"{args.port} minus {args.official}, {len(seeds)} paired seeds"]
    ok = True
    for key, lim in LIMITS.items():
        a = np.array([off[s][key] for s in seeds])
        b = np.array([port[s][key] for s in seeds])
        m, lo, hi = interval(b - a)
        good = -lim <= lo and hi <= lim
        ok &= good
        lines.append(f"  {key}: official {a.mean():.4f} +- {a.std(ddof=1):.4f}, port {b.mean():.4f} +- "
                     f"{b.std(ddof=1):.4f}; mean difference {m:+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}], "
                     f"limit +-{lim}; {'within' if good else 'OUTSIDE'}")
    lines.append(f"RESULT: {'PASS' if ok else 'FAIL'}")
    print("\n".join(lines))
    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
