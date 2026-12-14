# Weighted-loss sensitivity (exploratory): each weighted run against the unchanged E4 FedAvg_GCN
# on the same seeds. Test AP is the per-client AP (test_metrics_local), as in tools/final_tables.py.
# The unweighted E4 runs are listed too, for reference. Reads E4 results; writes only next to this file.
#
#   python results_weighted_sens/analyze_sens.py

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
E4 = HERE.parent
PAIRS = [("FedSagePlus", "FedSagePlus_W"), ("FedSpray", "FedSpray_W"), ("FedSpray_PyGInit", "FedSpray_PyGInit_W")]


def load(d):
    runs = json.loads((d / "artifacts.json").read_text(encoding="utf-8"))["runs"].values()
    rows = {int(r["seed"]): r for r in runs if r.get("status") == "completed"}
    threads = sorted(set(re.findall(r"torch threads = (\d+)", (d / "run.log").read_text(encoding="utf-8", errors="replace"))))
    return rows, ",".join(threads)


def row(proto, name, loss, runs, threads, base):
    seeds = sorted(set(runs) & set(base))
    ap = np.array([runs[s]["test_metrics_local"]["ap"] for s in seeds])
    b = np.array([base[s]["test_metrics_local"]["ap"] for s in seeds])
    d = ap - b
    n = len(d)
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    t = np.array([runs[s]["runtime_sec"] for s in seeds])
    tb = np.array([base[s]["runtime_sec"] for s in seeds])
    return {"protocol": proto, "method": name, "loss": loss, "n": n, "seeds": f"{seeds[0]}-{seeds[-1]}",
            "mean_ap": ap.mean(), "fedavg_ap": b.mean(), "diff": d.mean(), "ci_low": d.mean() - half,
            "ci_high": d.mean() + half, "ahead": int((d > 0).sum()),
            "p_wilcoxon_exact": stats.wilcoxon(d, alternative="two-sided", method="exact").pvalue,
            "runtime_ratio": t.mean() / tb.mean(), "mean_runtime_min": t.mean() / 60,
            "fedavg_runtime_min": tb.mean() / 60, "threads": threads,
            "weighted_flag": sorted({str((runs[s].get("fedsageplus_settings") or runs[s].get("fedspray_settings") or {}).get("weighted")) for s in seeds})}


def main():
    out = []
    for proto in ("N", "R"):
        base, base_thr = load(E4 / "results" / f"{proto}_FedAvg_GCN")
        for orig, new in PAIRS:
            r, thr = load(E4 / "results" / f"{proto}_{orig}")
            out.append(row(proto, orig, "unweighted (E4 main)", r, thr, base))
            d = HERE / f"{proto}_{new}"
            if (d / "artifacts.json").is_file():
                r, thr = load(d)
                out.append(row(proto, new, "class-weighted (cap 50)", r, thr, base))
        out[-1]["fedavg_threads"] = base_thr
    df = pd.DataFrame(out)
    df.to_csv(HERE / "summary.csv", index=False, lineterminator="\n")
    show = df.copy()
    show["Δ [95% CI]"] = [f"{a:+.4f} [{b:+.4f}, {c:+.4f}]" for a, b, c in zip(df["diff"], df.ci_low, df.ci_high)]
    show["Ahead/n"] = [f"{a}/{n}" for a, n in zip(df.ahead, df.n)]
    show = show[["protocol", "method", "loss", "threads", "n", "mean_ap", "fedavg_ap", "Δ [95% CI]", "Ahead/n",
                 "p_wilcoxon_exact", "runtime_ratio"]]
    (HERE / "summary.md").write_text(show.to_markdown(index=False, floatfmt=".4g"), encoding="utf-8", newline="\n")
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
