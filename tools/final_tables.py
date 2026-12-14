# Builds the result tables of the paper from the E4 runs (Fig. 1 is drawn by tools/fig1_edge_cut.py).
# FedAvg on NB comes from the e2 runs of fedgnn-amlworld-audit (same code), copied unchanged to
# external/; every other number comes from results/.
#
#   python tools/final_tables.py

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "FedAvg_GCN"
ORDER = ["FedAvg_GCN", "FedGCN_L2_GCN", "FedSagePlus", "FedGTA_GCN", "FedSpray", "FedSpray_PyGInit"]
PROTOCOLS = {"N": "Elliptic, Louvain (N)", "R": "Elliptic, random (R)", "NB": "AMLworld, bank (NB)"}


def rows_from(path, protocol, only=None):
    out = []
    for r in json.loads(path.read_text(encoding="utf-8"))["runs"].values():
        if r.get("status") != "completed" or (only and r["variant_name"] != only):
            continue
        local, glob = r.get("test_metrics_local") or {}, r.get("test_metrics") or {}
        diag = r.get("partition_diagnostics") or {}
        out.append({"protocol": protocol, "method": r["variant_name"], "seed": int(r["seed"]),
                    "ap": local.get("ap"), "auc": local.get("auc"), "f1": local.get("f1"),
                    "mcc": local.get("mcc"), "ap_global": glob.get("ap"),
                    "hours": r.get("runtime_sec", np.nan) / 3600,
                    "edge_cut": 1 - diag.get("edge_retention_rate", np.nan)})
    return out


def collect(e4, e2):
    rows = []
    for d in sorted(e4.iterdir(), key=lambda p: p.name.lower()):
        m = re.fullmatch(r"(N|R|NB)_(.+?)(_b)?", d.name)
        if m and m.group(2) != "smoke" and (d / "artifacts.json").is_file():
            rows += rows_from(d / "artifacts.json", m.group(1))
    if not any(r["protocol"] == "NB" and r["method"] == BASELINE for r in rows):
        for d in sorted(e2.glob("NB[0-9]")):
            rows += rows_from(d / "artifacts.json", "NB", only=BASELINE)
    df = pd.DataFrame(rows).drop_duplicates(["protocol", "method", "seed"])
    nb = set(df.loc[(df.protocol == "NB") & (df.method != BASELINE), "seed"])
    df = df[~((df.protocol == "NB") & (df.method == BASELINE) & ~df.seed.isin(nb))]
    return df


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired(df):
    out = []
    for proto, g in df.groupby("protocol"):
        base = g[g.method == BASELINE].set_index("seed").ap
        block = []
        for method in [m for m in ORDER if m != BASELINE and m in set(g.method)]:
            x = g[g.method == method].set_index("seed").ap
            seeds = x.index.intersection(base.index)
            d = (x[seeds] - base[seeds]).to_numpy()
            n = len(d)
            half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
            p_w = stats.wilcoxon(d).pvalue if n >= 6 else np.nan
            p_t = stats.ttest_1samp(d, 0).pvalue
            block.append({"protocol": proto, "method": method, "n": n, "diff": d.mean(),
                          "ci_low": d.mean() - half, "ci_high": d.mean() + half,
                          "seeds_above": int((d > 0).sum()), "p_wilcoxon": p_w, "p_ttest": p_t,
                          "test": "wilcoxon" if n >= 6 else "t"})
        if block:
            primary = [b["p_wilcoxon"] if b["test"] == "wilcoxon" else b["p_ttest"] for b in block]
            for b, a in zip(block, holm(primary)):
                b["p_holm"] = a
        out += block
    return pd.DataFrame(out)


def summary(df):
    s = df.groupby(["protocol", "method"]).agg(
        n=("seed", "size"), ap=("ap", "mean"), ap_sd=("ap", "std"), auc=("auc", "mean"),
        f1=("f1", "mean"), mcc=("mcc", "mean"), ap_global=("ap_global", "mean"),
        hours=("hours", "mean"), edge_cut=("edge_cut", "mean")).reset_index()
    s["method"] = pd.Categorical(s.method, ORDER)
    return s.sort_values(["protocol", "method"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e4-results", default=str(ROOT / "results"))
    ap.add_argument("--e2-results", default=str(ROOT / "external" / "fedgnn-amlworld-audit" / "e2" / "results"))
    ap.add_argument("--out", default=str(ROOT / "analysis"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = collect(Path(args.e4_results), Path(args.e2_results))
    s, d = summary(df), paired(df)
    df.to_csv(out / "runs.csv", index=False, lineterminator="\n")
    s.to_csv(out / "summary.csv", index=False, lineterminator="\n")
    d.to_csv(out / "paired_vs_fedavg.csv", index=False, lineterminator="\n")

    pd.set_option("display.width", 160)
    print(s.round(4).to_string(index=False))
    print()
    print(d.round(4).to_string(index=False))
    print(f"\nwrote {len(df)} runs to {out}")


if __name__ == "__main__":
    main()
