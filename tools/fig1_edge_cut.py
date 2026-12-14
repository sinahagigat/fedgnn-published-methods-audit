# Fig. 1: FedGCN and FedGTA minus FedAvg per protocol (paired 95% t-intervals).
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = ["N", "R", "NB"]
TICKS = ["N: Elliptic,\nLouvain\n0.17% cut", "R: Elliptic,\nrandom\n90.06% cut", "NB: AMLworld,\nbanks\n88.4% cut"]
SERIES = [("FedGCN_L2_GCN", "FedGCN", "o", "#1f5aa6", "#1f5aa6", -0.12),
          ("FedGTA_GCN", "FedGTA", "s", "#7a7a7a", "white", 0.12)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default=str(ROOT / "analysis" / "paired_vs_fedavg.csv"))
    ap.add_argument("--out", default=str(ROOT / "analysis" / "Fig1.eps"))
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "ps.fonttype": 42,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 3, "ytick.major.size": 3})
    d = pd.read_csv(args.paired)
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.axhline(0, color="#6B6B6B", lw=0.8, zorder=0)
    for method, label, marker, edge, face, dx in SERIES:
        s = d[d.method == method].set_index("protocol").loc[PROTOCOLS]
        x = [i + dx for i in range(len(PROTOCOLS))]
        err = [s["diff"] - s["ci_low"], s["ci_high"] - s["diff"]]
        ax.errorbar(x, s["diff"], yerr=err, fmt=marker, ms=5, mec=edge, mfc=face, ecolor=edge,
                    elinewidth=1, capsize=2.5, mew=1.2, label=label)
    ax.set_xticks(range(len(PROTOCOLS)))
    ax.set_xticklabels(TICKS)
    ax.set_xlim(-0.5, len(PROTOCOLS) - 0.5)
    ax.set_ylabel("Test AP difference to FedAvg")
    ax.legend(loc="upper left", handletextpad=0.3)
    ax.margins(y=0.06)
    fig.savefig(args.out, format="eps", bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
