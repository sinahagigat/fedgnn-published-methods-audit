# Fig. 2 of the paper and Figs. S1 and S9 of Online Resource 1.
# Fig. 2 and Fig. S9 redraw values of the earlier Elliptic study from its released analysis output
# (external/fedgnn-elliptic-audit/analysis/output/tables.json, tables fixed_detail and runB);
# Fig. S1 reads the per-round validation AP of the E4 runs and of the e2 FedAvg runs on AMLworld.
#
#   python tools/or1_figures.py

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
STYLE = {"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
         "axes.spines.right": False, "legend.frameon": False, "xtick.direction": "out", "ytick.direction": "out",
         "ps.fonttype": 42, "pdf.fonttype": 42, "savefig.dpi": 400, "axes.linewidth": 0.6,
         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3}


def released_table(name):
    t = json.loads((EXT / "fedgnn-elliptic-audit/analysis/output/tables.json").read_text(encoding="utf-8"))[name]
    return t["header"], t["rows"]


def fig2(path):
    header, rows = released_table("fixed_detail")
    col = {h: i for i, h in enumerate(header)}
    cell = re.compile(r"([+\-−]\d\.\d+)(\*?)\s*\((\d+)\)")
    data = []
    for r in rows:
        soft, proto = cell.match(r[col["Soft"]]), cell.match(r[col["FedProto"]])
        data.append((r[col["Partition"]], float(soft.group(1).replace("−", "-")), soft.group(2) == "*",
                     float(proto.group(1).replace("−", "-")), proto.group(2) == "*"))
    data.sort(key=lambda d: d[1])
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.axhline(0, color="#6B6B6B", lw=0.8, zorder=0)
    for i, (_, soft, s_sig, _, _) in enumerate(data):
        ax.plot(i - 0.15, soft, "o", ms=5, mec="#1f5aa6", mfc="#1f5aa6" if s_sig else "white", mew=1.1)
    for i, (_, _, _, proto, p_sig) in enumerate(data):
        ax.plot(i + 0.15, proto, "s", ms=5, mec="#7a7a7a", mfc="#7a7a7a" if p_sig else "white", mew=1.1)
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels([d[0] for d in data])
    ax.set_xlim(-0.6, len(data) - 0.4)
    ax.set_xlabel("Fixed partition, ordered by the difference of Soft")
    ax.set_ylabel("Test AP difference to FedAvg")
    handles = [Line2D([], [], ls="", marker="o", mec="#1f5aa6", mfc="#1f5aa6", label="Soft (validation-weighted)"),
               Line2D([], [], ls="", marker="s", mec="#7a7a7a", mfc="#7a7a7a", label="FedProto (shared prototypes)"),
               Line2D([], [], ls="", marker="o", mec="black", mfc="black", label="significant (Holm)"),
               Line2D([], [], ls="", marker="o", mec="black", mfc="white", label="not significant")]
    ax.legend(handles=handles, loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.8)
    ax.margins(y=0.08)
    fig.savefig(path, format="eps", bbox_inches="tight")
    plt.close(fig)


def curves(path, variant, only_seeds=None):
    runs = json.loads(Path(path).read_text(encoding="utf-8"))["runs"].values()
    out = []
    for r in runs:
        if r.get("status") == "completed" and r["variant_name"] == variant:
            if only_seeds is None or int(r["seed"]) in only_seeds:
                out.append([h["avg_val_ap"] for h in r["history"]])
    return np.mean(out, axis=0), len(out)


def fig_s1(path):
    series = [("FedAvg_GCN", "FedAvg", "#4d4d4d", "-"), ("FedSpray", "FedSpray, official init", "#1f5aa6", "-"),
              ("FedSpray_PyGInit", "FedSpray, PyG init", "#c0392b", "--")]
    nb_seeds = {int(r["seed"]) for r in json.loads((ROOT / "results/NB_FedSpray/artifacts.json")
                .read_text(encoding="utf-8"))["runs"].values() if r.get("status") == "completed"}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, p, letter in zip(axs, ["N", "R", "NB"], "abc"):
        for v, label, color, ls in series:
            if p == "NB" and v == "FedAvg_GCN":
                y, n = curves(EXT / "fedgnn-amlworld-audit/e2/results/NB1/artifacts.json", v, nb_seeds)
            else:
                y, n = curves(ROOT / "results" / f"{p}_{v}" / "artifacts.json", v)
            ax.plot(np.arange(1, len(y) + 1), y, color=color, ls=ls, lw=1.3, label=label)
        ax.set_xlabel("Round")
        ax.set_xlim(0, 305)
        ax.set_ylim(0, None)
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    axs[0].set_ylabel("Validation AP")
    axs[0].legend(loc="lower right", handlelength=1.8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_s9(path):
    header, rows = released_table("runB")
    col = {h: i for i, h in enumerate(header)}
    series = [("A: global", "A: Louvain, global inference", "#9a9a9a", "o", -0.2),
              ("B: global inference", "B: random, global inference", "#1f3b57", "s", 0.0),
              ("B: per-client inference", "B: random, per-client inference", "#c0392b", "D", 0.2)]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    for key, label, color, marker, dx in series:
        ax.plot([i + dx for i in range(len(rows))], [float(r[col[key]]) for r in rows], marker, color=color, ms=5,
                ls="", label=label)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[col["Design"]] for r in rows], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Mean test AP (20 seeds)")
    ax.margins(x=0.03, y=0.12)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, handletextpad=0.3, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.99))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.86, bottom=0.27)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "analysis" / "or1"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    fig2(out / "Fig2.eps")
    fig_s1(out / "OR1_fedspray_curves.pdf")
    fig_s9(out / "fig3_runB.pdf")
    print("wrote Fig2.eps, OR1_fedspray_curves.pdf and fig3_runB.pdf to", out)


if __name__ == "__main__":
    main()
