# Tables of Part A of Online Resource 1 (A1-A9), the main-text table of published methods with the
# FED-PUB row, the edge cuts of the protocol table and the other numbers quoted in Sections 4.1-4.4.
# Reads only results/, results_weighted_sens/, checks/ and external/; writes to analysis/or1/.
#
#   python tools/or1_tables.py

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
ORDER = ["FedAvg_GCN", "FedGCN_L2_GCN", "FedGTA_GCN", "FedSagePlus", "FedSpray", "FedSpray_PyGInit"]
NAMES = {"FedAvg_GCN": "FedAvg", "FedGCN_L2_GCN": "FedGCN", "FedGTA_GCN": "FedGTA", "FedSagePlus": "FedSage+",
         "FedSpray": "FedSpray", "FedSpray_PyGInit": "FedSpray (PyG init)", "FedPub_GCN": "FED-PUB"}
LONG = {"N": "Elliptic, Louvain partition (N)", "R": "Elliptic, random partition (R)",
        "NB": "AMLworld, bank partition (NB)"}
# The e2 run logs are not part of the fedgnn-amlworld-audit release; its README states six threads per run.
E2_THREADS = 6


def load_runs(path, only=None, seeds=None):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for r in data["runs"].values():
        if r.get("status") != "completed" or (only and r["variant_name"] != only):
            continue
        if seeds is None or int(r["seed"]) in seeds:
            out[(r["variant_name"], int(r["seed"]))] = r
    return out


def threads_in(folder):
    # threads of the session in which each run completed; a log may hold several sessions
    log = Path(folder) / "run.log"
    out, current = {}, None
    if not log.is_file():
        return out
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"torch threads = (\d+)", line)
        if m:
            current = m.group(1)
        m = re.search(r"completed: (\S+)__seed(\d+) ", line)
        if m:
            out[(m.group(1), int(m.group(2)))] = current
    return out


def collect():
    runs, threads = {}, {}
    for d in sorted((ROOT / "results").iterdir(), key=lambda p: p.name.lower()):
        m = re.fullmatch(r"(N|R|NB)_(.+?)(_b)?", d.name)
        if not m or m.group(2) == "smoke" or not (d / "artifacts.json").is_file():
            continue
        done = threads_in(d)
        for (v, s), r in load_runs(d / "artifacts.json").items():
            runs[(m.group(1), v, s)] = r
            threads.setdefault((m.group(1), v), set()).add(done.get((v, s), "?"))
    nb_seeds = {s for p, v, s in runs if p == "NB"}
    e2 = load_runs(EXT / "fedgnn-amlworld-audit/e2/results/NB1/artifacts.json", "FedAvg_GCN", nb_seeds)
    for (v, s), r in e2.items():
        runs[("NB", v, s)] = r
    threads[("NB", "FedAvg_GCN")] = {str(E2_THREADS)}
    return runs, threads


def ci(d):
    d = np.asarray(d, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def sgn(x, nd=3):
    s = f"{x:+.{nd}f}"
    if float(s) == 0:
        s = f"{0:.{nd}f}"
    return s.replace("-", "$-$")


def sgn_dollar(x, nd=3):
    return sgn(x, nd).replace("+", "$+$")


def pval(p):
    return "$<$0.0001" if p < 1e-4 else f"{p:.4f}"


def seeds_of(runs, p):
    return sorted({s for q, v, s in runs if q == p and v == "FedAvg_GCN"})


def methods_of(runs, p):
    return [m for m in ORDER if any(q == p and v == m for q, v, s in runs)]


def ap(r, key="test_metrics_local"):
    return r[key]["ap"]


def table(label, caption, spec, header, rows, size=r"\scriptsize\setlength{\tabcolsep}{2.5pt}", extra_head=()):
    return "\n".join([r"\begin{table}[!htbp]", r"\caption{" + caption + "}", r"\label{" + label + "}",
                      r"\centering", size, r"\begin{tabular}{" + spec + "}", r"\toprule", *extra_head,
                      header + r"\\", r"\midrule",
                      *rows, r"\botrule", r"\end{tabular}", r"\end{table}", ""])


def a1(runs):
    out = []
    for p, label in (("N", "tab:A1n"), ("R", "tab:A1r"), ("NB", "tab:A1nb")):
        ms = methods_of(runs, p)
        rows = []
        for s in seeds_of(runs, p):
            base = ap(runs[(p, "FedAvg_GCN", s)])
            cells = [str(s), f"{base:.3f}"]
            for m in ms[1:]:
                x = ap(runs[(p, m, s)])
                cells.append(f"{x:.3f} ({sgn(x - base)})")
            cut = 1 - runs[(p, "FedAvg_GCN", s)]["partition_diagnostics"]["edge_retention_rate"]
            cells.append(f"{100 * cut:.2f}")
            rows.append(" & ".join(cells) + r"\\")
        cap = (f"Test AP per seed under per-client inference, {LONG[p]}; in parentheses the difference to FedAvg "
               f"on the same seed. Edge cut: share of arcs cut by that seed's partition")
        head = "Seed & " + " & ".join(NAMES[m] for m in ms) + r" & Edge cut (\%)"
        out.append(table(label, cap, "@{}r" + "l" * len(ms) + "r@{}", head, rows))
    return "\n".join(out)


def a2(runs):
    rows = []
    for p in ("N", "R", "NB"):
        for m in methods_of(runs, p):
            rs = [runs[(p, m, s)] for s in seeds_of(runs, p)]
            loc = [r["test_metrics_local"] for r in rs]
            tun = [r["test_metrics_local_tuned"] for r in rs]
            v = [np.mean([x[k] for x in loc]) for k in ("ap", "auc", "f1", "mcc")]
            v += [np.mean([x[k] for x in tun]) for k in ("f1", "mcc")]
            thr = np.mean([x["threshold"] for x in tun])
            rows.append(f"{p} & {NAMES[m]} & " + " & ".join(f"{x:.3f}" for x in v) + f" & {thr:.2f}" + r"\\")
        rows.append(r"\midrule")
    rows.pop()
    cap = ("Mean test metrics under per-client inference over seeds (20 on Elliptic, 5 on AMLworld). F1 and MCC at "
           "the threshold 0.5 and at the threshold that maximizes F1 on the pooled validation scores of the run, "
           "applied unchanged to the test period; the last column gives the mean of that threshold")
    head = r"Protocol & Method & AP & ROC-AUC & F1 & MCC & F1 & MCC & Threshold"
    extra = (r" & & & & \multicolumn{2}{c}{Threshold 0.5} & \multicolumn{3}{c}{Validation threshold}\\",
             r"\cmidrule(lr){5-6}\cmidrule(lr){7-9}")
    return table("tab:A2", cap, "@{}llrrrrrrr@{}", head, rows, r"\footnotesize\setlength{\tabcolsep}{3pt}", extra)


def a3(runs):
    rows = []
    for p in ("N", "R", "NB"):
        ss = seeds_of(runs, p)
        a = np.array([ap(runs[(p, "FedAvg_GCN", s)], "test_metrics") for s in ss])
        g = np.array([ap(runs[(p, "FedGCN_L2_GCN", s)], "test_metrics") for s in ss])
        m, lo, hi = ci(g - a)
        rows.append(f"{p} & {a.mean():.3f} & {g.mean():.3f} & {sgn(m)} [{sgn(lo)}, {sgn(hi)}] & "
                    f"{int((g > a).sum())}/{len(ss)}" + r"\\")
    cap = ("Global inference: test AP when the selected global model of FedAvg and of FedGCN scores every node on "
           "the full graph. Difference: FedGCN minus FedAvg with 95\\% paired t-interval; Ahead: seeds on which "
           "FedGCN is ahead. Exploratory, not tested")
    return table("tab:A3", cap, "@{}lrrrr@{}", r"Protocol & FedAvg & FedGCN & Difference [95\% CI] & Ahead", rows,
                 r"\footnotesize\setlength{\tabcolsep}{3pt}")


def a4(runs):
    rows = []
    label = {"N": "Elliptic, Louvain (N)", "R": "Elliptic, random (R)", "NB": "AMLworld, banks (NB)"}
    name = {"FedAvg_GCN": "FedAvg", "FedSpray": "FedSpray, official init", "FedSpray_PyGInit": "FedSpray, PyG init"}
    for p in ("N", "R", "NB"):
        ss = seeds_of(runs, p)
        base = np.array([ap(runs[(p, "FedAvg_GCN", s)]) for s in ss])
        for i, m in enumerate(name):
            rs = [runs[(p, m, s)] for s in ss]
            x = np.array([ap(r) for r in rs])
            diff = "--" if m == "FedAvg_GCN" else "{} [{}, {}]".format(*(sgn_dollar(v) for v in ci(x - base)))
            best = np.mean([r["best_val_ap"] for r in rs])
            rnd = np.median([r["best_round_idx"] for r in rs])
            rnd = f"{rnd:.1f}" if rnd % 1 else f"{rnd:.0f}"
            rows.append(f"{label[p] if i == 0 else ''} & {name[m]} & {len(ss)} & {x.mean():.3f} & {diff} & "
                        f"{best:.3f} & {rnd}" + r"\\")
        rows.append(r"\midrule")
    rows.pop()
    cap = ("FedSpray with its official initialization and with the PyTorch Geometric default initialization of the "
           "SAGE layers (exploratory, added after the main result), against FedAvg: per-client test AP, paired "
           "difference to FedAvg with 95\\% t-interval, mean best validation AP and median round of the selected "
           "checkpoint")
    head = (r"Protocol & Method & Seeds & Test AP & Difference to FedAvg [95\% CI] & Best validation AP & "
            r"Best round")
    return table("tab:A4", cap, "@{}llrrlrr@{}", head, rows, r"\scriptsize\setlength{\tabcolsep}{2.5pt}")


def a5(runs):
    block_a, block_b, csv = [], [], []
    name = {"FedSagePlus": "FedSage+", "FedSpray": "FedSpray (official init)",
            "FedSpray_PyGInit": "FedSpray (PyG init)"}
    for p in ("N", "R"):
        ss = seeds_of(runs, p)
        base = np.array([ap(runs[(p, "FedAvg_GCN", s)]) for s in ss])
        res = []
        for m in name:
            w = load_runs(ROOT / "results_weighted_sens" / f"{p}_{m}_W" / "artifacts.json")
            wv = np.array([ap(w[(m + "_W", s)]) for s in ss])
            uv = np.array([ap(runs[(p, m, s)]) for s in ss])
            d1, d2 = wv - base, wv - uv
            res.append((m, uv, wv, d1, d2, stats.wilcoxon(d1, method="exact").pvalue,
                        stats.wilcoxon(d2, method="exact").pvalue))
        h1, h2 = holm([r[5] for r in res]), holm([r[6] for r in res])
        for i, (m, uv, wv, d1, d2, p1, p2) in enumerate(res):
            lead = p if i == 0 else ""
            c1, c2 = ci(d1), ci(d2)
            block_a.append(f"{lead} & {name[m]} & {uv.mean():.3f} & {wv.mean():.3f} & "
                           "{} [{}, {}]".format(*(sgn_dollar(v) for v in c1)) +
                           f" & {int((d1 > 0).sum())}/{len(ss)} & {pval(h1[i])}" + r"\\")
            block_b.append(f"{lead} & {name[m]} & & & " + "{} [{}, {}]".format(*(sgn_dollar(v, 4) for v in c2)) +
                           f" & {int((d2 > 0).sum())}/{len(ss)} & {pval(h2[i])}" + r"\\")
            csv.append({"protocol": p, "method": m, "ap_unweighted": uv.mean(), "ap_weighted": wv.mean(),
                        "w_minus_fedavg": c1[0], "w_minus_fedavg_lo": c1[1], "w_minus_fedavg_hi": c1[2],
                        "ahead_fedavg": int((d1 > 0).sum()), "p_fedavg": p1, "holm_fedavg": h1[i],
                        "w_minus_u": c2[0], "w_minus_u_lo": c2[1], "w_minus_u_hi": c2[2],
                        "ahead_u": int((d2 > 0).sum()), "p_u": p2, "holm_u": h2[i]})
        block_a.append(r"\addlinespace")
        block_b.append(r"\addlinespace")
    block_a.pop()
    block_b.pop()
    fa = {p: np.mean([ap(runs[(p, "FedAvg_GCN", s)]) for s in seeds_of(runs, p)]) for p in ("N", "R")}
    cap = ("Class-weighted loss for FedSage+ and FedSpray on Elliptic (exploratory, run after the main results), "
           "twenty paired seeds. Unweighted: the runs of the main table; weighted: the same configuration with the "
           "class-weighted loss of FedAvg (positive-class weight capped at 50). Differences are paired by seed with "
           "95\\% t-intervals and counts of seeds ahead. The $p$-values come from exact Wilcoxon signed-rank tests "
           "with Holm correction over the three weighted runs within each protocol, separately for each of the two "
           "comparisons and separately from the Holm family of the main table. FedAvg AP: "
           f"{fa['N']:.3f} on the Louvain partition (N) and {fa['R']:.3f} on the random partition (R)")
    head = (r"Protocol & Method & \makecell[br]{AP,\\{}unweighted} & \makecell[br]{AP,\\{}weighted} & "
            r"Difference [95\% CI] & Ahead & Holm $p$")
    rows = [r"\multicolumn{7}{@{}l}{\textit{Weighted minus FedAvg}}\\", *block_a, r"\midrule",
            r"\multicolumn{7}{@{}l}{\textit{Weighted minus unweighted}}\\", *block_b]
    return table("tab:A5", cap, "@{}llrrlrr@{}", head, rows, r"\footnotesize\setlength{\tabcolsep}{4pt}"), csv


def a6(runs):
    ss = seeds_of(runs, "NB")
    nc = load_runs(EXT / "fedgnn-amlworld-audit/e2/results/NC1/artifacts.json", "Centralized_GCN", set(ss))
    rows, clos, gap = [], [], []
    for s in ss:
        fa, fg = ap(runs[("NB", "FedAvg_GCN", s)]), ap(runs[("NB", "FedGCN_L2_GCN", s)])
        c = nc[("Centralized_GCN", s)]["test_metrics"]["ap"]
        clos.append((fg - fa) / (c - fa))
        gap.append(fg - c)
        rows.append(f"{s} & {fa:.4f} & {fg:.4f} & {c:.4f} & {100 * clos[-1]:.1f} & {sgn(fg - c, 4)}" + r"\\")
    cap = ("FedGCN against the centralized GCN on AMLworld (bank partition), per seed. Gap closure: (FedGCN $-$ "
           "FedAvg) / (centralized $-$ FedAvg). The centralized GCN uses no partition, so its value is the same run "
           "whichever partition the seed draws")
    head = r"Seed & FedAvg & FedGCN & Centralized GCN & Gap closure (\%) & FedGCN $-$ centralized"
    return table("tab:A6", cap, "@{}rrrrrr@{}", head, rows, r"\footnotesize\setlength{\tabcolsep}{3pt}"), clos, gap


def a7(runs, threads):
    rows = []
    for p in ("N", "R", "NB"):
        ss = seeds_of(runs, p)
        t0 = np.mean([runs[(p, "FedAvg_GCN", s)]["runtime_sec"] for s in ss])
        for m in methods_of(runs, p):
            t = np.mean([runs[(p, m, s)]["runtime_sec"] for s in ss])
            shown = f"{t / 3600:.2f} h" if p == "NB" else f"{t / 60:.1f} min"
            th = ",".join(sorted(threads.get((p, m), set()), key=int))
            rows.append(f"{p} & {NAMES[m]} & {shown} & {t / t0:.2f} & {th}" + r"\\")
        rows.append(r"\midrule")
    rows.pop()
    cap = ("Mean wall time per run, its ratio to FedAvg within the protocol, and the number of threads per run. "
           "Runs shared one workstation, so only ratios between runs with equal thread counts compare cost directly")
    return table("tab:A7", cap, "@{}llrrr@{}", r"Protocol & Method & Time per run & Ratio to FedAvg & Threads",
                 rows, r"\footnotesize\setlength{\tabcolsep}{3pt}")


def a8():
    rows = []
    order = [("FedAvg_GCN", "FedAvg"), ("FedGCN_L2_GCN", "FedGCN"), ("FedGTA_GCN", "FedGTA"),
             ("FedSpray", "FedSpray"), ("FedSagePlus", "FedSage+")]
    checks = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((ROOT / "checks").glob("gate1_*.json"))]
    for v, name in order:
        for p in ("N", "R"):
            for control in (False, True):
                for d in checks:
                    if d["variant"] == v and d["protocol"] == p and ("control" in d["perturbed"]) == control:
                        ident = "yes" if d["identical"] else f"no, from round {d['first_differing_round']}"
                        nodes = "training period (control)" if control else "validation and test periods"
                        rows.append(f"{name} & {p} & {nodes} & {d['rounds_compared']} & {ident} & {d['torch']} & "
                                    f"{d['threads']}" + r"\\")
    cap = ("Leakage test (Gate 1), seed 42. The features or labels of the nodes of the stated periods are perturbed "
           "and the server and client weights of every round are compared with those of an unperturbed run. "
           "Identical weights over all compared rounds pass the test; the control, which perturbs training-period "
           "nodes, must change the trajectory")
    return table("tab:A8", cap, "@{}lllrlll@{}",
                 "Method & Protocol & Nodes perturbed & Rounds & Weights identical & PyTorch & Threads", rows,
                 r"\footnotesize\setlength{\tabcolsep}{4pt}")


def a9():
    rows = []
    for method, data in (("FedGTA", "Cora"), ("FedGTA", "PubMed"), ("FedSpray", "PubMed")):
        stem = ROOT / "checks" / f"{method.lower()}_level2_{data}"
        off = {r["seed"]: r for r in json.loads(Path(f"{stem}_official.json").read_text(encoding="utf-8"))}
        port = {r["seed"]: r for r in json.loads(Path(f"{stem}_port.json").read_text(encoding="utf-8"))}
        ss = sorted(set(off) & set(port))
        for key, metric in (("test_acc", "accuracy"), ("test_ap", "AP")):
            a = np.array([off[s][key] for s in ss])
            b = np.array([port[s][key] for s in ss])
            m, lo, hi = ci(b - a)
            rows.append(f"{method} & {data} & {metric} & {a.mean():.4f} ({a.std(ddof=1):.4f}) & "
                        f"{b.mean():.4f} ({b.std(ddof=1):.4f}) & "
                        f"{sgn_dollar(m, 4)} [{sgn_dollar(lo, 4)}, {sgn_dollar(hi, 4)}]" + r"\\")
        rows.append(r"\midrule")
    rows.pop()
    cap = ("Gate 2, level 2: the port against the official code on the official data and client splits, ten paired "
           "seeds, mean (SD) and port minus official with 95\\% t-interval. The test passes when both the accuracy "
           "and the AP difference lie within $\\pm$0.01")
    return table("tab:A9", cap, "@{}lllrrr@{}", r"Method & Data & Metric & Official & Port & Difference [95\% CI]",
                 rows, r"\footnotesize\setlength{\tabcolsep}{4pt}")


def main_table(runs):
    rows = []
    e1 = pd.read_csv(EXT / "fedgnn-amlworld-audit/e1/analysis/output/runs.csv")
    e1 = e1[e1.protocol == "N"].pivot(index="seed", columns="variant", values="ap_local")
    for p in ("N", "R", "NB"):
        ss = seeds_of(runs, p)
        base = np.array([ap(runs[(p, "FedAvg_GCN", s)]) for s in ss])
        t0 = np.mean([runs[(p, "FedAvg_GCN", s)]["runtime_sec"] for s in ss])
        block = []
        for m in methods_of(runs, p)[1:]:
            x = np.array([ap(runs[(p, m, s)]) for s in ss])
            t = np.mean([runs[(p, m, s)]["runtime_sec"] for s in ss])
            block.append((m, x, x - base, t / t0))
        if p == "N":
            x = e1["FedPub_GCN"].to_numpy()
            block.append(("FedPub_GCN", x, x - e1["FedAvg_GCN"].to_numpy(), np.nan))
        raw = [stats.wilcoxon(d, method="exact").pvalue if len(d) > 5 else stats.ttest_1samp(d, 0).pvalue
               for _, _, d, _ in block]
        for (m, x, d, ratio), pr, ph in zip(block, raw, holm(raw)):
            mm, lo, hi = ci(d)
            rows.append({"protocol": p, "method": NAMES[m], "n": len(d), "ap": x.mean(), "diff": mm, "ci_low": lo,
                         "ci_high": hi, "ahead": int((d > 0).sum()), "p_raw": pr, "p_holm": ph, "time_ratio": ratio})
    return pd.DataFrame(rows), float(e1["FedAvg_GCN"].mean())


def numbers(runs, clos, gap):
    lines = []
    for p in ("N", "R", "NB"):
        cut = 100 * (1 - np.array([runs[(p, "FedAvg_GCN", s)]["partition_diagnostics"]["edge_retention_rate"]
                                   for s in seeds_of(runs, p)]))
        lines.append(f"edge cut {p}: mean {cut.mean():.2f}% range [{cut.min():.2f}, {cut.max():.2f}]")
    clos = 100 * np.array(clos)
    lines.append(f"NB gap closure by FedGCN: mean {clos.mean():.1f}% range {clos.min():.1f}-{clos.max():.1f}%")
    m, lo, hi = ci(-np.array(gap))
    below = sum(g < 0 for g in gap)
    lines.append(f"NB centralized minus FedGCN: {m:.4f} [{lo:.4f}, {hi:.4f}], FedGCN below on {below}/{len(gap)} seeds")
    cent = {}
    for f in sorted((EXT / "fedgnn-elliptic-audit/results/v7").glob("D*/artifacts_slim.json")):
        for (v, s), r in load_runs(f, "Centralized_GCN").items():
            cent[s] = r["test_metrics"]["ap"]
    ss = seeds_of(runs, "R")
    d = np.array([ap(runs[("R", "FedGCN_L2_GCN", s)]) - cent[s] for s in ss])
    m, lo, hi = ci(d)
    lines.append(f"R FedGCN minus centralized GCN (Elliptic, protocol D records): {m:.4f} [{lo:.4f}, {hi:.4f}], "
                 f"ahead {(d > 0).sum()}/{len(d)}")
    for p in ("N", "R"):
        for m_ in ("FedSpray_PyGInit",):
            rs = [runs[(p, m_, s)]["best_round_idx"] for s in seeds_of(runs, p)]
            lines.append(f"{p} {m_} median selected round {np.median(rs):g} (range {min(rs)}-{max(rs)})")
    return lines


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--out", default=str(ROOT / "analysis" / "or1"))
    out = Path(ap_.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    runs, threads = collect()
    t5, csv5 = a5(runs)
    t6, clos, gap = a6(runs)
    parts = {"A1": a1(runs), "A2": a2(runs), "A3": a3(runs), "A4": a4(runs), "A5": t5, "A6": t6,
             "A7": a7(runs, threads), "A8": a8(), "A9": a9()}
    for k, v in parts.items():
        (out / f"{k}.tex").write_text(v, encoding="utf-8", newline="\n")
    pd.DataFrame(csv5).to_csv(out / "A5_weighted_loss.csv", index=False, lineterminator="\n")
    main_df, fedavg_e1 = main_table(runs)
    main_df.to_csv(out / "main_table.csv", index=False, lineterminator="\n")
    lines = numbers(runs, clos, gap) + [f"FedAvg of the earlier experiments on N (FED-PUB comparison): {fedavg_e1:.4f}"]
    (out / "numbers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    pd.set_option("display.width", 200)
    print(main_df.round(4).to_string(index=False))
    print("\n".join(lines))
    print(f"wrote {len(parts)} tables to {out}")


if __name__ == "__main__":
    main()
