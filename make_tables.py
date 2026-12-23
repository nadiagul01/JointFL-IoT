#!/usr/bin/env python3
"""Rebuild every results table of the RAFL thesis/paper from the saved run files (no training, no GPU).

    python3 make_tables.py                 # reads ./results, writes ./tables
    python3 make_tables.py --results results --out tables

Each run folder in results/ holds config.json, summary.json, history.json (and f1.json for runs whose F1 was
computed afterwards from the final model by eval_f1.py). Rules used everywhere:
  * value of one run  = mean over the evaluations in the last 30% of rounds (rounds 710-1000), as in summary.json
  * tick (RAFL vs X)  = W if RAFL is better by more than the larger SAMPLE std (ddof=1) of the two methods
                        over seeds (3) or folds (5), L if worse by more than that, T (tie) otherwise
  * paired t-test     = two-sided, over seeds (df=2) or folds (df=4); Holm correction over the tests of a table
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

STORED = ["acc_L1", "acc_avg3", "f1_L1", "f1_avg3", "client_mean", "client_worst10", "client_std", "jain_select",
          "energy", "wasted_energy", "comm", "comm_waste", "sim_time", "l1_share", "failures"]
METRICS = ["acc_avg3", "acc_L1", "f1_avg3", "f1_L1", "client_mean", "client_worst10", "client_std", "jain_select",
           "energy", "wasted_energy", "comm", "comm_waste", "sim_time", "failures", "E_per_update",
           "comm_per_update", "E_to_target"]
LOW = {"client_std", "energy", "wasted_energy", "comm", "comm_waste", "sim_time", "failures", "E_per_update",
       "comm_per_update", "E_to_target", "R_to_target", "R_to_target2", "Rc", "R95", "tail_std", "drops", "max_drop"}
PCT = {"acc_L1", "acc_avg3", "f1_L1", "f1_avg3", "client_mean", "client_worst10", "client_std"}
LABEL = {"acc_avg3": "Accuracy, avg (%)", "acc_L1": "Accuracy, L1 (%)", "f1_avg3": "Macro-F1, avg (%)",
         "f1_L1": "Macro-F1, L1 (%)", "client_mean": "Client accuracy, mean (%)",
         "client_worst10": "Client accuracy, worst 10% (%)", "client_std": "Client accuracy std (pts) ↓",
         "jain_select": "Selection fairness, Jain", "energy": "Total energy ↓", "wasted_energy": "Wasted energy ↓",
         "comm": "Total communication (×10⁹ params) ↓", "comm_waste": "Wasted communication (×10⁸ params) ↓",
         "sim_time": "Training time (sim. s) ↓", "failures": "Failed updates ↓",
         "E_per_update": "Energy per useful update ↓",
         "comm_per_update": "Communication per useful update (×10⁵ params) ↓",
         "E_to_target": "Energy to target accuracy ↓"}
# accuracy targets (target 1, target 2) for energy/rounds-to-target (not used for the IoT datasets)
TARGETS = {"cifar10": (0.55, 0.70), "cifar100": (0.30, 0.40), "widar": None, "uthar": None}
IOT = {"widar": "Widar (Wi-Fi gesture recognition)", "uthar": "UT-HAR (Wi-Fi CSI activity recognition)"}
SYM = {"W": "✅", "T": "≈", "L": "❌", "-": "–"}
BASE = ["adaptivefl", "heterofl", "fedcs", "scalefl", "decoupled", "fedavg"]
NAME = {"rafl": "RAFL", "adaptivefl": "AdaptiveFL", "heterofl": "HeteroFL", "fedcs": "FedCS", "scalefl": "ScaleFL",
        "decoupled": "Decoupled", "fedavg": "FedAvg"}
SETS = [(ds, m, a, d) for ds in ("cifar10", "cifar100") for m in ("S", "L") for a in (0.3, 0.6) for d in (False, True)]
ABL = [("b08nogate", "Readiness gate removed (--no-gate)"), ("b08nofloor", "Participation floor removed (--window 0)"),
       ("b08nobudget", "Energy budget removed (--budget 1.0)"), ("b08nomom", "Server momentum removed (--server-momentum 0)")]


# ------------------------------------------------------------------ loading
def load(root):
    rows = []
    for f in sorted(root.rglob("summary.json")):
        d = f.parent
        if "diagnostics" in d.parts:
            continue
        cfg, h = json.loads((d / "config.json").read_text()), json.loads((d / "history.json").read_text())
        if h[-1]["round"] != cfg["rounds"] or cfg["rounds"] != 1000 or cfg.get("tag") == "nokd":
            continue
        s = json.loads(f.read_text())
        r = {k: ((s[k]["mean"] if isinstance(s[k], dict) else s[k]) if k in s else float("nan")) for k in STORED}
        if math.isnan(r["f1_L1"]) and (d / "f1.json").exists():
            f1 = json.loads((d / "f1.json").read_text())
            r["f1_L1"], r["f1_avg3"] = f1["L1"], f1["avg3"]
        done = cfg["rounds"] * max(1, int(cfg["clients"] * cfg["frac"])) - r["failures"]
        r["E_per_update"], r["comm_per_update"] = r["energy"] / done, r["comm"] / done
        t1, t2 = TARGETS[cfg["dataset"]] or (float("inf"), float("inf"))   # no target set -> "never"
        r["E_to_target"] = next((x["energy"] for x in h if x["acc_avg3"] >= t1), float("nan"))
        r["R_to_target"] = next((x["round"] for x in h if x["acc_avg3"] >= t1), float("nan"))
        r["R_to_target2"] = next((x["round"] for x in h if x["acc_avg3"] >= t2), float("nan"))
        rd, acc = np.array([x["round"] for x in h]), 100 * np.array([x["acc_avg3"] for x in h])
        tail, steps = acc[rd > 700], np.diff(acc[rd >= 100])
        r["tail_std"], r["drops"], r["max_drop"] = tail.std(), int((steps < -1).sum()), -steps.min()
        final = tail.mean()
        ma = np.array([acc[max(0, i - 4):i + 1].mean() for i in range(len(acc))])   # 5-evaluation moving average
        r["Rc"] = rd[np.flatnonzero(ma >= final - 1)[0]]                              # within 1 pt of final
        r["R95"] = rd[np.flatnonzero(ma >= 0.95 * final)[0]]                          # 95% of final
        last = h[-1]
        for tr in ("weak", "medium", "strong"):
            if f"n_{tr}" in last and last[f"n_{tr}"]:
                r[f"late_{tr}"] = last[f"late_{tr}"] / last[f"n_{tr}"]
                r[f"hlate_{tr}"] = last[f"hlate_{tr}"] / last[f"n_{tr}"]
        r["wall_h"] = last.get("wall_s", float("nan")) / 3600
        w = cfg.get("width") or (1 if cfg["dataset"] == "cifar10" else 2)
        r.update(run=str(d.relative_to(root)), ds=cfg["dataset"], model="S" if w == 1 else "L", alpha=cfg["alpha"],
                 seed=cfg["seed"], fold=cfg.get("fold"), dropout=bool(cfg["dropout"]), method=cfg["method"],
                 agg=cfg["agg"], tag=cfg.get("tag") or "")
        rows.append(r)
    return pd.DataFrame(rows)


def study(r):
    if r["ds"] in IOT:
        return r["ds"]
    if r["fold"] is not None and not (isinstance(r["fold"], float) and math.isnan(r["fold"])):
        return "cross-validation"
    if r["method"] == "rafl" and r["tag"] in dict(ABL):
        return "ablation"
    if r["method"] == "rafl" and r["agg"] in ("sync", "async"):
        return "aggregation"
    if r["method"] == "rafl" and r["agg"] == "hybrid-tier":
        return "hybrid-tier"
    return "main"


def main_sel(df, method, ds, m, a, d, agg=None, tag=None):
    q = df[(df.study == "main") | (df.study == "aggregation") | (df.study == "hybrid-tier") | (df.study == "ablation")]
    q = q[(q.method == method) & (q.ds == ds) & (q.model == m) & (q.alpha == a) & (q.dropout == d)]
    if method == "rafl":
        q = q[(q["agg"] == (agg or "hybrid")) & (q["tag"] == (tag or "b08"))]
    else:
        q = q[(q["agg"] == "sync") & (q.study == "main")]
    return q.sort_values("seed")


def iot_sel(df, ds, tag, method, m, a, d):
    q = df[(df.study == ds) & (df.method == method) & (df.model == m) & (df.alpha == a) & (df.dropout == d)]
    if method == "rafl":
        q = q[(q["agg"] == "hybrid") & (q["tag"] == tag)]
    return q.sort_values("seed")


def t_iot(df, ds, tag, note=""):
    """RAFL (runs with this tag) vs AdaptiveFL on an IoT dataset, same layout for every IoT dataset."""
    def sel(df_, method, m, a, d):
        return iot_sel(df_, ds, tag, method, m, a, d)
    if not (df.study == ds).any():
        return f"# {IOT[ds]}\n\nNo {ds} runs found.\n"
    if not ((df.study == ds) & (df.method == "rafl") & (df["tag"] == tag)).any():
        return f"# {IOT[ds]}, RAFL tag {tag}\n\nNo RAFL runs with tag {tag} found.\n"
    mets = [c for c in METRICS if c != "E_to_target" or TARGETS[ds]]
    cols = [(0.3, False), (0.3, True), (0.6, False), (0.6, True)]
    out = [f"# {IOT[ds]}, IoT dataset: AdaptiveFL → RAFL (tag {tag}), 3 seeds\n{note}"]
    for m in ("S", "L"):
        rows, wtl = [], [[0, 0, 0] for _ in cols]
        for c in mets:
            cells = []
            for j, (a, d) in enumerate(cols):
                r, b = sel(df, "rafl", m, a, d), sel(df, "adaptivefl", m, a, d)
                if len(r) == 0 or len(b) == 0 or list(r.seed) != list(b.seed):
                    cells.append(f"runs: RAFL {len(r)}, AdaptiveFL {len(b)}")
                    continue
                t = tick(c, r[c], b[c])
                wtl[j]["WTL".index(t)] += 1 if t in "WTL" else 0
                cells.append(f"{fmt(c, b[c].mean())} → {fmt(c, r[c].mean())} {SYM[t]}")
            rows.append([LABEL[c]] + cells)
        rows.append([f"Wins / ties / losses ({len(mets)} metrics)"] + [f"{w[0]} / {w[1]} / {w[2]}" for w in wtl])
        out.append(f"\n## {IOT[ds].split(' (')[0]}, LiteNet-{m}\n\n" + table(["Metric", "α 0.3, no dropout", "α 0.3, dropout",
                                                           "α 0.6, no dropout", "α 0.6, dropout"], rows))
    rows = []
    for m in ("S", "L"):
        for a, d in cols:
            r, b = sel(df, "rafl", m, a, d), sel(df, "adaptivefl", m, a, d)
            if len(r) < 2 or list(r.seed) != list(b.seed):
                continue
            for c in ("acc_avg3", "acc_L1"):
                md, t, p = paired(100 * r[c].values, 100 * b[c].values)
                rows.append([f"LiteNet-{m} α {a} {'dropout' if d else 'no dropout'}", c,
                             " / ".join(f"{100 * v:.2f}" for v in r[c]), " / ".join(f"{100 * v:.2f}" for v in b[c]),
                             f"{md:+.2f}", f"{p:.3f}{' *' if p < 0.05 else ''}"])
    if rows:
        adj = holm([float(x[5].rstrip(" *")) for x in rows])
        rows = [x + [f"{h:.2f}"] for x, h in zip(rows, adj)]
        out.append("\n## Every seed and paired t-test (df = 2), Holm over all tests in this table\n\n" +
                   table(["Setting", "Metric", "RAFL s42 / s43 / s44", "AdaptiveFL s42 / s43 / s44",
                          "Difference", "p", "Holm p"], rows))
    return "".join(out)


def cv_sel(df, method, m, a):
    return df[(df.study == "cross-validation") & (df.method == method) & (df.model == m) & (df.alpha == a)].sort_values("fold")


# ------------------------------------------------------------------ statistics
def tick(c, r, b):
    r, b = np.asarray(r, float), np.asarray(b, float)
    if np.isnan(r).any() or np.isnan(b).any():   # a target not reached in some seeds counts as "not reached"
        if np.isnan(b).any() and not np.isnan(r).any():
            return "W"
        if np.isnan(r).any() and not np.isnan(b).any():
            return "L"
        return "-"
    s = max(r.std(ddof=1), b.std(ddof=1))
    d = (b.mean() - r.mean()) if c in LOW else (r.mean() - b.mean())
    return "W" if d > s + 1e-12 else "L" if -d > s + 1e-12 else "T"


def t_p(t, df_):
    if not math.isfinite(t):
        return 0.0
    c = math.gamma((df_ + 1) / 2) / (math.sqrt(df_ * math.pi) * math.gamma(df_ / 2))
    x = np.linspace(0, abs(t), 200001)
    y = c * (1 + x * x / df_) ** (-(df_ + 1) / 2)
    return max(0.0, 1 - 2 * float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2))


def paired(r, b):
    d = np.asarray(r, float) - np.asarray(b, float)
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    return d.mean(), t, t_p(t, len(d) - 1)


def holm(ps):
    order, adj, run = sorted(range(len(ps)), key=lambda i: ps[i]), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


# ------------------------------------------------------------------ formatting
def fmt(c, v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "never"
    if c in PCT:
        return f"{100 * v:.2f}"
    return {"comm": f"{v / 1e9:.2f}", "comm_waste": f"{v / 1e8:.2f}", "comm_per_update": f"{v / 1e5:.2f}",
            "jain_select": f"{v:.3f}", "E_per_update": f"{v:.3f}"}.get(c, f"{v:.0f}")


def mean_nan(c, q):
    v = q[c].values.astype(float)
    k = int((~np.isnan(v)).sum())
    if k == 0:
        return "never"
    s = f"{np.nanmean(v):.0f}" if c in ("R_to_target", "R_to_target2", "Rc", "R95") else \
        f"{np.nanmean(v):.1f}" if c == "drops" else f"{np.nanmean(v):.2f}"
    return s + ("" if k == len(v) else f" ({k} of {len(v)} reached)")


def sname(ds, m, a, d):
    return f"{'CIFAR-10' if ds == 'cifar10' else 'CIFAR-100'} LiteNet-{m} α {a} {'dropout' if d else 'no dropout'}"


def table(header, rows):
    return "| " + " | ".join(header) + " |\n|" + " --- |" * len(header) + "\n" + \
        "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n"


# ------------------------------------------------------------------ tables
def t_inventory(df):
    c = df.groupby("study").size()
    rows = [[s, int(c.get(s, 0))] for s in ("main", "aggregation", "ablation", "cross-validation", "hybrid-tier", "widar", "uthar")]
    rows.append(["**Total**", int(c.sum())])
    wall = df.groupby("study").wall_h.agg(["mean", "sum"]).round(2)
    rows2 = [[s, f"{wall.loc[s, 'mean']:.2f}", f"{wall.loc[s, 'sum']:.0f}"] for s in wall.index]
    return "# Run inventory\n\n" + table(["Study", "Runs"], rows) + \
        "\nGPU wall-clock hours recorded by each run (6 runs shared one GPU):\n\n" + \
        table(["Study", "Mean hours per run", "Total run-hours"], rows2)


def t_main(df):
    out = ["# Main study (3 seeds): AdaptiveFL → RAFL, all 17 metrics\n"]
    cols = [(0.3, False), (0.3, True), (0.6, False), (0.6, True)]
    for ds in ("cifar10", "cifar100"):
        for m in ("S", "L"):
            rows, wtl = [], [[0, 0, 0] for _ in cols]
            for c in METRICS:
                cells = []
                for j, (a, d) in enumerate(cols):
                    r, b = main_sel(df, "rafl", ds, m, a, d), main_sel(df, "adaptivefl", ds, m, a, d)
                    assert list(r.seed) == list(b.seed) == [42, 43, 44], (ds, m, a, d)
                    t = tick(c, r[c], b[c])
                    wtl[j]["WTL".index(t)] += 1
                    cells.append(f"{fmt(c, b[c].mean())} → {fmt(c, r[c].mean())} {SYM[t]}")
                rows.append([LABEL[c]] + cells)
            rows.append(["Wins / ties / losses (17 metrics)"] + [f"{w[0]} / {w[1]} / {w[2]}" for w in wtl])
            out.append(f"\n## {'CIFAR-10' if ds == 'cifar10' else 'CIFAR-100'}, LiteNet-{m}\n\n" +
                       table(["Metric", "α 0.3, no dropout", "α 0.3, dropout", "α 0.6, no dropout", "α 0.6, dropout"], rows))
    return "".join(out)


def t_seeds(df):
    out = ["# Main study: every seed, RAFL vs AdaptiveFL\n"]
    for c, lab in (("acc_avg3", "Average accuracy (%)"), ("acc_L1", "L1 accuracy (%)")):
        rows = []
        for s in SETS:
            r, b = main_sel(df, "rafl", *s), main_sel(df, "adaptivefl", *s)
            rows.append([sname(*s)] + [f"{100 * v:.2f}" for v in r[c]] + [f"{100 * v:.2f}" for v in b[c]] +
                        [f"{100 * r[c].mean():.2f} ± {100 * r[c].std(ddof=1):.2f}",
                         f"{100 * b[c].mean():.2f} ± {100 * b[c].std(ddof=1):.2f}", SYM[tick(c, r[c], b[c])]])
        out.append(f"\n## {lab}\n\n" + table(["Setting", "RAFL s42", "RAFL s43", "RAFL s44", "AdaptiveFL s42",
                                               "AdaptiveFL s43", "AdaptiveFL s44", "RAFL mean ± sd",
                                               "AdaptiveFL mean ± sd", "Tick"], rows))
    return "".join(out)


def t_all_methods(df):
    out = ["# Main study: all 7 methods (mean ± sample std over 3 seeds; tick = RAFL vs that baseline)\n"]
    for c, lab in (("acc_avg3", "Average accuracy (%)"), ("acc_L1", "L1 accuracy (%)")):
        rows = []
        for s in SETS:
            r = main_sel(df, "rafl", *s)
            cells = [f"**{100 * r[c].mean():.2f} ± {100 * r[c].std(ddof=1):.2f}**"]
            for b in BASE:
                q = main_sel(df, b, *s)
                cells.append(f"{100 * q[c].mean():.2f} ± {100 * q[c].std(ddof=1):.2f} {SYM[tick(c, r[c], q[c])]}")
            rows.append([sname(*s)] + cells)
        out.append(f"\n## {lab}\n\n" + table(["Setting", "RAFL"] + [NAME[b] for b in BASE], rows))
    rows, tot = [], {b: Counter() for b in BASE}
    for s in SETS:
        r, cells = main_sel(df, "rafl", *s), []
        for b in BASE:
            q = main_sel(df, b, *s)
            t = Counter(tick(c, r[c], q[c]) for c in METRICS)
            tot[b].update(t)
            cells.append(f"{t['W']} / {t['T']} / {t['L']}")
        rows.append([sname(*s)] + cells)
    rows.append(["**Total (272)**"] + [f"**{tot[b]['W']} / {tot[b]['T']} / {tot[b]['L']}**" for b in BASE])
    out.append("\n## RAFL vs every baseline, wins / ties / losses over 17 metrics\n\n" +
               table(["Setting"] + [NAME[b] for b in BASE], rows))
    return "".join(out)


def t_stats(df):
    tests = []
    for s in SETS:
        r, b = main_sel(df, "rafl", *s), main_sel(df, "adaptivefl", *s)
        for c in ("acc_avg3", "acc_L1"):
            tests.append((s, c) + paired(100 * r[c].values, 100 * b[c].values))
    adj = holm([x[4] for x in tests])
    rows = []
    for i in range(0, len(tests), 2):
        a, l = tests[i], tests[i + 1]
        rows.append([sname(*a[0]), f"{a[2]:+.2f}", f"{a[4]:.3f}{' *' if a[4] < 0.05 else ''}", f"{adj[i]:.2f}",
                     f"{l[2]:+.2f}", f"{l[4]:.3f}{' *' if l[4] < 0.05 else ''}", f"{adj[i + 1]:.2f}"])
    n_unc, n_holm = sum(x[4] < 0.05 for x in tests), sum(p < 0.05 for p in adj)
    return ("# Paired t-test, RAFL − AdaptiveFL (3 seeds, df = 2), Holm over all 32 tests\n\n" +
            f"p < 0.05 before correction: {n_unc} of {len(tests)}; after Holm: {n_holm}.\n\n" +
            table(["Setting", "Avg acc: difference", "p", "Holm p", "L1 acc: difference", "p", "Holm p"], rows))


def t_cv(df):
    CS = [("S", 0.3), ("S", 0.6), ("L", 0.3), ("L", 0.6)]
    rows, wtl = [], [[0, 0, 0] for _ in CS]
    for c in METRICS:
        cells = []
        for j, (m, a) in enumerate(CS):
            r, b = cv_sel(df, "rafl", m, a), cv_sel(df, "adaptivefl", m, a)
            assert list(r.fold) == list(b.fold) == [0, 1, 2, 3, 4], (m, a)
            t = tick(c, r[c], b[c])
            wtl[j]["WTL".index(t)] += 1
            cells.append(f"{fmt(c, b[c].mean())} → {fmt(c, r[c].mean())} {SYM[t]}")
        rows.append([LABEL[c]] + cells)
    rows.append(["Wins / ties / losses (17 metrics)"] + [f"{w[0]} / {w[1]} / {w[2]}" for w in wtl])
    out = ["# 5-fold cross-validation (CIFAR-10, dropout, seed 42): AdaptiveFL → RAFL\n\n" +
           table(["Metric"] + [f"LiteNet-{m}, α {a}" for m, a in CS], rows)]
    tests = []
    for c, lab in (("acc_avg3", "Average accuracy (%)"), ("acc_L1", "L1 accuracy (%)")):
        rr = []
        for m, a in CS:
            r, b = cv_sel(df, "rafl", m, a), cv_sel(df, "adaptivefl", m, a)
            md, t, p = paired(100 * r[c].values, 100 * b[c].values)
            tests.append(p)
            rr.append([f"LiteNet-{m} α {a}", "RAFL"] + [f"{100 * v:.2f}" for v in r[c]] +
                      [f"{100 * r[c].mean():.2f} ± {100 * r[c].std(ddof=1):.2f}", SYM[tick(c, r[c], b[c])],
                       f"{md:+.2f} pts, p = {p:.3f}{' *' if p < 0.05 else ''}"])
            rr.append([f"LiteNet-{m} α {a}", "AdaptiveFL"] + [f"{100 * v:.2f}" for v in b[c]] +
                      [f"{100 * b[c].mean():.2f} ± {100 * b[c].std(ddof=1):.2f}", "", ""])
        out.append(f"\n## Every fold: {lab}\n\n" + table(["Setting", "Method", "Fold 0", "Fold 1", "Fold 2", "Fold 3",
                                                           "Fold 4", "Mean ± sd", "Tick", "Paired t-test (df = 4)"], rr))
    out.append(f"\nHolm over these {len(tests)} tests: {sum(p < 0.05 for p in holm(tests))} stay below 0.05.\n")
    rows, tot = [], {b: Counter() for b in BASE}
    for m, a in CS:
        r = cv_sel(df, "rafl", m, a)
        cells = [f"**{100 * r.acc_avg3.mean():.2f} ± {100 * r.acc_avg3.std(ddof=1):.2f}**"]
        for b in BASE:
            q = cv_sel(df, b, m, a)
            cells.append(f"{100 * q.acc_avg3.mean():.2f} ± {100 * q.acc_avg3.std(ddof=1):.2f} "
                         f"{SYM[tick('acc_avg3', r.acc_avg3, q.acc_avg3)]}")
            tot[b].update(tick(c, r[c], q[c]) for c in METRICS)
        rows.append([f"LiteNet-{m} α {a}"] + cells)
    out.append("\n## All 7 methods, average accuracy (%)\n\n" + table(["Setting", "RAFL"] + [NAME[b] for b in BASE], rows))
    out.append("\n" + table(["RAFL vs"] + [NAME[b] for b in BASE],
                            [["W / T / L (4 settings × 17 metrics)"] +
                             [f"{tot[b]['W']} / {tot[b]['T']} / {tot[b]['L']}" for b in BASE]]))
    return "".join(out)


def t_ablation(df):
    spec = {"b08nogate": ["acc_avg3", "acc_L1", "failures", "wasted_energy", "E_per_update", "sim_time"],
            "b08nofloor": ["acc_avg3", "acc_L1", "jain_select", "failures", "tail_std"],
            "b08nobudget": ["acc_avg3", "acc_L1", "energy", "E_per_update", "sim_time"],
            "b08nomom": ["acc_avg3", "acc_L1", "tail_std", "drops", "R_to_target"]}
    lab = dict(LABEL, tail_std="Tail std (pts) ↓", drops="Drops > 1 pt ↓", R_to_target="Rounds to first target ↓",
               sim_time="Time (s) ↓")

    def cell(c, f, x):
        g = (lambda q: mean_nan(c, q)) if c in ("tail_std", "drops", "R_to_target") else (lambda q: fmt(c, q[c].mean()))
        return f"{g(f)} → {g(x)} {SYM[tick(c, f[c], x[c])]}"

    out = ["# Ablation: full RAFL → RAFL without one part (✅ = full RAFL better, i.e. the part helps)\n"]
    for tag, title in ABL:
        sets = [(ds, m, a, True) for ds in ("cifar10", "cifar100") for m in ("S", "L") for a in (0.3, 0.6)]
        if tag == "b08nomom":
            sets += [(ds, m, a, False) for ds, m in (("cifar10", "S"), ("cifar100", "L")) for a in (0.3, 0.6)]
        rows = []
        for s in sets:
            f, x = main_sel(df, "rafl", *s), main_sel(df, "rafl", *s, tag=tag)
            assert len(f) == len(x) == 3, (tag, s)
            rows.append([sname(*s)] + [cell(c, f, x) for c in spec[tag]])
        out.append(f"\n## {title}\n\n" + table(["Setting"] + [lab[c] for c in spec[tag]], rows))
    return "".join(out)


def t_aggregation(df):
    rows, cnt = [], {k: Counter() for k in ("sync", "async", "tier", "tsync", "tasync", "ttier")}
    for s in SETS:
        h = main_sel(df, "rafl", *s)
        alt = {"sync": main_sel(df, "rafl", *s, agg="sync"), "async": main_sel(df, "rafl", *s, agg="async"),
               "tier": main_sel(df, "rafl", *s, agg="hybrid-tier")}
        cells = []
        for k, q in alt.items():
            assert len(q) == 3, (k, s)
            t = tick("acc_avg3", h.acc_avg3, q.acc_avg3)
            cnt[k][t] += 1
            cnt["t" + k][tick("sim_time", h.sim_time, q.sim_time)] += 1
            cells.append(f"{100 * q.acc_avg3.mean():.2f} {SYM[t]}")
        rows.append([sname(*s), f"{100 * h.acc_avg3.mean():.2f}"] + cells +
                    [" / ".join(f"{q.sim_time.mean():.0f}" for q in [h] + list(alt.values()))])
    summ = [[k, f"✅ {cnt[k]['W']}, ≈ {cnt[k]['T']}, ❌ {cnt[k]['L']}",
             f"✅ {cnt['t' + k]['W']}, ≈ {cnt['t' + k]['T']}, ❌ {cnt['t' + k]['L']}"] for k in ("sync", "async", "tier")]
    late = df[(df.study == "hybrid-tier")]
    lt = [[tr, f"{100 * late[f'hlate_{tr}'].min():.1f}–{100 * late[f'hlate_{tr}'].max():.1f}%",
           f"{100 * late[f'late_{tr}'].min():.1f}–{100 * late[f'late_{tr}'].max():.1f}%"] for tr in ("weak", "medium", "strong")]
    return ("# Aggregation study: hybrid (RAFL) vs sync, simplified async and hybrid-tier (tick = hybrid vs that one)\n\n" +
            table(["Hybrid vs", "Average accuracy (16 settings)", "Training time (16 settings)"], summ) + "\n" +
            table(["Setting", "Hybrid", "Sync", "Async", "Hybrid-tier", "Time (s): hybrid / sync / async / hybrid-tier"], rows) +
            "\n## Late updates per device tier (hybrid-tier runs, per run)\n\n" +
            table(["Tier", "Late with one 80th-percentile deadline", "Late with per-tier deadlines"], lt))


def t_convergence(df):
    cols = [("R_to_target", "Rounds to target 1"), ("R_to_target2", "Rounds to target 2"),
            ("Rc", "Rounds to within 1 pt of final"), ("R95", "Rounds to 95% of final"), ("tail_std", "Tail std (pts)"),
            ("drops", "Drops > 1 pt"), ("max_drop", "Max drop (pts)")]
    rows, cnt = [], {(st, c): Counter() for st in ("Main", "CV") for c, _ in cols}
    keys = [("Main",) + s for s in SETS] + [("CV", "cifar10", m, a, True) for m in ("S", "L") for a in (0.3, 0.6)]
    for st, ds, m, a, d in keys:
        r = main_sel(df, "rafl", ds, m, a, d) if st == "Main" else cv_sel(df, "rafl", m, a)
        b = main_sel(df, "adaptivefl", ds, m, a, d) if st == "Main" else cv_sel(df, "adaptivefl", m, a)
        cells = []
        for c, _ in cols:
            t = tick(c, r[c], b[c])
            cnt[(st, c)][t] += 1
            cells.append(f"{mean_nan(c, b)} → {mean_nan(c, r)} {SYM[t]}")
        rows.append([st, sname(ds, m, a, d)] + cells)
    summ = [[lab, f"{cnt[('Main', c)]['W']} / {cnt[('Main', c)]['T']} / {cnt[('Main', c)]['L']}",
             f"{cnt[('CV', c)]['W']} / {cnt[('CV', c)]['T']} / {cnt[('CV', c)]['L']}"] for c, lab in cols]
    return ("# Convergence and stability: AdaptiveFL → RAFL (lower is better in every column)\n\n"
            "Target 1 = 55% (CIFAR-10) / 30% (CIFAR-100) average accuracy; target 2 = 70% / 40%.\n\n" +
            table(["RAFL vs AdaptiveFL (✅ / ≈ / ❌)", "Main study (16)", "Cross-validation (4)"], summ) + "\n" +
            table(["Study", "Setting"] + [l + " ↓" for _, l in cols], rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()
    df = load(Path(a.results))
    df["study"] = [study(r) for _, r in df.iterrows()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = [("00_run_inventory", t_inventory), ("01_main_rafl_vs_adaptivefl", t_main), ("02_main_every_seed", t_seeds),
             ("03_main_all_methods", t_all_methods), ("04_statistical_tests", t_stats),
             ("05_cross_validation", t_cv), ("06_ablation", t_ablation), ("07_aggregation", t_aggregation),
             ("08_convergence_stability", t_convergence),
             ("09_widar", lambda df: t_iot(df, "widar", "b08s03",
                                           "\nRAFL with cross-tier sharing: --share 0.3 (medium/strong devices train "
                                           "a small model with probability 0.3).\n")),
             ("10_uthar", lambda df: t_iot(df, "uthar", "b08"))]
    allmd = []
    for name, fn in parts:
        md = fn(df)
        (out / f"{name}.md").write_text(md)
        allmd.append(md)
        print("wrote", out / f"{name}.md")
    (out / "ALL_TABLES.md").write_text("\n\n".join(allmd))
    cols = ["run", "study", "method", "ds", "model", "alpha", "dropout", "agg", "tag", "seed", "fold"] + METRICS + \
           ["l1_share", "R_to_target", "R_to_target2", "Rc", "R95", "tail_std", "drops", "max_drop", "wall_h"]
    df[cols].sort_values("run").to_csv(out / "all_runs.csv", index=False)
    print("wrote", out / "all_runs.csv", f"({len(df)} runs)")


if __name__ == "__main__":
    main()
