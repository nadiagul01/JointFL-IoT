#!/usr/bin/env python3
"""IoT tables against all baselines (Widar and UT-HAR), from results/. Same functions and rules as make_tables.py,
which writes the RAFL vs AdaptiveFL tables (09_widar.md, 10_uthar.md).
  python3 make_iot_tables.py --results results --out tables
Writes 11_widar_all_methods.md, 12_uthar_all_methods.md (RAFL vs all 6 baselines, every metric) and
13_iot_convergence.md (convergence and stability, RAFL vs all methods).
"""
import argparse
from pathlib import Path

import make_tables as M

COLS = [(0.3, False), (0.3, True), (0.6, False), (0.6, True)]
METHODS = ["rafl"] + M.BASE
MAIN_TAG = {"widar": "b08s03", "uthar": "b08"}   # RAFL runs used in the all-method tables
CONV = [("Rc", "Rounds to within 1 pt of final"), ("R95", "Rounds to 95% of final"), ("tail_std", "Tail std (pts)"),
        ("drops", "Drops > 1 pt"), ("max_drop", "Max drop (pts)")]


def sname(m, a, d):
    return f"LiteNet-{m} α {a} {'dropout' if d else 'no dropout'}"


def groups(df, ds, m, a, d):
    """RAFL and each baseline for one setting; a method counts only with the same seeds as RAFL."""
    r = M.iot_sel(df, ds, MAIN_TAG[ds], "rafl", m, a, d)
    out = {"rafl": r}
    for b in M.BASE:
        q = M.iot_sel(df, ds, MAIN_TAG[ds], b, m, a, d)
        out[b] = q if len(r) and list(q.seed) == list(r.seed) else None
        if out[b] is None:
            out[b + "_n"] = len(q)
    return out


def t_all_methods(df, ds):
    mets = [c for c in M.METRICS if c != "E_to_target"]   # no accuracy target is set for the IoT datasets
    name = M.IOT[ds]
    out = [f"# {name}: RAFL vs all baselines (mean ± sample std over seeds; tick = RAFL vs that method)\n\n"
           f"RAFL runs: tag {MAIN_TAG[ds]}{' (--share 0.3)' if ds == 'widar' else ''}. "
           f"\"runs: k\" = the method does not yet have the same seeds as RAFL (k finished).\n"]
    sets = [(m, a, d) for m in ("S", "L") for a, d in COLS]
    for c in ("acc_avg3", "acc_L1"):
        rows = []
        for s in sets:
            g = groups(df, ds, *s)
            r = g["rafl"]
            if len(r) == 0:
                rows.append([sname(*s), "runs: 0"] + ["–"] * len(M.BASE))
                continue
            cells = [f"**{100 * r[c].mean():.2f} ± {100 * r[c].std(ddof=1):.2f}** ({len(r)} seeds)"]
            for b in M.BASE:
                q = g[b]
                cells.append(f"runs: {g[b + '_n']}" if q is None else
                             f"{100 * q[c].mean():.2f} ± {100 * q[c].std(ddof=1):.2f} {M.SYM[M.tick(c, r[c], q[c])]}")
            rows.append([sname(*s)] + cells)
        out.append(f"\n## {M.LABEL[c]}\n\n" + M.table(["Setting", "RAFL"] + [M.NAME[b] for b in M.BASE], rows))
    rows, tot = [], {b: [0, 0, 0] for b in M.BASE}
    for s in sets:
        g, cells = groups(df, ds, *s), []
        for b in M.BASE:
            if g[b] is None or len(g["rafl"]) == 0:
                cells.append("–")
                continue
            t = [M.tick(c, g["rafl"][c], g[b][c]) for c in mets]
            w, ti, lo = t.count("W"), t.count("T"), t.count("L")
            tot[b] = [tot[b][0] + w, tot[b][1] + ti, tot[b][2] + lo]
            cells.append(f"{w} / {ti} / {lo}")
        rows.append([sname(*s)] + cells)
    rows.append(["**Total**"] + [f"**{t[0]} / {t[1]} / {t[2]}**" for t in tot.values()])
    out.append(f"\n## RAFL vs every baseline, wins / ties / losses over {len(mets)} metrics\n\n" +
               M.table(["Setting"] + [M.NAME[b] for b in M.BASE], rows))
    for s in sets:   # every metric, every method
        g = groups(df, ds, *s)
        r = g["rafl"]
        if len(r) == 0:
            continue
        rows = []
        for c in mets:
            cells = [f"**{M.fmt(c, r[c].mean())}**"]
            for b in M.BASE:
                q = g[b]
                cells.append(f"runs: {g[b + '_n']}" if q is None else f"{M.fmt(c, q[c].mean())} {M.SYM[M.tick(c, r[c], q[c])]}")
            rows.append([M.LABEL[c]] + cells)
        out.append(f"\n### Every metric: {sname(*s)}\n\n" + M.table(["Metric", "RAFL"] + [M.NAME[b] for b in M.BASE], rows))
    return "".join(out)


def t_convergence(df):
    out = ["# IoT datasets: convergence and stability (lower is better in every column; tick = RAFL vs that method)\n\n"
           "Same definitions as the CIFAR convergence table (5-evaluation moving average of average accuracy; tail = "
           "rounds 710-1000; drops counted from round 100). Rounds-to-target is not reported: no accuracy target is "
           "set for the IoT datasets.\n"]
    for ds in ("widar", "uthar"):
        for c, lab in CONV:
            rows = []
            for m in ("S", "L"):
                for a, d in COLS:
                    g = groups(df, ds, m, a, d)
                    r = g["rafl"]
                    if len(r) == 0:
                        continue
                    cells = [f"**{M.mean_nan(c, r)}**"]
                    for b in M.BASE:
                        q = g[b]
                        cells.append(f"runs: {g[b + '_n']}" if q is None else f"{M.mean_nan(c, q)} {M.SYM[M.tick(c, r[c], q[c])]}")
                    rows.append([sname(m, a, d)] + cells)
            if rows:
                out.append(f"\n## {M.IOT[ds].split(' (')[0]}: {lab} ↓\n\n" +
                           M.table(["Setting", "RAFL"] + [M.NAME[b] for b in M.BASE], rows))
    return "".join(out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()
    df = M.load(Path(a.results))
    df = df[df.ds.isin(["widar", "uthar"])].reset_index(drop=True)
    df["study"] = [M.study(r) for _, r in df.iterrows()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("finished runs:", {f"{s} {m} {t if m == 'rafl' else ''}".strip(): n
                             for (s, m, t), n in df.groupby(["study", "method", "tag"]).size().items()})
    for name, md in [("11_widar_all_methods", t_all_methods(df, "widar")),
                     ("12_uthar_all_methods", t_all_methods(df, "uthar")), ("13_iot_convergence", t_convergence(df))]:
        (out / f"{name}.md").write_text(md)
