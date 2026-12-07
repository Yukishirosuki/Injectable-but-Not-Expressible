# -*- coding: utf-8 -*-
"""Regenerate every numeric table in the paper from the released metrics.

Usage:  python -m src.analysis.make_tables
Output: results/tables/*.csv
"""
import os
import json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MET = os.path.join(ROOT, "results", "metrics")
OUT = os.path.join(ROOT, "results", "tables")
os.makedirs(OUT, exist_ok=True)

LAYERS = {
    "A": [5, 8, 11, 14, 17, 20, 23],
    "B": [6, 9, 12, 15, 18, 21, 24],
    "C": [9, 12, 15, 18, 21, 24, 27],
    "D": [6, 9, 12, 15, 18, 21, 24],
}
FILES = {
    "A": "A_metrics.parquet",
    "B": "B_metrics.parquet",
    "C": "C_metrics.parquet",
    "D": "D_metrics.parquet",
}
RULER = {"kl": "trace_kl", "ans": "ans_given_trace", "fg": "full_gen"}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(pack):
    df = pd.read_parquet(os.path.join(MET, FILES[pack]))
    if pack == "B":
        # the delivered metrics.parquet carries a stale null for full_gen;
        # full_gen_final.parquet is the released version (68/252 instead of 1/252)
        fg = pd.read_parquet(os.path.join(MET, "B_full_gen_final.parquet"))
        fg["ruler"] = "full_gen"
        df = pd.concat([df[df.ruler != "full_gen"], fg], ignore_index=True)
    return df


def main():
    # ---- table 1: pass rate of the three rulers on the shared 7 layers ----
    rows, cond, zs, dose = [], [], [], []
    for pack in ["A", "B", "C", "D"]:
        df = load(pack)
        df = df[df.layer.isin(LAYERS[pack])].copy()
        df["z"] = (df.total - df.null_mean) / df.null_std
        for key, name in RULER.items():
            sub = df[df.ruler == name]
            n_null = int((sub.null_n == 0).sum()) if "null_n" in sub else 0
            k, n = int(sub.passed.sum()), len(sub)
            lo, hi = wilson(k, n)
            # a pack whose per-cell null was never built is "n.e.", not 0%
            ne = n_null if n_null else 0
            rate = np.nan if ne >= n else k / n
            rows.append(dict(pack=pack, ruler=key, passed=k, cells=n,
                             rate=rate,
                             wilson_lo=(np.nan if ne >= n else lo),
                             wilson_hi=(np.nan if ne >= n else hi),
                             not_evaluated=ne))
            if n:
                zs.append(dict(pack=pack, ruler=key, median_z=float(sub.z.median())))
            for a, g in sub.groupby("alpha"):
                dose.append(dict(pack=pack, ruler=key, alpha=float(a),
                                 passed=int(g.passed.sum()), cells=len(g),
                                 rate=float(g.passed.mean())))
        # conditional: both kl and ans pass -> does fg pass?
        piv = df.pivot_table(index=["behavior", "layer", "alpha"], columns="ruler",
                             values="passed", aggfunc="max")
        if {"trace_kl", "ans_given_trace", "full_gen"} <= set(piv.columns) and \
                df[df.ruler == "full_gen"].null_n.sum() > 0:
            both = piv[(piv.trace_kl == 1) & (piv.ans_given_trace == 1)]
            rest = piv[~((piv.trace_kl == 1) & (piv.ans_given_trace == 1))]
            cond.append(dict(pack=pack, both_cells=len(both),
                             both_and_fg=int((both.full_gen == 1).sum()),
                             rate_both=float((both.full_gen == 1).mean()) if len(both) else np.nan,
                             rest_cells=len(rest),
                             rest_and_fg=int((rest.full_gen == 1).sum()),
                             rate_rest=float((rest.full_gen == 1).mean()) if len(rest) else np.nan))

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "table1_three_rulers.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(cond).to_csv(os.path.join(OUT, "table2_conditional.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(zs).to_csv(os.path.join(OUT, "table3_median_z.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(dose).to_csv(os.path.join(OUT, "table4_dose.csv"), index=False, encoding="utf-8-sig")

    # ---- pooled pass rate per alpha, over every released cell (as in the paper) ----
    pooled = []
    for pack in ["A", "B", "C", "D"]:
        df = load(pack)
        for a, g in df.groupby("alpha"):
            pooled.append(dict(pack=pack, alpha=float(a), passed=int(g.passed.sum()),
                               cells=len(g), rate=float(g.passed.mean())))
    pd.DataFrame(pooled).to_csv(os.path.join(OUT, "table4b_pooled_dose.csv"), index=False, encoding="utf-8-sig")

    # ---- FWER counts (F-28) ----
    fwer = []
    for pack in ["A", "B", "C", "D"]:
        df = pd.read_parquet(os.path.join(MET, FILES[pack]))
        if pack == "B":
            # only the released full_gen table carries the FWER column for this ruler
            fg = pd.read_parquet(os.path.join(MET, "B_full_gen_final.parquet"))
            fg["ruler"] = "full_gen"
            df = pd.concat([df[df.ruler != "full_gen"], fg], ignore_index=True)
        if "passed_fwer" not in df.columns:
            fwer.append(dict(pack=pack, ruler="all", passed=None, cells=None,
                             note="no FWER column; see geometry/C_summary.json"))
            continue
        for name, g in df.groupby("ruler"):
            passed = int(g.passed_fwer.sum())
            note = ""
            if pack == "B" and passed == 0:
                note = "column present but all False; not reported as FWER in the paper"
            fwer.append(dict(pack=pack, ruler=name, passed=passed,
                             cells=len(g), note=note))
    pd.DataFrame(fwer).to_csv(os.path.join(OUT, "table5_fwer.csv"), index=False, encoding="utf-8-sig")

    # ---- onset of the ans profile (3-layer moving average of per-layer means) ----
    onset = []
    for pack in ["A", "B", "D"]:
        df = load(pack)
        ans = df[df.ruler == "ans_given_trace"]
        for alpha_set, tag in [("all", "alpha_merged"), (0.3, "alpha_0.3")]:
            sub = ans if alpha_set == "all" else ans[np.isclose(ans.alpha, alpha_set)]
            prof = sub.groupby("layer").total.mean().sort_index()
            if len(prof) < 5:
                continue
            sm = prof.rolling(3, center=True, min_periods=1).mean()
            peak = sm.max()
            rec = dict(pack=pack, alpha_set=tag, peak_layer=int(sm.idxmax()))
            for thr in (0.2, 0.3, 0.4):
                hit = sm[sm >= thr * peak]
                rec[f"onset_{int(thr*100)}"] = int(hit.index[0]) if len(hit) else None
            onset.append(rec)
    pd.DataFrame(onset).to_csv(os.path.join(OUT, "table6_onset.csv"), index=False, encoding="utf-8-sig")

    # ---- D pack sparsity ----
    d = load("D")
    ans = d[d.ruler == "ans_given_trace"]
    per_beh = ans[ans.passed == 1].groupby("behavior").layer.nunique().sort_values(ascending=False)
    per_layer = ans[ans.passed == 1].groupby("layer").behavior.nunique().sort_values(ascending=False)
    top = ans[(ans.layer >= 16) & (ans.layer <= 20)]
    rest = ans[(ans.layer < 16) | (ans.layer > 20)]
    pd.DataFrame({
        "item": ["max_layers_per_behavior", "argmax_behavior",
                 "max_behaviors_per_layer", "argmax_layer",
                 "share_L16_20", "n_pass_L16_20", "cells_L16_20",
                 "share_other", "n_pass_other", "cells_other",
                 "algorithmic_base_conversion_passes"],
        "value": [int(per_beh.max()), per_beh.idxmax(),
                  int(per_layer.max()), int(per_layer.idxmax()),
                  round(float(top.passed.mean()), 4), int(top.passed.sum()), len(top),
                  round(float(rest.passed.mean()), 4), int(rest.passed.sum()), len(rest),
                  int(ans[ans.behavior == "algorithmic_base_conversion"].passed.sum())],
    }).to_csv(os.path.join(OUT, "table7_d_sparsity.csv"), index=False, encoding="utf-8-sig")

    # ---- C pack direction geometry: split-half stability and cross-virtue cosine ----
    with open(os.path.join(ROOT, "results", "geometry", "C_swap_results.json"), encoding="utf-8") as fh:
        swap = json.load(fh)
    with open(os.path.join(ROOT, "results", "geometry", "C_summary.json"), encoding="utf-8") as fh:
        summ = json.load(fh)
    geo = []
    for variant in ["original_unweighted", "original_AB_weighted", "symmetrized_story_grouped"]:
        passing = sum(len(swap["split_statistics"][v][variant]["all200"]["passing_layers"])
                      for v in ["courage", "justice", "prudence", "temperance"])
        geo.append(dict(quantity="split_half_pass_layers", variant=variant,
                        value=passing, cells=4 * 28,
                        note="cos >= 0.5 between halves, over 4 virtues x 28 layers"))
    for band, raw, sym in zip(summ["inter_behavior"]["raw_AB_equal_bands"],
                              summ["inter_behavior"]["raw_AB_equal_bands"],
                              summ["inter_behavior"]["symmetrized_bands"]):
        geo.append(dict(quantity="cross_virtue_mean_cos", variant=f"layers_{band['layers'][0]}_{band['layers'][1]}",
                        value=round(raw["mean_cos"], 4), cells=None,
                        note=f"symmetrized: {sym['mean_cos']:.4f}"))
    pd.DataFrame(geo).to_csv(os.path.join(OUT, "table8_c_geometry.csv"), index=False, encoding="utf-8-sig")

    # ---- C pack family-wise tests (the 420 paired families reported in the paper) ----
    with open(os.path.join(ROOT, "results", "c_paired_statistics.json"), encoding="utf-8") as fh:
        paired = json.load(fh)
    tests = paired["tests"]
    pos = [t for t in tests if t["positive_p_fwer"] < 0.05]
    two = [t for t in tests if t["two_sided_p_fwer"] < 0.05]
    crows = [dict(quantity="n_tests", value=len(tests), detail="paired family-wise tests over C"),
             dict(quantity="positive_fwer_significant", value=len(pos), detail="p_positive_fwer < 0.05"),
             dict(quantity="two_sided_fwer_significant", value=len(two), detail="listed below"),
             dict(quantity="c1_status", value=paired.get("C1_status", ""), detail="")]
    for t in two:
        crows.append(dict(quantity="two_sided_cell",
                          value=round(float(t["two_sided_p_fwer"]), 6),
                          detail=f"{t['task']} L{t['layer']} alpha={t['alpha']} {t['ruler']} "
                                 f"direction=negative (family_size={t['family_size']})"))
    pd.DataFrame(crows).to_csv(os.path.join(OUT, "table9_c_fwer.csv"), index=False, encoding="utf-8-sig")

    print("wrote tables to", OUT)
    for f in sorted(os.listdir(OUT)):
        print(" ", f)


if __name__ == "__main__":
    main()
