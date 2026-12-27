"""Subclaim 1a (exploratory): do perception datasets peak earlier than knowledge/reasoning datasets?

The grouping and the test were fixed in CLAIMS.md before this script was run. Uses only the saved per-layer
predictions (routing_diagnosis_rows.pt); no GPU.

Primary: (fixed - full) at each model's dev-chosen layer, averaged within each group; perception minus
reasoning, paired and set-stratified bootstrap over test questions (2B: mean over its 3 seeds).
Secondary: per-dataset (fixed - full) and the layer where each dataset's test curve peaks, with bootstrap
intervals.

    python early_exit_probe/dataset_layers.py --runs_dir ../goldilocks_results/hub --out ../goldilocks_results/dataset_layers
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from early_exit_probe.analyze_goldilocks import EVAL_SETS, Boot, first_within, load_runs, macro_static

PERCEPTION = ("VOC2007", "ImageNet-A", "ImageNet-R", "ObjectNet", "Visual7W")
REASONING = ("A-OKVQA", "ScienceQA", "N24News", "HatefulMemes")
EXCLUDED = ("Country211",)
CONFIGS = (("2B (3 seeds)", "2b", "none"), ("8B (1 seed)", "8b", "none"))


def per_set_curves(runs, boot, L):
    """{set: (L, R+1)} test accuracy per layer, mean over seeds, under each bootstrap resample."""
    out = {}
    for n in EVAL_SETS:
        k = boot.n[n]
        acc = [np.stack([r["test"][n][d]["correct"].astype(np.float32) for d in range(1, L + 1)]) @ boot.W[n].T / k
               for r in runs]
        out[n] = 100 * np.mean(acc, axis=0)
    return out


def interval(x):
    return [float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))]


def fmt(c, nd=1, signed=True):
    s = "+" if signed else ""
    return f"{c[0]:{s}.{nd}f} [{c[1]:{s}.{nd}f}, {c[2]:{s}.{nd}f}]"


def analyze(runs, boot, tol):
    L = runs[0]["L"]
    L_star = first_within(np.mean([macro_static(r["dev"], L) for r in runs], axis=0), tol)  # same as main analysis
    curves = per_set_curves(runs, boot, L)
    gap = {n: curves[n][L_star - 1] - curves[n][L - 1] for n in EVAL_SETS}
    peak = {n: np.argmax(curves[n], axis=0) + 1 for n in EVAL_SETS}     # (R+1,) 1-indexed layer
    g_p = np.mean([gap[n] for n in PERCEPTION], axis=0)
    g_r = np.mean([gap[n] for n in REASONING], axis=0)
    return {"L": L, "L_star": L_star,
            "perception_gap": interval(g_p), "reasoning_gap": interval(g_r),
            "perception_minus_reasoning": interval(g_p - g_r),
            "per_set": {n: {"group": "perception" if n in PERCEPTION else "reasoning" if n in REASONING else "excluded",
                            "full": float(curves[n][L - 1][0]), "fixed": float(curves[n][L_star - 1][0]),
                            "gap": interval(gap[n]), "peak_layer": interval(peak[n].astype(float)),
                            "test_curve": curves[n][:, 0].tolist()}
                        for n in EVAL_SETS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tolerance", type=float, default=0.5)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=20270201)
    args = ap.parse_args()
    assert set(PERCEPTION) | set(REASONING) | set(EXCLUDED) == set(EVAL_SETS)

    runs = load_runs(args.runs_dir)
    boot = Boot({n: len(runs[0]["test"][n][runs[0]["L"]]["pred"]) for n in EVAL_SETS}, args.n_boot, args.boot_seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res, md = {}, ["# Subclaim 1a (exploratory): per-dataset exit layers", "",
                   "Grouping fixed in CLAIMS.md before running. Test rows only; 95% paired, set-stratified bootstrap "
                   f"over test questions ({args.n_boot} resamples). Gap = accuracy at the dev-chosen fixed layer "
                   "minus full depth.", ""]
    for label, model, abl in CONFIGS:
        rs = [r for r in runs if r["model"] == model and r["ablation"] == abl]
        if not rs:
            continue
        a = analyze(rs, boot, args.tolerance)
        res[label] = {"runs": [r["name"] for r in rs], **a}
        md += [f"## {label}: fixed layer {a['L_star']} of {a['L']}", "",
               f"- Perception mean gap: {fmt(a['perception_gap'])}",
               f"- Reasoning mean gap: {fmt(a['reasoning_gap'])}",
               f"- **Perception minus reasoning: {fmt(a['perception_minus_reasoning'])}**", "",
               "| Set | Group | Full | Fixed | Gap [95% CI] | Peak layer [95% interval] |", "|---|---|---|---|---|---|"]
        order = [*PERCEPTION, *REASONING, *EXCLUDED]
        for n in order:
            p = a["per_set"][n]
            md.append(f"| {n} | {p['group']} | {p['full']:.1f} | {p['fixed']:.1f} | {fmt(p['gap'])} | "
                      f"{p['peak_layer'][0]:.0f} [{p['peak_layer'][1]:.0f}, {p['peak_layer'][2]:.0f}] |")
        md.append("")
    (out / "dataset_layers.md").write_text("\n".join(md), encoding="utf-8")
    json.dump(res, open(out / "dataset_layers.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
