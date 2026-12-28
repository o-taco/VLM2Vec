"""Figures for the Goldilocks paper, drawn only from saved predictions and analyze_goldilocks.py output.

Fig. 1  Test accuracy vs depth (fraction of layers), 2B (3-seed mean) and 8B.
        (a) absolute accuracy; (b) accuracy minus full depth with 95% paired bootstrap bands, the 0.5-point
        tolerance, and the layer chosen on dev rows.
Fig. 2  Gain over a fixed exit at the same mean depth, margin vs agreement head, 2B and 8B, with 95% CIs.
        With --bounds (exit_bounds.py output): also the patience rule and the final-answer oracle, and
        (c) the batch halt depth (largest exit layer in a batch) vs batch size.

    python early_exit_probe/make_goldilocks_figures.py --runs_dir ../goldilocks_results/hub \
        --analysis ../goldilocks_results/analysis_full/analysis.json --out ../goldilocks_results/figures \
        [--bounds ../goldilocks_results/exit_bounds/exit_bounds.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from early_exit_probe.analyze_goldilocks import EVAL_SETS, Boot, load_runs

# Default validated categorical slots 1-3 (dataviz palette), light surface.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CONFIGS = (("2b_none", "2B (3 seeds)", BLUE), ("8b_none", "8B (1 seed)", ORANGE))

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def curves(runs, boot):
    """Per-layer test accuracy (L, R+1), mean over seeds; index 0 is the observed sample."""
    L = runs[0]["L"]
    per_run = [boot.macro({n: np.stack([100 * r["test"][n][d]["correct"].astype(np.float32)
                                         for d in range(1, L + 1)]) for n in EVAL_SETS}) for r in runs]
    return np.mean(per_run, axis=0)


def band(x):
    return x[:, 0], np.percentile(x[:, 1:], 2.5, axis=1), np.percentile(x[:, 1:], 97.5, axis=1)


def fig1(runs, res, boot, tol, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.1), gridspec_kw={"wspace": 0.32})
    check = {}
    for key, label, color in CONFIGS:
        model, abl = key.split("_", 1)
        rs = [r for r in runs if r["model"] == model and r["ablation"] == abl]
        L, L_star = rs[0]["L"], res[key]["L_star"]
        c = curves(rs, boot)
        x = np.arange(1, L + 1) / L
        est, lo, hi = band(c)
        a.plot(x, est, color=color, lw=1.5, label=label)
        a.axhline(est[-1], color=color, lw=0.8, ls=":", alpha=0.9)
        d_est, d_lo, d_hi = band(c - c[L - 1])
        keep = x >= 0.35
        b.fill_between(x[keep], d_lo[keep], d_hi[keep], color=color, alpha=0.18, lw=0)
        b.plot(x[keep], d_est[keep], color=color, lw=1.5, label=label)
        b.plot([L_star / L], [d_est[L_star - 1]], "o", ms=5, color=color, mec="white", mew=1.2, zorder=5)
        b.annotate(f"layer {L_star}/{L}", (L_star / L, d_est[L_star - 1]), textcoords="offset points",
                   xytext=(4, -11 if model == "2b" else 6), fontsize=6.5, color=INK2)
        check[key] = (d_est[L_star - 1], d_lo[L_star - 1], d_hi[L_star - 1])
    a.set(xlabel="Exit depth (fraction of layers)", ylabel="Test accuracy (%)", xlim=(0, 1.02))
    a.set_title("(a) Accuracy by exit layer", fontsize=8, loc="left")
    a.legend(loc="lower right")
    b.axhspan(-tol, tol, color=INK2, alpha=0.08, lw=0)
    b.axhline(0, color=INK2, lw=0.8)
    b.set(xlabel="Exit depth (fraction of layers)", ylabel="Minus full depth (points)", xlim=(0.34, 1.01))
    b.set_title(f"(b) Zoom: gap to full depth (band: \u00b1{tol} tolerance)", fontsize=8, loc="left")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig1_depth.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    return check


def fig2(res, out, bounds=None):
    """(a, b) gain over a fixed exit at the same depth; with bounds (exit_bounds.json) also patience and the
    final-answer oracle, and (c) batched halt depth."""
    ncol = 3 if bounds else 2
    fig = plt.figure(figsize=(5.5, 2.15))
    if bounds:  # a spacer column keeps panel (c)'s axis clear of panel (b)'s labels
        gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.42, 0.95], wspace=0.12)
    else:
        gs = fig.add_gridspec(1, 2, wspace=0.12)
    axes = [fig.add_subplot(gs[0])]
    axes.append(fig.add_subplot(gs[1], sharey=axes[0]))
    dropped, top = {}, 0.0
    for ax, (key, label, _), tag in zip(axes, CONFIGS, "ab"):
        r = res[key]
        L = r["L"]
        for pol, name, color, dx in (("margin", "Margin (free)", BLUE, -0.004), ("agreement", "Agreement head (learned)", ORANGE, 0.004)):
            pts = [(b[pol]["depth"]["est"] / L, b[pol]["gain"]) for f, b in sorted(r["budgets"].items(), key=lambda t: float(t[0]))
                   if pol in b and b[pol]["reachable"]]
            dropped[(key, pol)] = [f for f, b in r["budgets"].items() if pol in b and not b[pol]["reachable"]]
            x = np.array([p[0] for p in pts]) + dx
            g = np.array([[p[1]["est"], p[1]["lo"], p[1]["hi"]] for p in pts])
            top = max(top, float(g[:, 2].max()))
            ax.errorbar(x, g[:, 0], yerr=[g[:, 0] - g[:, 1], g[:, 2] - g[:, 0]], color=color, lw=1.5, ms=4.5,
                        marker="o", mec="white", mew=0.8, capsize=0, elinewidth=1.0, label=name)
        if bounds:
            br = bounds[key]
            pts = sorted((b["patience"]["depth"]["est"] / L, b["patience"]["gain"]) for b in br["budgets"].values())
            x = np.array([p[0] for p in pts])
            g = np.array([[p[1]["est"], p[1]["lo"], p[1]["hi"]] for p in pts])
            ax.errorbar(x, g[:, 0], yerr=[g[:, 0] - g[:, 1], g[:, 2] - g[:, 0]], color=AQUA, lw=1.5, ms=4.5,
                        marker="s", mec="white", mew=0.8, capsize=0, elinewidth=1.0, label="Patience (PABEE rule, free)")
            fa = br["final_answer_oracle"]
            c = fa["fixed_minus_full"]                       # oracle accuracy = full, so its gain = -(fixed - full)
            oy, olo, ohi = -c["est"], -c["hi"], -c["lo"]
            top = max(top, ohi)
            ax.errorbar([fa["depth"]["est"] / L], [oy], yerr=[[oy - olo], [ohi - oy]], color=INK, ms=8, marker="*",
                        mec="white", mew=0.6, capsize=0, elinewidth=1.0, ls="none", label="Final-answer oracle (ceiling)",
                        zorder=6)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(r["L_star"] / L, color=INK2, lw=0.8, ls=":")
        ax.text(r["L_star"] / L + 0.008, 0.97, f"fixed cut\n(layer {r['L_star']})", transform=ax.get_xaxis_transform(),
                fontsize=6.5, color=INK2, va="top", ha="left")
        ax.set_title(f"({tag}) {label}" if bounds else label, fontsize=8, loc="left")
        if not bounds:
            ax.set_xlabel("Mean exit depth (fraction of layers)")
    if bounds:
        pa, pb = axes[0].get_position(), axes[1].get_position()
        fig.text((pa.x0 + pb.x1) / 2, pa.y0 - 0.13, "Mean exit depth (fraction of layers)", ha="center", va="top",
                 fontsize=8, color=INK)
    plt.setp(axes[1].get_yticklabels(), visible=False)
    axes[0].set_ylabel("Gain over fixed exit\nat same depth (points)")
    axes[0].set_ylim(-2.6 if bounds else -1.8, np.ceil(top + 0.5))
    h, l = axes[0].get_legend_handles_labels()
    if bounds:
        c_ax = fig.add_subplot(gs[3])
        bs = [1, 8, 32]
        for name, col, mk in (("final-answer oracle", INK, "*"), ("margin @0.40", BLUE, "o"), ("agreement @0.40", ORANGE, "o")):
            for (key, label, _), ls in zip(CONFIGS, ("-", "--")):
                L = bounds[key]["L"]
                y = [bounds[key]["halt_depth"][name][str(b)] / L for b in bs]
                c_ax.plot(bs, y, color=col, ls=ls, lw=1.3, marker=mk, ms=6 if mk == "*" else 3.5, mec="white", mew=0.5)
        for (key, label, _), ls in zip(CONFIGS, ("-", "--")):
            c_ax.axhline(res[key]["L_star"] / res[key]["L"], color=INK2, ls=ls, lw=0.9)
        c_ax.text(32, res["2b_none"]["L_star"] / res["2b_none"]["L"] - 0.035, "fixed cut", fontsize=6.5, color=INK2,
                  ha="right", va="top")
        c_ax.set_xscale("log", base=2)
        c_ax.set_xticks(bs, [str(b) for b in bs])
        c_ax.minorticks_off()
        c_ax.set(xlabel="Batch size", ylim=(0.2, 1.0))
        c_ax.set_ylabel("Batch halt depth\n(fraction of layers)")
        c_ax.set_title("(c) Batch waits for its last exit", fontsize=8, loc="left")
        from matplotlib.lines import Line2D
        c_ax.legend([Line2D([], [], color=INK2, ls="-"), Line2D([], [], color=INK2, ls="--")], ["2B", "8B"],
                    loc="lower right", fontsize=6.5, handlelength=1.8)
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4 if bounds else 2, columnspacing=1.2,
               handletextpad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig2_matched_depth.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    return dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--analysis", required=True, help="analysis.json from analyze_goldilocks.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bounds", default=None, help="exit_bounds.json (adds patience, the oracle and panel c to Fig. 2)")
    args = ap.parse_args()
    A = json.load(open(args.analysis))
    res, proto = A["results"], A["protocol"]
    runs = load_runs(args.runs_dir)
    boot = Boot({n: len(runs[0]["test"][n][runs[0]["L"]]["pred"]) for n in EVAL_SETS}, proto["n_boot"], proto["boot_seed"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    check = fig1(runs, res, boot, proto["tolerance"], out)
    for key, (e, lo, hi) in check.items():  # must reproduce the analysis's own fixed-minus-full numbers
        ref = res[key]["fixed_minus_full"]
        ok = max(abs(e - ref["est"]), abs(lo - ref["lo"]), abs(hi - ref["hi"])) < 1e-3
        print(f"[figures] {key}: fixed - full {e:+.2f} [{lo:+.2f}, {hi:+.2f}]; analysis.json "
              f"{ref['est']:+.2f} [{ref['lo']:+.2f}, {ref['hi']:+.2f}] -> {'match' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit("figure 1 does not reproduce analysis.json")
    dropped = fig2(res, out, json.load(open(args.bounds))["results"] if args.bounds else None)
    for (key, pol), fs in dropped.items():
        if fs:
            print(f"[figures] fig2 {key} {pol}: budgets {sorted(fs)} left out (not reachable on dev rows, as in the verdicts)")
    print(f"[figures] wrote fig1_depth and fig2_matched_depth (.pdf, .png) to {out}")


if __name__ == "__main__":
    main()
