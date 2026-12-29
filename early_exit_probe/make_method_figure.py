"""Method diagram for the Goldilocks paper (schematic: contains no measured results).

(a) One prompt goes through the decoder; one shared MLP, told the layer number, scores the choices after
    every layer. (b) The three exit rules on one question. Exit positions for the two adaptive rules are
    ILLUSTRATIVE; the fixed exit is drawn at 2B's dev-chosen layer, 15 of 28.

    python early_exit_probe/make_method_figure.py --out ../goldilocks_results/figures

Edit the text and positions below, or edit fig_method.svg in Inkscape / Illustrator / Figma.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

# Same rule colors as fig2_matched_depth: margin blue, agreement orange, fixed gray.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, LINE = "#191919", "#666666", "#b5b5b5"
FROZEN, TRAINED = "#eeeeee", "#fff0d6"

N_LAYERS = 28
FIXED_EXIT = 15              # 2B dev-chosen layer (CLAIMS.md, claim 1)
MARGIN_EXIT, AGREE_EXIT = 9, 12  # illustrative only

plt.rcParams.update({"font.size": 7, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "svg.fonttype": "none"})


def box(ax, x, y, w, h, fc="white", ec=LINE, lw=0.8, r=0.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def arrow(ax, x0, y0, x1, y1, color=INK2):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8,
                                                      mutation_scale=6, shrinkA=0, shrinkB=0))


def picture(ax, x, y, w, h):
    """Placeholder image icon; swap in a real example if its license allows."""
    ax.add_patch(Rectangle((x, y), w, h, fc="#dcebfa", ec=INK2, lw=0.7))
    ax.add_patch(Polygon([(x, y), (x + .38 * w, y + .62 * h), (x + .72 * w, y)], fc="#8fae94", ec="none"))
    ax.add_patch(Polygon([(x + .4 * w, y), (x + .72 * w, y + .45 * h), (x + w, y)], fc="#6d9275", ec="none"))
    ax.add_patch(Circle((x + .78 * w, y + .75 * h), .1 * h, fc="#f5c451", ec="none"))


def panel_a(ax):
    ax.text(0, 27, "(a) One shared answer head after every layer", fontsize=8, va="center")
    # Input prompt
    box(ax, 0, 7.6, 8.6, 16.6)
    picture(ax, 1.3, 18.1, 6, 5)
    ax.text(0.8, 16.4, "Question", fontsize=6.5, va="center", weight="bold")
    for i, choice in enumerate(("A. choice 1", "B. choice 2", "C. choice 3", "D. choice 4")):
        ax.text(0.8, 14.3 - 1.8 * i, choice, fontsize=6.5, va="center")
    arrow(ax, 8.6, 21, 10.6, 21)

    # Decoder layers, each feeding the shared MLP
    xs = [10.6, 16.0, 23.4, 30.8]
    names = ["Layer 1", "Layer 2", "Layer $d$", "Layer $D$"]
    w = 4.4
    for x, name in zip(xs, names):
        box(ax, x, 18.6, w, 4.8, fc=FROZEN)
        ax.text(x + w / 2, 21.7, name, ha="center", va="center", fontsize=6.5)
        box(ax, x + 0.6, 19.1, w - 1.2, 1.5, fc=TRAINED, r=0.3, lw=0.6)
        ax.text(x + w / 2, 19.8, "LoRA", ha="center", va="center", fontsize=5.5)
        arrow(ax, x + w / 2, 18.6, x + w / 2, 14.8)
    arrow(ax, 15.0, 21, 16.0, 21)
    for x0, x1 in ((20.4, 23.4), (27.8, 30.8)):
        ax.text((x0 + x1) / 2 - .3, 21, "\u2026", ha="center", va="center", fontsize=9)
    ax.text(26.0, 16.7, "choice states", fontsize=5.8, color=INK2, va="center")

    box(ax, 10.6, 11.6, 24.6, 3.2, fc=TRAINED)
    ax.text(22.9, 13.2, "Shared MLP (told which layer it is reading)", ha="center", va="center", fontsize=6.8)

    # The two outputs
    arrow(ax, 16.4, 11.6, 16.4, 9.6)
    arrow(ax, 29.4, 11.6, 29.4, 9.6)
    box(ax, 10.6, 4.2, 11.6, 5.4, ec=BLUE)
    ax.text(16.4, 8.2, "Answer head", ha="center", va="center", weight="bold", fontsize=6.8)
    ax.text(16.4, 5.9, "scores each choice;\ntop score = answer", ha="center", va="center", fontsize=6)
    box(ax, 23.6, 4.2, 11.6, 5.4, ec=ORANGE)
    ax.text(29.4, 8.2, "Agreement head", ha="center", va="center", weight="bold", fontsize=6.8)
    ax.text(29.4, 5.9, "will this answer match\nthe final layer's?", ha="center", va="center", fontsize=6)

    # Key
    for x, fc, label in ((10.6, FROZEN, "frozen"), (17.2, TRAINED, "trained")):
        box(ax, x, 1.1, 1.6, 1.3, fc=fc, r=0.2, lw=0.6)
        ax.text(x + 2.1, 1.75, label, fontsize=6, va="center", color=INK2)


def panel_b(ax):
    x0, step, w = 39.5, 0.64, 0.5
    ax.text(x0, 27, "(b) When to stop", fontsize=8, va="center")
    rows = ((21.0, "Fixed", "same layer for every question", INK2, FIXED_EXIT),
            (13.6, "Margin", "top two choices far enough apart", BLUE, MARGIN_EXIT),
            (6.2, "Agreement", "agreement head confident enough", ORANGE, AGREE_EXIT))
    for y, name, rule, color, stop in rows:
        ax.text(x0, y + 2.9, name, color=color, weight="bold", fontsize=7, va="center")
        ax.text(x0, y + 1.1, rule, fontsize=6, va="center")
        for i in range(N_LAYERS):
            used = i < stop
            ax.add_patch(Rectangle((x0 + i * step, y - 1.9), w, 1.9, fc=color if used else "white",
                                   ec=color if used else LINE, lw=0.5))
        ax.text(x0 + stop * step + 0.1, y - 2.9, "exit", ha="right", va="center", fontsize=6, color=color)
    ax.text(x0, 1.75, "layer 1", fontsize=6, color=INK2, va="center")
    ax.text(x0 + N_LAYERS * step, 1.75, f"layer {N_LAYERS}", fontsize=6, color=INK2, va="center", ha="right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(5.5, 2.72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(-0.5, 58.1), ylim=(0, 28.6))
    ax.axis("off")
    panel_a(ax)
    panel_b(ax)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(args.out / f"fig_method.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
