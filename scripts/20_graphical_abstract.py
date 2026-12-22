"""Build a graphical-abstract summary figure from the project's key results.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.patheffects import withStroke

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")

DARK = "#1a202c"
MUTED = "#4a5568"


def text_width_data(fig, ax, text, fontsize, weight="normal"):
    t = ax.text(0, 0, text, fontsize=fontsize, weight=weight, alpha=0)
    fig.canvas.draw()
    bbox = t.get_window_extent(renderer=fig.canvas.get_renderer())
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(bbox.x0, bbox.y0), (bbox.x1, bbox.y1)])
    t.remove()
    return abs(x1 - x0)


def shadow_card(ax, cx, cy, w, h, facecolor="white", header_color=None, header_h=0.55):
    shadow = FancyBboxPatch((cx - w / 2 + 0.06, cy - h / 2 - 0.06), w, h,
                             boxstyle="round,pad=0,rounding_size=0.12",
                             linewidth=0, facecolor="#00000022", zorder=1)
    ax.add_patch(shadow)
    card = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                           boxstyle="round,pad=0,rounding_size=0.12",
                           linewidth=1.0, edgecolor="#cbd5e0", facecolor=facecolor, zorder=2)
    ax.add_patch(card)
    if header_color:
        top = cy + h / 2
        header = FancyBboxPatch((cx - w / 2, top - header_h), w, header_h,
                                 boxstyle="round,pad=0,rounding_size=0.12",
                                 linewidth=0, facecolor=header_color, zorder=3)
        ax.add_patch(header)
    return cy + h / 2


def header(ax, cx, top, text, w, color="white"):
    ax.text(cx, top - 0.28, text, fontsize=14, weight="bold", ha="center", va="center",
            color=color, zorder=4)


def body_text(ax, x, y, text, fontsize=9.5, color=DARK, ha="center", weight="normal", style="normal"):
    ax.text(x, y, text, fontsize=fontsize, color=color, ha=ha, va="center",
            weight=weight, style=style, zorder=4, wrap=True)


def divider(ax, cx, y, w, color="#e2e8f0"):
    ax.plot([cx - w / 2 + 0.15, cx + w / 2 - 0.15], [y, y], color=color, lw=1, zorder=4)


def node_network_icon(ax, cx, cy, w, h, color="#2166ac"):
    in_y = np.linspace(cy - h * 0.3, cy + h * 0.3, 3)
    hid_y = np.linspace(cy - h * 0.4, cy + h * 0.4, 4)
    out_y = np.linspace(cy - h * 0.15, cy + h * 0.15, 2)
    xin, xhid, xout = cx - w * 0.35, cx, cx + w * 0.35
    for y1 in in_y:
        for y2 in hid_y:
            ax.plot([xin, xhid], [y1, y2], color=color, alpha=0.25, lw=0.8, zorder=4)
    for y1 in hid_y:
        for y2 in out_y:
            ax.plot([xhid, xout], [y1, y2], color=color, alpha=0.25, lw=0.8, zorder=4)
    for y in in_y:
        ax.add_patch(Circle((xin, y), 0.045, facecolor=color, edgecolor="black", lw=0.5, zorder=5))
    for y in hid_y:
        ax.add_patch(Circle((xhid, y), 0.045, facecolor="#fdae61", edgecolor="black", lw=0.5, zorder=5))
    for y in out_y:
        ax.add_patch(Circle((xout, y), 0.055, facecolor="#d6604d", edgecolor="black", lw=0.5, zorder=5))


def mini_bar(ax, cx, cy, values, labels, colors, w, h, ylim):
    n = len(values)
    bw = w / (n * 1.8)
    x0 = cx - w / 2 + bw
    lo, hi = ylim
    for i, (v, lab, col) in enumerate(zip(values, labels, colors)):
        x = x0 + i * (w - 2 * bw) / max(n - 1, 1)
        bar_h = (v - lo) / (hi - lo) * h
        ax.add_patch(plt.Rectangle((x - bw / 2, cy - h / 2), bw, max(bar_h, 0.01),
                                    facecolor=col, edgecolor="black", lw=0.6, zorder=4))
        ax.text(x, cy - h / 2 - 0.12, lab, fontsize=7.5, ha="center", va="top", color=DARK, zorder=4)
        ax.text(x, cy - h / 2 + max(bar_h, 0.01) + 0.05, f"{v:.2f}", fontsize=7.5,
                ha="center", va="bottom", color=DARK, zorder=4)
    ax.plot([cx - w / 2, cx + w / 2], [cy - h / 2, cy - h / 2], color="#a0aec0", lw=1, zorder=3)


def named_box(ax, cx, cy, w, h, name, sub, color):
    box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                          boxstyle="round,pad=0,rounding_size=0.06",
                          linewidth=1.0, edgecolor="black", facecolor=color, zorder=4)
    ax.add_patch(box)
    ax.text(cx, cy + 0.04, name, fontsize=9, weight="bold", ha="center", va="center",
            color="white", zorder=5)
    ax.text(cx, cy - 0.14, sub, fontsize=7, ha="center", va="center", color="white", zorder=5)


def build():
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 19)
    ax.set_ylim(0, 11.5)
    ax.axis("off")

    ax.text(9.5, 10.9, "Does machine learning actually generalize for MOF drug delivery?",
            fontsize=17, weight="bold", ha="center", va="center", color=DARK)

    col_w = 5.6
    gap = 0.95
    centers = [1 + col_w / 2, 1 + col_w + gap + col_w / 2, 1 + 2 * (col_w + gap) + col_w / 2]
    card_h = 8.6
    card_cy = 5.3

    # INPUT card
    cx = centers[0]
    top = shadow_card(ax, cx, card_cy, col_w, card_h, header_color="#2166ac")
    header(ax, cx, top, "INPUT", col_w)
    named_box(ax, cx - 1.1, top - 1.1, 1.9, 0.55, "Loading capacity", "151 rows, 89 sources", "#2166ac")
    named_box(ax, cx + 1.1, top - 1.1, 1.9, 0.55, "Cell viability", "439 rows, 38 sources", "#b2182b")
    body_text(ax, cx, top - 1.75, "Literature-compiled, fully\nreconstructed from the\npublished supplementary data",
               fontsize=8.5, color=MUTED)
    divider(ax, cx, top - 2.25, col_w)
    body_text(ax, cx, top - 2.7, "110 one-hot MOF and drug\nfeatures (loading capacity)\n21 flags + 4 covariates (viability)",
               fontsize=9)
    divider(ax, cx, top - 3.5, col_w)
    body_text(ax, cx, top - 3.9, "Zero singleton sources for\nviability: every source is a\ndose-response series, not a\nsingle measurement",
               fontsize=8.7, color=MUTED)
    divider(ax, cx, top - 4.9, col_w)
    body_text(ax, cx, top - 5.4, "590 total measured records", fontsize=11, weight="bold")
    divider(ax, cx, top - 5.9, col_w)
    body_text(ax, cx, top - 6.6, "Every chemistry checked against\nreal MOF identity (e.g.\nZIF-8/ZIF-90 to zinc,\nUiO-66/67 to zirconium)",
               fontsize=8.5, color=MUTED)

    # METHOD card
    cx = centers[1]
    top = shadow_card(ax, cx, card_cy, col_w, card_h, header_color="#d4a017")
    header(ax, cx, top, "METHOD", col_w)
    node_network_icon(ax, cx, top - 1.3, 2.6, 1.3)
    body_text(ax, cx, top - 2.2, "25 model families:\nlinear, kernel, tree, boosting,\nneural network",
               fontsize=9)
    divider(ax, cx, top - 2.7, col_w)
    body_text(ax, cx, top - 3.2, "Three validation protocols:\nrandom, duplicate-aware,\nsource-publication-held-out",
               fontsize=9)
    divider(ax, cx, top - 3.75, col_w)
    body_text(ax, cx, top - 4.2, "Source-level cluster bootstrap\n(200 resamples), never\nresampling individual rows",
               fontsize=8.7, color=MUTED)
    divider(ax, cx, top - 4.85, col_w)
    body_text(ax, cx, top - 5.35, "SHAP, Sobol sensitivity,\nleave-one-metal-out,\nuncertainty calibration,\nliterature dose-response baseline",
               fontsize=8.7, color=MUTED)
    divider(ax, cx, top - 6.3, col_w)
    body_text(ax, cx, top - 6.8, "Zero new synthesis, zero new\nmeasurement: a pure reanalysis\nof already-published data",
               fontsize=8.5, color=MUTED)

    # DISCOVERY card
    cx = centers[2]
    top = shadow_card(ax, cx, card_cy, col_w, card_h, header_color="#b2182b")
    header(ax, cx, top, "DISCOVERY", col_w)
    mini_bar(ax, cx, top - 1.6, [0.74, 0.67, -0.06], ["Random", "Dup.-safe", "Source\nheld-out"],
             ["#999999", "#fdae61", "#b2182b"], 3.6, 1.1, (-0.5, 1.0))
    body_text(ax, cx, top - 2.75, "Cell viability accuracy collapses once\nwhole source papers are held out", fontsize=9)
    divider(ax, cx, top - 3.25, col_w)
    body_text(ax, cx, top - 3.75, "29.8% of loading-capacity rows\nencode different compounds\nidentically: a hard ceiling near\nR-squared = 0.64",
               fontsize=9, weight="bold")
    divider(ax, cx, top - 4.75, col_w)
    body_text(ax, cx, top - 5.2, "No uncertainty-quantification\nmethod flags either failure\nin advance", fontsize=8.7, color=MUTED)
    divider(ax, cx, top - 5.7, col_w)
    body_text(ax, cx, top - 6.2, "A literature dose-response\nformula matches the best\nmachine-learning model with\nno training at all",
               fontsize=8.7, color=MUTED)

    # arrows between cards
    for c1, c2 in zip(centers[:-1], centers[1:]):
        arr = FancyArrowPatch((c1 + col_w / 2 + 0.12, card_cy), (c2 - col_w / 2 - 0.12, card_cy),
                               arrowstyle="-|>", mutation_scale=22, color="#4a5568", lw=2, zorder=6)
        ax.add_patch(arr)

    # bottom ribbon
    ribbon = FancyBboxPatch((0.6, 0.35), 17.8, 0.95, boxstyle="round,pad=0,rounding_size=0.08",
                             linewidth=0, facecolor="#1a365d", zorder=4)
    ax.add_patch(ribbon)
    ax.text(9.5, 0.82, "Reported accuracy for MOF drug-delivery machine learning does not"
                       " survive a source-publication-held-out test", fontsize=12.5,
            weight="bold", ha="center", va="center", color="white", zorder=5)

    # outer frame
    ax.add_patch(plt.Rectangle((0.15, 0.15), 18.7, 11.2, fill=False, edgecolor="black", lw=1.5, zorder=1000))

    fig.savefig(os.path.join(FIGDIR, "graphical_abstract_Version1.png"), dpi=280, bbox_inches="tight")
    plt.close(fig)
    print("saved graphical_abstract_Version1.png")


if __name__ == "__main__":
    build()
