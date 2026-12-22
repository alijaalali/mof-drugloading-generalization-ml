"""Graphical abstract, Version 2: full-width INPUT band forking into METHOD
(left) and DISCOVERY (right) cards below. Enriched pattern: three real-figure
insets (one per structural unit) plus the mandatory numeric callouts.
"""
import os
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

FIGDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")

DARK = "#1a202c"
MUTED = "#4a5568"


def crop(src_name, box, out_name):
    im = Image.open(os.path.join(FIGDIR, src_name))
    w, h = im.size
    l, t, r, b = box
    cropped = im.crop((int(l * w), int(t * h), int(r * w), int(b * h)))
    out_path = os.path.join(FIGDIR, out_name)
    cropped.save(out_path)
    return out_path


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
        header_patch = FancyBboxPatch((cx - w / 2, top - header_h), w, header_h,
                                       boxstyle="round,pad=0,rounding_size=0.12",
                                       linewidth=0, facecolor=header_color, zorder=3)
        ax.add_patch(header_patch)
    return cy + h / 2


def header(ax, cx, top, text, w, color="white"):
    ax.text(cx, top - 0.28, text, fontsize=14, weight="bold", ha="center", va="center",
            color=color, zorder=4)


def body_text(ax, x, y, text, fontsize=9.5, color=DARK, ha="center", weight="normal"):
    ax.text(x, y, text, fontsize=fontsize, color=color, ha=ha, va="center",
            weight=weight, zorder=4, wrap=True)


def divider(ax, cx, y, w, color="#e2e8f0"):
    ax.plot([cx - w / 2 + 0.15, cx + w / 2 - 0.15], [y, y], color=color, lw=1, zorder=4)


def named_box(ax, cx, cy, w, h, name, sub, color):
    box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                          boxstyle="round,pad=0,rounding_size=0.06",
                          linewidth=1.0, edgecolor="black", facecolor=color, zorder=4)
    ax.add_patch(box)
    ax.text(cx, cy + 0.04, name, fontsize=9, weight="bold", ha="center", va="center",
            color="white", zorder=5)
    ax.text(cx, cy - 0.14, sub, fontsize=7, ha="center", va="center", color="white", zorder=5)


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
        ax.text(x, cy - h / 2 - 0.12, lab, fontsize=7.2, ha="center", va="top", color=DARK, zorder=4)
        ax.text(x, cy - h / 2 + max(bar_h, 0.01) + 0.05, f"{v:.2f}", fontsize=7.2,
                ha="center", va="bottom", color=DARK, zorder=4)
    ax.plot([cx - w / 2, cx + w / 2], [cy - h / 2, cy - h / 2], color="#a0aec0", lw=1, zorder=3)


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


def inset_image(ax, cx, cy, w, h, path):
    im = plt.imread(path)
    extent = (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)
    ax.imshow(im, extent=extent, zorder=4, aspect="auto")
    ax.add_patch(plt.Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False,
                                edgecolor="#cbd5e0", lw=1.0, zorder=5))


def build():
    inset_dataset = crop("fig_dataset_overview.png", (0.0, 0.05, 1.0, 0.55), "_crop_dataset_v2.png")
    inset_sobol = crop("fig_sobol_sensitivity.png", (0.0, 0.06, 0.50, 0.94), "_crop_sobol_v2.png")
    inset_headline = crop("fig_headline_benchmark.png", (0.0, 0.0, 1.0, 0.48), "_crop_headline_v2.png")

    fig = plt.figure(figsize=(16, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 19)
    ax.set_ylim(0, 12.6)
    ax.axis("off")

    ax.text(9.5, 12.0, "Does machine learning actually generalize for MOF drug delivery?",
            fontsize=17, weight="bold", ha="center", va="center", color=DARK)
    band_cy, band_h, band_w = 9.7, 3.6, 17.8
    top = shadow_card(ax, 9.5, band_cy, band_w, band_h, header_color="#2166ac")
    header(ax, 9.5, top, "INPUT", band_w)

    col_centers = [3.6, 9.5, 15.4]
    named_box(ax, col_centers[0], top - 0.95, 2.7, 0.55, "Loading capacity", "151 rows, 89 sources", "#2166ac")
    body_text(ax, col_centers[0], top - 1.6, "110 one-hot MOF and\ndrug-fingerprint features", fontsize=8.7)
    body_text(ax, col_centers[0], top - 2.35, "29.8% of rows share an\nidentical encoding with a\nchemically distinct compound",
              fontsize=8.2, color=MUTED)
    ax.plot([col_centers[0] + 2.0, col_centers[0] + 2.0], [top - 2.95, top - 0.3], color="#e2e8f0", lw=1, zorder=4)

    named_box(ax, col_centers[1], top - 0.95, 2.7, 0.55, "Cell viability", "439 rows, 38 sources", "#b2182b")
    body_text(ax, col_centers[1], top - 1.6, "21 flags + 4 continuous\ncovariates", fontsize=8.7)
    body_text(ax, col_centers[1], top - 2.35, "Zero singleton sources:\nevery source is a dose-response\nseries, not one measurement",
              fontsize=8.2, color=MUTED)
    ax.plot([col_centers[1] + 2.0, col_centers[1] + 2.0], [top - 2.95, top - 0.3], color="#e2e8f0", lw=1, zorder=4)

    inset_image(ax, col_centers[2], top - 1.6, 3.6, 2.0, inset_dataset)
    body_text(ax, col_centers[2], top - 2.75, "From main-text Figure S6", fontsize=8.6, color="#555555")

    body_text(ax, 9.5, top - 3.3, "590 total measured records, fully reconstructed from the published supplementary data",
              fontsize=10.5, weight="bold")
    fork_y0 = band_cy - band_h / 2 - 0.05
    lower_cy = 4.525
    lower_h = 5.85
    lower_w = 8.4
    lower_centers = [4.9, 14.1]
    for cx2 in lower_centers:
        arr = FancyArrowPatch((9.5, fork_y0), (cx2, lower_cy + lower_h / 2 + 0.12),
                               arrowstyle="-|>", mutation_scale=22, color="#4a5568", lw=2,
                               connectionstyle="arc3,rad=0.0", zorder=6)
        ax.add_patch(arr)
    cx = lower_centers[0]
    top_m = shadow_card(ax, cx, lower_cy, lower_w, lower_h, header_color="#d4a017")
    header(ax, cx, top_m, "METHOD", lower_w)
    node_network_icon(ax, cx - 2.3, top_m - 0.95, 2.1, 1.0)
    body_text(ax, cx + 1.4, top_m - 0.95, "26 model families:\nlinear, kernel, tree,\nboosting, neural network", fontsize=8.5)
    divider(ax, cx, top_m - 1.55, lower_w)
    body_text(ax, cx, top_m - 1.95, "Three validation protocols: random, duplicate-aware, source-publication-held-out,\nwith a source-level cluster bootstrap (200 resamples)",
              fontsize=8.5)
    divider(ax, cx, top_m - 2.55, lower_w)
    inset_image(ax, cx - 1.9, top_m - 3.75, 2.5, 2.0, inset_sobol)
    body_text(ax, cx - 1.9, top_m - 4.95, "From main-text Figure 6", fontsize=7.8, color="#555555")
    body_text(ax, cx + 2.3, top_m - 3.75, "Global Sobol sensitivity,\nSHAP, leave-one-metal-\nout, UQ calibration,\nliterature dose-response\nbaseline", fontsize=7.8, color=MUTED, ha="left")
    cx = lower_centers[1]
    top_d = shadow_card(ax, cx, lower_cy, lower_w, lower_h, header_color="#b2182b")
    header(ax, cx, top_d, "DISCOVERY", lower_w)
    mini_bar(ax, cx - 2.4, top_d - 0.9, [0.74, 0.67, -0.06], ["Random", "Dup.\nsafe", "Source\nheld-out"],
             ["#999999", "#fdae61", "#b2182b"], 3.3, 1.0, (-0.5, 1.0))
    body_text(ax, cx + 1.6, top_d - 0.95, "Cell-viability accuracy\ncollapses from $R^2{=}0.74$\nto $R^2{=}-0.06$ once whole\nsource papers are held out",
              fontsize=8.3, weight="bold", ha="left")
    divider(ax, cx, top_d - 1.85, lower_w)
    body_text(ax, cx, top_d - 2.35, "29.8% of loading-capacity rows encode different compounds identically: a hard\ninformation-theoretic ceiling near $R^2 \\approx 0.64$, independent of model choice",
              fontsize=8.5, weight="bold")
    divider(ax, cx, top_d - 2.95, lower_w)
    inset_image(ax, cx, top_d - 4.0, 4.6, 1.75, inset_headline)
    body_text(ax, cx, top_d - 5.05, "From main-text Figure 1", fontsize=7.8, color="#555555")
    ribbon = FancyBboxPatch((0.6, 0.35), 17.8, 0.95, boxstyle="round,pad=0,rounding_size=0.08",
                             linewidth=0, facecolor="#1a365d", zorder=4)
    ax.add_patch(ribbon)
    ax.text(9.5, 0.82, "Reported accuracy for MOF drug-delivery machine learning does not"
                       " survive a source-publication-held-out test", fontsize=12.5,
            weight="bold", ha="center", va="center", color="white", zorder=5)
    ax.add_patch(plt.Rectangle((0.15, 0.15), 18.7, 12.3, fill=False, edgecolor="black", lw=1.5, zorder=1000))

    fig.savefig(os.path.join(FIGDIR, "graphical_abstract_Version2.png"), dpi=280, bbox_inches="tight")
    plt.close(fig)
    print("saved graphical_abstract_Version2.png")


if __name__ == "__main__":
    build()
