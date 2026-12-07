"""
Figure: structure-activity relationships differ by pathogen, from the platform's own module.

Four panels in a 2x2 crossing two descriptors with two organisms, which is what makes the
finding visible rather than merely stated. Net charge tracks activity against the Gram-negative
*E. coli* and barely moves against the Gram-positive *S. aureus*; logP does the opposite. Four
panels of four unrelated organisms would show four slopes and no contrast.

Reads the live release through :mod:`sample.sar`, so the figure cannot drift from the numbers
the web platform reports or the manuscript quotes. Run from the project root:

    python paper/generate_sar_figure.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sample import sar  # noqa: E402

#: The figure is drawn at 8.2 in but placed in the manuscript at 6.2 in, so everything on it is
#: reduced to 75.6% of its drawn size. ACS requires >= 300 dpi for colour artwork and >= 0.5 pt
#: lines AT THE PUBLISHED SIZE, so the raster density and every linewidth below are set from the
#: reduced size, not the drawn one: 400 dpi here lands at 529 dpi on the page, and the 0.8 pt
#: minimum line lands at 0.60 pt.
PLACED_WIDTH_IN = 6.2
DRAWN_WIDTH_IN = 8.2
RENDER_DPI = 400

#: Output stem, continuing the numbering of the other figures in paper/figures.
STEM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures",
                    "18_sar_by_pathogen")

#: (row descriptor, column organism) -> one panel. The crossing is the point.
DESCRIPTORS = [("net_charge_ph74", "Net charge (pH 7.4)"),
               ("logp", "logP")]
ORGANISMS = [("Escherichia coli", "Escherichia coli", "Gram-negative"),
             ("Staphylococcus aureus", "Staphylococcus aureus", "Gram-positive")]

PANEL_LABELS = ["A", "B", "C", "D"]

#: ASCII unit spellings as stored, mapped to their typeset form for axis labels only.
UNIT_DISPLAY = {"uM": "\u03bcM", "ug/mL": "\u03bcg/mL", "ug/ml": "\u03bcg/mL"}


def display_label(label: str) -> str:
    """:returns: `label` with stored ASCII unit spellings replaced by typeset ones."""
    for stored, typeset in UNIT_DISPLAY.items():
        label = label.replace(stored, typeset)
    return label


def format_q(q: float) -> str:
    """:returns: a BH-adjusted q value as typeset scientific notation, not 5e-158."""
    if q >= 1e-3:
        return f"{q:.3f}"
    mantissa, exponent = f"{q:.0e}".split("e")
    return f"{mantissa}$\\times$10$^{{{int(exponent)}}}$"


def panel(axes, series, label, organism, gram):
    """Draws one scatter with its dashed trend and quartile medians."""
    x = np.asarray(series["x"], dtype=float)
    y = np.asarray(series["y"], dtype=float)

    axes.scatter(x, y, s=7, alpha=0.18, color="#0284c7", linewidths=0, rasterized=True,
                 label="Peptide (one point per sequence)")

    if series.get("slope") is not None:
        span = np.linspace(float(x.min()), float(x.max()), 100)
        axes.plot(span, series["slope"] * span + series["intercept"],
                  color="#dc2626", linestyle="--", linewidth=2.1, zorder=4,
                  label="Least-squares trend")

    quartile_x = [v for v in series["by_quartile"] if v is not None]
    quartile_y = [q["activity_median"] for q, v in zip(series["quartiles"], series["by_quartile"])
                  if v is not None]
    if len(quartile_x) >= 2:
        axes.plot(quartile_x, quartile_y, color="#b45309", marker="o", markersize=5.5,
                  linewidth=1.9, markeredgecolor="white", markeredgewidth=1.1, zorder=5,
                  label="Activity-quartile median")

    axes.annotate(f"$\\rho$ = {series['rho']:+.3f}\nq = {format_q(series['q_value'])}\n"
                  f"n = {len(x):,}",
                  xy=(0.03, 0.97), xycoords="axes fraction", va="top", ha="left", fontsize=9,
                  bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92,
                            edgecolor="#94a3b8", linewidth=1.0))
    axes.annotate(label, xy=(-0.14, 1.06), xycoords="axes fraction", fontsize=14,
                  fontweight="bold", va="top")
    axes.set_title(f"$\\it{{{organism.split()[0][0]}. {organism.split()[1]}}}$  ({gram})",
                   fontsize=10.5, pad=6)

    # Percentile clipping on the x-axis only: a handful of extreme descriptor values otherwise
    # compress the bulk of the cohort into a narrow band and hide the trend the panel is for.
    low, high = np.percentile(x, [0.5, 99.5])
    if high > low:
        axes.set_xlim(low - 0.04 * (high - low), high + 0.04 * (high - low))
    axes.grid(True, color="#dbe3ec", linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color("#64748b")
        axes.spines[side].set_linewidth(0.9)
    axes.tick_params(colors="#334155", labelsize=9, width=0.9)


def main() -> int:
    figure, grid = plt.subplots(2, 2, figsize=(DRAWN_WIDTH_IN, 6.6), dpi=RENDER_DPI)
    figure.patch.set_facecolor("white")

    index = 0
    for row, (key, descriptor_label) in enumerate(DESCRIPTORS):
        for column, (target, organism, gram) in enumerate(ORGANISMS):
            series = sar.descriptor_series(target, key, metric="MIC", unit="uM")
            if series is None:
                print(f"no series for {target} / {key}", file=sys.stderr)
                return 1
            axes = grid[row][column]
            panel(axes, series, PANEL_LABELS[index], organism, gram)
            axes.set_xlabel(descriptor_label, fontsize=10.5)
            if column == 0:
                axes.set_ylabel(display_label(series["activity_label"]), fontsize=10.5)
            index += 1

    # An en dash, not the LaTeX "--" markup: this string goes to matplotlib, which renders it
    # literally.
    figure.suptitle("Structure–activity relationships are target-specific: "
                    "MIC against each organism, in $\\mu$M",
                    fontsize=12, y=0.985)

    # The three marks are distinguished by shape and dash pattern as well as hue, so the panels
    # stay readable in greyscale and to a colour-blind reader; the legend names them so neither
    # the trend nor the quartile track depends on the caption to be identified.
    handles, labels = grid[0][0].get_legend_handles_labels()
    legend = figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=9.5,
                           frameon=True, framealpha=1.0, edgecolor="#94a3b8",
                           bbox_to_anchor=(0.5, 0.0), borderpad=0.6, columnspacing=1.8)
    legend.get_frame().set_linewidth(0.9)
    for handle in legend.legend_handles:
        try:
            handle.set_alpha(1.0)
        except AttributeError:
            pass

    figure.tight_layout(rect=(0, 0.055, 1, 0.965))

    os.makedirs(os.path.dirname(STEM), exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(f"{STEM}.{extension}", facecolor="white", bbox_inches="tight",
                       dpi=RENDER_DPI)
        print(f"wrote {STEM}.{extension}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
