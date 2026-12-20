"""ALWAYS-PAINT - AutoSxy threshold helper.

Reads a Picasso localization table (HDF5) and prints the Mode +/- 3 SD retention
boundaries for the point spread function widths ``sx`` and ``sy``, so that they
can be applied by hand in Picasso:Filter, as described in Basic Protocol 6.

The mode is estimated with a kernel density estimate (KDE), which is bin-free:
it has no binning parameter that could disagree between tools. The standard
deviation uses the n-1 divisor, so that the value can be reproduced in R, in a
spreadsheet, or by hand.

The script never writes to the input file.

The helper is **autonomous**: it carries its own copy of the rule of the mode,
the same one as the plugin ``AlwPa_AutoSxy.py``, so it runs without Picasso
and without the plugin file next to it. The test suite checks that the two
copies agree.

Usage
-----
Terminal, with the path given as an argument (recommended, and the form to
quote in a protocol)::

    python Helper_AutoSxy.py DL_ImageStack_Box7_MNG1500_InBox_NoHtPx_PhotonLess_AutoLpXY.hdf5

Terminal, with the path typed at the prompt::

    python Helper_AutoSxy.py

Terminal, also writing the diagnostic plots (three PNG files)::

    python Helper_AutoSxy.py <file.hdf5> --plot

The script is a full terminal application and needs no graphical session. It
reads the localization table with ``h5py`` and estimates the mode with
``scipy``: ordinary Python packages, not Picasso.
"""

from __future__ import annotations

import argparse
import os

import h5py
import numpy as np

# scipy is imported at module level on purpose: if it is missing the helper
# must stop with a clear error, not silently fall back to the mean.
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

__version__ = "1.1.0"

# --------------------------------------------------------------------------
# The rule of the mode (a self-contained copy of AlwPa_AutoSxy.py)
# --------------------------------------------------------------------------
#: The bounds are the mode plus or minus this many standard deviations.
SD_MULTIPLIER = 3.0

#: The standard deviation uses the n-1 divisor (as in R and the spreadsheets).
SD_DDOF = 1

#: A peak must reach this fraction of the tallest one to be eligible as mode.
PROMINENCE_FOR_MODE = 0.1

#: A peak must reach this fraction of the tallest one to be reported at all.
PROMINENCE_FOR_REPORT = 0.05

#: The number of points of the grid where the KDE is evaluated.
GRID_SIZE = 1000


def peaks_from_density(density: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return the peaks of a density, and whether the mode sits at an edge.

    Two prominence thresholds are applied, both relative to the tallest peak:

    * ``PROMINENCE_FOR_REPORT`` decides which peaks are listed at all. A
      minority artefact population produces a peak that is clearly above the
      noise but much lower than the main one, so this threshold is low enough
      to show it.
    * ``PROMINENCE_FOR_MODE`` decides which peaks are eligible to be the mode.

    If no peak qualifies, any local maximum is accepted. If the density has no
    local maximum at all, it is monotone, and its highest point lies at one of
    the two ends of the range; that end is then taken as the mode and
    ``at_edge`` is set.

    This is a copy of the rule in ``AlwPa_AutoSxy.py``: the helper must run
    without Picasso, and the test suite checks that both agree.
    """
    top = float(density.max())
    reported, _ = find_peaks(density, prominence=PROMINENCE_FOR_REPORT * top)
    eligible, _ = find_peaks(density, prominence=PROMINENCE_FOR_MODE * top)
    if eligible.size == 0:
        eligible = reported
    if eligible.size == 0:
        eligible, _ = find_peaks(density)
    at_edge = False
    if eligible.size == 0:
        # No local maximum: the density is monotone, so the highest point is
        # at one of the two ends of the range.
        if float(density[0]) >= float(density[-1]):
            eligible = np.array([0])
        else:
            eligible = np.array([density.size - 1])
        at_edge = True
    if reported.size == 0:
        reported = eligible
    return reported, eligible, at_edge


def find_density_peaks(
    values: np.ndarray, grid_size: int = GRID_SIZE
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return the KDE grid, its density, the peaks and whether the mode is at
    the edge of the range."""
    clean = values[~np.isnan(values)]
    kde = gaussian_kde(clean)
    grid = np.linspace(clean.min(), clean.max(), grid_size)
    density = kde(grid)
    reported, eligible, at_edge = peaks_from_density(density)
    return grid, density, reported, eligible, at_edge


def width_statistics(values: np.ndarray) -> dict:
    """Return the mode, the standard deviation and the retention boundaries.

    The mode is the tallest peak of the KDE. The boundaries are centred on the
    mode and span three standard deviations. The lower boundary is never
    negative.
    """
    clean = values[~np.isnan(values)]
    mean = float(clean.mean())
    sd = float(clean.std(ddof=SD_DDOF))

    grid, density, reported, eligible, at_edge = find_density_peaks(clean)
    top = float(density.max())
    heights = density[reported]
    eligible_heights = density[eligible]
    tallest = int(eligible[int(np.argmax(eligible_heights))])
    mode = float(grid[tallest])
    fallback = False
    if not np.isfinite(mode):
        mode, fallback = mean, True

    lower = max(0.0000, mode - SD_MULTIPLIER * sd)
    upper = mode + SD_MULTIPLIER * sd

    return {
        "n": int(clean.size),
        "mean": mean,
        "sd": sd,
        "mode": mode,
        "lower": lower,
        "upper": upper,
        "n_peaks": int(reported.size),
        "peak_positions": [float(grid[p]) for p in reported],
        "peak_heights": [float(h / top) for h in heights],
        "at_edge": at_edge,
        "fallback": fallback,
    }

#: Columns of the Picasso localization table that this helper needs, with the
#: label used to refer to them in the output.
REQUIRED_COLUMNS = (("sx", "Sx"), ("sy", "Sy"))

#: The name that a localization table is expected to carry at this stage.
EXPECTED_NAME_PART = "AutoLpXY"

# Okabe-Ito colourblind-friendly palette.
BLUE = "#56B4E9"  # input
ORANGE = "#E69F00"  # output, i.e. what survives the filter
GREY = "#999999"  # rejected region

# Plain ASCII separators, in the style of early console graphics. The asterisks
# are reserved for the result, which closes the print.
RULE_EQUAL = "= " * 32
RULE_DASH = "- " * 32
RULE_FENCE = "|" + "-|" * 31
RULE_ASTERISK = "* " * 32

#: Marker for a warning. Deliberately not an asterisk, which is reserved for
#: the result block.
WARNING = "!"


# --------------------------------------------------------------------------
# Core calculation
# --------------------------------------------------------------------------
def read_column(path: str, column: str) -> np.ndarray:
    """Read one column of the ``locs`` dataset of a Picasso HDF5 file.

    The file is opened read-only and is never modified.
    """
    with h5py.File(path, "r") as handle:
        if "locs" not in handle:
            raise KeyError(
                f"'{os.path.basename(path)}' has no 'locs' dataset. "
                "This does not look like a Picasso localization table."
            )
        try:
            return handle["locs"][column][:]
        except KeyError:
            raise KeyError(
                f"'{os.path.basename(path)}' has no '{column}' column."
            ) from None


# --------------------------------------------------------------------------
# Input path
# --------------------------------------------------------------------------
def resolve_input_path(cli_path: str | None) -> str | None:
    """Return the localization table path, from the argument or the prompt."""
    if cli_path:
        return os.path.expanduser(cli_path)
    typed = input("  Path to the .hdf5 file: ").strip().strip('"').strip("'")
    return os.path.expanduser(typed) if typed else None


def confirm_file_name(path: str) -> bool:
    """Ask for confirmation when the file name does not carry the expected tag.

    The table that feeds this module is expected to be named after the previous
    module. A user who follows the naming convention never sees this question.
    """
    name = os.path.basename(path)
    if EXPECTED_NAME_PART.lower() in name.lower():
        return True
    print()
    print(f"  Note: the name '{name}' does not have the '{EXPECTED_NAME_PART}' part.")
    try:
        answer = input(
            f"  This file does not have the {EXPECTED_NAME_PART} part in the name, "
            "should we continue? [Y/N]: "
        ).strip().upper()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer.startswith("Y")


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def report(path: str, stats: dict, counts: dict) -> None:
    """Print how the boundaries were obtained, and end with the values to use."""
    print(RULE_EQUAL.rstrip())
    print("  ALWAYS-PAINT  |  AutoSxy threshold helper  |  v" + __version__)
    print("  Mode +/- 3 SD retention boundaries for the PSF widths")
    print(RULE_EQUAL.rstrip())
    print()
    print(f"  File          : {os.path.basename(path)}")
    print(f"  Localizations : {stats['sx']['n']}")
    print("  Units         : Sx and Sy are in camera pixels")
    print()

    print(RULE_DASH.rstrip())
    print("  >>  PEAK SEARCH")
    print(RULE_DASH.rstrip())
    print()
    multi = False
    for name, label in REQUIRED_COLUMNS:
        s = stats[name]
        peaks = ", ".join(
            f"{pos:.5f} (height {round(h * 100)}%)"
            for pos, h in zip(s["peak_positions"], s["peak_heights"])
        )
        print(f"  {label}   {s['n_peaks']} peak(s)   {peaks}")
        if s["n_peaks"] > 1:
            multi = True
        if s["at_edge"]:
            print(
                "       (the mode lies at the edge of the measured range; "
                "the distribution is truncated there)"
            )
    print()

    print(RULE_DASH.rstrip())
    print("  >>  HOW THESE NUMBERS WERE OBTAINED")
    print(RULE_DASH.rstrip())
    print()
    print("  The mode is the tallest peak of a kernel density estimate, which is")
    print("  bin-free, so it has no binning parameter that could disagree between")
    print("  tools. The standard deviation uses the n-1 divisor, as in R.")
    print()
    for name, label in REQUIRED_COLUMNS:
        s = stats[name]
        print(f"  {label}")
        print(RULE_DASH.rstrip())
        print(f"       mean = {s['mean']:.5f}")
        print(f"       mode = {s['mode']:.5f}            (KDE, {s['n_peaks']} peak(s))")
        print(f"       sd   = {s['sd']:.5f}            (n-1 divisor)")
        print("       |")
        print("       v")
        print("       Lower = mode - 3 x sd")
        print(f"       Lower = {s['mode']:.5f} - {SD_MULTIPLIER:.0f} x {s['sd']:.5f}")
        print(f"       Lower = {s['lower']:.5f}")
        print("       |")
        print("       v")
        print("       Upper = mode + 3 x sd")
        print(f"       Upper = {s['mode']:.5f} + {SD_MULTIPLIER:.0f} x {s['sd']:.5f}")
        print(f"       Upper = {s['upper']:.5f}")
        print(RULE_DASH.rstrip())
        print()

    print(RULE_FENCE)
    print("  >>  HOW MANY LOCALIZATIONS FALL OUTSIDE THE BOUNDS")
    print(RULE_FENCE)
    print()
    for name, label in REQUIRED_COLUMNS:
        c = counts[name]
        print(
            f"  {label}   below {c['below']:>9}   above {c['above']:>9}   "
            f"of {c['total']} localizations"
        )
    print()

    # The values to type into Picasso close the print.
    print(RULE_ASTERISK.rstrip())
    print("  >>  COPY THESE VALUES INTO THE PICASSO 'Filter by numeric value' DIALOG")
    print()
    print()
    print(" " * 8 + "Sx" + " " * 16 + "Sy")
    print(f"  {'Min = ' + format(stats['sx']['lower'], '.5f'):<23}"
          f"Min = {stats['sy']['lower']:.5f}")
    print(f"  {'Max = ' + format(stats['sx']['upper'], '.5f'):<23}"
          f"Max = {stats['sy']['upper']:.5f}")
    if multi:
        print()
        print(
            f"  {WARNING} more than one peak was found in the data, which means "
            "that artefact"
        )
        print(
            "    populations are present. Inspect the histograms before trusting "
            "these bounds."
        )
    print(RULE_ASTERISK.rstrip())


# --------------------------------------------------------------------------
# Diagnostic plots
# --------------------------------------------------------------------------
def plot_one_width(
    values: np.ndarray,
    label: str,
    stats: dict,
    output_path: str,
) -> str:
    """Write the two-panel figure for one width column.

    The top panel is the 1D histogram with the rejected region greyed out, the
    bottom panel the mode and the two bounds, on the same x axis, so that both
    panels show exactly the same values.
    """
    import matplotlib

    matplotlib.use("Agg")  # write the figure to file without needing a display
    import matplotlib.pyplot as plt

    s = stats
    lower, upper = s["lower"], s["upper"]
    values = values[~np.isnan(values)]
    retained = values[(values >= lower) & (values <= upper)]

    x_min = float(values.min())
    x_max = float(values.max())
    pad = 0.04 * (x_max - x_min or 1.0)
    x_min, x_max = x_min - pad, x_max + pad

    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=(7.2, 6.0), dpi=150, sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.0], "hspace": 0.08},
    )

    bins = 80
    ax_top.hist(values, bins=bins, color=BLUE, alpha=0.85, linewidth=0)
    ax_top.hist(retained, bins=bins, color=ORANGE, alpha=0.9, linewidth=0)
    ax_top.axvspan(x_min, lower, color=GREY, alpha=0.55, linewidth=0, zorder=0)
    ax_top.axvspan(upper, x_max, color=GREY, alpha=0.55, linewidth=0, zorder=0)
    ax_top.axvline(lower, color=ORANGE, linestyle="--", linewidth=1.4)
    ax_top.axvline(upper, color=ORANGE, linestyle="--", linewidth=1.4)
    ax_top.set_ylabel("Localizations")
    ax_top.set_title(
        f"AutoSxy  |  {label}  (Picasso column '{label.lower()}')",
        fontsize=11,
    )
    ax_top.text(
        lower,
        ax_top.get_ylim()[1] * 0.97,
        f" Lower = {lower:.5f}",
        color="#8a5b00",
        fontsize=8.5,
        va="top",
        ha="left",
    )
    ax_top.text(
        upper,
        ax_top.get_ylim()[1] * 0.97,
        f"Upper = {upper:.5f} ",
        color="#8a5b00",
        fontsize=8.5,
        va="top",
        ha="right",
    )
    ax_top.text(
        (x_min + lower) / 2,
        ax_top.get_ylim()[1] * 0.97,
        "grey =\nrejected",
        color="#5c5c5c",
        fontsize=8.5,
        va="top",
        ha="center",
    )
    ax_top.grid(alpha=0.18, linewidth=0.6)

    ax_bottom.plot(
        [x_min, x_max], [0.46, 0.46], color=BLUE, linewidth=1.3, solid_capstyle="butt"
    )
    ax_bottom.axvline(s["mode"], color=ORANGE, linewidth=2.0)
    ax_bottom.axvline(lower, color=ORANGE, linestyle="--", linewidth=1.4)
    ax_bottom.axvline(upper, color=ORANGE, linestyle="--", linewidth=1.4)
    ax_bottom.text(
        s["mode"], 0.72, f"mode\n{s['mode']:.5f}", ha="center", va="bottom",
        fontsize=7.5, color="#8a5b00",
    )
    ax_bottom.text(
        lower, 0.72, f"Lower\n{lower:.5f}", ha="center", va="bottom",
        fontsize=7.5, color="#444444",
    )
    ax_bottom.text(
        upper, 0.72, f"Upper\n{upper:.5f}", ha="center", va="bottom",
        fontsize=7.5, color="#444444",
    )
    ax_bottom.set_ylim(0, 1.45)
    ax_bottom.set_yticks([])
    ax_bottom.set_xlabel(f"PSF width {label.lower()} (camera pixels)")
    ax_bottom.spines["left"].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_two_widths(
    sx: np.ndarray,
    sy: np.ndarray,
    stats: dict,
    output_path: str,
) -> str:
    """Write the hexbin figure of Sx against Sy.

    The retained region is the rectangle delimited by the four bounds; the
    in-focus, symmetric emitters lie on its diagonal.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    lower_x, upper_x = stats["sx"]["lower"], stats["sx"]["upper"]
    lower_y, upper_y = stats["sy"]["lower"], stats["sy"]["upper"]

    sx = sx[~np.isnan(sx)]
    sy = sy[~np.isnan(sy)]
    keep = (sx >= lower_x) & (sx <= upper_x) & (sy >= lower_y) & (sy <= upper_y)

    x_min, x_max = float(sx.min()), float(sx.max())
    y_min, y_max = float(sy.min()), float(sy.max())
    pad_x = 0.04 * (x_max - x_min or 1.0)
    pad_y = 0.04 * (y_max - y_min or 1.0)
    x_min, x_max = x_min - pad_x, x_max + pad_x
    y_min, y_max = y_min - pad_y, y_max + pad_y

    fig, ax = plt.subplots(figsize=(6.8, 6.0), dpi=150)

    # Everything outside the retained rectangle is rejected.
    ax.add_patch(
        Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            facecolor=GREY, alpha=0.45, edgecolor="none", zorder=0,
        )
    )
    ax.add_patch(
        Rectangle(
            (lower_x, lower_y), upper_x - lower_x, upper_y - lower_y,
            facecolor="white", alpha=0.9, edgecolor="none", zorder=1,
        )
    )

    gridsize = 55
    ax.hexbin(
        sx[keep], sy[keep], gridsize=gridsize, bins="log",
        cmap=ListedColormap([ORANGE]), mincnt=1, zorder=2,
    )
    ax.hexbin(
        sx[~keep], sy[~keep], gridsize=gridsize, bins="log",
        cmap=ListedColormap([BLUE]), mincnt=1, zorder=3,
    )
    ax.add_patch(
        Rectangle(
            (lower_x, lower_y), upper_x - lower_x, upper_y - lower_y,
            facecolor="none", edgecolor=ORANGE, linewidth=1.6, zorder=4,
        )
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("PSF width Sx (camera pixels)")
    ax.set_ylabel("PSF width Sy (camera pixels)")
    ax.set_title(
        "AutoSxy  |  Sx vs Sy\n"
        f"bounds: Sx {lower_x:.5f}-{upper_x:.5f}, Sy {lower_y:.5f}-{upper_y:.5f}   |   "
        f"{int((~keep).sum())} of {len(sx)} rejected",
        fontsize=10,
    )
    ax.grid(alpha=0.15, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Print the Mode +/- 3 SD retention boundaries for Sx and Sy of a "
            "Picasso localization table (ALWAYS-PAINT, Basic Protocol 6)."
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="path to the Picasso localization table (.hdf5). "
        "If omitted, the path is asked for.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="also write the three diagnostic plots (PNG)",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="prefix of the PNG files written by --plot "
        "(default: <input name>_AutoSxy next to the input)",
    )
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    path = resolve_input_path(args.path)
    if not path:
        print("  No file selected. Nothing to do.")
        return 1
    if not os.path.isfile(path):
        print(f"  '{path}' is not a readable file.")
        return 1
    if not confirm_file_name(path):
        print("  Cancelled.")
        return 1

    columns = {}
    for name, _ in REQUIRED_COLUMNS:
        try:
            columns[name] = read_column(path, name)
        except (OSError, KeyError) as error:
            print(f"  Error: {error}")
            return 1

    stats = {name: width_statistics(columns[name]) for name, _ in REQUIRED_COLUMNS}

    counts = {}
    for name, _ in REQUIRED_COLUMNS:
        s = stats[name]
        values = columns[name][~np.isnan(columns[name])]
        counts[name] = {
            "below": int((values < s["lower"]).sum()),
            "above": int((values > s["upper"]).sum()),
            "total": int(values.size),
        }

    report(path, stats, counts)

    if args.plot:
        if args.output_prefix:
            prefix = os.path.abspath(args.output_prefix)
        else:
            stem = os.path.splitext(os.path.basename(path))[0]
            prefix = os.path.abspath(f"{stem}_AutoSxy")
        written = []
        try:
            written.append(
                plot_one_width(columns["sx"], "Sx", stats["sx"], f"{prefix}_Sx.png")
            )
            written.append(
                plot_one_width(columns["sy"], "Sy", stats["sy"], f"{prefix}_Sy.png")
            )
            written.append(
                plot_two_widths(
                    columns["sx"], columns["sy"], stats, f"{prefix}_Sx_vs_Sy.png"
                )
            )
        except Exception as error:  # noqa: BLE001  # plotting must never break the run
            print(f"  The plots could not be written: {error}")
            return 1
        print("  Diagnostic plots")
        for item in written:
            print(f"    {item}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
