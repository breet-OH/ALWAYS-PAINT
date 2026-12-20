"""ALWAYS-PAINT - AutoLpXY threshold helper.

Reads a Picasso localization table (HDF5) and prints the Tukey upper inner
fences for the localization precisions, so that they can be applied by hand in
Picasso:Filter, as described in Basic Protocol 5.

The script never writes to the input file.

The helper is **autonomous**: it carries its own copy of the Tukey rule, the
same one as the plugin ``AlwPa_AutoLpXY.py``, so it runs without Picasso and
without the plugin file next to it. The test suite checks that the two copies
agree.

Usage
-----
Terminal, with the path given as an argument (recommended, and the form to
quote in a protocol)::

    python Helper_AutoLpXY.py DL_ImageStack_Box7_MNG1500_InBox_NoHtPx_PhotonLess.hdf5

Terminal, with the path typed at the prompt::

    python Helper_AutoLpXY.py

Terminal, also writing the diagnostic plots (three PNG files)::

    python Helper_AutoLpXY.py <file.hdf5> --plot

The script is a full terminal application and needs no graphical session. It
reads the localization table with ``h5py`` and ``pandas``, and writes the plots
with ``matplotlib``: ordinary Python packages, not Picasso.
"""

from __future__ import annotations

import argparse
import os

import h5py
import numpy as np
import pandas as pd

__version__ = "1.1.0"

# --------------------------------------------------------------------------
# The rule of the fence (a self-contained copy of AlwPa_AutoLpXY.py)
# --------------------------------------------------------------------------
#: Tukey's multiplier: the fence sits this many IQRs above the upper hinge.
IQR_MULTIPLIER = 1.5


def tukey_upper_fence(values) -> dict:
    """Return the Tukey statistics and the upper inner fence of ``values``.

    The Tukey upper inner fence is Q3 + 1.5 x IQR, with IQR = Q3 - Q1. The
    five-number summary uses Tukey's convention: Q1 is the lower hinge (the
    25th percentile), Q2 the median, Q3 the upper hinge (the 75th percentile)
    and Q4 the maximum.

    This is a copy of the rule in ``AlwPa_AutoLpXY.py``: the helper must run
    without Picasso, and the test suite checks that both agree.
    """
    values = values.dropna()
    q1 = float(values.quantile(0.25))
    q2 = float(values.quantile(0.50))
    q3 = float(values.quantile(0.75))
    iqr = q3 - q1
    return {
        "min": float(values.min()),
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "max": float(values.max()),
        "iqr": iqr,
        "fence": q3 + IQR_MULTIPLIER * iqr,
        "n": int(values.size),
    }

#: Columns of the Picasso localization table that this helper needs, with the
#: label used to refer to them in the output.
REQUIRED_COLUMNS = (("lpx", "LpX"), ("lpy", "LpY"))

#: The name that a localization table is expected to carry at this stage.
EXPECTED_NAME_PART = "PhotonLess"

#: Okabe-Ito colourblind-friendly palette.
BLUE = "#56B4E9"  # input
ORANGE = "#E69F00"  # output, i.e. what survives the filter
GREY = "#999999"  # rejected region

#: Plain ASCII separators, in the style of early console graphics. The
#: asterisks are reserved for the result block, which closes the print.
RULE_EQUAL = "= " * 32
RULE_DASH = "- " * 32
RULE_FENCE = "|" + "-|" * 31
RULE_ASTERISK = "* " * 32


# --------------------------------------------------------------------------
# Core calculation
# --------------------------------------------------------------------------
def load_localizations(path: str) -> pd.DataFrame:
    """Load the ``locs`` dataset of a Picasso HDF5 file into a DataFrame.

    The file is opened read-only and is never modified.
    """
    with h5py.File(path, "r") as handle:
        if "locs" not in handle:
            raise KeyError(
                f"'{os.path.basename(path)}' has no 'locs' dataset. "
                "This does not look like a Picasso localization table."
            )
        records = handle["locs"][:]
    return pd.DataFrame(records)


def check_columns(frame: pd.DataFrame, path: str) -> None:
    """Raise a clear error if the required precision columns are missing."""
    missing = [name for name, _ in REQUIRED_COLUMNS if name not in frame.columns]
    if missing:
        raise KeyError(
            f"'{os.path.basename(path)}' has no {', '.join(missing)} column(s). "
            f"Available columns: {', '.join(map(str, frame.columns))}"
        )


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
            "  This file does not have the PhotonLess part in the name, "
            "should we continue? [Y/N]: "
        ).strip().upper()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer.startswith("Y")


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def report(path: str, frame: pd.DataFrame, stats: dict) -> None:
    """Print how the fences were obtained, and end with the values to use.

    The two values that have to be typed into Picasso are the last thing on
    screen, so that a reader who only needs the numbers does not have to scroll
    back, while a reader who wants to know where they come from can scroll up.
    """
    print(RULE_EQUAL.rstrip())
    print("  ALWAYS-PAINT  |  AutoLpXY threshold helper  |  v" + __version__)
    print("  Tukey inner fences for the localization precisions")
    print(RULE_EQUAL.rstrip())
    print()
    print(f"  File          : {os.path.basename(path)}")
    print(f"  Localizations : {len(frame)}")
    print("  Units         : LpX and LpY are in camera pixels")
    print()

    print(RULE_FENCE)
    print("  >>  HOW THESE NUMBERS WERE OBTAINED")
    print()
    print("  Tukey's rule: the inner fence of the box-and-whisker summary, placed")
    print("  1.5 x IQR above the upper hinge (Tukey, 1977; Dawson, 2011).")
    print()
    print()
    for name, label in REQUIRED_COLUMNS:
        s = stats[name]
        print(f"  {label}")
        print(RULE_DASH.rstrip())
        print(f"       min = quantile(0.00)   ->   {s['min']:.5f}")
        print(f"       Q1  = quantile(0.25)   ->   {s['q1']:.5f}    lower hinge")
        print(f"       Q2  = quantile(0.50)   ->   {s['q2']:.5f}    median")
        print(f"       Q3  = quantile(0.75)   ->   {s['q3']:.5f}    upper hinge")
        print(f"       Q4  = quantile(1.00)   ->   {s['max']:.5f}    maximum")
        print(RULE_DASH.rstrip())
        print("       |")
        print("       v")
        print("       IQR = Q3 - Q1")
        print(f"       IQR = {s['q3']:.5f} - {s['q1']:.5f}")
        print(f"       IQR = {s['iqr']:.5f}")
        print("       |")
        print("       v")
        print("       Fence = Q3 + 1.5 x IQR")
        print(
            f"       Fence = {s['q3']:.5f} + {IQR_MULTIPLIER} x {s['iqr']:.5f}"
        )
        print(f"       Fence = {s['fence']:.5f}")
        print(RULE_DASH.rstrip())
        print()
        print()
    print(RULE_FENCE)

    # The values to type into Picasso close the print.
    print(RULE_ASTERISK.rstrip())
    print("  >>  COPY THESE VALUES INTO THE PICASSO 'Filter by numeric value' DIALOG")
    print()
    print()
    print(" " * 8 + "LpX" + " " * 14 + "LpY")
    print(f"  {'Min = 0.00000':<17}Min = 0.00000")
    print(
        f"  {'Max = ' + format(stats['lpx']['fence'], '.5f'):<17}"
        f"Max = {stats['lpy']['fence']:.5f}"
    )
    print(RULE_ASTERISK.rstrip())


# --------------------------------------------------------------------------
# Diagnostic plots
# --------------------------------------------------------------------------
def plot_one_dimension(
    frame: pd.DataFrame,
    column: str,
    label: str,
    stats: dict,
    output_path: str,
) -> str:
    """Write the two-panel figure for one precision column.

    The top panel is the 1D histogram with the rejected region greyed out, the
    bottom panel the Tukey box and limits on the same x axis, so that both
    panels show exactly the same values.
    """
    import matplotlib

    matplotlib.use("Agg")  # write the figure to file without needing a display
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    s = stats[column]
    fence = s["fence"]
    values = frame[column].dropna().to_numpy(dtype=float)
    retained = values[values <= fence]

    x_min = float(values.min())
    x_max = float(max(values.max(), fence))
    pad = 0.04 * (x_max - x_min or 1.0)
    x_min, x_max = x_min - pad, x_max + pad

    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=(7.2, 6.0), dpi=150, sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.0], "hspace": 0.08},
    )

    # Top: the input distribution, with the rejected region greyed out and the
    # retained part drawn in the output colour.
    bins = 80
    ax_top.hist(values, bins=bins, color=BLUE, alpha=0.85, linewidth=0)
    ax_top.hist(retained, bins=bins, color=ORANGE, alpha=0.9, linewidth=0)
    ax_top.axvspan(
        fence, x_max, color=GREY, alpha=0.55, linewidth=0, zorder=0
    )
    ax_top.axvline(fence, color=ORANGE, linestyle="--", linewidth=1.4)
    ax_top.set_ylabel("Localizations")
    ax_top.set_title(
        f"AutoLpXY  |  {label}  (Picasso column '{column}')",
        fontsize=11,
    )
    ax_top.text(
        fence,
        ax_top.get_ylim()[1] * 0.97,
        f"Fence = {fence:.5f}",
        color="#8a5b00",
        fontsize=8.5,
        va="top",
        ha="right",
    )
    ax_top.text(
        x_min + 0.02 * (x_max - x_min),
        ax_top.get_ylim()[1] * 0.97,
        "grey = rejected",
        color="#5c5c5c",
        fontsize=8.5,
        va="top",
        ha="left",
    )
    ax_top.grid(alpha=0.18, linewidth=0.6)

    # Bottom: the Tukey box and limits, on the same x axis as the histogram.
    ax_bottom.plot(
        [x_min, s["max"]], [0.46, 0.46], color=BLUE, linewidth=1.3, solid_capstyle="butt"
    )
    ax_bottom.add_patch(
        Rectangle(
            (s["q1"], 0.30),
            s["q3"] - s["q1"],
            0.32,
            facecolor=ORANGE,
            alpha=0.45,
            edgecolor=ORANGE,
            linewidth=1.2,
        )
    )
    ax_bottom.plot(
        [s["q2"], s["q2"]], [0.26, 0.66], color=ORANGE, linewidth=2.0
    )
    ax_bottom.axvline(fence, color=ORANGE, linestyle="--", linewidth=1.4)
    for value, name in (
        (s["q1"], "Q1"),
        (s["q2"], "Q2"),
        (s["q3"], "Q3"),
        (s["max"], "Q4"),
    ):
        ax_bottom.plot([value, value], [0.22, 0.60], color=GREY, linewidth=1.1)
        ax_bottom.text(
            value,
            0.72,
            f"{name}\n{value:.5f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#444444",
        )
    ax_bottom.text(
        fence,
        1.20,
        f"Fence\n{fence:.5f}",
        ha="center",
        va="top",
        fontsize=7.5,
        color="#8a5b00",
    )
    ax_bottom.set_ylim(0, 1.45)
    ax_bottom.set_yticks([])
    ax_bottom.set_xlabel(
        f"Localization precision {column} (camera pixels)"
    )
    for spine in ("left",):
        ax_bottom.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_two_dimensions(
    frame: pd.DataFrame,
    stats: dict,
    output_path: str,
) -> str:
    """Write the hexbin figure of LpX against LpY.

    The rejected region is the complement of the lower-left rectangle, because
    the two fences are applied independently: a localization is rejected when
    LpX exceeds its fence OR LpY exceeds its own.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    fence_x = stats["lpx"]["fence"]
    fence_y = stats["lpy"]["fence"]

    lpx = frame["lpx"].to_numpy(dtype=float)
    lpy = frame["lpy"].to_numpy(dtype=float)
    keep = (lpx <= fence_x) & (lpy <= fence_y)

    x_min, x_max = float(np.nanmin(lpx)), float(np.nanmax(lpx))
    y_min, y_max = float(np.nanmin(lpy)), float(np.nanmax(lpy))
    # Always keep both fences inside the axes, even when nothing is rejected,
    # so that the rejected region is always visible.
    x_max = max(x_max, fence_x)
    y_max = max(y_max, fence_y)
    pad_x = 0.04 * (x_max - x_min or 1.0)
    pad_y = 0.04 * (y_max - y_min or 1.0)
    x_min, x_max = x_min - pad_x, x_max + pad_x
    y_min, y_max = y_min - pad_y, y_max + pad_y

    fig, ax = plt.subplots(figsize=(6.8, 6.0), dpi=150)

    # The rejected region: everything outside the lower-left rectangle.
    from matplotlib.patches import Polygon

    ax.add_patch(
        Polygon(
            [
                (fence_x, y_min),
                (x_max, y_min),
                (x_max, y_max),
                (x_min, y_max),
                (x_min, fence_y),
                (fence_x, fence_y),
            ],
            closed=True,
            facecolor=GREY,
            alpha=0.45,
            edgecolor="none",
            zorder=0,
        )
    )

    gridsize = 55
    ax.hexbin(
        lpx[keep],
        lpy[keep],
        gridsize=gridsize,
        bins="log",
        cmap=ListedColormap([ORANGE]),
        mincnt=1,
        zorder=2,
    )
    ax.hexbin(
        lpx[~keep],
        lpy[~keep],
        gridsize=gridsize,
        bins="log",
        cmap=ListedColormap([BLUE]),
        mincnt=1,
        zorder=3,
    )

    ax.add_patch(
        Rectangle(
            (x_min, y_min),
            fence_x - x_min,
            fence_y - y_min,
            facecolor="none",
            edgecolor=ORANGE,
            linewidth=1.6,
            linestyle="-",
            zorder=4,
        )
    )
    ax.axvline(fence_x, color=ORANGE, linestyle="--", linewidth=1.3, zorder=5)
    ax.axhline(fence_y, color=ORANGE, linestyle="--", linewidth=1.3, zorder=5)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Localization precision LpX / lpx (camera pixels)")
    ax.set_ylabel("Localization precision LpY / lpy (camera pixels)")
    ax.set_title(
        "AutoLpXY  |  LpX vs LpY\n"
        f"fences: LpX = {fence_x:.5f}, LpY = {fence_y:.5f}   |   "
        f"{int((~keep).sum())} of {len(frame)} rejected",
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
            "Print the Tukey upper inner fences for LpX and LpY of a Picasso "
            "localization table (ALWAYS-PAINT, Basic Protocol 5)."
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
        "(default: <input name>_AutoLpXY next to the input)",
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

    try:
        frame = load_localizations(path)
        check_columns(frame, path)
    except (OSError, KeyError) as error:
        print(f"  Error: {error}")
        return 1

    n_before = len(frame)
    frame = frame.dropna(subset=[name for name, _ in REQUIRED_COLUMNS])
    n_dropped = n_before - len(frame)
    if n_dropped:
        print(
            f"  Note: {n_dropped} localization(s) with undefined precision "
            "were ignored."
        )

    stats = {name: tukey_upper_fence(frame[name]) for name, _ in REQUIRED_COLUMNS}
    report(path, frame, stats)

    if args.plot:
        if args.output_prefix:
            prefix = os.path.abspath(args.output_prefix)
        else:
            stem = os.path.splitext(os.path.basename(path))[0]
            prefix = os.path.abspath(f"{stem}_AutoLpXY")
        written = []
        try:
            written.append(
                plot_one_dimension(
                    frame, "lpx", "LpX", stats, f"{prefix}_LpX.png"
                )
            )
            written.append(
                plot_one_dimension(
                    frame, "lpy", "LpY", stats, f"{prefix}_LpY.png"
                )
            )
            written.append(
                plot_two_dimensions(frame, stats, f"{prefix}_LpX_vs_LpY.png")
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
