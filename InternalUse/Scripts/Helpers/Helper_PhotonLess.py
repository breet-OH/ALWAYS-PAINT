"""The threshold helper of PhotonLess, Basic Protocol 4.

PhotonLess enforces a floor on the photon budget. The helper prints the two
numbers that the filter needs, so that they can be checked before they are
used:

* the **floor**, the lowest number of photons a localization may have. The
  default is 500, the number the protocol uses.
* the **ceiling**, the upper bound of the column. It is **five times the
  highest photon count of the table**, with the decimals of that maximum
  rounded off, so that the bound is a whole number of photons and it is
  always above every value of the column. The ceiling is the safety net of
  the protocol: it must never cut a localization.

The helper is **autonomous**: it carries its own copy of the rule of the
ceiling, the same one as the plugin ``AlwPa_PhotonLess.py``, so it runs
without Picasso and without the plugin file next to it. The test suite checks
that the two copies agree.

It needs only ``numpy`` and ``h5py``; Picasso is not needed. The file is opened
**read-only** and is never modified.

Usage::

    python Helper_PhotonLess.py <table.hdf5>
"""

from __future__ import annotations

import argparse
import os

import h5py
import numpy as np

__version__ = "1.1.0"

# --------------------------------------------------------------------------
# The rule of the ceiling (a self-contained copy of AlwPa_PhotonLess.py)
# --------------------------------------------------------------------------
#: The default photon floor of the protocol, in photons.
DEFAULT_PHOTON_FLOOR = 500

#: The ceiling is this many times the highest photon count of the table.
CEILING_MULTIPLIER = 5


def photon_ceiling(photons) -> float:
    """Return the upper bound of the photons of a table.

    It is five times the highest photon count of the table, with the
    decimals of that maximum rounded off, so that the bound is a whole
    number of photons and it is always above every value of the column.

    This is a copy of the rule in ``AlwPa_PhotonLess.py``: the helper must
    run without Picasso, and the test suite checks that both agree.
    """
    values = np.asarray(photons, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("the table has no finite photon count.")
    return float(CEILING_MULTIPLIER * round(float(values.max())))

#: The name that a localization table is expected to carry at this stage.
EXPECTED_NAME_PART = "NoHtPx"

#: Plain ASCII separators, in the style of early console graphics. The
#: asterisks are reserved for the result block, which closes the print.
RULE_EQUAL = "= " * 32
RULE_PICKET = "|-" * 32
RULE_DASH = "- " * 32
RULE_ASTERISK = "* " * 32


# --------------------------------------------------------------------------
# Core calculation
# --------------------------------------------------------------------------
def photon_statistics(photons: np.ndarray) -> dict:
    """Return the statistics of the photon column.

    The column is read as it is, and only the finite values are counted.
    """
    values = np.asarray(photons, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("the table has no finite photon count.")
    below = int((finite < DEFAULT_PHOTON_FLOOR).sum())
    return {
        "n": int(finite.size),
        "min": float(finite.min()),
        "max": float(finite.max()),
        "median": float(np.median(finite)),
        "below_floor": below,
        "fraction_below": below / finite.size,
        "ceiling": photon_ceiling(finite),
    }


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

    The table that feeds this module is expected to be named after the
    previous module. A user who follows the naming convention never sees this
    question.
    """
    name = os.path.basename(path)
    if EXPECTED_NAME_PART.lower() in name.lower():
        return True
    print()
    print(f"  Note: the name '{name}' does not have the '{EXPECTED_NAME_PART}' part.")
    try:
        answer = input(
            f"  This file does not have the {EXPECTED_NAME_PART} part in the "
            "name, should we continue? [Y/N]: "
        ).strip().upper()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer.startswith("Y")


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def report(path: str, stats: dict, floor: float) -> None:
    """Print how the bounds were obtained, and end with the values to use.

    The values that have to be used are the last thing on screen, so that a
    reader who only needs the numbers does not have to scroll back, while a
    reader who wants to know where they come from can scroll up.
    """
    print(RULE_EQUAL.rstrip())
    print("  ALWAYS-PAINT  |  PhotonLess threshold helper  |  v" + __version__)
    print("  The photon budget of the table")
    print(RULE_EQUAL.rstrip())
    print()
    print(f"  File          : {os.path.basename(path)}")
    print(f"  Localizations : {stats['n']:,}")
    print(f"  Floor         : {floor:,.0f} photons")
    print(f"  Ceiling       : {CEILING_MULTIPLIER} x the maximum, "
          f"rounded to {stats['ceiling']:,.0f} photons")
    print()
    print(RULE_PICKET.rstrip())
    print("  >>  HOW THESE NUMBERS WERE OBTAINED")
    print(RULE_PICKET.rstrip())
    print()
    print(RULE_DASH.rstrip())
    print("  photons")
    print(RULE_DASH.rstrip())
    print(f"  minimum       : {stats['min']:,.2f}")
    print(f"  median        : {stats['median']:,.2f}")
    print(f"  maximum       : {stats['max']:,.2f}")
    print(f"  below {floor:,.0f}    : {stats['below_floor']:,} "
          f"({stats['fraction_below']:.4%})")
    print()
    print(RULE_DASH.rstrip())
    print("  the ceiling")
    print(RULE_DASH.rstrip())
    print(f"  the highest photon count of the table is {stats['max']:,.2f}")
    print(f"  {CEILING_MULTIPLIER} times that is {CEILING_MULTIPLIER * stats['max']:,.2f}")
    print("  and the decimals are rounded off, so the bound is a whole number")
    print(f"  of photons: {stats['ceiling']:,.0f}")
    print()
    print("  the bound is above every value of the column, so it never cuts a")
    print("  localization. It is the safety net of the protocol.")
    print()
    print(RULE_ASTERISK.rstrip())
    print("  >>  COPY THESE VALUES INTO THE PICASSO 'Filter by numeric value' DIALOG")
    print()
    print("        photons")
    print(f"     Min = {floor:.0f}")
    print(f"     Max = {stats['ceiling']:.0f}")
    print(RULE_ASTERISK.rstrip())


# --------------------------------------------------------------------------
# The program
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Print the photon budget bounds of a localization table: the "
            "floor and the ceiling."
        )
    )
    parser.add_argument(
        "table", nargs="?", default=None, help="the localization table (.hdf5)"
    )
    parser.add_argument(
        "--floor",
        type=float,
        default=DEFAULT_PHOTON_FLOOR,
        help="the lowest number of photons a localization may have",
    )
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    path = resolve_input_path(args.table)
    if not path:
        print("  No file given. Nothing to do.")
        return 1
    if not os.path.isfile(path):
        print(f"  '{path}' does not exist.")
        return 1
    if not confirm_file_name(path):
        print("  Stopped.")
        return 1

    photons = read_column(path, "photons")
    stats = photon_statistics(photons)
    report(path, stats, args.floor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
