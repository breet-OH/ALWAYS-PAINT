"""ALWAYS-PAINT - DBClean parameter guide.

Reads the name of a Picasso localization table (HDF5) of the chain and tells
the reader which number to visualize and where to type it, so that DBClean can
be run by hand in Picasso:Render, as described in Basic Protocol 7.

DBClean removes the isolated localizations, that is, the ones that belong to
no repeatedly occupied site. It is the DBSCAN clustering of Picasso:Render:
Picasso clusters the localizations and keeps the clusters, so everything that
belongs to a cluster is kept and only the isolated points are removed. Three
parameters are set in the dialog:

* **Radius (nm)** = the NeNA precision of the table, in nanometers. It is the
  distance below which two localizations are neighbours, and NeNA is by
  construction the typical distance between the localizations of a site. The
  value is not computed here: the helper says where to read it (the NeNA that
  Picasso itself shows) and where to type it.
* **Min. samples** = 2. A localization is kept when it has at least one other
  localization within the radius.
* **Min. no. of locs** = 2. With Min. samples = 2 every cluster already holds
  at least two localizations, so this value does not change the outcome. It is
  stated positively so that it cannot be misread as an unset value.

The helper is **autonomous**: it imports neither the plugin ``AlwPa_DBClean.py``
nor Picasso. It computes no threshold and writes no table; it only guides. The
test suite checks that its fixed parameters agree with the plugin's.

Usage
-----
Terminal, with the path given as an argument (recommended, and the form to
quote in a protocol)::

    python Helper_DBClean.py DL_ImageStack_Box7_MNG1500_InBox_NoHtPx_PhotonLess_AutoLpXY_AutoSxy.hdf5

Terminal, with the path typed at the prompt::

    python Helper_DBClean.py

The script is a full terminal application and needs no graphical session.
It uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import os

__version__ = "1.1.0"

#: The name the input file is expected to carry at this stage. It is the stage
#: the DBClean plugin requires, so the guide and the plugin agree.
EXPECTED_NAME_PART = "AutoSxy"

#: Min. samples of the DBSCAN dialog: one neighbour is enough to be kept.
MIN_SAMPLES = 2

#: Min. no. of locs of the DBSCAN dialog, stated positively (it is 2 anyway).
MIN_LOCS = 2

# Plain ASCII separators, in the style of early console graphics. The asterisks
# are reserved for the result, which closes the print.
RULE_EQUAL = "= " * 32
RULE_DASH = "- " * 32
RULE_ASTERISK = "* " * 32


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
def report(path: str) -> None:
    """Print the number to visualize, where to put it, and why."""
    print(RULE_EQUAL.rstrip())
    print("  ALWAYS-PAINT  |  DBClean parameter guide  |  v" + __version__)
    print("  The isolated localizations are removed (DBClean)")
    print(RULE_EQUAL.rstrip())
    print()
    print(f"  File : {os.path.basename(path)}")
    print()

    print(RULE_DASH.rstrip())
    print("  >>  THE NUMBER TO VISUALIZE")
    print(RULE_DASH.rstrip())
    print()
    print("  NeNA (nm), the nearest-neighbour precision of the table.")
    print("  In Picasso:Render open the table, then:")
    print()
    print("      View -> Show info -> Calculate NeNA")
    print()
    print("  The dialog shows the value in nm, after the label 'NeNA'.")
    print()

    print(RULE_DASH.rstrip())
    print("  >>  WHERE TO PUT IT")
    print(RULE_DASH.rstrip())
    print()
    print("  Postprocess -> Clustering -> DBSCAN   ('Enter parameters (2D)')")
    print()
    print("      Radius (nm)      = the NeNA you just read")
    print(f"      Min. samples     = {MIN_SAMPLES}      <- fixed")
    print(f"      Min. no. of locs = {MIN_LOCS}      <- fixed")
    print()
    print("  Press OK, and save the output with the stage tag of the chain:")
    print("      <input name>_DBclean.hdf5")
    print()

    print(RULE_ASTERISK.rstrip())
    print("  >>  WHY THESE VALUES")
    print()
    print("  Radius: NeNA is the typical distance between two localizations of")
    print("  the same site, so it is the radius below which two localizations")
    print("  are neighbours.")
    print(f"  Min. samples = {MIN_SAMPLES}: a localization is kept only if it has")
    print("  at least one neighbour within the radius.")
    print(f"  Min. no. of locs = {MIN_LOCS}: stated positively so that it cannot be")
    print("  misread as an unset value.")
    print(RULE_ASTERISK.rstrip())


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Indicate which number to visualize and where to put it, to run "
            "DBClean by hand in Picasso:Render (ALWAYS-PAINT, Basic Protocol 7)."
        )
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="path to the Picasso localization table (.hdf5). "
        "If omitted, the path is asked for.",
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

    report(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
