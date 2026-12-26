"""Compatibility launcher for the packaged core (offsetshift.core)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from offsetshift.core import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
