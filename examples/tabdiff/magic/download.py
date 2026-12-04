"""Fetch the UCI Magic gamma telescope table used by the TabDiff Magic example.

The archive has no header row. ``magic_info`` in the shared TabDiff workflow sets
``header`` to null so that all 19,020 observations are kept.

Run from the repository root:

    python -m examples.tabdiff.magic.download --dest <directory>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from midst_toolkit.models.tabdiff.workflow import fetch_magic


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: download the table and print its path."""
    parser = argparse.ArgumentParser(description="Download the UCI Magic table for the TabDiff example.")
    parser.add_argument("--dest", type=Path, required=True, help="Directory to store the download.")
    args = parser.parse_args(argv)
    print(fetch_magic(args.dest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
