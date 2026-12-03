"""Fetch the UCI Magic gamma telescope table used by the TabDiff Magic example.

The archive has no header row. The Info template in ``info/magic.json`` sets
``header`` to null so that all 19,020 observations are kept.

Run from the repository root:

    python -m examples.tabdiff.magic.download --dest <directory>
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from urllib import request


MAGIC_URL = "https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip"
MAGIC_MEMBER = "magic04.data"


def fetch_magic(dest_dir: Path) -> Path:
    """Download and extract ``magic04.data`` into ``dest_dir`` and return its path.

    An existing extracted file is reused without a network request.
    """
    dest_dir = dest_dir.expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    data_path = dest_dir / MAGIC_MEMBER
    if data_path.is_file():
        return data_path
    zip_path = dest_dir / "magic.zip"
    request.urlretrieve(MAGIC_URL, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extract(MAGIC_MEMBER, dest_dir)
    return data_path


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: download the table and print its path."""
    parser = argparse.ArgumentParser(description="Download the UCI Magic table for the TabDiff example.")
    parser.add_argument("--dest", type=Path, required=True, help="Directory to store the download.")
    args = parser.parse_args(argv)
    print(fetch_magic(args.dest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
