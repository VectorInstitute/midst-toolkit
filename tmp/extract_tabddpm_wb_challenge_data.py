#!/usr/bin/env python3
"""TabDDPM defaults for extract_midst_challenge_data.py (must sit in the same directory)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_main():
    sibling = Path(__file__).with_name("extract_midst_challenge_data.py")
    spec = importlib.util.spec_from_file_location("extract_midst_challenge_data", sibling)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {sibling}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main, module.normalize_path


if __name__ == "__main__":
    main, normalize_path = _load_main()
    argv = list(sys.argv[1:])
    if "--mapping" not in argv:
        argv = [
            "--family",
            "tabddpm",
            "--mapping",
            "/projects/aieng/midst_competition/data/tabddpm_wb_mapping.json",
            "--output-dir",
            str(normalize_path(Path("~/midsct_competition_challenge_data/tabddpm_wb_challenge_only"))),
            *argv,
        ]
    elif "--family" not in argv:
        argv = ["--family", "tabddpm", *argv]
    raise SystemExit(main(argv))