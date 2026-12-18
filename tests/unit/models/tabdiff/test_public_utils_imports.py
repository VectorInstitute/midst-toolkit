"""Pin that recover/EMA utilities live in the public TabDiff package."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path


def test_public_utils_symbols_and_compatibility_aliases(tabdiff_dir: Path) -> None:
    from midst_toolkit.models.tabdiff import pipeline as trainer
    from midst_toolkit.models.tabdiff import utils as public_utils

    assert public_utils.split_num_cat_target.__module__ == "midst_toolkit.models.tabdiff.utils"
    assert public_utils.recover_data.__module__ == "midst_toolkit.models.tabdiff.utils"
    assert public_utils.update_ema.__module__ == "midst_toolkit.models.tabdiff.utils"

    assert trainer.recover_data is public_utils.recover_data
    assert trainer.split_num_cat_target is public_utils.split_num_cat_target
    assert trainer.update_ema is public_utils.update_ema


def test_public_utils_import_without_vendored_sys_path() -> None:
    """Fresh process: public utils imports without vendored sys.path."""
    script = textwrap.dedent(
        """
        import midst_toolkit.models.tabdiff.utils as utils
        assert utils.split_num_cat_target.__module__ == "midst_toolkit.models.tabdiff.utils"
        assert utils.recover_data.__module__ == "midst_toolkit.models.tabdiff.utils"
        assert utils.update_ema.__module__ == "midst_toolkit.models.tabdiff.utils"
        print("ok")
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "ok" in completed.stdout
