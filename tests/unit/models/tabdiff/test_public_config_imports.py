"""Pin that TabDiff config helpers live in the public package."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

from tests.integration.models.tabdiff.path_helper import TABDIFF_DIR


TOML_PATH = TABDIFF_DIR / "tabdiff" / "configs" / "tabdiff_configs.toml"


def test_public_config_import_without_path_helper() -> None:
    """Fresh process: public config imports without path_helper / vendored sys.path."""
    script = textwrap.dedent(
        """
        import midst_toolkit.models.tabdiff.config as config
        assert config.load_config.__module__ == "midst_toolkit.models.tabdiff.config"
        assert config.dump_config.__module__ == "midst_toolkit.models.tabdiff.config"
        assert config.pack_config.__module__ == "midst_toolkit.models.tabdiff.config"
        assert config.unpack_config.__module__ == "midst_toolkit.models.tabdiff.config"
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


def test_public_load_config_loads_shipped_toml() -> None:
    from midst_toolkit.models.tabdiff.config import load_config

    raw = load_config(str(TOML_PATH))
    for section in ("unimodmlp_params", "diffusion_params", "train", "data", "sample"):
        assert section in raw


def test_config_module_uses_stdlib_tomllib_not_tomli() -> None:
    """Import inspection: config.py must not depend on third-party tomli."""
    import ast

    import midst_toolkit.models.tabdiff.config as config

    source = Path(config.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "tomllib" in imported
    assert "tomli" not in imported
    assert "tomli_w" in imported


def test_public_and_legacy_loaders_identical_dicts(tabdiff_dir: Path) -> None:
    from midst_toolkit.models.tabdiff.config import load_config
    import src

    public = load_config(str(TOML_PATH))
    legacy = src.load_config(str(TOML_PATH))
    assert public == legacy


def test_legacy_aliases_are_public_objects(tabdiff_dir: Path) -> None:
    from midst_toolkit.models.tabdiff import config as public_config
    import src
    import src.util as src_util

    assert public_config.load_config.__module__ == "midst_toolkit.models.tabdiff.config"
    assert src.load_config is public_config.load_config
    assert src.util.load_config is public_config.load_config
    assert src_util.load_config is public_config.load_config
    assert src.dump_config is public_config.dump_config
    assert src.pack_config is public_config.pack_config
    assert src.unpack_config is public_config.unpack_config
    # Underscore names are not re-exported by src's star-import; pin via src.util.
    assert src_util.dump_config is public_config.dump_config
    assert src_util._CONFIG_NONE is public_config._CONFIG_NONE
    assert src_util._replace is public_config._replace


def test_nested_none_survives_pack_unpack() -> None:
    from midst_toolkit.models.tabdiff.config import pack_config, unpack_config

    cfg = {"a": None, "b": {"c": None, "d": [1, None, {"e": None}]}}
    assert unpack_config(pack_config(cfg)) == cfg


def test_dump_load_round_trip(tmp_path: Path) -> None:
    from midst_toolkit.models.tabdiff.config import dump_config, load_config

    cfg = {"train": {"main": {"steps": 2}}, "nested": {"x": None, "y": [None, 1]}}
    out = tmp_path / "roundtrip.toml"
    dump_config(cfg, out)
    assert load_config(out) == cfg
    assert load_config(str(out)) == cfg


def test_none_sentinel_behavior_preserved() -> None:
    from midst_toolkit.models.tabdiff.config import (
        _CONFIG_NONE,
        pack_config,
        unpack_config,
    )

    assert _CONFIG_NONE == "__none__"
    assert pack_config({"x": None, "y": [None]}) == {"x": "__none__", "y": ["__none__"]}
    assert unpack_config({"x": "__none__", "y": ["__none__"]}) == {"x": None, "y": [None]}
    # Non-sentinel strings are left alone.
    assert unpack_config({"x": "__none__", "y": "keep"}) == {"x": None, "y": "keep"}
