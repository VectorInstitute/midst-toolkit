"""Network-free pins for the Magic TabDiff example under ``examples/tabdiff/magic``.

Constant and metadata pins check the shared TabDiff workflow values directly. Behavioral
pins exercise checkpoint selection, bundle round trips, invalid-latent rejection, and output
refusal with small fakes. Import-origin pins run in fresh subprocesses because the vendored
``tabdiff`` / ``src`` modules are process-global.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
import types
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch


REPO = Path(__file__).resolve().parents[4]
EXAMPLE_ROOT = REPO / "examples" / "tabdiff"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from examples.tabdiff.magic import train as example  # noqa: E402
from midst_toolkit.models.tabdiff import workflow  # noqa: E402
from midst_toolkit.models.tabdiff.config import load_config  # noqa: E402


VENDORED = ("tabdiff", "src", "utils_train", "process_dataset")
FORBIDDEN_IMPORT_ROOTS = {"pytest", "tests", "wandb"}


def _run_python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


# Constants and metadata pins (literal values from the UCI Magic table and the shared workflow)


def test_shared_magic_constants_match_the_uci_table() -> None:
    assert workflow.MAGIC_URL == "https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip"
    assert workflow.MAGIC_MEMBER == "magic04.data"
    assert workflow.COLUMN_NAMES == [
        "Length",
        "Width",
        "Size",
        "Conc",
        "Conc1",
        "Asym",
        "M3Long",
        "M3Trans",
        "Alpha",
        "Dist",
        "class",
    ]
    assert list(range(10)) == workflow.NUM_COL_IDX
    assert workflow.TARGET_COL_IDX == [10]
    assert {"g", "h"} == workflow.ALLOWED_CLASSES
    assert workflow.SEED == 0
    assert workflow.MAGIC_ROWS == 19020
    assert example.MAGIC_ROWS == workflow.MAGIC_ROWS


def test_magic_info_has_null_header_and_the_table_fields(tmp_path: Path) -> None:
    info = workflow.magic_info(tmp_path / "magic04.data")
    assert info["name"] == "magic"
    assert info["task_type"] == "binclass"
    assert info["header"] is None
    assert info["column_names"] == workflow.COLUMN_NAMES
    assert info["num_col_idx"] == workflow.NUM_COL_IDX
    assert info["cat_col_idx"] == []
    assert info["target_col_idx"] == workflow.TARGET_COL_IDX
    assert info["file_type"] == "csv"
    assert info["data_path"] == str(tmp_path / "magic04.data")
    assert info["val_path"] is None
    assert info["test_path"] is None


# Profiles and CLI validation


def test_default_budget_is_the_smoke_profile() -> None:
    args = example.build_parser().parse_args([])
    assert (args.epochs, args.samples, args.checkpoint_every, args.score) == (2, 128, None, "none")
    assert example.RunPlan().label == "smoke"


def test_verification_profile_flags_produce_verification_label() -> None:
    args = example.build_parser().parse_args(["--epochs", "200", "--checkpoint-every", "50"])
    plan = example.RunPlan(epochs=args.epochs, samples=args.samples, checkpoint_every=args.checkpoint_every)
    assert plan.label == "verification"


@pytest.mark.parametrize(
    "argv",
    [["--epochs", "0"], ["--samples", "0"], ["--checkpoint-every", "0"], ["--score", "wandb"]],
)
def test_invalid_budget_exits_with_usage_error(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        example.main(argv)
    assert exc.value.code == 2


def test_run_plan_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="epochs"):
        example.RunPlan(epochs=0)
    with pytest.raises(ValueError, match="checkpoint"):
        example.RunPlan(checkpoint_every=0)


# Determinism


def test_seed_everything_enables_strict_deterministic_algorithms() -> None:
    algorithms = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = torch.backends.cudnn.deterministic
    try:
        workflow.seed_everything(0)
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        assert torch.backends.cudnn.deterministic
    finally:
        torch.use_deterministic_algorithms(algorithms, warn_only=warn_only)
        torch.backends.cudnn.deterministic = cudnn


# Epoch records


def _epoch_record(epoch: int, value: float = 1.0) -> dict:
    row = {"epoch": epoch}
    row.update(dict.fromkeys(example.LOSS_KEYS, value))
    return row


def test_epoch_records_must_be_complete_ordered_and_finite() -> None:
    records = [_epoch_record(1), {"training_time": 1.0}, _epoch_record(2)]
    assert len(example.check_epoch_records(records, 2)) == 2

    with pytest.raises(RuntimeError, match="expected epoch records"):
        example.check_epoch_records([_epoch_record(1)], 2)
    with pytest.raises(RuntimeError, match="expected epoch records"):
        example.check_epoch_records([_epoch_record(1), _epoch_record(1)], 2)

    nonfinite = _epoch_record(2)
    nonfinite["ema_loss/total_loss"] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        example.check_epoch_records([_epoch_record(1), nonfinite], 2)

    missing = _epoch_record(2)
    del missing["loss/c_loss"]
    with pytest.raises(RuntimeError, match="missing"):
        example.check_epoch_records([_epoch_record(1), missing], 2)


# Block-best checkpoint selection


def _rows(raw: list[float], ema: list[float]) -> list[dict]:
    rows = []
    for index, (raw_loss, ema_loss) in enumerate(zip(raw, ema, strict=True), start=1):
        row = _epoch_record(index)
        row["loss/total_loss"] = raw_loss
        row["ema_loss/total_loss"] = ema_loss
        rows.append(row)
    return rows


def _drive(selector: example.BlockBestSelector, rows: list[dict]) -> tuple[list, list]:
    captured: list[tuple[int, str]] = []

    def capture(epoch: int):
        def inner(role: str):
            captured.append((epoch, role))
            return (epoch, role)

        return inner

    closed = []
    for row in rows:
        losses = {"raw": row["loss/total_loss"], "ema": row["ema_loss/total_loss"]}
        closed += selector.observe(row["epoch"], losses, capture(row["epoch"]))
    return closed, captured


def test_block_best_selector_matches_brute_force_reference() -> None:
    raw = [2.0, 1.5, 1.7, 1.9, 1.2, 1.8, 1.6]
    ema = [1.9, 1.1, 1.3, 1.4, 1.5, 1.0, 1.2]
    rows = _rows(raw, ema)
    closed, captured = _drive(example.BlockBestSelector(3, 7), rows)

    got = [(s.role, s.block_start, s.block_end, s.selected_epoch, s.loss) for s in closed]
    assert got == example.expected_selections(rows, 3, 7)
    # Blocks 1-3, 4-6, and the trailing partial block 7 are all saved.
    assert sorted({(s.block_start, s.block_end) for s in closed}) == [(1, 3), (4, 6), (7, 7)]
    # Capture happens only on improvement, not every epoch for both roles.
    assert len(captured) < 2 * len(rows)


def test_block_best_ties_keep_the_earlier_epoch() -> None:
    raw = [1.0, 2.0, 1.0, 3.0, 3.0, 3.0, 3.0]
    ema = [1.0, 2.0, 1.0, 3.0, 3.0, 3.0, 3.0]
    closed, _ = _drive(example.BlockBestSelector(3, 7), _rows(raw, ema))
    selected = {(s.role, s.block_start): s.selected_epoch for s in closed}
    assert selected[("raw", 1)] == 1
    assert selected[("ema", 1)] == 1
    assert selected[("raw", 4)] == 4
    assert selected[("raw", 7)] == 7


def test_checkpoint_index_must_match_the_epoch_records() -> None:
    rows = _rows([2.0, 1.5, 1.7, 1.9, 1.2, 1.8], [1.9, 1.1, 1.3, 1.4, 1.5, 1.0])
    entries = [
        {"role": role, "block_start": start, "block_end": end, "selected_epoch": epoch, "loss": loss}
        for role, start, end, epoch, loss in example.expected_selections(rows, 3, 6)
    ]
    example.verify_checkpoints(rows, entries, 3, 6)

    entries[0]["selected_epoch"] = 3
    with pytest.raises(RuntimeError, match="does not match"):
        example.verify_checkpoints(rows, entries, 3, 6)


def test_selector_refuses_non_finite_losses() -> None:
    selector = example.BlockBestSelector(3, 3)
    with pytest.raises(RuntimeError, match="non-finite"):
        selector.observe(1, {"raw": float("nan"), "ema": 1.0}, lambda role: role)


# Bundles


def _toy_diffusion() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        _denoise_fn=torch.nn.Linear(3, 2),
        num_schedule=torch.nn.Linear(2, 2),
        cat_schedule=torch.nn.Linear(2, 2),
    )


def _capture(diffusion: types.SimpleNamespace) -> dict:
    return workflow.capture_bundle(diffusion._denoise_fn, diffusion.num_schedule, diffusion.cat_schedule)


def test_bundle_round_trip_restores_denoiser_and_both_schedules(tmp_path: Path) -> None:
    source = _toy_diffusion()
    path = tmp_path / "bundle.pt"
    workflow.save_bundle(path, _capture(source))

    target = _toy_diffusion()
    assert not torch.equal(target._denoise_fn.weight, source._denoise_fn.weight)
    workflow.load_bundle(target, path, torch.device("cpu"))
    pairs = (
        (target._denoise_fn, source._denoise_fn),
        (target.num_schedule, source.num_schedule),
        (target.cat_schedule, source.cat_schedule),
    )
    for live, reference in pairs:
        for key, value in reference.state_dict().items():
            assert torch.equal(live.state_dict()[key], value)


def test_non_finite_bundle_is_refused_before_writing(tmp_path: Path) -> None:
    bundle = _capture(_toy_diffusion())
    bundle["num_schedule"]["weight"][0, 0] = float("nan")
    path = tmp_path / "bad.pt"
    with pytest.raises(RuntimeError, match="non-finite"):
        workflow.save_bundle(path, bundle)
    assert not path.exists()


def test_bundle_must_have_all_three_parts() -> None:
    with pytest.raises(RuntimeError, match="do not match"):
        workflow.assert_finite_bundle({"denoise_fn": {}})


# Invalid latents


class _FakeDiffusion:
    def __init__(self, sample: torch.Tensor) -> None:
        self._sample = sample

    def sample_all(self, num_samples: int, batch_size: int, keep_nan_samples: bool = True) -> torch.Tensor:
        return self._sample.clone()


class _FakeTrainer:
    def __init__(self, diffusion: _FakeDiffusion) -> None:
        self.diffusion = diffusion
        self.inverse_called = False

    def sample_synthetic(self, num_samples: int, keep_nan_samples: bool = True, ema: bool = False) -> pd.DataFrame:
        latents = self.diffusion.sample_all(num_samples, 8, keep_nan_samples=keep_nan_samples)
        self.inverse_called = True  # stands in for the inverse transform
        return pd.DataFrame(latents.numpy())


def test_reject_invalid_latents_flags_nonfinite_rows_only() -> None:
    workflow.reject_invalid_latents(torch.tensor([[1.0, 0.0], [0.0, 0.0]]))  # all-zero row is valid
    with pytest.raises(workflow.InvalidLatentSamplesError, match=r"\[1\]"):
        workflow.reject_invalid_latents(torch.tensor([[1.0, 0.0], [float("nan"), 0.0]]))


def test_sampling_rejects_invalid_latents_before_inverse_transform() -> None:
    trainer = _FakeTrainer(_FakeDiffusion(torch.tensor([[0.5, 0.5], [float("nan"), 1.0]])))
    with pytest.raises(workflow.InvalidLatentSamplesError):
        workflow.sample_rejecting_invalid(trainer, 2)
    assert trainer.inverse_called is False


def test_sampling_passes_finite_latents_to_inverse_transform() -> None:
    trainer = _FakeTrainer(_FakeDiffusion(torch.tensor([[0.5, 0.5], [0.1, 1.0]])))
    out = workflow.sample_rejecting_invalid(trainer, 2)
    assert trainer.inverse_called is True
    assert len(out) == 2


# Sample frame and download


def test_sample_frame_checks_columns_rows_nan_and_classes() -> None:
    frame = pd.DataFrame(np.zeros((2, 11)), columns=workflow.COLUMN_NAMES)
    frame["class"] = ["g", "h"]
    workflow.assert_sample_frame(frame, 2)

    with pytest.raises(RuntimeError, match="expected 3 sample rows"):
        workflow.assert_sample_frame(frame, 3)
    bad_class = frame.copy()
    bad_class.loc[0, "class"] = "x"
    with pytest.raises(RuntimeError, match="unexpected class"):
        workflow.assert_sample_frame(bad_class, 2)


def test_fetch_reuses_existing_extract_without_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "magic04.data").write_text("1,2\n")

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("network used")

    monkeypatch.setattr(urllib.request, "urlretrieve", no_network)
    assert workflow.fetch_magic(tmp_path).resolve() == (tmp_path / "magic04.data").resolve()


def test_align_tables_takes_the_seeded_real_subset_and_leading_synthetic_rows() -> None:
    real = pd.DataFrame({"row": list(range(6))})
    synthetic = pd.DataFrame({"row": [100, 101]})
    aligned_real, aligned_synthetic = workflow.align_tables(real, synthetic)
    # count = min(6, 2) = 2. Pandas sample(n=2, random_state=0) selects rows 5 and 2 (seed 1 selects 2 and 1).
    assert aligned_real["row"].tolist() == [5, 2]
    assert aligned_synthetic["row"].tolist() == [100, 101]


# Output directories


def test_existing_nonempty_run_directory_is_refused_and_kept(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    keep = run / "keep.txt"
    keep.write_text("x")
    with pytest.raises(FileExistsError):
        example.claim_empty_dir(run)
    assert keep.read_text() == "x"


def test_empty_run_directory_is_claimed(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    assert example.claim_empty_dir(tmp_path / "empty").is_dir()
    assert example.claim_empty_dir(tmp_path / "new" / "deeper").is_dir()


def test_default_run_directories_are_under_ignored_data_and_results_trees() -> None:
    work, output = example.resolve_run_dirs("probe-run", None, None)
    assert work == (example.EXAMPLE_DIR / "data" / "probe-run").resolve()
    assert output == (example.EXAMPLE_DIR / "results" / "probe-run").resolve()


def test_protected_magic_tree_is_refused(tmp_path: Path) -> None:
    with pytest.raises(example.ProtectedPathError):
        example.resolve_run_dirs("x", example.PROTECTED_ROOT / "run1", tmp_path / "out")
    with pytest.raises(example.ProtectedPathError):
        example.resolve_run_dirs("x", tmp_path / "work", example.PROTECTED_ROOT)


def test_run_name_must_be_a_plain_directory_name() -> None:
    with pytest.raises(ValueError, match="plain directory name"):
        example.resolve_run_dirs("../escape", None, None)


# Effective configuration


def test_run_overrides_record_the_actual_budget_without_mutating_input() -> None:
    raw = load_config(str(workflow.SHIPPED_CONFIG))
    assert raw["train"]["main"]["steps"] == 8000

    config = example.apply_run_overrides(raw, example.RunPlan(epochs=200, checkpoint_every=50))
    assert config["train"]["main"]["steps"] == 200
    assert config["train"]["main"]["check_val_every"] == 201
    assert raw["train"]["main"]["steps"] == 8000


def test_model_overrides_set_dimensions_and_per_column_schedules() -> None:
    dataset = types.SimpleNamespace(d_numerical=10, categories=np.array([2]))
    config = workflow.configure_model(load_config(str(workflow.SHIPPED_CONFIG)), dataset)
    assert config["unimodmlp_params"]["d_numerical"] == 10
    assert config["unimodmlp_params"]["categories"] == [3]
    assert config["diffusion_params"]["scheduler"] == "power_mean_per_column"
    assert config["diffusion_params"]["cat_scheduler"] == "log_linear_per_column"


# Static pins on the example sources


def _example_python_files() -> list[Path]:
    return sorted(EXAMPLE_ROOT.rglob("*.py"))


def test_example_files_import_no_pytest_tests_or_wandb() -> None:
    for path in _example_python_files():
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                assert name.split(".")[0] not in FORBIDDEN_IMPORT_ROOTS, f"{path.name} imports {name}"


# Fresh-process import origins


def test_importing_the_example_leaves_sys_path_and_vendored_modules_alone() -> None:
    result = _run_python(
        """
        import sys
        before = list(sys.path)
        import examples.tabdiff.magic.train  # noqa
        assert sys.path == before, "sys.path changed on import"
        loaded = [name for name in ("tabdiff", "src", "utils_train", "process_dataset") if name in sys.modules]
        assert loaded == [], loaded
        assert "wandb" not in sys.modules
        print("OK")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_activation_loads_vendored_modules_from_the_package_directory() -> None:
    result = _run_python(
        """
        import sys
        from pathlib import Path
        from midst_toolkit.models.tabdiff import workflow
        workflow.activate_package_imports()
        for name in ("tabdiff", "src", "utils_train", "process_dataset"):
            module = sys.modules[name]
            file = getattr(module, "__file__", None)
            locations = [Path(file).resolve()] if file else [Path(p).resolve() for p in module.__path__]
            assert all(workflow.PACKAGE_DIR in location.parents for location in locations), (name, locations)
        assert "wandb" not in sys.modules
        print("OK")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_activation_refuses_a_vendored_module_cached_from_elsewhere() -> None:
    result = _run_python(
        """
        import sys, types
        fake = types.ModuleType("tabdiff")
        fake.__file__ = "/nonexistent/elsewhere/tabdiff/__init__.py"
        sys.modules["tabdiff"] = fake
        from midst_toolkit.models.tabdiff import workflow
        try:
            workflow.activate_package_imports()
        except RuntimeError as error:
            print("REFUSED", error)
        else:
            raise SystemExit("cached module was not refused")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "REFUSED" in result.stdout


def test_module_entrypoint_resolves_the_namespace_subpackage() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "examples.tabdiff.magic.train", "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout
