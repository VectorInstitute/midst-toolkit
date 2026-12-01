"""Pin that the public model package is canonical vs temporary vendored re-exports."""

from __future__ import annotations

from pathlib import Path


def test_public_model_package_matches_vendored_reexports(tabdiff_dir: Path) -> None:
    """Characterization may still load tabdiff.*; model symbols must be the public classes."""
    from midst_toolkit.models.tabdiff import model as public
    from tabdiff.models import noise_schedule as vendored_noise
    from tabdiff.models import unified_ctime_diffusion as vendored_diffusion
    from tabdiff.modules import main_modules as vendored_modules

    assert public.Model is vendored_modules.Model
    assert public.UniModMLP is vendored_modules.UniModMLP
    assert public.UnifiedCtimeDiffusion is vendored_diffusion.UnifiedCtimeDiffusion
    assert public.PowerMeanNoise is vendored_noise.PowerMeanNoise
    assert public.Model.__module__.startswith("midst_toolkit.models.tabdiff.model")
    assert public.UnifiedCtimeDiffusion.__module__.startswith("midst_toolkit.models.tabdiff.model")
    assert public.PowerMeanNoise.__module__.startswith("midst_toolkit.models.tabdiff.model")
