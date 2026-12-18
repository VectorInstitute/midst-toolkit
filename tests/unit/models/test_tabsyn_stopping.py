"""Exercise the actual diffusion stopping threshold with a constant-loss model."""

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from midst_toolkit.models.tabsyn.pipeline import TabSyn


class Plateau(torch.nn.Module):
    """Count forward passes in the checkpoint while returning a constant loss."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the same loss each epoch."""
        self.steps.add_(1)
        return x * self.weight * 0 + 1


@pytest.mark.parametrize("early_stopping, expected_epochs", [(True, 501), (False, 503)])
def test_diffusion_plateau(tmp_path: Path, early_stopping: bool, expected_epochs: int) -> None:
    """Defaults stop after 500 misses. Full training preserves the best and last states."""
    loader = DataLoader(torch.ones(1, 1))
    model = TabSyn(loader, torch.empty(0), torch.empty(0), 1, [], device=torch.device("cpu"))
    model.diffusion_model = Plateau()
    model.dif_optimizer = torch.optim.SGD(model.diffusion_model.parameters(), lr=0.01)
    model.dif_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(model.dif_optimizer)
    if early_stopping:
        model.train_diffusion(loader, 503, tmp_path)
    else:
        model.train_diffusion(loader, 503, tmp_path, early_stopping=False)
    assert model.dif_scheduler.last_epoch == expected_epochs
    assert torch.load(tmp_path / "model.pt", weights_only=True)["steps"].item() == 1
    final = tmp_path / "model_final.pt"
    if early_stopping:
        assert not final.exists()
    else:
        assert torch.load(final, weights_only=True)["steps"].item() == 503
