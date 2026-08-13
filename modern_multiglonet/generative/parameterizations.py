from __future__ import annotations

from dataclasses import dataclass

import torch

from modern_multiglonet.core.stack import OpticalStack


@dataclass
class ContinuousIndexParameterization:
    """Maps unconstrained network outputs to a physical continuous-index stack."""

    min_thickness_um: float
    max_thickness_um: float
    min_index: float
    max_index: float

    def __call__(self, thickness_raw: torch.Tensor, index_raw: torch.Tensor) -> OpticalStack:
        thickness = self.min_thickness_um + torch.sigmoid(thickness_raw) * (
            self.max_thickness_um - self.min_thickness_um
        )
        refractive_index = self.min_index + torch.sigmoid(index_raw) * (
            self.max_index - self.min_index
        )
        return OpticalStack(
            thickness_um=thickness,
            refractive_index=refractive_index,
        )

