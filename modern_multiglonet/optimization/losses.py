from __future__ import annotations

from dataclasses import dataclass

import torch

from modern_multiglonet.core.response import OpticalResponse
from modern_multiglonet.core.stack import OpticalStack
from modern_multiglonet.core.targets import TargetSet


@dataclass
class SpectralMSELoss:
    """Mean squared error over every available target channel."""

    reflection_weight: float = 1.0
    transmission_weight: float = 1.0

    def __call__(
        self,
        response: OpticalResponse,
        targets: TargetSet,
        stack: OpticalStack | None = None,
    ) -> torch.Tensor:
        del stack
        losses: list[torch.Tensor] = []
        for name, target in targets.targets.items():
            if target.reflection is not None:
                losses.append(
                    self.reflection_weight
                    * torch.mean(torch.square(response.reflection[name] - target.reflection))
                )
            if target.transmission is not None:
                losses.append(
                    self.transmission_weight
                    * torch.mean(torch.square(response.transmission[name] - target.transmission))
                )

        if not losses:
            raise ValueError("At least one reflection or transmission target is required.")
        return torch.stack(losses).sum()


@dataclass
class ExponentialMeritLoss:
    """GLOnet-style negative exponential merit objective."""

    sigma: float = 0.05
    reflection_weight: float = 1.0
    transmission_weight: float = 1.0

    def __call__(
        self,
        response: OpticalResponse,
        targets: TargetSet,
        stack: OpticalStack | None = None,
    ) -> torch.Tensor:
        del stack
        merits: list[torch.Tensor] = []
        for name, target in targets.targets.items():
            if target.reflection is not None:
                error = torch.mean(
                    torch.square(response.reflection[name] - target.reflection),
                    dim=(1, 2, 3),
                )
                merits.append(self.reflection_weight * torch.mean(torch.exp(-error / self.sigma)))
            if target.transmission is not None:
                error = torch.mean(
                    torch.square(response.transmission[name] - target.transmission),
                    dim=(1, 2, 3),
                )
                merits.append(self.transmission_weight * torch.mean(torch.exp(-error / self.sigma)))

        if not merits:
            raise ValueError("At least one reflection or transmission target is required.")
        return -torch.stack(merits).sum()

