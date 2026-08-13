from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class OpticalTarget:
    """Desired optical response for one condition."""

    condition_name: str
    reflection: torch.Tensor | None = None
    transmission: torch.Tensor | None = None

    def to(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> "OpticalTarget":
        return OpticalTarget(
            condition_name=self.condition_name,
            reflection=self.reflection.to(device=device, dtype=dtype) if self.reflection is not None else None,
            transmission=self.transmission.to(device=device, dtype=dtype) if self.transmission is not None else None,
        )


@dataclass
class TargetSet:
    """Collection of targets keyed by condition name."""

    targets: dict[str, OpticalTarget]

    @classmethod
    def from_list(cls, targets: list[OpticalTarget]) -> "TargetSet":
        return cls({target.condition_name: target for target in targets})

    def to(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> "TargetSet":
        return TargetSet(
            {name: target.to(device=device, dtype=dtype) for name, target in self.targets.items()}
        )

