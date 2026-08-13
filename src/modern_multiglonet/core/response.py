from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class OpticalResponse:
    """Reflection and transmission tensors keyed by condition name.

    Each tensor follows the shape:

        batch x wavelength x angle x polarization
    """

    reflection: dict[str, torch.Tensor]
    transmission: dict[str, torch.Tensor]

    def condition_names(self) -> list[str]:
        return sorted(set(self.reflection) | set(self.transmission))

