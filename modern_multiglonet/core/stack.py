from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class OpticalStack:
    """Model-agnostic representation of a thin-film stack.

    This is the main boundary object between generative models and physics.
    Generators create it; solvers consume it.
    """

    thickness_um: torch.Tensor
    refractive_index: torch.Tensor | None = None
    material_logits: torch.Tensor | None = None
    material_ids: torch.Tensor | None = None

    def require_refractive_index(self) -> torch.Tensor:
        if self.refractive_index is None:
            raise ValueError("OpticalStack requires refractive_index for this solver.")
        return self.refractive_index

    @property
    def batch_size(self) -> int:
        return int(self.thickness_um.shape[0])

    @property
    def num_layers(self) -> int:
        return int(self.thickness_um.shape[1])

    def to(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> "OpticalStack":
        def move(value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            return value.to(device=device, dtype=dtype if value.is_floating_point() else None)

        return OpticalStack(
            thickness_um=move(self.thickness_um),
            refractive_index=move(self.refractive_index),
            material_logits=move(self.material_logits),
            material_ids=self.material_ids.to(device=device) if self.material_ids is not None else None,
        )

