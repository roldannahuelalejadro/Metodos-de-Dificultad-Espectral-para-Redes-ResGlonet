from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ConstantIndexMaterial:
    """Simple material with wavelength-independent refractive index."""

    name: str
    n: float

    def refractive_index(self, wavelength_um: torch.Tensor) -> torch.Tensor:
        return torch.full_like(wavelength_um, float(self.n))


@dataclass
class MaterialLibrary:
    """Small in-Python material registry for early experiments.

    Real dispersive tables can later be represented by another material class
    without changing the physics or generative interfaces.
    """

    materials: dict[str, ConstantIndexMaterial]

    def refractive_indices(self, names: list[str], wavelength_um: torch.Tensor) -> torch.Tensor:
        values = [self.materials[name].refractive_index(wavelength_um) for name in names]
        return torch.stack(values, dim=0)


def default_library() -> MaterialLibrary:
    return MaterialLibrary(
        {
            "air": ConstantIndexMaterial("air", 1.0),
            "sio2": ConstantIndexMaterial("sio2", 1.45),
            "al2o3": ConstantIndexMaterial("al2o3", 1.76),
            "tio2": ConstantIndexMaterial("tio2", 2.35),
        }
    )

