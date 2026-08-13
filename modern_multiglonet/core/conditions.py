from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class OpticalCondition:
    """One optical evaluation condition for a stack.

    The condition is intentionally independent from the generative model.
    Wavelengths are stored in micrometers and angles in radians.
    """

    name: str
    wavelength_um: torch.Tensor
    theta_rad: torch.Tensor
    n_in: float | torch.Tensor = 1.0
    n_out: float | torch.Tensor = 1.0
    polarization: str = "TE"

    def to(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> "OpticalCondition":
        return OpticalCondition(
            name=self.name,
            wavelength_um=self.wavelength_um.to(device=device, dtype=dtype),
            theta_rad=self.theta_rad.to(device=device, dtype=dtype),
            n_in=torch.as_tensor(self.n_in, device=device, dtype=dtype),
            n_out=torch.as_tensor(self.n_out, device=device, dtype=dtype),
            polarization=self.polarization,
        )

