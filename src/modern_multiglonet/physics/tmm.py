from __future__ import annotations

import math

import torch

from modern_multiglonet.core.conditions import OpticalCondition
from modern_multiglonet.core.response import OpticalResponse
from modern_multiglonet.core.stack import OpticalStack


class TransferMatrixSolver:
    """Differentiable transfer-matrix solver using native torch complex tensors."""

    def solve(
        self,
        stack: OpticalStack,
        conditions: list[OpticalCondition],
    ) -> OpticalResponse:
        reflection: dict[str, torch.Tensor] = {}
        transmission: dict[str, torch.Tensor] = {}

        for condition in conditions:
            r, t = self.solve_condition(stack, condition)
            reflection[condition.name] = r
            transmission[condition.name] = t

        return OpticalResponse(reflection=reflection, transmission=transmission)

    def solve_condition(
        self,
        stack: OpticalStack,
        condition: OpticalCondition,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        thickness = stack.thickness_um
        n_layers = stack.require_refractive_index()
        if n_layers.ndim == 2:
            n_layers = n_layers.unsqueeze(-1)

        dtype = thickness.dtype
        device = thickness.device
        cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128

        wavelength = condition.wavelength_um.to(device=device, dtype=dtype)
        theta = condition.theta_rad.to(device=device, dtype=dtype)
        n_in = torch.as_tensor(condition.n_in, device=device, dtype=dtype)
        n_out = torch.as_tensor(condition.n_out, device=device, dtype=dtype)

        k0 = (2.0 * math.pi / wavelength).view(1, -1, 1, 1).to(cdtype)
        theta = theta.view(1, 1, -1, 1).to(cdtype)
        n_in = n_in.view(1, -1, 1, 1).to(cdtype)
        n_out = n_out.view(1, -1, 1, 1).to(cdtype)

        ky = k0 * n_in * torch.sin(theta)
        matrix = self._identity(
            batch=thickness.shape[0],
            freq=wavelength.shape[0],
            angle=condition.theta_rad.numel(),
            pol_count=self._pol_count(condition.polarization),
            device=device,
            dtype=cdtype,
        )

        for layer_idx in range(thickness.shape[1]):
            layer = self._layer_matrix(
                thickness_um=thickness[:, layer_idx].view(-1, 1, 1, 1).to(cdtype),
                refractive_index=n_layers[:, layer_idx, :].view(-1, wavelength.shape[0], 1, 1).to(cdtype),
                k0=k0,
                ky=ky,
                polarization=condition.polarization,
            )
            matrix = torch.matmul(matrix, layer)

        bottom = self._amplitude_to_field(n_in, k0, ky, condition.polarization)
        top = self._amplitude_to_field(n_out, k0, ky, condition.polarization)
        scattering = torch.matmul(torch.linalg.inv(top), torch.matmul(matrix, bottom))

        reflection = torch.abs(scattering[..., 1, 0] / scattering[..., 1, 1]).pow(2).real
        transmission = torch.abs(1.0 / scattering[..., 0, 0]).pow(2).real
        return reflection, transmission

    def _layer_matrix(
        self,
        thickness_um: torch.Tensor,
        refractive_index: torch.Tensor,
        k0: torch.Tensor,
        ky: torch.Tensor,
        polarization: str,
    ) -> torch.Tensor:
        kx = torch.sqrt(torch.pow(k0 * refractive_index, 2) - torch.pow(ky, 2))
        pol_multiplier = self._pol_multiplier(refractive_index, polarization)

        phase = kx * thickness_um
        cos_phase = torch.cos(phase)
        sin_phase = torch.sin(phase)
        zero = torch.zeros_like(cos_phase)
        imag = torch.complex(zero.real, torch.ones_like(zero.real))

        m11 = cos_phase
        m12 = imag * sin_phase * k0 / kx * pol_multiplier
        m21 = imag * sin_phase * kx / k0 / pol_multiplier
        m22 = cos_phase
        return torch.stack(
            (
                torch.stack((m11, m12), dim=-1),
                torch.stack((m21, m22), dim=-1),
            ),
            dim=-2,
        )

    def _amplitude_to_field(
        self,
        refractive_index: torch.Tensor,
        k0: torch.Tensor,
        ky: torch.Tensor,
        polarization: str,
    ) -> torch.Tensor:
        kx = torch.sqrt(torch.pow(k0 * refractive_index, 2) - torch.pow(ky, 2))
        pol_multiplier = self._pol_multiplier(refractive_index, polarization)
        one = torch.ones_like(kx * pol_multiplier)
        q = kx / k0 / pol_multiplier
        return torch.stack(
            (
                torch.stack((one, one), dim=-1),
                torch.stack((-q, q), dim=-1),
            ),
            dim=-2,
        )

    def _pol_multiplier(self, refractive_index: torch.Tensor, polarization: str) -> torch.Tensor:
        normalized = polarization.upper()
        tm = torch.ones_like(refractive_index)
        te = -torch.pow(refractive_index, 2)
        if normalized == "TM":
            return tm
        if normalized == "TE":
            return te
        if normalized == "BOTH":
            return torch.cat((tm, te), dim=-1)
        raise ValueError(f"Unsupported polarization: {polarization}")

    def _identity(
        self,
        batch: int,
        freq: int,
        angle: int,
        pol_count: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        eye = torch.eye(2, device=device, dtype=dtype)
        return eye.view(1, 1, 1, 1, 2, 2).repeat(batch, freq, angle, pol_count, 1, 1)

    def _pol_count(self, polarization: str) -> int:
        return 2 if polarization.upper() == "BOTH" else 1

