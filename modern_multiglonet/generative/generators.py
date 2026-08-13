from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from modern_multiglonet.core.stack import OpticalStack
from modern_multiglonet.generative.parameterizations import ContinuousIndexParameterization


class MLPStackGenerator(nn.Module):
    """Simple generator that maps noise to an OpticalStack."""

    def __init__(
        self,
        noise_dim: int,
        num_layers: int,
        num_wavelengths: int,
        parameterization: ContinuousIndexParameterization,
        hidden_dim: int = 256,
        depth: int = 3,
    ) -> None:
        super().__init__()
        self.noise_dim = noise_dim
        self.num_layers = num_layers
        self.num_wavelengths = num_wavelengths
        self.parameterization = parameterization

        layers: list[nn.Module] = []
        in_dim = noise_dim
        for _ in range(depth):
            layers.extend((nn.Linear(in_dim, hidden_dim), nn.SiLU()))
            in_dim = hidden_dim

        out_dim = num_layers + num_layers * num_wavelengths
        layers.append(nn.Linear(in_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, noise: torch.Tensor) -> OpticalStack:
        raw = self.net(noise)
        thickness_raw = raw[:, : self.num_layers]
        index_raw = raw[:, self.num_layers :].view(
            noise.shape[0],
            self.num_layers,
            self.num_wavelengths,
        )
        return self.parameterization(thickness_raw, index_raw)


class ResGLOnetBlock(nn.Module):
    """Fully-connected residual block used by the legacy ResGLOnet generator."""

    def __init__(self, dim: int, expansion: int = 2, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.negative_slope = negative_slope
        self.block = nn.Sequential(
            nn.Linear(dim, dim * expansion, bias=False),
            nn.BatchNorm1d(dim * expansion),
            nn.LeakyReLU(negative_slope),
            nn.Linear(dim * expansion, dim, bias=False),
            nn.BatchNorm1d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(self.block(x) + x, negative_slope=self.negative_slope)


class ResGLOnetStackGenerator(nn.Module):
    """ResGLOnet-style generator adapted to the modern continuous-index stack API.

    The old project generated thicknesses plus categorical material logits. The
    modern repo currently works with continuous refractive indices, so this
    class preserves the residual backbone shape while emitting the same raw
    thickness/index tensors consumed by ContinuousIndexParameterization.
    """

    def __init__(
        self,
        noise_dim: int,
        num_layers: int,
        num_wavelengths: int,
        parameterization: ContinuousIndexParameterization,
        res_dim: int = 256,
        res_layers: int = 4,
        dropout: float = 0.2,
        negative_slope: float = 0.2,
        thickness_hidden_dim: int = 16,
    ) -> None:
        super().__init__()
        self.noise_dim = noise_dim
        self.num_layers = num_layers
        self.num_wavelengths = num_wavelengths
        self.res_dim = res_dim
        self.res_layers = res_layers
        self.parameterization = parameterization

        self.init_block = nn.Sequential(
            nn.Linear(noise_dim, res_dim),
            nn.LeakyReLU(negative_slope),
            nn.Dropout(p=dropout),
        )
        self.res_blocks = nn.ModuleList(
            ResGLOnetBlock(res_dim, negative_slope=negative_slope) for _ in range(res_layers)
        )

        out_dim = num_layers + num_layers * num_wavelengths
        self.end_block = nn.Sequential(
            nn.Linear(res_dim, out_dim, bias=False),
            nn.BatchNorm1d(out_dim),
        )
        self.thickness_head = nn.Sequential(
            nn.Linear(num_layers, thickness_hidden_dim),
            nn.LeakyReLU(negative_slope),
            nn.BatchNorm1d(thickness_hidden_dim),
            nn.Linear(thickness_hidden_dim, num_layers),
        )

    def forward(self, noise: torch.Tensor) -> OpticalStack:
        net = self.init_block(noise)
        for block in self.res_blocks:
            net = block(net)
        net = self.end_block(net)

        net = net.view(-1, self.num_layers, self.num_wavelengths + 1)
        thickness_raw = self.thickness_head(net[:, :, 0])
        index_raw = net[:, :, 1:]
        return self.parameterization(thickness_raw, index_raw)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return human-readable groups for block-level Jacobian diagnostics."""

        groups: dict[str, list[nn.Parameter]] = {
            "init_block": list(self.init_block.parameters()),
            "end_block": list(self.end_block.parameters()),
            "thickness_head": list(self.thickness_head.parameters()),
        }
        for idx, block in enumerate(self.res_blocks):
            groups[f"res_block_{idx}"] = list(block.parameters())
        groups["all"] = [param for param in self.parameters() if param.requires_grad]
        return groups
