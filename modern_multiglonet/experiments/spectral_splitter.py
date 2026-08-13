from __future__ import annotations

import math

import torch

from modern_multiglonet.core.conditions import OpticalCondition
from modern_multiglonet.core.targets import OpticalTarget, TargetSet
from modern_multiglonet.generative.generators import MLPStackGenerator, ResGLOnetStackGenerator
from modern_multiglonet.generative.parameterizations import ContinuousIndexParameterization
from modern_multiglonet.optimization.losses import ExponentialMeritLoss
from modern_multiglonet.optimization.trainer import GenerationTrainer
from modern_multiglonet.physics.tmm import TransferMatrixSolver


def build_experiment(
    seed: int = 0,
    batch_size: int = 128,
    device: str = "cpu",
    generator_type: str = "resglonet",
) -> GenerationTrainer:
    """Builds a minimal reflection/transmission spectral splitter experiment."""

    torch.manual_seed(seed)
    dtype = torch.float32
    wavelength_um = torch.linspace(0.38, 0.75, 160, device=device, dtype=dtype)
    theta_rad = torch.tensor([math.radians(45.0)], device=device, dtype=dtype)

    conditions = [
        OpticalCondition(
            name="front_45deg_te",
            wavelength_um=wavelength_um,
            theta_rad=theta_rad,
            n_in=1.2,
            n_out=1.0,
            polarization="TE",
        ).to(device=device, dtype=dtype),
        OpticalCondition(
            name="back_45deg_te",
            wavelength_um=wavelength_um,
            theta_rad=theta_rad,
            n_in=1.0,
            n_out=1.2,
            polarization="TE",
        ).to(device=device, dtype=dtype),
    ]

    front_transmission = torch.zeros(1, wavelength_um.numel(), 1, 1, device=device, dtype=dtype)
    front_reflection = torch.zeros_like(front_transmission)
    split_idx = wavelength_um.numel() // 2
    front_transmission[:, :split_idx] = 1.0
    front_reflection[:, split_idx:] = 1.0

    back_transmission = torch.zeros_like(front_transmission)
    back_reflection = torch.zeros_like(front_reflection)
    back_transmission[:, : split_idx // 2] = 1.0
    back_reflection[:, split_idx // 2 :] = 1.0

    targets = TargetSet.from_list(
        [
            OpticalTarget(
                condition_name="front_45deg_te",
                reflection=front_reflection,
                transmission=front_transmission,
            ),
            OpticalTarget(
                condition_name="back_45deg_te",
                reflection=back_reflection,
                transmission=back_transmission,
            ),
        ]
    ).to(device=device, dtype=dtype)

    parameterization = ContinuousIndexParameterization(
        min_thickness_um=0.005,
        max_thickness_um=0.2,
        min_index=1.0,
        max_index=2.6,
    )
    noise_dim = 24
    normalized_generator_type = generator_type.lower()
    if normalized_generator_type == "mlp":
        generator = MLPStackGenerator(
            noise_dim=noise_dim,
            num_layers=24,
            num_wavelengths=wavelength_um.numel(),
            parameterization=parameterization,
            hidden_dim=256,
            depth=3,
        ).to(device=device)
    elif normalized_generator_type in {"res", "resglonet", "resglonet_stack"}:
        generator = ResGLOnetStackGenerator(
            noise_dim=noise_dim,
            num_layers=24,
            num_wavelengths=wavelength_um.numel(),
            parameterization=parameterization,
            res_dim=256,
            res_layers=4,
            dropout=0.2,
        ).to(device=device)
    else:
        raise ValueError(f"Unsupported generator_type: {generator_type}")

    optimizer = torch.optim.AdamW(generator.parameters(), lr=3e-4, weight_decay=1e-4)

    return GenerationTrainer(
        generator=generator,
        solver=TransferMatrixSolver(),
        conditions=conditions,
        targets=targets,
        objective=ExponentialMeritLoss(sigma=0.05),
        optimizer=optimizer,
        batch_size=batch_size,
        noise_dim=noise_dim,
        device=device,
    )
