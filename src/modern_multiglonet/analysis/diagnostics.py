from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log, sqrt

import torch

from modern_multiglonet.core.response import OpticalResponse
from modern_multiglonet.core.stack import OpticalStack
from modern_multiglonet.core.targets import TargetSet
from modern_multiglonet.optimization.trainer import GenerationTrainer


@dataclass
class DiagnosticsReport:
    """Compact numeric report for a generated batch."""

    samples: int
    tolerance: float
    successes: int
    probability_hat: float
    wilson_low: float
    wilson_high: float
    attempts_for_95: int | None
    per_condition_mean_error: dict[str, float]
    max_condition_error_mean: float


def summarize_experiment(trainer: GenerationTrainer) -> list[str]:
    """Return a friendly, deterministic description of the current experiment."""

    generator = trainer.generator
    lines = [
        "Experiment summary",
        f"  generator: {generator.__class__.__name__}",
        f"  noise_dim: {trainer.noise_dim}",
        f"  batch_size: {trainer.batch_size}",
        f"  device: {trainer.device}",
        f"  conditions: {len(trainer.conditions)}",
    ]

    num_layers = getattr(generator, "num_layers", None)
    num_wavelengths = getattr(generator, "num_wavelengths", None)
    if num_layers is not None:
        lines.append(f"  layers: {num_layers}")
    if num_wavelengths is not None:
        lines.append(f"  wavelengths per stack index: {num_wavelengths}")

    for condition in trainer.conditions:
        lines.extend(
            [
                f"  condition {condition.name}:",
                f"    wavelengths: {condition.wavelength_um.numel()}",
                f"    lambda_um: [{float(condition.wavelength_um.min()):.4f}, "
                f"{float(condition.wavelength_um.max()):.4f}]",
                f"    angles: {condition.theta_rad.numel()}",
                f"    theta_rad: [{float(condition.theta_rad.min()):.4f}, "
                f"{float(condition.theta_rad.max()):.4f}]",
                f"    n_in: {float(torch.as_tensor(condition.n_in).flatten()[0]):.4f}",
                f"    n_out: {float(torch.as_tensor(condition.n_out).flatten()[0]):.4f}",
                f"    polarization: {condition.polarization}",
            ]
        )

    lines.append(f"  targets: {len(trainer.targets.targets)}")
    for name, target in trainer.targets.targets.items():
        channels = []
        if target.reflection is not None:
            channels.append(f"R{tuple(target.reflection.shape)}")
        if target.transmission is not None:
            channels.append(f"T{tuple(target.transmission.shape)}")
        lines.append(f"    {name}: {', '.join(channels)}")

    return lines


def estimate_joint_success_probability(
    trainer: GenerationTrainer,
    samples: int,
    tolerance: float,
) -> DiagnosticsReport:
    """Estimate P(candidate satisfies every objective within tolerance).

    A candidate is counted as successful when every condition has mean squared
    error <= tolerance. Under iid sampling, the probability of finding at least
    one successful candidate in K attempts is 1 - (1 - p)**K.
    """

    original_batch_size = trainer.batch_size
    trainer.batch_size = samples
    try:
        with torch.no_grad():
            stack = trainer.generator(trainer.sample_noise())
            response = trainer.solver.solve(stack, trainer.conditions)
            errors = candidate_errors(response, trainer.targets)
    finally:
        trainer.batch_size = original_batch_size

    error_matrix = torch.stack([values for values in errors.values()], dim=1)
    success_mask = torch.all(error_matrix <= tolerance, dim=1)
    successes = int(success_mask.sum().item())
    probability_hat = successes / samples
    wilson_low, wilson_high = wilson_interval(successes, samples)

    attempts_for_95 = None
    if wilson_low > 0.0:
        attempts_for_95 = ceil(log(1.0 - 0.95) / log(1.0 - wilson_low))

    return DiagnosticsReport(
        samples=samples,
        tolerance=tolerance,
        successes=successes,
        probability_hat=probability_hat,
        wilson_low=wilson_low,
        wilson_high=wilson_high,
        attempts_for_95=attempts_for_95,
        per_condition_mean_error={
            name: float(values.mean().detach().cpu()) for name, values in errors.items()
        },
        max_condition_error_mean=float(error_matrix.max(dim=1).values.mean().detach().cpu()),
    )


def gradient_compatibility(trainer: GenerationTrainer) -> dict[str, object]:
    """Compute local conflict diagnostics between condition gradients.

    Gradients are taken with respect to the physical stack variables, not the
    neural-network weights. This makes the report about local physical
    compatibility of objectives.
    """

    stack_seed = trainer.generator(torch.randn(1, trainer.noise_dim, device=trainer.device))
    thickness = stack_seed.thickness_um.detach().clone().requires_grad_(True)
    refractive_index = stack_seed.require_refractive_index().detach().clone().requires_grad_(True)
    stack = OpticalStack(thickness_um=thickness, refractive_index=refractive_index)
    response = trainer.solver.solve(stack, trainer.conditions)

    names: list[str] = []
    gradients: list[torch.Tensor] = []
    losses: dict[str, float] = {}

    for name, target in trainer.targets.targets.items():
        loss = condition_error(response, trainer.targets, name).mean()
        grad_thickness, grad_index = torch.autograd.grad(
            loss,
            (thickness, refractive_index),
            retain_graph=True,
            allow_unused=False,
        )
        names.append(name)
        gradients.append(torch.cat((grad_thickness.reshape(-1), grad_index.reshape(-1))))
        losses[name] = float(loss.detach().cpu())

    gradient_tensor = torch.stack(gradients, dim=0)
    norms = torch.linalg.vector_norm(gradient_tensor, dim=1).clamp_min(1e-12)
    cosine = gradient_tensor @ gradient_tensor.T / (norms[:, None] * norms[None, :])
    pairwise = cosine.detach().cpu()

    off_diag = pairwise[~torch.eye(len(names), dtype=torch.bool)]
    conflict_fraction = float((off_diag < 0).float().mean().item()) if off_diag.numel() else 0.0
    mean_pairwise_cosine = float(off_diag.mean().item()) if off_diag.numel() else 1.0
    min_pairwise_cosine = float(off_diag.min().item()) if off_diag.numel() else 1.0

    total_gradient = gradient_tensor.sum(dim=0)
    cancellation_ratio = float(
        torch.linalg.vector_norm(total_gradient).detach().cpu()
        / torch.sum(torch.linalg.vector_norm(gradient_tensor, dim=1)).detach().cpu().clamp_min(1e-12)
    )

    return {
        "names": names,
        "losses": losses,
        "norms": [float(value) for value in norms.detach().cpu()],
        "cosine_matrix": pairwise.tolist(),
        "conflict_fraction": conflict_fraction,
        "mean_pairwise_cosine": mean_pairwise_cosine,
        "min_pairwise_cosine": min_pairwise_cosine,
        "cancellation_ratio": cancellation_ratio,
    }


def candidate_errors(response: OpticalResponse, targets: TargetSet) -> dict[str, torch.Tensor]:
    errors: dict[str, torch.Tensor] = {}
    for name in targets.targets:
        errors[name] = condition_error(response, targets, name)
    return errors


def condition_error(response: OpticalResponse, targets: TargetSet, name: str) -> torch.Tensor:
    target = targets.targets[name]
    terms: list[torch.Tensor] = []
    if target.reflection is not None:
        terms.append(torch.mean(torch.square(response.reflection[name] - target.reflection), dim=(1, 2, 3)))
    if target.transmission is not None:
        terms.append(torch.mean(torch.square(response.transmission[name] - target.transmission), dim=(1, 2, 3)))
    if not terms:
        raise ValueError(f"Target {name} has no active response channel.")
    return torch.stack(terms, dim=0).sum(dim=0)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("total must be positive")
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    radius = z * sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return max(0.0, center - radius), min(1.0, center + radius)

