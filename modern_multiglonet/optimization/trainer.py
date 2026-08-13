from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from modern_multiglonet.core.conditions import OpticalCondition
from modern_multiglonet.core.response import OpticalResponse
from modern_multiglonet.core.stack import OpticalStack
from modern_multiglonet.core.targets import TargetSet
from modern_multiglonet.physics.tmm import TransferMatrixSolver


class Objective(Protocol):
    def __call__(
        self,
        response: OpticalResponse,
        targets: TargetSet,
        stack: OpticalStack | None = None,
    ) -> torch.Tensor:
        ...


@dataclass
class GenerationTrainer:
    """Coordinates generator, physics solver, objective, and optimizer."""

    generator: torch.nn.Module
    solver: TransferMatrixSolver
    conditions: list[OpticalCondition]
    targets: TargetSet
    objective: Objective
    optimizer: torch.optim.Optimizer
    batch_size: int
    noise_dim: int
    device: torch.device | str = "cpu"

    def sample_noise(self) -> torch.Tensor:
        return torch.randn(self.batch_size, self.noise_dim, device=self.device)

    def step(self) -> float:
        self.generator.train()
        self.optimizer.zero_grad(set_to_none=True)

        stack = self.generator(self.sample_noise())
        response = self.solver.solve(stack, self.conditions)
        loss = self.objective(response, self.targets, stack)

        loss.backward()
        self.optimizer.step()
        return float(loss.detach().cpu())

    def fit(self, steps: int) -> list[float]:
        return [self.step() for _ in range(steps)]

