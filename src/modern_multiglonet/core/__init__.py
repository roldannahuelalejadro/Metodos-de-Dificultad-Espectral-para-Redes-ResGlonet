"""Neutral contracts shared by generators, physics solvers, and trainers."""

from modern_multiglonet.core.conditions import OpticalCondition
from modern_multiglonet.core.response import OpticalResponse
from modern_multiglonet.core.stack import OpticalStack
from modern_multiglonet.core.targets import OpticalTarget, TargetSet

__all__ = [
    "OpticalCondition",
    "OpticalResponse",
    "OpticalStack",
    "OpticalTarget",
    "TargetSet",
]

