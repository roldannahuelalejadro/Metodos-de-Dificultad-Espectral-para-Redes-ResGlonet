"""Generative models and stack parameterizations.

This package must not import from modern_multiglonet.physics.
"""

from modern_multiglonet.generative.generators import MLPStackGenerator, ResGLOnetBlock, ResGLOnetStackGenerator
from modern_multiglonet.generative.parameterizations import ContinuousIndexParameterization

__all__ = [
    "ContinuousIndexParameterization",
    "MLPStackGenerator",
    "ResGLOnetBlock",
    "ResGLOnetStackGenerator",
]
