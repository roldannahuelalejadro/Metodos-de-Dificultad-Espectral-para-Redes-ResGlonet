"""Physics solvers and material models.

This package must not import from modern_multiglonet.generative.
"""

from modern_multiglonet.physics.materials import ConstantIndexMaterial, MaterialLibrary
from modern_multiglonet.physics.tmm import TransferMatrixSolver

__all__ = ["ConstantIndexMaterial", "MaterialLibrary", "TransferMatrixSolver"]

