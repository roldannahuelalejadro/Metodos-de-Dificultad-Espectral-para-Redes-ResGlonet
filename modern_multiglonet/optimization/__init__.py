"""Training and objective code that connects generative models with physics."""

from modern_multiglonet.optimization.losses import ExponentialMeritLoss, SpectralMSELoss
from modern_multiglonet.optimization.trainer import GenerationTrainer

__all__ = ["ExponentialMeritLoss", "GenerationTrainer", "SpectralMSELoss"]

