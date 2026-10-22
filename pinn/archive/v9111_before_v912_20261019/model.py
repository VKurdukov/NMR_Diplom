from __future__ import annotations

import torch
from torch import nn
from .config import TrainingConfig


class DistributionNet(nn.Module):
    """Plain positive coordinate MLP: no Fourier encoding or Gaussian basis."""

    def __init__(self, hidden: int = TrainingConfig.hidden, depth: int = TrainingConfig.depth,
                 activation: str = TrainingConfig.activation,
                 output: str = TrainingConfig.output) -> None:
        super().__init__()
        if hidden < 1 or depth < 1:
            raise ValueError("hidden and depth must be positive")
        if activation not in ("tanh", "silu"):
            raise ValueError("activation must be tanh or silu")
        if output not in ("softplus", "exp"):
            raise ValueError("output must be softplus or exp")
        self.output = output
        nonlinearity = nn.Tanh if activation == "tanh" else nn.SiLU
        layers: list[nn.Module] = []
        for index in range(depth):
            layers.extend([nn.Linear(1 if index == 0 else hidden, hidden), nonlinearity()])
        layers.append(nn.Linear(hidden, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, coordinate: torch.Tensor) -> torch.Tensor:
        if self.output == "exp":
            # ONE MLP, not Gaussian components. A common reference is independent
            # of the evaluation batch, so grid/dense/collocation normalizations
            # agree. The normalization cancels this offset. The clamp is only a
            # numerical dynamic-range guard, not a learned width or local weight.
            reference = self.network(coordinate.new_zeros((1, 1))).reshape(())
            log_ratio = self.network(coordinate).squeeze(-1) - reference
            return torch.exp(log_ratio.clamp(-60., 60.))
        return torch.nn.functional.softplus(self.network(coordinate).squeeze(-1)) + 1e-12
