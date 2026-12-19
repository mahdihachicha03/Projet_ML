from __future__ import annotations

import torch
from torch import nn


class VectorPolicy(nn.Module):
    def __init__(self, obs_shape: tuple[int, ...], action_dim: int = 6):
        super().__init__()
        input_dim = 1
        for dim in obs_shape:
            input_dim *= dim
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.10),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.10),
            nn.Linear(256, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


class GridPolicy(nn.Module):
    """CNN for channels-last (width, height, channels) Overcooked observations."""
    def __init__(self, obs_shape: tuple[int, ...], action_dim: int = 6):
        super().__init__()
        if len(obs_shape) != 3:
            raise ValueError(f"GridPolicy expects a 3-D observation, got {obs_shape}")
        channels = obs_shape[-1]
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(96 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.10),
            nn.Linear(256, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if x.ndim != 4:
            raise ValueError(f"Expected batch of grid observations [B,W,H,C], got {tuple(x.shape)}")
        x = x.permute(0, 3, 1, 2).contiguous()
        return self.head(self.encoder(x))


def build_policy(obs_shape: tuple[int, ...], action_dim: int = 6) -> tuple[nn.Module, str]:
    if len(obs_shape) == 1:
        return VectorPolicy(obs_shape, action_dim), "mlp"
    if len(obs_shape) == 3:
        return GridPolicy(obs_shape, action_dim), "cnn"
    raise ValueError(
        f"Unsupported observation shape {obs_shape}. Expected a feature vector (D,) or grid (W,H,C)."
    )
