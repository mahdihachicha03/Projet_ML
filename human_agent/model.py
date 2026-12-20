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
    def __init__(
        self,
        obs_shape: tuple[int, ...],
        action_dim: int = 6,
        channels: int = 64,
        hidden: int = 256,
    ):
        super().__init__()
        if len(obs_shape) != 3:
            raise ValueError(f"GridPolicy expects a 3-D observation, got {obs_shape}")
        in_channels = obs_shape[-1]
        last = channels * 3 // 2
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, last, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(last * 4 * 4, hidden), nn.ReLU(), nn.Dropout(0.10),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if x.ndim != 4:
            raise ValueError(f"Expected batch of grid observations [B,W,H,C], got {tuple(x.shape)}")
        x = x.permute(0, 3, 1, 2).contiguous()
        return self.head(self.encoder(x))


class AttentionPolicy(nn.Module):
    """Self-attention over grid cells: each (x, y) cell is a token holding its 26 features."""
    def __init__(
        self,
        obs_shape: tuple[int, ...],
        action_dim: int = 6,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
    ):
        super().__init__()
        if len(obs_shape) != 3:
            raise ValueError(f"AttentionPolicy expects a 3-D observation, got {obs_shape}")
        width, height, channels = obs_shape
        n_tokens = width * height
        self.embed = nn.Linear(channels, d_model)
        # Learned position embedding so the model knows where each cell is.
        self.position = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=2 * d_model, dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Sequential(
            nn.Linear(2 * d_model, 256), nn.ReLU(),
            nn.Linear(256, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if x.ndim != 4:
            raise ValueError(f"Expected batch of grid observations [B,W,H,C], got {tuple(x.shape)}")
        tokens = self.embed(x.flatten(1, 2)) + self.position
        h = self.encoder(tokens)
        # Mean-pool for the whole kitchen plus max-pool for the strongest single cell.
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.head(pooled)


def build_policy(
    obs_shape: tuple[int, ...],
    action_dim: int = 6,
    model_type: str | None = None,
    **model_kwargs,
) -> tuple[nn.Module, str]:
    """
    Build a policy network. model_type and model_kwargs come from a checkpoint;
    model_type None picks the network from the observation shape.
    """
    if model_type == "attention":
        return AttentionPolicy(obs_shape, action_dim, **model_kwargs), "attention"
    if model_type not in (None, "mlp", "cnn"):
        raise ValueError(f"Unknown model_type {model_type!r}")
    if len(obs_shape) == 1:
        return VectorPolicy(obs_shape, action_dim), "mlp"
    if len(obs_shape) == 3:
        return GridPolicy(obs_shape, action_dim, **model_kwargs), "cnn"
    raise ValueError(
        f"Unsupported observation shape {obs_shape}. Expected a feature vector (D,) or grid (W,H,C)."
    )
