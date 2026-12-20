from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .model import build_policy


class HumanImitationPartner:
    """Inference wrapper: encode one player's observation and return an environment Action."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        adapter: Any,
        device: str = "cpu",
        deterministic: bool = True,
        temperature: float = 1.0,
    ):
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.adapter = adapter
        self.device = torch.device(device)
        self.deterministic = deterministic
        self.temperature = temperature
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model, _ = build_policy(
            tuple(checkpoint["obs_shape"]),
            checkpoint["action_dim"],
            checkpoint.get("model_type"),
            **checkpoint.get("model_kwargs", {}),
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def act(self, state: Any, player_idx: int = 1):
        if player_idx not in (0, 1):
            raise ValueError("player_idx must be 0 or 1")
        obs = np.asarray(self.adapter.encode_state(state, player_idx), dtype=np.float32)
        x = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        logits = self.model(x) / self.temperature
        if self.deterministic:
            action_index = int(logits.argmax(dim=-1).item())
        else:
            probs = torch.softmax(logits, dim=-1)
            action_index = int(torch.multinomial(probs, num_samples=1).item())
        return self.adapter.index_to_action(action_index)
