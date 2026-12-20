from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from human_agent.model import build_policy

STAY_INDEX = 4


class RandomAgent:
    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        return int(self.rng.integers(6))


class StayAgent:
    name = "stay"

    def act(self, obs: np.ndarray) -> int:
        return STAY_INDEX


def load_actor(checkpoint_path: str | Path, device: str = "cpu") -> tuple[torch.nn.Module, dict]:
    """Load a BC policy or a PPO/MAPPO actor; both use the same checkpoint keys."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model, _ = build_policy(
        tuple(checkpoint["obs_shape"]),
        checkpoint["action_dim"],
        checkpoint.get("model_type"),
        **checkpoint.get("model_kwargs", {}),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint


class PolicyAgent:
    """Any saved policy network acting from its own padded observation."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        greedy: bool = False,
        device: str = "cpu",
        seed: int | None = None,
    ):
        self.model, self.checkpoint = load_actor(checkpoint_path, device)
        self.device = torch.device(device)
        self.greedy = greedy
        self.generator = torch.Generator().manual_seed(seed) if seed is not None else None
        self.name = f"{'greedy' if greedy else 'sample'}:{checkpoint_path}"

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> int:
        x = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(self.device)
        logits = self.model(x)
        if self.greedy:
            return int(logits.argmax(dim=-1).item())
        probs = torch.softmax(logits, dim=-1).cpu()
        return int(torch.multinomial(probs, 1, generator=self.generator).item())


def make_agent(spec: str, seed: int | None = None, device: str = "cpu"):
    """
    Agent specs:
      random | stay
      sample:PATH   policy checkpoint, actions sampled from its probabilities
      greedy:PATH   policy checkpoint, always the most likely action
    """
    if spec == "random":
        return RandomAgent(seed)
    if spec == "stay":
        return StayAgent()
    kind, sep, path = spec.partition(":")
    if sep and kind in ("sample", "greedy"):
        return PolicyAgent(path, greedy=(kind == "greedy"), device=device, seed=seed)
    raise ValueError(f"Unknown agent spec {spec!r}; use random, stay, sample:PATH or greedy:PATH")
