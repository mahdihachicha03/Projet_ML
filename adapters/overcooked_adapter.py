from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Import helpers from the project package.
from human_agent.real_data import resolve_repo_src


class OvercookedAdapter:
    """
    Runtime adapter for HumanImitationPartner.

    Construct one adapter per layout, using the observation shape saved in the
    trained checkpoint. This ensures variable-sized kitchen maps are padded
    identically during training and inference.
    """

    def __init__(
        self,
        repo_src: str | Path,
        layout_name: str,
        observation_shape: tuple[int, int, int],
        horizon: int = 400,
    ):
        resolve_repo_src(repo_src)
        from overcooked_ai_py.mdp.actions import Action
        from overcooked_ai_py.mdp.overcooked_mdp import (
            OvercookedGridworld,
            OvercookedState,
        )

        self.Action = Action
        self.OvercookedState = OvercookedState
        self.layout_name = layout_name
        self.horizon = int(horizon)
        self.observation_shape = tuple(int(x) for x in observation_shape)
        self.mdp = OvercookedGridworld.from_layout_name(layout_name)

    def _deserialize_state(self, state: Any):
        if isinstance(state, str):
            state = json.loads(state)
        if isinstance(state, dict):
            return self.OvercookedState.from_dict(state)
        return state

    def encode_state(self, state: Any, player_idx: int) -> np.ndarray:
        if player_idx not in (0, 1):
            raise ValueError("player_idx must be 0 or 1")
        state_obj = self._deserialize_state(state)
        per_player = self.mdp.lossless_state_encoding(
            state_obj, horizon=self.horizon
        )
        obs = np.asarray(per_player[player_idx], dtype=np.float32)
        target_w, target_h, target_c = self.observation_shape
        if obs.shape[-1] != target_c or obs.shape[0] > target_w or obs.shape[1] > target_h:
            raise ValueError(
                f"Observation {obs.shape} cannot fit checkpoint shape {self.observation_shape}"
            )
        padded = np.zeros(self.observation_shape, dtype=np.float32)
        padded[:obs.shape[0], :obs.shape[1], :] = obs
        return padded

    def action_to_index(self, action: Any) -> int:
        if isinstance(action, list):
            action = tuple(action)
        if isinstance(action, str) and action.lower() == "interact":
            action = self.Action.INTERACT
        return int(self.Action.ACTION_TO_INDEX[action])

    def index_to_action(self, index: int):
        return self.Action.INDEX_TO_ACTION[int(index)]
