from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def add_legacy_pandas_pickle_compatibility() -> None:
    """
    Compatibility shim for older pandas pickles that reference
    pandas.core.indexes.numeric.{Int64Index, Float64Index, UInt64Index}.
    Newer pandas versions removed that module path.
    """
    module_name = "pandas.core.indexes.numeric"
    if module_name not in sys.modules:
        legacy_module = types.ModuleType(module_name)
        for class_name in ("Int64Index", "Float64Index", "UInt64Index"):
            # New pandas uses the general Index class for these legacy types.
            setattr(legacy_module, class_name, pd.Index)
        sys.modules[module_name] = legacy_module


def load_human_dataframe(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Human data file not found: {path}")
    add_legacy_pandas_pickle_compatibility()
    suffix = path.suffix.lower()
    if suffix in {".pickle", ".pkl"}:
        obj = pd.read_pickle(path)
    elif suffix == ".csv":
        obj = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported dataset extension: {suffix}")
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(obj).__name__}")
    required = {"state", "joint_action", "trial_id", "layout_name"}
    missing = required.difference(obj.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: {sorted(missing)}. "
            f"Available columns: {list(obj.columns)}"
        )
    return obj


def parse_serialized(value: Any) -> Any:
    """Parse JSON or Python-literal strings from the 2019/2020 recordings."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Could not parse serialized value: {value[:160]!r}") from exc


def normalize_action(action: Any, action_class: Any) -> Any:
    """Convert a recorded action into the exact key used by Action.ACTION_TO_INDEX."""
    if isinstance(action, str):
        if action.strip().lower() == "interact":
            return action_class.INTERACT
        raise ValueError(f"Unknown string action: {action!r}")

    if isinstance(action, (list, tuple, np.ndarray)):
        if len(action) != 2:
            raise ValueError(f"Expected 2-D movement action, got {action!r}")
        movement = tuple(int(component) for component in action)
        if movement in action_class.ACTION_TO_INDEX:
            return movement

    raise ValueError(f"Unrecognized Overcooked action: {action!r}")


def parse_joint_action(value: Any, action_class: Any) -> tuple[int, int]:
    joint_action = parse_serialized(value)
    if not isinstance(joint_action, (list, tuple)) or len(joint_action) != 2:
        raise ValueError(
            f"Expected a two-player joint action, got {joint_action!r}"
        )
    result = []
    for player_idx in (0, 1):
        action = normalize_action(joint_action[player_idx], action_class)
        try:
            result.append(int(action_class.ACTION_TO_INDEX[action]))
        except KeyError as exc:
            raise ValueError(
                f"Action {action!r} is not in Action.ACTION_TO_INDEX"
            ) from exc
    return result[0], result[1]


def resolve_repo_src(repo_src: str | Path) -> Path:
    path = Path(repo_src).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"Overcooked source directory not found: {path}\n"
            "Expected the cloned repository's src folder, for example "
            "'overcooked_ai/src'."
        )
    if not (path / "overcooked_ai_py").is_dir():
        raise FileNotFoundError(
            f"{path} does not contain the 'overcooked_ai_py' package. "
            "Point --repo-src to the 'src' directory inside overcooked_ai."
        )
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


class OvercookedRepository:
    """Thin adapter around the real Overcooked-AI checkout."""

    def __init__(self, repo_src: str | Path, layout_names: list[str], horizon: int = 400):
        self.repo_src = resolve_repo_src(repo_src)
        try:
            from overcooked_ai_py.mdp.actions import Action
            from overcooked_ai_py.mdp.overcooked_mdp import (
                OvercookedGridworld,
                OvercookedState,
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not import the Overcooked-AI Python API. "
                "Check that --repo-src points to overcooked_ai/src and install "
                "the repository dependencies (try: pip install -e .\\overcooked_ai). "
                f"Original import error: {type(exc).__name__}: {exc}"
            ) from exc

        self.Action = Action
        self.OvercookedGridworld = OvercookedGridworld
        self.OvercookedState = OvercookedState
        self.horizon = int(horizon)
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")

        self.mdps: dict[str, Any] = {}
        self.layout_shapes: dict[str, tuple[int, int, int]] = {}

        for layout_name in sorted(set(layout_names)):
            try:
                mdp = self.OvercookedGridworld.from_layout_name(layout_name)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not initialize layout {layout_name!r} using "
                    "OvercookedGridworld.from_layout_name(). Check that this "
                    "layout exists in your cloned repository. "
                    f"Original error: {type(exc).__name__}: {exc}"
                ) from exc
            shape = tuple(int(x) for x in mdp.get_lossless_state_encoding_shape())
            if len(shape) != 3 or shape[-1] != 26:
                raise ValueError(
                    f"Unexpected lossless encoding shape for {layout_name}: {shape}; "
                    "expected (width, height, 26)."
                )
            self.mdps[layout_name] = mdp
            self.layout_shapes[layout_name] = shape

        if not self.mdps:
            raise ValueError("No layouts were initialized")

        self.target_shape = (
            max(shape[0] for shape in self.layout_shapes.values()),
            max(shape[1] for shape in self.layout_shapes.values()),
            26,
        )

    def deserialize_state(self, state: Any) -> Any:
        if isinstance(state, str):
            state = parse_serialized(state)
        if isinstance(state, dict):
            return self.OvercookedState.from_dict(state)
        # Already an OvercookedState object.
        return state

    def encode_state(self, state: Any, layout_name: str, player_idx: int) -> np.ndarray:
        if player_idx not in (0, 1):
            raise ValueError("player_idx must be 0 or 1")
        if layout_name not in self.mdps:
            raise KeyError(
                f"Layout {layout_name!r} was not initialized. "
                f"Known layouts: {sorted(self.mdps)}"
            )
        state_obj = self.deserialize_state(state)
        player_observations = self.mdps[layout_name].lossless_state_encoding(
            state_obj, horizon=self.horizon
        )
        if not isinstance(player_observations, (tuple, list)) or len(player_observations) != 2:
            raise TypeError(
                "Expected lossless_state_encoding() to return two player-relative "
                f"observations; received {type(player_observations).__name__}."
            )
        obs = np.asarray(player_observations[player_idx])
        if obs.ndim != 3 or obs.shape[-1] != 26:
            raise ValueError(
                f"Unexpected observation shape {obs.shape} for {layout_name}; "
                "expected (width, height, 26)."
            )
        target_w, target_h, _ = self.target_shape
        if obs.shape[0] > target_w or obs.shape[1] > target_h:
            raise ValueError(
                f"Observation {obs.shape} is larger than padded target {self.target_shape}."
            )
        padded = np.zeros(self.target_shape, dtype=obs.dtype)
        padded[: obs.shape[0], : obs.shape[1], :] = obs
        return padded

    def action_to_index(self, action: Any) -> int:
        normalized = normalize_action(action, self.Action)
        return int(self.Action.ACTION_TO_INDEX[normalized])

    def index_to_action(self, index: int) -> Any:
        index = int(index)
        if index < 0 or index >= len(self.Action.INDEX_TO_ACTION):
            raise ValueError(f"Invalid action index: {index}")
        return self.Action.INDEX_TO_ACTION[index]
