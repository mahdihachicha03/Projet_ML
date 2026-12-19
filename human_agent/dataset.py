from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd


class OvercookedAdapterProtocol(Protocol):
    def encode_state(self, state: Any, player_idx: int) -> np.ndarray: ...
    def action_to_index(self, action: Any) -> int: ...


def load_dataframe(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".pickle", ".pkl"}:
        # Only load pickle files from trusted sources.
        obj = pd.read_pickle(path)
    elif suffix == ".csv":
        obj = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported input extension {suffix!r}; use .pickle, .pkl, or .csv")
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, received {type(obj).__name__}")
    return obj


def split_trial_ids(
    trial_ids: list[Any], val_frac: float, test_frac: float, seed: int
) -> tuple[set[str], set[str], set[str]]:
    """Deterministically split complete trials, never individual timesteps."""
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be >= 0 and sum to less than 1")
    groups = sorted({str(x) for x in trial_ids if pd.notna(x)})
    if len(groups) < 3 and (val_frac > 0 or test_frac > 0):
        raise ValueError(
            f"Need at least 3 distinct trial_id values for train/validation/test; found {len(groups)}. "
            "Use more trials or set --val-frac/--test-frac to 0 for a smoke test."
        )
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(groups, dtype=object)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_test = int(round(n * test_frac)) if test_frac > 0 else 0
    n_val = int(round(n * val_frac)) if val_frac > 0 else 0
    if test_frac > 0:
        n_test = max(1, n_test)
    if val_frac > 0:
        n_val = max(1, n_val)
    while n_test + n_val >= n:
        if n_val >= n_test and n_val > (1 if val_frac > 0 else 0):
            n_val -= 1
        elif n_test > (1 if test_frac > 0 else 0):
            n_test -= 1
        else:
            raise ValueError("Not enough trials for the requested split fractions")
    test_ids = set(map(str, shuffled[:n_test]))
    val_ids = set(map(str, shuffled[n_test:n_test + n_val]))
    train_ids = set(map(str, shuffled[n_test + n_val:]))
    return train_ids, val_ids, test_ids


def _as_joint_action(value: Any) -> tuple[Any, Any]:
    """Read the documented two-player joint_action tuple, including CSV JSON values."""
    if isinstance(value, str):
        stripped = value.strip()
        # CSV exports may encode a list/tuple as JSON. Do not eval arbitrary strings.
        try:
            parsed = json.loads(stripped)
            value = parsed
        except json.JSONDecodeError:
            raise ValueError(
                "joint_action is a string that is not JSON. Parse it in your adapter or re-export "
                "the cleaned data as a pickle DataFrame."
            )
    if not isinstance(value, (tuple, list, np.ndarray)) or len(value) != 2:
        raise ValueError(f"joint_action must contain exactly two player actions; got {value!r}")
    return value[0], value[1]


def build_split_arrays(
    df: pd.DataFrame,
    trial_ids: set[str],
    adapter: OvercookedAdapterProtocol,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    required = {"state", "joint_action", "trial_id"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required DataFrame columns: {sorted(missing)}")

    features: list[np.ndarray] = []
    labels: list[int] = []
    selected = df[df["trial_id"].astype(str).isin(trial_ids)]
    if selected.empty:
        raise ValueError(f"No rows found for {split_name} trial IDs")

    expected_shape: tuple[int, ...] | None = None
    for row_index, row in selected.iterrows():
        trial_id = str(row["trial_id"])
        try:
            actions = _as_joint_action(row["joint_action"])
        except Exception as exc:
            raise ValueError(f"Bad joint_action at row={row_index}, trial_id={trial_id}: {exc}") from exc

        for player_idx in (0, 1):
            try:
                obs = np.asarray(adapter.encode_state(row["state"], player_idx), dtype=np.float32)
                label = int(adapter.action_to_index(actions[player_idx]))
            except Exception as exc:
                raise ValueError(
                    f"Encoding/action mapping failed at row={row_index}, "
                    f"trial_id={trial_id}, player_idx={player_idx}: {exc}"
                ) from exc
            if obs.size == 0 or not np.isfinite(obs).all():
                raise ValueError(f"Invalid/non-finite observation at row={row_index}, player={player_idx}")
            if expected_shape is None:
                expected_shape = tuple(obs.shape)
            elif tuple(obs.shape) != expected_shape:
                raise ValueError(
                    f"Inconsistent observation shapes: expected {expected_shape}, got {tuple(obs.shape)} "
                    f"at row={row_index}, player={player_idx}"
                )
            if not 0 <= label < 6:
                raise ValueError(f"Action index must be in [0, 5], got {label}")
            features.append(obs)
            labels.append(label)

    X = np.stack(features).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    return X, y
