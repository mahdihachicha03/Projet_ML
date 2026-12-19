"""Copy and complete this adapter for the exact Overcooked-AI checkout you use.

The project spec says states may be OvercookedState objects or JSON strings and that
labels should use Action.ACTION_TO_INDEX. Confirm the real import paths in your clone.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np


class OvercookedAdapter:
    def __init__(self):
        # TODO: import the exact functions/classes from your installed checkout.
        # Example responsibilities:
        #   - OvercookedState.from_dict(...), if the state is serialized JSON
        #   - lossless_state_encoding(...) or featurize_state(...)
        #   - Action.ACTION_TO_INDEX and its inverse
        raise NotImplementedError(
            "Complete this adapter against your installed overcooked_ai / human_aware_rl checkout."
        )

    def _deserialize_state(self, state: Any):
        if isinstance(state, str):
            raw = json.loads(state)
            # TODO: return OvercookedState.from_dict(raw) using your repository class.
            raise NotImplementedError("Convert the JSON dict to OvercookedState here")
        return state

    def encode_state(self, state: Any, player_idx: int) -> np.ndarray:
        state = self._deserialize_state(state)
        # TODO: call the installed repository's lossless_state_encoding or featurize_state.
        # Return float32 channels-last (W, H, 26) for the CNN or (96,) for the MLP.
        # CRITICAL: make the selected player the ego player. Confirm whether the
        # repository function takes player_idx or requires an explicit perspective transform.
        raise NotImplementedError

    def action_to_index(self, action: Any) -> int:
        # TODO: return int(Action.ACTION_TO_INDEX[action]) using the repository mapping.
        raise NotImplementedError

    def index_to_action(self, index: int):
        # TODO: invert Action.ACTION_TO_INDEX safely and return the original Action value.
        raise NotImplementedError
