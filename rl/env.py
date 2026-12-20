from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from human_agent.real_data import resolve_repo_src

# Same padded shape as data/2020_human_bc_3layouts.npz, so RL agents and the
# BC partner read identical observations on every layout.
DEFAULT_OBS_SHAPE = (11, 5, 26)


class OvercookedGame:
    """
    Two-player Overcooked game built directly on the repository's game rules.

    Actions are class indices 0-5 (Action.INDEX_TO_ACTION order). Observations
    are the repository's lossless player-relative encoding, zero-padded to
    obs_shape. obs[i] is always player i's own point of view.

    OvercookedEnv.step() is bypassed on purpose: it builds a motion planner on
    first use (minutes per layout) that is only needed for debug output.
    """

    def __init__(
        self,
        layout_name: str,
        repo_src: str | Path = "overcooked_ai/src",
        horizon: int = 400,
        obs_shape: tuple[int, int, int] = DEFAULT_OBS_SHAPE,
        cook_start_reward: float = 3.0,
        soup_distance_reward: float = 1.0,
    ):
        resolve_repo_src(repo_src)
        from overcooked_ai_py.mdp.actions import Action
        from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, Recipe

        self.Action = Action
        self.Recipe = Recipe
        self.layout_name = layout_name
        self.horizon = int(horizon)
        self.obs_shape = tuple(int(x) for x in obs_shape)
        self.cook_start_reward = float(cook_start_reward)
        self.soup_distance_reward = float(soup_distance_reward)
        self.mdp = OvercookedGridworld.from_layout_name(layout_name)
        self.serve_distance = self._distances_to_serving()
        self.max_serve_distance = max(self.serve_distance.values()) + 1
        w, h, c = (int(x) for x in self.mdp.get_lossless_state_encoding_shape())
        if c != self.obs_shape[2] or w > self.obs_shape[0] or h > self.obs_shape[1]:
            raise ValueError(
                f"Layout {layout_name!r} encodes to {(w, h, c)}, which does not fit {self.obs_shape}"
            )
        self.state = None

    def encode(self, state=None) -> np.ndarray:
        """Return both players' padded observations, shape (2, W, H, C)."""
        state = self.state if state is None else state
        per_player = self.mdp.lossless_state_encoding(state, horizon=self.horizon)
        obs = np.zeros((2, *self.obs_shape), dtype=np.float32)
        for player_idx in (0, 1):
            o = per_player[player_idx]
            obs[player_idx, : o.shape[0], : o.shape[1], :] = o
        return obs

    def reset(self) -> np.ndarray:
        self.state = self.mdp.get_standard_start_state()
        return self.encode()

    def step(self, action0: int, action1: int):
        """
        Returns (obs, sparse_reward, shaped_by_agent, done, info).

        sparse_reward is the team reward for soups delivered this step.
        shaped_by_agent holds each player's own bonus rewards (ingredient in
        pot, dish pickup, soup pickup), used only to help RL early in training.
        Two additions to the repository's bonuses:
          - cook_start_reward for starting a pot whose ingredients match an
            order: these layouts need an explicit interact to start cooking,
            which the repository does not reward. Soups matching no order are
            worth 0 when delivered, so starting them earns no bonus either;
          - a bonus for carrying soup toward a serving counter (see
            _soup_potential), without which agents learned to pick up soup
            but never walked to the counter to deliver it.
        """
        if self.state is None:
            raise RuntimeError("Call reset() before step()")
        joint_action = (
            self.Action.INDEX_TO_ACTION[int(action0)],
            self.Action.INDEX_TO_ACTION[int(action1)],
        )
        cook_starts = self._cook_starts(joint_action)
        potential_before = self._soup_potential(self.state)
        self.state, infos = self.mdp.get_state_transition(self.state, joint_action)
        sparse = float(sum(infos["sparse_reward_by_agent"]))
        shaped = np.asarray(infos["shaped_reward_by_agent"], dtype=np.float32)
        shaped += self.cook_start_reward * cook_starts
        delivered = np.asarray(infos["event_infos"]["soup_delivery"], dtype=np.float32)
        potential_after = self._soup_potential(self.state)
        # A delivery keeps the carrying bonus; only dropping the soup gives it back.
        potential_after += delivered * potential_before
        shaped += self.soup_distance_reward * (potential_after - potential_before)
        soups = int(delivered.sum())
        done = self.state.timestep >= self.horizon
        return self.encode(), sparse, shaped, done, {"soups": soups}

    def _cook_starts(self, joint_action) -> np.ndarray:
        """1.0 for each player whose interact will start cooking a soup that matches an order."""
        starts = np.zeros(2, dtype=np.float32)
        for player_idx, (player, action) in enumerate(zip(self.state.players, joint_action)):
            if action != self.Action.INTERACT or player.has_object():
                continue
            pos = self.Action.move_in_direction(player.position, player.orientation)
            if (
                self.mdp.get_terrain_type_at_pos(pos) == "P"
                and self.mdp.soup_to_be_cooked_at_location(self.state, pos)
                and self.Recipe(self.state.get_object(pos).ingredients) in self.state.all_orders
            ):
                starts[player_idx] = 1.0
        return starts

    def _distances_to_serving(self) -> dict[tuple[int, int], int]:
        """Walking distance from every floor cell to the nearest cell facing a serving counter."""
        terrain = self.mdp.terrain_mtx
        height, width = len(terrain), len(terrain[0])

        def floor(x, y):
            return 0 <= x < width and 0 <= y < height and terrain[y][x] == " "

        directions = [(0, -1), (0, 1), (1, 0), (-1, 0)]
        queue = deque()
        dist: dict[tuple[int, int], int] = {}
        for x, y in self.mdp.get_serving_locations():
            for dx, dy in directions:
                cell = (x + dx, y + dy)
                if floor(*cell) and cell not in dist:
                    dist[cell] = 0
                    queue.append(cell)
        while queue:
            x, y = queue.popleft()
            for dx, dy in directions:
                cell = (x + dx, y + dy)
                if floor(*cell) and cell not in dist:
                    dist[cell] = dist[(x, y)] + 1
                    queue.append(cell)
        return dist

    def _soup_potential(self, state) -> np.ndarray:
        """
        Per-player potential: (max_distance - distance to serving) while
        holding soup, 0 otherwise. Rewarding the change in potential pays for
        steps toward the counter, charges for steps away, and takes back the
        pickup gain if the soup is dropped, so it cannot be farmed (Ng et al.,
        1999, potential-based shaping). step() lets a delivery keep the gain,
        otherwise delivering a worthless soup would score below zero.
        """
        potential = np.zeros(2, dtype=np.float32)
        for player_idx, player in enumerate(state.players):
            if player.held_object is not None and player.held_object.name == "soup":
                d = self.serve_distance.get(player.position, self.max_serve_distance)
                potential[player_idx] = self.max_serve_distance - d
        return potential
