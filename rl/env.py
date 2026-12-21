from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from human_agent.real_data import resolve_repo_src

# Same padded shape as data/2020_human_bc_3layouts.npz, so RL agents and the
# BC partner read identical observations on every layout.
DEFAULT_OBS_SHAPE = (11, 5, 26)

# Where each held item should be carried next. Dishes are left out: a bonus
# for carrying a dish to the pot made agents park next to it holding a dish.
CARRY_TARGET = {"onion": "pot", "tomato": "pot", "soup": "serve"}

# Repository events for potting that still allows a soup worth points.
VIABLE_POTTING = ("viable_onion_potting", "viable_tomato_potting")
POTTING = ("potting_onion", "potting_tomato")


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
        carry_reward: float = 1.0,
        shaping_gamma: float = 0.99,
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
        self.carry_reward = float(carry_reward)
        self.shaping_gamma = float(shaping_gamma)
        self.mdp = OvercookedGridworld.from_layout_name(layout_name)
        w, h, c = (int(x) for x in self.mdp.get_lossless_state_encoding_shape())
        if c != self.obs_shape[2] or w > self.obs_shape[0] or h > self.obs_shape[1]:
            raise ValueError(
                f"Layout {layout_name!r} encodes to {(w, h, c)}, which does not fit {self.obs_shape}"
            )
        self.pot_locations = list(self.mdp.get_pot_locations())
        self.pot_distance = {pot: self._walking_distances([pot]) for pot in self.pot_locations}
        self.serve_distance = self._walking_distances(self.mdp.get_serving_locations())
        all_maps = [self.serve_distance, *self.pot_distance.values()]
        self.max_distance = max(max(d.values()) for d in all_maps) + 1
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
        shaped_by_agent holds each player's own bonus rewards, used only to
        help RL early in training. It starts from the repository's bonuses
        (ingredient in pot, useful dish pickup, soup pickup), with changes for
        these layouts, where a soup matching no order is worth 0:
          - the ingredient and soup-pickup bonuses are only paid when the soup
            can still match an order. Otherwise agents on counter_circuit
            farmed them by cooking worthless one-onion soups;
          - cook_start_reward for starting a pot whose ingredients match an
            order. These layouts need an explicit interact to start cooking,
            which the repository does not reward;
          - a carrying bonus (see _carry_potential): ingredients toward a pot,
            soup toward a serving counter. Without it agents never carried
            soup to the counter on cramped_corridor, and never carried
            ingredients around the ring to the pots on counter_circuit.
        """
        if self.state is None:
            raise RuntimeError("Call reset() before step()")
        joint_action = (
            self.Action.INDEX_TO_ACTION[int(action0)],
            self.Action.INDEX_TO_ACTION[int(action1)],
        )
        cook_starts = self._cook_starts(joint_action)
        potential_before = self._carry_potential(self.state)
        held_dish = [self._held(p) == "dish" for p in self.state.players]
        self.state, infos = self.mdp.get_state_transition(self.state, joint_action)
        events = infos["event_infos"]
        sparse = float(sum(infos["sparse_reward_by_agent"]))
        shaped = np.asarray(infos["shaped_reward_by_agent"], dtype=np.float32)
        shaped += self.cook_start_reward * cook_starts

        params = self.mdp.reward_shaping_params
        used = np.zeros(2, dtype=np.float32)
        for i, player in enumerate(self.state.players):
            viable_potting = any(events[e][i] for e in VIABLE_POTTING)
            if any(events[e][i] for e in POTTING) and not viable_potting:
                shaped[i] -= params["PLACEMENT_IN_POT_REW"]
            if held_dish[i] and self._held(player) == "soup":
                # Filled a dish at the pot: only worth a bonus if the soup can be delivered for points.
                if self.Recipe(player.held_object.ingredients) not in self.state.all_orders:
                    shaped[i] -= params["SOUP_PICKUP_REWARD"]
            # Viable potting and delivering keep the carrying bonus;
            # dropping an item, or potting it uselessly, gives it back.
            used[i] = float(viable_potting or events["soup_delivery"][i])
        # Discounted like the RL return (F = gamma * phi' - phi), so standing
        # still while holding an item costs a little every step.
        potential_after = (
            self.shaping_gamma * self._carry_potential(self.state) + used * potential_before
        )
        shaped += self.carry_reward * (potential_after - potential_before)

        soups = int(sum(events["soup_delivery"]))
        done = self.state.timestep >= self.horizon
        info = {
            "soups": soups,
            # Per player, for displays that show who delivered what.
            "delivered": [bool(d) for d in events["soup_delivery"]],
            "points": [float(r) for r in infos["sparse_reward_by_agent"]],
        }
        return self.encode(), sparse, shaped, done, info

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

    @staticmethod
    def _held(player) -> str | None:
        return player.held_object.name if player.held_object is not None else None

    def _walking_distances(self, targets) -> dict[tuple[int, int], int]:
        """Walking distance from every floor cell to the nearest cell facing one of targets."""
        terrain = self.mdp.terrain_mtx
        height, width = len(terrain), len(terrain[0])

        def floor(x, y):
            return 0 <= x < width and 0 <= y < height and terrain[y][x] == " "

        directions = [(0, -1), (0, 1), (1, 0), (-1, 0)]
        queue = deque()
        dist: dict[tuple[int, int], int] = {}
        for x, y in targets:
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

    def _pot_accepts(self, state, pot, ingredient: str) -> bool:
        """True if adding ingredient to this pot still allows a soup worth points."""
        ingredients = []
        if state.has_object(pot):
            soup = state.get_object(pot)
            if soup.is_full:  # also covers cooking and ready soups
                return False
            ingredients = list(soup.ingredients)
        recipe = self.Recipe(ingredients + [ingredient])
        best = self.mdp.get_optimal_possible_recipe(state, recipe)
        return self.mdp.get_recipe_value(state, best) > 0

    def _carry_potential(self, state) -> np.ndarray:
        """
        Per-player potential: (max_distance - distance to the held item's
        target), 0 when holding nothing or when there is no useful target.
        Soup's target is the nearest serving counter. An ingredient's target
        is the nearest pot that can still take it usefully, so an ingredient
        held next to a full or cooking pot is worth nothing.

        Rewarding the (discounted) change in potential pays for steps toward
        the target, charges for steps away, and takes back the pickup gain if
        the item is dropped, so it cannot be farmed (Ng et al., 1999,
        potential-based shaping). step() lets a useful use keep the gain;
        otherwise e.g. delivering a worthless soup would score below zero.
        """
        potential = np.zeros(2, dtype=np.float32)
        for player_idx, player in enumerate(state.players):
            item = self._held(player)
            target = CARRY_TARGET.get(item)
            if target == "serve":
                d = self.serve_distance.get(player.position, self.max_distance)
            elif target == "pot":
                pots = [p for p in self.pot_locations if self._pot_accepts(state, p, item)]
                if not pots:
                    continue
                d = min(self.pot_distance[p].get(player.position, self.max_distance) for p in pots)
            else:
                continue
            potential[player_idx] = self.max_distance - d
        return potential
