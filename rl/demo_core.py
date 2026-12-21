"""Shared, UI-independent pieces of the play-with-an-agent demos (rl.demo and rl.web)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .agents import load_actor

REPO_SRC = "overcooked_ai/src"
RUNS_DIR = Path("runs/rl")
GAMES_DIR = Path("runs/demo_games")
HUMAN_BC = Path("runs/2020_human_bc_baseline/best_policy.pt")
LAYOUTS = ["cramped_corridor", "soup_coordination", "counter_circuit"]
METHOD_NAMES = {"mappo": "MAPPO", "ppo": "PPO", "mappo_attn": "MAPPO + attention"}
HUMAN_BC_LABEL = "Human-like BC partner"

_models: dict[str, torch.nn.Module] = {}


def get_model(checkpoint: str) -> torch.nn.Module:
    if checkpoint not in _models:
        _models[checkpoint], _ = load_actor(checkpoint)
    return _models[checkpoint]


@torch.no_grad()
def action_probs(model: torch.nn.Module, obs: np.ndarray) -> np.ndarray:
    logits = model(torch.from_numpy(obs).unsqueeze(0).float())
    # float64 so the probabilities sum to 1 within numpy's tolerance for sampling.
    return torch.softmax(logits.double(), dim=-1).squeeze(0).numpy()


def available_partners(layout: str) -> dict[str, str]:
    """Label -> checkpoint for every finished RL run on this layout, plus the BC model."""
    partners = {}
    for method, name in METHOD_NAMES.items():
        for run in sorted((RUNS_DIR / layout).glob(f"{method}_s*")):
            actor = run / "final_actor.pt"
            if actor.exists():
                partners[f"{name} (seed {run.name.rsplit('_s', 1)[1]})"] = str(actor)
    if HUMAN_BC.exists():
        partners[HUMAN_BC_LABEL] = str(HUMAN_BC)
    return partners


def evaluation_scores(layout: str, partner_label: str) -> dict[str, float]:
    """
    Mean score per 400-step game from the cross-play evaluation:
    {"self": with a copy of itself, "human_bc": with the human-like BC model}.
    Empty if this layout or partner was not evaluated.
    """
    details_path = RUNS_DIR / layout / "eval" / "details.json"
    if not details_path.exists():
        return {}
    if partner_label == HUMAN_BC_LABEL:
        name = "human_bc"
    else:
        method = next((m for m, n in METHOD_NAMES.items() if partner_label.startswith(n + " (")), None)
        if method is None:
            return {}
        name = f"{method}/s{partner_label.rsplit('seed ', 1)[1].rstrip(')')}"
    scores = {}
    for row in json.loads(details_path.read_text()):
        if name in (row["agent_a"], row["agent_b"]):
            other = row["agent_b"] if row["agent_a"] == name else row["agent_a"]
            scores[other] = row["reward_mean"]
    result = {}
    if name in scores:
        result["self"] = scores[name]
    if "human_bc" in scores and name != "human_bc":
        result["human_bc"] = scores["human_bc"]
    return result


def orders(game) -> list[dict]:
    """The layout's orders with their point values; any other soup is worth 0."""
    state = game.state
    return [
        {
            "ingredients": list(recipe.ingredients),
            "value": int(game.mdp.get_recipe_value(state, recipe)),
            "bonus": recipe in state.bonus_orders,
        }
        for recipe in state.all_orders
    ]


def save_game_log(log: dict) -> Path:
    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    log["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path = GAMES_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{log['layout']}.json"
    path.write_text(json.dumps(log, indent=2))
    return path
