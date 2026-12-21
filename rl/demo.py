"""
Play Overcooked in the browser with a trained agent as your teammate.

    python -m rl.demo                 # then open http://127.0.0.1:7860
    python -m rl.demo --open          # also opens the browser

The game is turn-based: every move you make (button or keyboard) advances the
game one step, and the AI partner moves at the same time. Each finished game is
saved to runs/demo_games/ for later analysis.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

# Render with pygame without opening a window.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import gradio as gr
import numpy as np
import pygame
import torch

from human_agent.real_data import resolve_repo_src

from .agents import load_actor
from .env import OvercookedGame
from .play import ACTION_NAMES

REPO_SRC = "overcooked_ai/src"
RUNS_DIR = Path("runs/rl")
GAMES_DIR = Path("runs/demo_games")
HUMAN_BC = Path("runs/2020_human_bc_baseline/best_policy.pt")
LAYOUTS = ["cramped_corridor", "soup_coordination", "counter_circuit"]
METHOD_NAMES = {"mappo": "MAPPO", "ppo": "PPO", "mappo_attn": "MAPPO + attention"}
HUMAN_BC_LABEL = "Human-like BC partner"
SEATS = ["Blue chef", "Green chef"]  # StateVisualizer colors player 0 blue, player 1 green
GAME_LENGTHS = [100, 200, 400]
MOVE_LABELS = {"NORTH": "↑", "SOUTH": "↓", "EAST": "→", "WEST": "←", "STAY": "stay", "INTERACT": "interact"}

# Arrow keys move, Space interacts, S stays. Ignored while typing in a form field.
KEYBOARD_JS = """
<script>
document.addEventListener("keydown", (event) => {
  const tag = (event.target.tagName || "").toLowerCase();
  if (["input", "textarea", "select"].includes(tag) || event.target.isContentEditable) return;
  if (event.repeat) return;
  const ids = {
    ArrowUp: "btn-north", ArrowDown: "btn-south", ArrowRight: "btn-east", ArrowLeft: "btn-west",
    " ": "btn-interact", s: "btn-stay", S: "btn-stay",
  };
  const id = ids[event.key];
  if (!id) return;
  let el = document.getElementById(id);
  if (el && el.tagName !== "BUTTON") el = el.querySelector("button");
  if (el) { event.preventDefault(); el.click(); }
});
</script>
"""


def load_visualizer():
    """
    Import the repository's StateVisualizer. Its module imports IPython and
    ipywidgets for Jupyter helpers this app never calls; when those packages
    are missing, empty stand-ins are registered instead of installing them.
    """
    resolve_repo_src(REPO_SRC)
    stubs = {"IPython": [], "IPython.display": ["Image", "display"], "ipywidgets": ["IntSlider", "interactive"]}
    missing = {
        root for root in ("IPython", "ipywidgets")
        if root not in sys.modules and importlib.util.find_spec(root) is None
    }
    for name, attributes in stubs.items():
        if name.split(".")[0] in missing:
            module = types.ModuleType(name)
            for attribute in attributes:
                setattr(module, attribute, None)
            sys.modules[name] = module
    from overcooked_ai_py.visualization.state_visualizer import StateVisualizer

    return StateVisualizer(tile_size=60, is_rendering_hud=False)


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


def reference_scores(layout: str, partner_label: str) -> str:
    """How this partner scored in the cross-play evaluation, if it was evaluated."""
    details_path = RUNS_DIR / layout / "eval" / "details.json"
    if not details_path.exists():
        return ""
    if partner_label == HUMAN_BC_LABEL:
        name = "human_bc"
    else:
        method = next(m for m, n in METHOD_NAMES.items() if partner_label.startswith(n + " ("))
        name = f"{method}/s{partner_label.rsplit('seed ', 1)[1].rstrip(')')}"
    scores = {}
    for row in json.loads(details_path.read_text()):
        if name in (row["agent_a"], row["agent_b"]):
            other = row["agent_b"] if row["agent_a"] == name else row["agent_a"]
            scores[other] = row["reward_mean"]
    if not scores:
        return ""
    parts = [f"with itself **{scores[name]:.0f}**"] if name in scores else []
    if "human_bc" in scores and name != "human_bc":
        parts.append(f"with the human-like BC partner **{scores['human_bc']:.0f}**")
    return f"In full 400-step evaluation games this partner scored {' and '.join(parts)}."


def describe_ingredients(ingredients) -> str:
    counts = {i: list(ingredients).count(i) for i in ("onion", "tomato")}
    icons = {"onion": "🧅 onion", "tomato": "🍅 tomato"}
    return " + ".join(f"{icons[i]} ×{n}" for i, n in counts.items() if n)


def orders_markdown(game: OvercookedGame) -> str:
    state = game.state
    lines = ["**Orders** (any other soup is worth 0):"]
    for recipe in state.all_orders:
        value = game.mdp.get_recipe_value(state, recipe)
        bonus = " ⭐ bonus" if recipe in state.bonus_orders else ""
        lines.append(f"- {describe_ingredients(recipe.ingredients)}: **{value}** pts{bonus}")
    return "\n".join(lines)


def held(player) -> str:
    return player.held_object.name if player.held_object is not None else "nothing"


def status_markdown(session: dict) -> str:
    game = session["game"]
    you, partner = session["human_seat"], 1 - session["human_seat"]
    players = game.state.players
    lines = [
        f"### Score: {session['score']:.0f} · Soups: {session['soups']} · "
        f"Step {game.state.timestep} / {session['length']}",
        f"**You:** {SEATS[you].lower()}, holding {held(players[you])}  \n"
        f"**Partner:** {SEATS[partner].lower()} · {session['partner_label']} · holding {held(players[partner])}",
    ]
    if session["log"]["human_actions"]:
        lines.append(
            f"Last move: you {MOVE_LABELS[session['log']['human_actions'][-1]]}, "
            f"partner {MOVE_LABELS[session['log']['partner_actions'][-1]]}"
        )
    if session["over"]:
        lines.append(
            f"## Game over! Final score {session['score']:.0f} ({session['soups']} soups). "
            "Press **New game** to play again."
        )
        reference = reference_scores(game.layout_name, session["partner_label"])
        if reference:
            lines.append(reference)
    return "\n\n".join(lines)


def render(session: dict | None, show_intent: bool, visualizer) -> np.ndarray | None:
    if session is None:
        return None
    game = session["game"]
    probs = [None, None]
    if show_intent and not session["over"]:
        probs[1 - session["human_seat"]] = session["partner_probs"]
    surface = visualizer.render_state(game.state, grid=game.mdp.terrain_mtx, action_probs=probs)
    return pygame.surfarray.array3d(surface).transpose(1, 0, 2)


def save_game(session: dict) -> Path:
    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    log = session["log"]
    log.update(score=session["score"], soups=session["soups"], finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    path = GAMES_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{log['layout']}.json"
    path.write_text(json.dumps(log, indent=2))
    return path


_visualizer = None


def outputs(session: dict | None, show_intent: bool):
    """Values for the (session, board, status, orders) components."""
    global _visualizer
    if session is None:
        return session, None, "Choose a layout and partner, then press **New game**.", ""
    if _visualizer is None:
        _visualizer = load_visualizer()
    return (session, render(session, show_intent, _visualizer),
            status_markdown(session), orders_markdown(session["game"]))


def new_game(layout: str, partner_label: str, seat: str, length: int, show_intent: bool):
    partners = available_partners(layout)
    if partner_label not in partners:
        raise gr.Error("Pick a partner for this layout.")
    game = OvercookedGame(layout, repo_src=REPO_SRC)
    obs = game.reset()
    human_seat = SEATS.index(seat)
    model = get_model(partners[partner_label])
    session = {
        "game": game,
        "model": model,
        "partner_label": partner_label,
        "human_seat": human_seat,
        "length": int(length),
        "score": 0.0,
        "soups": 0,
        "over": False,
        "rng": np.random.default_rng(),
        "partner_probs": action_probs(model, obs[1 - human_seat]),
        "log": {
            "layout": layout,
            "partner": partner_label,
            "partner_checkpoint": partners[partner_label],
            "human_seat": human_seat,
            "length": int(length),
            "human_actions": [],
            "partner_actions": [],
        },
    }
    return outputs(session, show_intent)


def step(session: dict | None, action_index: int, show_intent: bool):
    if session is None or session["over"]:
        return outputs(session, show_intent)
    game, you = session["game"], session["human_seat"]
    # The partner samples from the same probabilities the arrows show.
    partner_action = int(session["rng"].choice(len(ACTION_NAMES), p=session["partner_probs"]))
    actions = [0, 0]
    actions[you], actions[1 - you] = action_index, partner_action
    obs, sparse, _, _, info = game.step(*actions)
    session["score"] += sparse
    session["soups"] += info["soups"]
    session["log"]["human_actions"].append(ACTION_NAMES[action_index])
    session["log"]["partner_actions"].append(ACTION_NAMES[partner_action])
    if game.state.timestep >= session["length"]:
        session["over"] = True
        save_game(session)
    else:
        session["partner_probs"] = action_probs(session["model"], obs[1 - you])
    return outputs(session, show_intent)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Overcooked with an AI teammate") as app:
        gr.Markdown(
            "# 🍲 Cook with an AI teammate\n"
            "Work together to cook soups that match an order and deliver them to the grey serving counter. "
            "To cook: put ingredients in a pot, then **interact with the pot empty-handed** to start it, "
            "wait for the timer, scoop it with a dish, and deliver it.\n\n"
            "**Controls:** arrow keys move (or turn, if blocked) · **Space** interacts (pick up, put down, use) · "
            "**S** stays. Every move advances the game one step; your partner moves at the same time."
        )
        session = gr.State(None)
        with gr.Row():
            layout = gr.Dropdown(LAYOUTS, value=LAYOUTS[0], label="Kitchen")
            initial = list(available_partners(LAYOUTS[0]))
            partner = gr.Dropdown(initial, value=initial[0] if initial else None, label="AI partner")
            seat = gr.Radio(SEATS, value=SEATS[0], label="You play")
            length = gr.Radio(GAME_LENGTHS, value=200, label="Game length (steps)")
        with gr.Row():
            new_button = gr.Button("New game", variant="primary")
            show_intent = gr.Checkbox(value=False, label="Show partner's next-move probabilities")
        with gr.Row():
            with gr.Column(scale=3):
                board = gr.Image(label="Kitchen", type="numpy", interactive=False)
            with gr.Column(scale=2):
                status = gr.Markdown("Choose a layout and partner, then press **New game**.")
                orders = gr.Markdown()
                with gr.Row():
                    gr.HTML("")
                    north = gr.Button("↑", elem_id="btn-north")
                    gr.HTML("")
                with gr.Row():
                    west = gr.Button("←", elem_id="btn-west")
                    stay = gr.Button("Stay (S)", elem_id="btn-stay")
                    east = gr.Button("→", elem_id="btn-east")
                with gr.Row():
                    gr.HTML("")
                    south = gr.Button("↓", elem_id="btn-south")
                    gr.HTML("")
                interact = gr.Button("Interact (Space)", elem_id="btn-interact", variant="secondary")

        shown = [session, board, status, orders]
        layout.change(
            lambda name: gr.update(choices=list(available_partners(name)),
                                   value=next(iter(available_partners(name)), None)),
            layout, partner,
        )
        new_button.click(new_game, [layout, partner, seat, length, show_intent], shown)
        show_intent.change(outputs, [session, show_intent], shown)
        for button, name in [(north, "NORTH"), (south, "SOUTH"), (east, "EAST"), (west, "WEST"),
                             (stay, "STAY"), (interact, "INTERACT")]:
            index = ACTION_NAMES.index(name)
            button.click(lambda s, intent, i=index: step(s, i, intent), [session, show_intent], shown)
    return app


def main():
    parser = argparse.ArgumentParser(description="Play Overcooked with a trained AI teammate")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open", action="store_true", help="Open the browser automatically")
    parser.add_argument("--share", action="store_true",
                        help="Create a temporary public gradio.live link (anyone with it can play)")
    args = parser.parse_args()
    build_app().launch(server_name=args.host, server_port=args.port, share=args.share,
                       inbrowser=args.open, head=KEYBOARD_JS)


if __name__ == "__main__":
    main()
