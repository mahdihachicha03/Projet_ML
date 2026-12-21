"""
Play Overcooked in the browser with a trained agent as your teammate.

    python -m rl.demo                 # then open http://127.0.0.1:7860
    python -m rl.demo --open          # also opens the browser

Two modes:
  - Real-time (default): the game ticks on its own at a fixed speed, your last
    key press is your move for the next tick, and the AI partner keeps working
    while you think. Holding an arrow key keeps walking.
  - Step by step: the game waits for you; every key press is one step.

Each finished game is saved to runs/demo_games/ for later analysis.
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import os
import sys
import threading
import time
import types
from pathlib import Path

# Render with pygame without opening a window.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import gradio as gr
import numpy as np
import pygame
from PIL import Image

from human_agent.real_data import resolve_repo_src

from .demo_core import (
    LAYOUTS,
    REPO_SRC,
    action_probs,
    available_partners,
    evaluation_scores,
    get_model,
    orders,
    save_game_log,
)
from .env import OvercookedGame
from .play import ACTION_NAMES

SEATS = ["Blue chef", "Green chef"]  # StateVisualizer colors player 0 blue, player 1 green
GAME_LENGTHS = [100, 200, 400]
MODES = ["Real-time", "Step by step"]
SPEEDS = {"Slow (3 steps/s)": 3, "Normal (5 steps/s)": 5, "Fast (8 steps/s)": 8}
MOVE_LABELS = {"NORTH": "↑", "SOUTH": "↓", "EAST": "→", "WEST": "←", "STAY": "stay", "INTERACT": "interact"}
STAY = ACTION_NAMES.index("STAY")
GRAPHICS_DIR = Path(REPO_SRC) / "overcooked_ai_py" / "data" / "graphics"

# Arrows move (holding one keeps walking), Space interacts, S stays,
# P pauses, H opens the instructions. Ignored while typing in a form field.
KEYBOARD_JS = """
<script>
document.addEventListener("keydown", (event) => {
  const tag = (event.target.tagName || "").toLowerCase();
  if (["input", "textarea", "select"].includes(tag) || event.target.isContentEditable) return;
  const ids = {
    ArrowUp: "btn-north", ArrowDown: "btn-south", ArrowRight: "btn-east", ArrowLeft: "btn-west",
    " ": "btn-interact", s: "btn-stay", S: "btn-stay", p: "btn-pause", P: "btn-pause",
    h: "btn-help", H: "btn-help",
  };
  const id = ids[event.key];
  if (!id) return;
  event.preventDefault();
  if (event.repeat && !event.key.startsWith("Arrow")) return;
  let el = document.getElementById(id);
  if (el && el.tagName !== "BUTTON") el = el.querySelector("button");
  if (el) el.click();
});
</script>
"""

CSS = """
#help-modal {
  position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%);
  z-index: 1000; width: min(760px, 94vw); max-height: 90vh; overflow-y: auto;
  background: var(--background-fill-primary); border-radius: 14px; padding: 22px 26px;
  box-shadow: 0 0 0 100vmax rgba(0, 0, 0, 0.6), 0 12px 40px rgba(0, 0, 0, 0.5);
}
#board img { width: 100%; max-width: 680px; image-rendering: pixelated; border-radius: 8px; display: block; }
#board .placeholder {
  max-width: 680px; aspect-ratio: 9 / 5; border-radius: 8px; background: #9b6500;
  display: flex; align-items: center; justify-content: center; color: white; font-size: 1.1em;
}
.help-steps { display: grid; grid-template-columns: 1fr 1fr; gap: 10px 18px; margin: 10px 0 14px; }
.help-step { display: flex; gap: 10px; align-items: center; }
.help-step img { width: 45px; height: 45px; image-rendering: pixelated; flex: none; }
.help-keys td { padding: 3px 12px 3px 0; }
kbd { border: 1px solid #999; border-bottom-width: 2px; border-radius: 4px; padding: 0 6px; font-size: 0.9em; }
"""


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------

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


_visualizer = None
_visualizer_lock = threading.Lock()  # pygame rendering is not thread-safe


def png_data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def board_html(session: dict | None) -> str:
    """The board as an inline image: no file round trip, so frames swap without flicker."""
    global _visualizer
    if session is None:
        return '<div class="placeholder">Choose a kitchen and a partner, then press New game</div>'
    game = session["game"]
    probs = [None, None]
    if session["show_intent"] and not session["over"]:
        probs[1 - session["human_seat"]] = session["partner_probs"]
    with _visualizer_lock:
        if _visualizer is None:
            _visualizer = load_visualizer()
        surface = _visualizer.render_state(game.state, grid=game.mdp.terrain_mtx, action_probs=probs)
        pixels = pygame.surfarray.array3d(surface).transpose(1, 0, 2)
    return f'<img src="{png_data_uri(Image.fromarray(pixels))}" alt="Overcooked kitchen">'


def sprite(sheet: str, *names: str, scale: int = 3) -> str:
    """Crop 15x15 sprites from the repository's sprite sheets (later names drawn on top)."""
    tile = None
    for name in names:
        frames = json.loads((GRAPHICS_DIR / f"{sheet[name]}.json").read_text())["frames"]
        box = frames[name + ".png"]["frame"]
        sheet_image = Image.open(GRAPHICS_DIR / f"{sheet[name]}.png").convert("RGBA")
        part = sheet_image.crop((box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]))
        tile = part if tile is None else Image.alpha_composite(tile, part)
    return png_data_uri(tile.resize((tile.width * scale, tile.height * scale), Image.NEAREST))


def help_html() -> str:
    terrain = ["onions", "tomatoes", "dishes", "pot", "serve"]
    sheets = {name: "terrain" for name in terrain}
    sheets.update({name: "objects" for name in ["soup-tomato-1-cooking", "soup-tomato-dish"]})
    try:
        icon = {
            "crates": sprite(sheets, "onions"), "tomatoes": sprite(sheets, "tomatoes"),
            "pot": sprite(sheets, "pot"), "cooking": sprite(sheets, "pot", "soup-tomato-1-cooking"),
            "dishes": sprite(sheets, "dishes"), "soup": sprite(sheets, "soup-tomato-dish"),
            "serve": sprite(sheets, "serve"),
        }
        img = {k: f'<img src="{v}" alt="">' for k, v in icon.items()}
    except (OSError, KeyError, ValueError):  # sprite sheets missing: text-only instructions
        img = {k: "" for k in ["crates", "tomatoes", "pot", "cooking", "dishes", "soup", "serve"]}

    def step(n, picture, text):
        return f'<div class="help-step">{picture}<div><b>{n}.</b> {text}</div></div>'

    return f"""
<h2 style="margin-top:0">🍲 How to play</h2>
<p>You and an AI partner share one kitchen. Cook soups that match an <b>order</b> and deliver them
before time runs out. Each delivered soup adds its points to your <b>team score</b>.</p>
<div class="help-steps">
  {step(1, img["crates"] + img["tomatoes"], "<b>Grab an ingredient</b>: walk up to an onion or tomato crate and press <kbd>Space</kbd>.")}
  {step(2, img["pot"], "<b>Put it in a pot</b>: face the pot and press <kbd>Space</kbd>. A pot holds up to 3 ingredients.")}
  {step(3, img["cooking"], "<b>Start cooking</b>: with <i>empty hands</i>, face the pot and press <kbd>Space</kbd>. A red timer counts down.")}
  {step(4, img["dishes"], "<b>Get a dish</b>: take one from the dish stack.")}
  {step(5, img["soup"], "<b>Scoop the soup</b>: when the timer is done, face the pot holding the dish and press <kbd>Space</kbd>.")}
  {step(6, img["serve"], "<b>Deliver it</b>: carry the soup to the grey serving counter and press <kbd>Space</kbd>.")}
</div>
<p>⚠️ Only soups listed under <b>Orders</b> score points (⭐ bonus orders are worth more). Any other soup is worth 0,
so check the recipe before you start cooking.</p>
<table class="help-keys">
  <tr><td><kbd>←</kbd> <kbd>↑</kbd> <kbd>→</kbd> <kbd>↓</kbd></td><td>Move. Walking into a counter just turns you to face it. Hold to keep walking.</td></tr>
  <tr><td><kbd>Space</kbd></td><td>Interact: pick up, put down, use a pot, deliver</td></tr>
  <tr><td><kbd>S</kbd></td><td>Stay in place for one step</td></tr>
  <tr><td><kbd>P</kbd></td><td>Pause / resume (real-time mode)</td></tr>
  <tr><td><kbd>H</kbd></td><td>Show these instructions again</td></tr>
</table>
<p><b>Real-time</b> mode runs on its own: your partner keeps working while you think. <b>Step by step</b> waits for you,
and every key press is one step. Tick <b>Show partner's next-move probabilities</b> to see arrows for what your partner
is likely to do next.</p>
<p>Your partner is either an AI trained by playing with copies of itself (PPO / MAPPO), or a model that imitates
recorded human players (BC). It cannot read your plans, so watch what it does and adapt.</p>
"""


# ----------------------------------------------------------------------------
# Game state
# ----------------------------------------------------------------------------

_sessions: dict[str, dict] = {}  # one game per browser session


def reference_scores(layout: str, partner_label: str) -> str:
    """How this partner scored in the cross-play evaluation, if it was evaluated."""
    scores = evaluation_scores(layout, partner_label)
    parts = []
    if "self" in scores:
        parts.append(f"with itself **{scores['self']:.0f}**")
    if "human_bc" in scores:
        parts.append(f"with the human-like BC partner **{scores['human_bc']:.0f}**")
    if not parts:
        return ""
    return f"In full 400-step evaluation games this partner scored {' and '.join(parts)}."


def describe_ingredients(ingredients) -> str:
    counts = {i: list(ingredients).count(i) for i in ("onion", "tomato")}
    icons = {"onion": "🧅 onion", "tomato": "🍅 tomato"}
    return " + ".join(f"{icons[i]} ×{n}" for i, n in counts.items() if n)


def orders_markdown(session: dict | None) -> str:
    if session is None:
        return ""
    lines = ["**Orders** (any other soup is worth 0):"]
    for order in orders(session["game"]):
        bonus = " ⭐ bonus" if order["bonus"] else ""
        lines.append(f"- {describe_ingredients(order['ingredients'])}: **{order['value']}** pts{bonus}")
    return "\n".join(lines)


def held(player) -> str:
    return player.held_object.name if player.held_object is not None else "nothing"


def status_markdown(session: dict | None) -> str:
    if session is None:
        return "Choose a kitchen and a partner, then press **New game**. Press **H** for instructions."
    game = session["game"]
    you, partner = session["human_seat"], 1 - session["human_seat"]
    players = game.state.players
    steps_left = session["length"] - game.state.timestep
    if session["mode"] == "Real-time":
        clock = f"⏱ {steps_left / session['speed']:.0f} s left"
    else:
        clock = f"Step {game.state.timestep} / {session['length']}"
    lines = [
        f"### Score: {session['score']:.0f} · Soups: {session['soups']} · {clock}",
        f"**You:** {SEATS[you].lower()} · holding {held(players[you])}  \n"
        f"**Partner:** {SEATS[partner].lower()} · {session['partner_label']} · holding {held(players[partner])}",
    ]
    if session["paused"] and not session["over"]:
        lines.append("⏸ **Paused**: press **P** or the Resume button to continue.")
    if session["over"]:
        lines.append(
            f"## Game over! Final score {session['score']:.0f} ({session['soups']} soups)\n"
            "Press **New game** to play again."
        )
        reference = reference_scores(game.layout_name, session["partner_label"])
        if reference:
            lines.append(reference)
    return "\n\n".join(lines)


def save_game(session: dict) -> Path:
    session["log"].update(score=session["score"], soups=session["soups"])
    return save_game_log(session["log"])


def new_session(layout: str, partner_label: str, seat: str, length: int, mode: str, speed_label: str,
                show_intent: bool) -> dict:
    partners = available_partners(layout)
    if partner_label not in partners:
        raise gr.Error("Pick a partner for this kitchen.")
    game = OvercookedGame(layout, repo_src=REPO_SRC)
    obs = game.reset()
    human_seat = SEATS.index(seat)
    model = get_model(partners[partner_label])
    return {
        "game": game,
        "model": model,
        "partner_label": partner_label,
        "human_seat": human_seat,
        "length": int(length),
        "mode": mode,
        "speed": SPEEDS[speed_label],
        "show_intent": bool(show_intent),
        "score": 0.0,
        "soups": 0,
        "over": False,
        "paused": False,
        "help_paused": False,
        "pending": None,  # real-time mode: the move to play on the next tick
        "rng": np.random.default_rng(),
        "partner_probs": action_probs(model, obs[1 - human_seat]),
        "lock": threading.Lock(),
        "log": {
            "layout": layout,
            "partner": partner_label,
            "partner_checkpoint": partners[partner_label],
            "human_seat": human_seat,
            "length": int(length),
            "mode": mode,
            "steps_per_second": SPEEDS[speed_label] if mode == "Real-time" else None,
            "human_actions": [],
            "partner_actions": [],
        },
    }


def advance(session: dict, action_index: int):
    """Play one step: your move plus the partner's move, sampled from the probabilities the arrows show."""
    with session["lock"]:
        if session["over"]:
            return
        game, you = session["game"], session["human_seat"]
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


# ----------------------------------------------------------------------------
# Event handlers
# ----------------------------------------------------------------------------

def pause_button(session: dict | None):
    if session is None or session["mode"] != "Real-time" or session["over"]:
        return gr.update(value="Pause (P)", interactive=False)
    return gr.update(value="Resume (P)" if session["paused"] else "Pause (P)", interactive=True)


def on_new_game(layout, partner_label, seat, length, mode, speed_label, show_intent, request: gr.Request):
    session = new_session(layout, partner_label, seat, length, mode, speed_label, show_intent)
    _sessions[request.session_hash] = session
    return board_html(session), status_markdown(session), orders_markdown(session), pause_button(session)


def run_real_time(request: gr.Request):
    """Tick the game at a steady rate until it ends or a new game replaces it."""
    session = _sessions.get(request.session_hash)
    if session is None or session["mode"] != "Real-time":
        return
    next_tick = time.monotonic()
    shown_paused = False
    while _sessions.get(request.session_hash) is session and not session["over"]:
        delay = next_tick - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        period = 1.0 / session["speed"]
        if session["paused"]:
            next_tick = time.monotonic() + period
            if not shown_paused:
                shown_paused = True
                yield gr.skip(), status_markdown(session), pause_button(session)
            continue
        if shown_paused:
            shown_paused = False
            yield gr.skip(), status_markdown(session), pause_button(session)
        action, session["pending"] = session["pending"], None
        advance(session, STAY if action is None else action)
        yield board_html(session), status_markdown(session), pause_button(session)
        # Keep a steady pace, but never try to "catch up" with a burst of steps after a slow frame.
        next_tick = max(next_tick + period, time.monotonic())


def on_move(action_index: int, request: gr.Request):
    session = _sessions.get(request.session_hash)
    if session is None or session["over"]:
        return gr.skip(), gr.skip()
    if session["mode"] == "Real-time":
        if not session["paused"]:
            session["pending"] = action_index  # played on the next tick
        return gr.skip(), gr.skip()
    advance(session, action_index)
    return board_html(session), status_markdown(session)


def move_handler(action_index: int):
    # A named function with a gr.Request annotation, so Gradio passes the browser session.
    def handler(request: gr.Request):
        return on_move(action_index, request)

    return handler


def on_pause(request: gr.Request):
    session = _sessions.get(request.session_hash)
    if session is not None and session["mode"] == "Real-time" and not session["over"]:
        session["paused"] = not session["paused"]
        session["pending"] = None
    return pause_button(session), status_markdown(session)


def on_show_intent(show_intent: bool, request: gr.Request):
    session = _sessions.get(request.session_hash)
    if session is None:
        return gr.skip()
    session["show_intent"] = bool(show_intent)
    return board_html(session)


def on_speed(speed_label: str, request: gr.Request):
    session = _sessions.get(request.session_hash)
    if session is not None:
        session["speed"] = SPEEDS[speed_label]


def on_open_help(request: gr.Request):
    session = _sessions.get(request.session_hash)
    if session is not None and session["mode"] == "Real-time" and not session["over"] and not session["paused"]:
        session["paused"] = session["help_paused"] = True
    return gr.update(visible=True)


def on_close_help(request: gr.Request):
    session = _sessions.get(request.session_hash)
    if session is not None and session["help_paused"]:
        session["paused"] = session["help_paused"] = False
        session["pending"] = None
    return gr.update(visible=False)


def build_app() -> gr.Blocks:
    no_progress = {"show_progress": "hidden"}
    with gr.Blocks(title="Overcooked with an AI teammate") as app:
        with gr.Column(visible=True, elem_id="help-modal") as help_modal:
            gr.HTML(help_html())
            close_help = gr.Button("Got it, let's cook!", variant="primary")

        gr.Markdown("# 🍲 Cook with an AI teammate")
        with gr.Row():
            layout = gr.Dropdown(LAYOUTS, value=LAYOUTS[0], label="Kitchen")
            initial = list(available_partners(LAYOUTS[0]))
            partner = gr.Dropdown(initial, value=initial[0] if initial else None, label="AI partner")
            seat = gr.Radio(SEATS, value=SEATS[0], label="You play")
        with gr.Row():
            mode = gr.Radio(MODES, value=MODES[0], label="Mode (applies to the next game)")
            speed = gr.Radio(list(SPEEDS), value="Normal (5 steps/s)", label="Speed (real-time)")
            length = gr.Radio(GAME_LENGTHS, value=200, label="Game length (steps)")
        with gr.Row():
            new_button = gr.Button("New game", variant="primary")
            help_button = gr.Button("❓ How to play (H)", elem_id="btn-help")
            show_intent = gr.Checkbox(value=False, label="Show partner's next-move probabilities")
        with gr.Row():
            with gr.Column(scale=3):
                board = gr.HTML(board_html(None), elem_id="board")
            with gr.Column(scale=2):
                status = gr.Markdown(status_markdown(None))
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
                with gr.Row():
                    interact = gr.Button("Interact (Space)", elem_id="btn-interact")
                    pause = gr.Button("Pause (P)", elem_id="btn-pause", interactive=False)

        layout.change(
            lambda name: gr.update(choices=list(available_partners(name)),
                                   value=next(iter(available_partners(name)), None)),
            layout, partner,
        )
        started = new_button.click(
            on_new_game, [layout, partner, seat, length, mode, speed, show_intent],
            [board, status, orders, pause], **no_progress,
        )
        # The tick loop runs for the whole game, so it must not block other events or users.
        started.then(run_real_time, None, [board, status, pause], concurrency_limit=None, **no_progress)
        # Moves skip the queue: in real-time mode they only record the next move.
        for button, name in [(north, "NORTH"), (south, "SOUTH"), (east, "EAST"), (west, "WEST"),
                             (stay, "STAY"), (interact, "INTERACT")]:
            button.click(move_handler(ACTION_NAMES.index(name)), None, [board, status],
                         queue=False, **no_progress)
        pause.click(on_pause, None, [pause, status], queue=False, **no_progress)
        show_intent.change(on_show_intent, show_intent, board, queue=False, **no_progress)
        speed.change(on_speed, speed, None, queue=False)
        help_button.click(on_open_help, None, help_modal, queue=False, **no_progress)
        close_help.click(on_close_help, None, help_modal, queue=False, **no_progress)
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
                       inbrowser=args.open, head=KEYBOARD_JS, css=CSS)


if __name__ == "__main__":
    main()
