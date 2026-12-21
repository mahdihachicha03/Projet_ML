"""
Overcooked web demo, version 2.

The browser draws and animates the kitchen at 60 frames per second; this
server only runs the game rules and the AI partner(s) at a fixed tick rate and
streams each new state over a WebSocket. (Version 1, rl.demo, renders images
on the server with Gradio and is kept unchanged.)

    python -m rl.web --open          # http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import threading
import webbrowser
from collections import deque
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..demo_core import (
    LAYOUTS,
    REPO_SRC,
    action_probs,
    available_partners,
    evaluation_scores,
    get_model,
    orders,
    save_game_log,
)
from ..env import OvercookedGame
from ..play import ACTION_NAMES

STATIC_DIR = Path(__file__).parent / "static"
SPEEDS = {"slow": 3, "normal": 5, "fast": 8}  # game steps per second
LENGTHS = [100, 200, 400]
STAY = ACTION_NAMES.index("STAY")

app = FastAPI(title="Overcooked with an AI teammate")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
_terrain_cache: dict[str, list[str]] = {}


def terrain(layout: str) -> list[str]:
    if layout not in _terrain_cache:
        mdp = OvercookedGame(layout, repo_src=REPO_SRC).mdp
        _terrain_cache[layout] = ["".join(row) for row in mdp.terrain_mtx]
    return _terrain_cache[layout]


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/options")
def options():
    layouts = []
    for layout in LAYOUTS:
        partners = list(available_partners(layout))
        if partners:
            layouts.append({"name": layout, "terrain": terrain(layout), "partners": partners})
    return {"layouts": layouts, "lengths": LENGTHS, "speeds": SPEEDS}


def object_json(obj) -> dict:
    data = {"name": obj.name, "pos": list(obj.position)}
    if obj.name == "soup":
        data["ingredients"] = list(obj.ingredients)
        data["cooking"] = bool(obj.is_cooking)
        data["ready"] = bool(obj.is_ready)
        if not obj.is_idle:
            data["tick"] = int(obj._cooking_tick)
            data["cook_time"] = int(obj.cook_time)
    return data


class Match:
    """One game in progress. seats[i] is None for the human player, else the AI's label."""

    def __init__(self, layout: str, seats: list[str | None], length: int, speed: str):
        partners = available_partners(layout)
        for label in seats:
            if label is not None and label not in partners:
                raise ValueError(f"Unknown partner {label!r} for {layout}")
        if layout not in LAYOUTS or length not in LENGTHS or speed not in SPEEDS:
            raise ValueError("Invalid game settings")
        self.game = OvercookedGame(layout, repo_src=REPO_SRC)
        self.obs = self.game.reset()
        self.seats = seats
        self.models = [get_model(partners[label]) if label else None for label in seats]
        self.length = length
        self.speed = speed
        self.paused = True  # the browser unpauses after its countdown
        self.over = False
        self.score = 0.0
        self.soups = 0
        self.queue: deque[int] = deque(maxlen=2)  # human moves waiting for the next tick
        self.rng = np.random.default_rng()
        self.probs = [None, None]
        self._update_probs()
        human = [i for i, label in enumerate(seats) if label is None]
        self.log = {
            "version": "web",
            "layout": layout,
            "seats": ["human" if label is None else label for label in seats],
            "partner": next((label for label in seats if label), None),
            "human_seat": human[0] if human else None,
            "length": length,
            "steps_per_second": SPEEDS[speed],
            "actions": [[], []],
        }

    def _update_probs(self):
        for i, model in enumerate(self.models):
            self.probs[i] = action_probs(model, self.obs[i]) if model is not None else None

    def step(self) -> tuple[list[int], list[dict]]:
        actions = []
        for i, probs in enumerate(self.probs):
            if probs is None:
                actions.append(self.queue.popleft() if self.queue else STAY)
            else:
                actions.append(int(self.rng.choice(len(ACTION_NAMES), p=probs)))
        self.obs, sparse, _, _, info = self.game.step(*actions)
        self.score += sparse
        self.soups += info["soups"]
        for i, action in enumerate(actions):
            self.log["actions"][i].append(ACTION_NAMES[action])
        events = [
            {"type": "delivery", "player": i, "points": info["points"][i]}
            for i in range(2) if info["delivered"][i]
        ]
        if self.game.state.timestep >= self.length:
            self.over = True
            self.log.update(score=self.score, soups=self.soups)
            save_game_log(self.log)
        else:
            self._update_probs()
        return actions, events

    def snapshot(self) -> dict:
        state = self.game.state
        return {
            "timestep": int(state.timestep),
            "score": self.score,
            "soups": self.soups,
            "players": [
                {
                    "pos": list(p.position),
                    "dir": list(p.orientation),
                    "held": object_json(p.held_object) if p.held_object is not None else None,
                }
                for p in state.players
            ],
            "objects": [object_json(obj) for obj in state.objects.values()],
            "probs": [None if p is None else [round(float(x), 4) for x in p] for p in self.probs],
        }


async def run_match(ws: WebSocket, conn: dict, match: Match):
    """Advance the game at a steady rate until it ends or another match replaces it."""
    loop = asyncio.get_running_loop()
    next_tick = loop.time()
    while not match.over and conn.get("match") is match:
        if match.paused:
            await asyncio.sleep(0.03)
            next_tick = loop.time()
            continue
        delay = next_tick - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
            if conn.get("match") is not match or match.paused:
                continue
        actions, events = match.step()
        await ws.send_json({
            "type": "state",
            "state": match.snapshot(),
            "actions": [ACTION_NAMES[a] for a in actions],
            "events": events,
        })
        # Steady pace, without a burst of catch-up steps after a slow tick.
        next_tick = max(next_tick + 1.0 / SPEEDS[match.speed], loop.time())
    if match.over and conn.get("match") is match:
        layout = match.log["layout"]
        reference = evaluation_scores(layout, match.log["partner"]) if match.log["partner"] else {}
        await ws.send_json({"type": "over", "score": match.score, "soups": match.soups, "reference": reference})


def start_message(match: Match) -> dict:
    return {
        "type": "init",
        "layout": match.log["layout"],
        "terrain": terrain(match.log["layout"]),
        "orders": orders(match.game),
        "seats": match.seats,
        "length": match.length,
        "steps_per_second": SPEEDS[match.speed],
        "state": match.snapshot(),
    }


@app.websocket("/ws")
async def play(ws: WebSocket):
    await ws.accept()
    conn: dict = {"match": None, "task": None}
    try:
        while True:
            message = await ws.receive_json()
            kind = message.get("type")
            match: Match | None = conn["match"]
            if kind == "start":
                if conn["task"] is not None:
                    conn["task"].cancel()
                try:
                    match = Match(
                        message["layout"],
                        [message["seats"][0], message["seats"][1]],
                        int(message["length"]),
                        message["speed"],
                    )
                except (KeyError, ValueError, TypeError, IndexError) as error:
                    await ws.send_json({"type": "error", "message": str(error)})
                    continue
                conn["match"] = match
                await ws.send_json(start_message(match))
                conn["task"] = asyncio.create_task(run_match(ws, conn, match))
            elif match is None:
                continue
            elif kind == "action":
                action = message.get("action")
                if isinstance(action, int) and 0 <= action < len(ACTION_NAMES) and not match.paused:
                    # A held key only refills an empty queue, so holding never builds a backlog.
                    if not (message.get("held") and match.queue):
                        match.queue.append(action)
            elif kind == "pause":
                match.paused = bool(message.get("paused"))
                match.queue.clear()
            elif kind == "speed" and message.get("speed") in SPEEDS:
                match.speed = message["speed"]
            elif kind == "quit":
                conn["match"] = None
    except WebSocketDisconnect:
        pass
    finally:
        conn["match"] = None
        if conn["task"] is not None:
            conn["task"].cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await conn["task"]


def main():
    parser = argparse.ArgumentParser(description="Overcooked web demo (version 2)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Use 0.0.0.0 to let other devices on your network play")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="Open the browser automatically")
    args = parser.parse_args()
    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
    print(f"Overcooked demo v2 running at {url}  (Ctrl+C to stop)")
    if args.open:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
