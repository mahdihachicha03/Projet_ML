from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .agents import make_agent
from .env import OvercookedGame

ACTION_NAMES = ["NORTH", "SOUTH", "EAST", "WEST", "STAY", "INTERACT"]


def play_episodes(game: OvercookedGame, agent_a, agent_b, episodes: int, swap_seats: bool = True) -> dict:
    """
    Play full games between two agents.

    With swap_seats, agent A takes seat 0 in even episodes and seat 1 in odd
    ones, so neither agent is favored by a starting position.
    """
    rewards, soups = [], []
    action_counts = {"a": np.zeros(6, dtype=np.int64), "b": np.zeros(6, dtype=np.int64)}
    for episode in range(episodes):
        a_seat = 1 if (swap_seats and episode % 2 == 1) else 0
        seats = [agent_b, agent_b]
        seats[a_seat] = agent_a
        keys = ["b", "b"]
        keys[a_seat] = "a"

        obs = game.reset()
        total_reward, total_soups, done = 0.0, 0, False
        while not done:
            a0 = seats[0].act(obs[0])
            a1 = seats[1].act(obs[1])
            action_counts[keys[0]][a0] += 1
            action_counts[keys[1]][a1] += 1
            obs, sparse, _, done, info = game.step(a0, a1)
            total_reward += sparse
            total_soups += info["soups"]
        rewards.append(total_reward)
        soups.append(total_soups)

    def freqs(counts):
        return {name: float(c / max(1, counts.sum())) for name, c in zip(ACTION_NAMES, counts)}

    return {
        "layout": game.layout_name,
        "episodes": episodes,
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "soups_mean": float(np.mean(soups)),
        "soups_std": float(np.std(soups)),
        "rewards": rewards,
        "soups": soups,
        "action_freq_a": freqs(action_counts["a"]),
        "action_freq_b": freqs(action_counts["b"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Play full Overcooked games between two agents")
    parser.add_argument("--layout", required=True)
    parser.add_argument("--agent-a", required=True, help="random | stay | sample:PATH | greedy:PATH")
    parser.add_argument("--agent-b", required=True, help="random | stay | sample:PATH | greedy:PATH")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=400)
    parser.add_argument("--no-swap-seats", action="store_true")
    parser.add_argument("--repo-src", default="overcooked_ai/src")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="Optional JSON file for the results")
    args = parser.parse_args()

    game = OvercookedGame(args.layout, repo_src=args.repo_src, horizon=args.horizon)
    agent_a = make_agent(args.agent_a, seed=args.seed)
    agent_b = make_agent(args.agent_b, seed=args.seed + 1)
    result = play_episodes(game, agent_a, agent_b, args.episodes, swap_seats=not args.no_swap_seats)
    result["agent_a"] = args.agent_a
    result["agent_b"] = args.agent_b

    print(f"{args.layout}: A={args.agent_a}  B={args.agent_b}  ({args.episodes} episodes)")
    print(f"  reward {result['reward_mean']:.1f} +/- {result['reward_std']:.1f}"
          f" | soups {result['soups_mean']:.2f} +/- {result['soups_std']:.2f}")
    for key in ("a", "b"):
        freq = result[f"action_freq_{key}"]
        print(f"  {key.upper()} actions: " + "  ".join(f"{n}={v:.2f}" for n, v in freq.items()))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
