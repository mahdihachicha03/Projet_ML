from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from .agents import make_agent
from .env import OvercookedGame
from .play import play_episodes


def parse_agents(items: list[str]) -> dict[str, str]:
    agents = {}
    for item in items:
        name, sep, spec = item.partition("=")
        if not sep or not name or not spec:
            raise ValueError(f"Expected NAME=SPEC, got {item!r}")
        if name in agents:
            raise ValueError(f"Duplicate agent name {name!r}")
        agents[name] = spec
    return agents


def summarize(names: list[str], scores: dict[tuple[str, str], list[float]]) -> list[dict]:
    """
    Group by method, where an agent named "mappo/s1" belongs to method "mappo".
    Names without "/" (e.g. "human_bc") are fixed partners, not trained methods.

    For each method, report mean score with:
      self        - an agent paired with a copy of itself (its training condition)
      cross-seed  - same method, different training seed (an unfamiliar AI partner)
      <partner>   - each fixed partner, e.g. the human-BC model
    """
    methods = sorted({n.split("/")[0] for n in names if "/" in n})
    partners = [n for n in names if "/" not in n]
    rows = []
    for method in methods:
        members = [n for n in names if n.split("/")[0] == method and "/" in n]
        groups = {
            "self": [scores[(m, m)] for m in members],
            "cross-seed": [scores[(a, b)] for a in members for b in members if a != b],
        }
        for partner in partners:
            groups[partner] = [scores[(m, partner)] for m in members]
        for condition, lists in groups.items():
            if not lists:
                continue
            values = np.concatenate(lists)
            rows.append({
                "method": method,
                "partner": condition,
                "mean": float(values.mean()),
                "std": float(values.std()),
                "games": int(values.size),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Cross-play evaluation: every agent with every agent")
    parser.add_argument("--layout", required=True)
    parser.add_argument("--agents", nargs="+", required=True,
                        help="NAME=SPEC, e.g. ppo/s0=sample:runs/rl/ppo_s0/final_actor.pt "
                             "human_bc=sample:runs/2020_human_bc_baseline/best_policy.pt")
    parser.add_argument("--episodes", type=int, default=10, help="Games per pair (seats alternate)")
    parser.add_argument("--metric", choices=["reward", "soups"], default="reward")
    parser.add_argument("--horizon", type=int, default=400)
    parser.add_argument("--repo-src", default="overcooked_ai/src")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    specs = parse_agents(args.agents)
    names = list(specs)
    game = OvercookedGame(args.layout, repo_src=args.repo_src, horizon=args.horizon)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scores: dict[tuple[str, str], list[float]] = {}
    details = []
    pairs = list(itertools.combinations_with_replacement(names, 2))
    for k, (a, b) in enumerate(pairs):
        seed = args.seed + 1000 * k
        # Separate instances so each seat has its own random stream.
        result = play_episodes(
            game, make_agent(specs[a], seed=seed), make_agent(specs[b], seed=seed + 1),
            args.episodes, swap_seats=True,
        )
        values = result["rewards"] if args.metric == "reward" else result["soups"]
        scores[(a, b)] = scores[(b, a)] = values
        details.append({"agent_a": a, "agent_b": b, **result})
        print(f"[{k + 1}/{len(pairs)}] {a} + {b}: {args.metric} "
              f"{np.mean(values):.1f} +/- {np.std(values):.1f}", flush=True)

    with open(out_dir / f"matrix_{args.metric}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] + names)
        for a in names:
            writer.writerow([a] + [f"{np.mean(scores[(a, b)]):.2f}" for b in names])

    summary = summarize(names, scores)
    (out_dir / "details.json").write_text(json.dumps(details, indent=2))
    (out_dir / "summary.json").write_text(json.dumps(
        {"layout": args.layout, "metric": args.metric, "episodes_per_pair": args.episodes,
         "agents": specs, "summary": summary}, indent=2))

    print(f"\n{args.layout} - mean {args.metric} per game")
    print(f"{'method':<16}{'partner':<16}{'mean':>8}{'std':>8}{'games':>7}")
    for row in summary:
        print(f"{row['method']:<16}{row['partner']:<16}{row['mean']:>8.1f}{row['std']:>8.1f}{row['games']:>7}")


if __name__ == "__main__":
    main()
