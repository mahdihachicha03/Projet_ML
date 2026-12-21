from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from human_agent.model import build_policy

from .env import OvercookedGame

ACTION_DIM = 6


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def critic_input(obs: torch.Tensor, central: bool) -> torch.Tensor:
    """
    obs: [..., 2, W, H, C], one ego-relative view per player.

    Local critic (PPO): each player's value is judged from its own view.
    Central critic (MAPPO): each player's own view is stacked with its
    partner's view along the channels, [..., 2, W, H, 2C].
    """
    if not central:
        return obs
    partner = obs.flip(dims=[-4])
    return torch.cat([obs, partner], dim=-1)


def atomic_save(obj, path: Path):
    """Write to a temporary file, then rename: a crash mid-write never leaves a broken file."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_policy(
    model: nn.Module,
    model_type: str,
    model_kwargs: dict,
    obs_shape,
    path: Path,
    extra: dict | None = None,
):
    # Same keys as human_agent.train_bc, so PolicyAgent / HumanImitationPartner load it.
    atomic_save(
        {
            "model_state_dict": model.state_dict(),
            "obs_shape": tuple(obs_shape),
            "action_dim": ACTION_DIM,
            "model_type": model_type,
            "model_kwargs": model_kwargs,
            **(extra or {}),
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser(description="Self-play PPO / MAPPO on one Overcooked layout")
    parser.add_argument("--layout", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--critic", choices=["local", "central"], default="local",
                        help="local = independent PPO, central = MAPPO")
    parser.add_argument("--arch", choices=["cnn", "attention"], default="cnn",
                        help="Actor encoder; the critic is always a small CNN")
    parser.add_argument("--channels", type=int, default=24, help="CNN width (actor and critic)")
    parser.add_argument("--hidden", type=int, default=128, help="CNN hidden layer size")
    parser.add_argument("--d-model", type=int, default=32, help="Attention token size")
    parser.add_argument("--attn-layers", type=int, default=1,
                        help="Attention layers (1 keeps CPU training time manageable)")
    parser.add_argument("--total-steps", type=int, default=2_000_000, help="Environment steps (all envs)")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=400, help="Steps per env per update")
    parser.add_argument("--horizon", type=int, default=400)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    # A strong early entropy bonus is needed on these layouts: with 0.01 the
    # policy stopped exploring before it ever found the serving counter.
    parser.add_argument("--ent-coef", type=float, default=0.1, help="Entropy bonus at the start")
    parser.add_argument("--ent-coef-end", type=float, default=0.01,
                        help="Entropy bonus at the end, linearly annealed")
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=1600)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--shaping-horizon", type=float, default=None,
                        help="Steps over which the bonus-reward weight decays 1 -> 0 (default: 75%% of --total-steps)")
    parser.add_argument("--save-every", type=int, default=500_000)
    parser.add_argument("--repo-src", default="overcooked_ai/src")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = default)")
    parser.add_argument("--checkpoint-every", type=int, default=10,
                        help="Save resumable training state every N updates")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from OUTPUT_DIR/checkpoint.pt if it exists")
    args = parser.parse_args()

    set_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    ent_coef_end = args.ent_coef_end
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    checkpoint_path = out_dir / "checkpoint.pt"

    games = [OvercookedGame(args.layout, args.repo_src, args.horizon) for _ in range(args.num_envs)]
    obs_shape = games[0].obs_shape
    central = args.critic == "central"
    critic_shape = (*obs_shape[:2], obs_shape[2] * (2 if central else 1))

    # One shared actor plays both seats (self-play); the critic is a separate network.
    cnn_kwargs = {"channels": args.channels, "hidden": args.hidden}
    if args.arch == "attention":
        actor_kwargs = {"d_model": args.d_model, "n_layers": args.attn_layers}
    else:
        actor_kwargs = cnn_kwargs
    actor, actor_type = build_policy(obs_shape, ACTION_DIM, args.arch, **actor_kwargs)
    critic, _ = build_policy(critic_shape, 1, "cnn", **cnn_kwargs)
    actor.to(device)
    critic.to(device)
    # Dropout off throughout: action log-probs must match between rollout and update.
    actor.eval()
    critic.eval()
    optimizer = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()), lr=args.lr, eps=1e-5
    )
    shaping_horizon = args.shaping_horizon or args.total_steps * 0.75

    N, T = args.num_envs, args.rollout_steps
    buf_obs = torch.zeros((T, N, 2, *obs_shape))
    buf_actions = torch.zeros((T, N, 2), dtype=torch.long)
    buf_logp = torch.zeros((T, N, 2))
    buf_values = torch.zeros((T, N, 2))
    buf_rewards = torch.zeros((T, N, 2))
    buf_dones = torch.zeros((T, N))

    next_obs = torch.from_numpy(np.stack([g.reset() for g in games]))
    ep_reward = np.zeros(N)
    ep_soups = np.zeros(N, dtype=np.int64)
    ep_bonus = np.zeros(N)
    recent_rewards: deque[float] = deque(maxlen=50)
    recent_bonus: deque[float] = deque(maxlen=50)
    recent_soups: deque[int] = deque(maxlen=50)

    history = []
    global_step = 0
    best_reward = -np.inf
    next_save = args.save_every
    start_update = 1
    n_updates = max(1, args.total_steps // (N * T))

    if args.resume and checkpoint_path.exists():
        # Games restart from fresh episodes; everything that affects learning is restored.
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        actor.load_state_dict(ckpt["actor"])
        critic.load_state_dict(ckpt["critic"])
        optimizer.load_state_dict(ckpt["optimizer"])
        history = ckpt["history"]
        global_step = ckpt["global_step"]
        best_reward = ckpt["best_reward"]
        next_save = ckpt["next_save"]
        start_update = ckpt["update"] + 1
        recent_rewards.extend(ckpt["recent_rewards"])
        recent_bonus.extend(ckpt["recent_bonus"])
        recent_soups.extend(ckpt["recent_soups"])
        random.setstate(ckpt["rng_python"])
        np.random.set_state(ckpt["rng_numpy"])
        torch.set_rng_state(ckpt["rng_torch"])
        print(f"Resumed from update {ckpt['update']} ({global_step:,} steps)", flush=True)

    start = time.time()
    start_step = global_step

    for update in range(start_update, n_updates + 1):
        frac = 1.0 - (update - 1) / n_updates
        for group in optimizer.param_groups:
            group["lr"] = args.lr * frac
        ent_coef = ent_coef_end + (args.ent_coef - ent_coef_end) * frac

        # ---- 1. Play: collect T steps from every env with the current policy ----
        for t in range(T):
            shaping = max(0.0, 1.0 - global_step / shaping_horizon)
            buf_obs[t] = next_obs
            with torch.no_grad():
                flat = next_obs.reshape(N * 2, *obs_shape).to(device)
                dist = torch.distributions.Categorical(logits=actor(flat))
                actions = dist.sample()
                logp = dist.log_prob(actions)
                values = critic(critic_input(next_obs, central).reshape(N * 2, *critic_shape).to(device))
            actions = actions.reshape(N, 2).cpu()
            buf_actions[t] = actions
            buf_logp[t] = logp.reshape(N, 2).cpu()
            buf_values[t] = values.reshape(N, 2).cpu()

            obs_list = []
            for i, game in enumerate(games):
                obs_i, sparse, shaped, done, info = game.step(int(actions[i, 0]), int(actions[i, 1]))
                # Team reward for soups plus each player's own (decaying) bonus.
                buf_rewards[t, i] = torch.from_numpy(sparse + shaping * shaped)
                buf_dones[t, i] = float(done)
                ep_reward[i] += sparse
                ep_soups[i] += info["soups"]
                ep_bonus[i] += float(shaped.sum())
                if done:
                    recent_rewards.append(float(ep_reward[i]))
                    recent_soups.append(int(ep_soups[i]))
                    recent_bonus.append(float(ep_bonus[i]))
                    ep_reward[i], ep_soups[i], ep_bonus[i] = 0.0, 0, 0.0
                    obs_i = game.reset()
                obs_list.append(obs_i)
            next_obs = torch.from_numpy(np.stack(obs_list))
            global_step += N

        # ---- 2. Advantages (GAE): was each move better or worse than the critic expected? ----
        with torch.no_grad():
            next_value = critic(
                critic_input(next_obs, central).reshape(N * 2, *critic_shape).to(device)
            ).reshape(N, 2).cpu()
        advantages = torch.zeros((T, N, 2))
        last_gae = torch.zeros((N, 2))
        for t in reversed(range(T)):
            not_done = (1.0 - buf_dones[t]).unsqueeze(-1)
            following = next_value if t == T - 1 else buf_values[t + 1]
            delta = buf_rewards[t] + args.gamma * following * not_done - buf_values[t]
            last_gae = delta + args.gamma * args.gae_lambda * not_done * last_gae
            advantages[t] = last_gae
        returns = advantages + buf_values

        # ---- 3. Update actor and critic with the clipped PPO objective ----
        b_obs = buf_obs.reshape(T * N * 2, *obs_shape)
        b_critic_obs = critic_input(buf_obs, central).reshape(T * N * 2, *critic_shape)
        b_actions = buf_actions.reshape(-1)
        b_logp = buf_logp.reshape(-1)
        b_adv = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        batch = b_actions.numel()

        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
        for _ in range(args.update_epochs):
            perm = torch.randperm(batch)
            for lo in range(0, batch, args.minibatch_size):
                idx = perm[lo:lo + args.minibatch_size]
                dist = torch.distributions.Categorical(logits=actor(b_obs[idx].to(device)))
                new_logp = dist.log_prob(b_actions[idx].to(device))
                entropy = dist.entropy().mean()
                log_ratio = new_logp - b_logp[idx].to(device)
                ratio = log_ratio.exp()

                adv = b_adv[idx].to(device)
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                policy_loss = torch.max(
                    -adv * ratio,
                    -adv * torch.clamp(ratio, 1 - args.clip, 1 + args.clip),
                ).mean()
                new_values = critic(b_critic_obs[idx].to(device)).squeeze(-1)
                value_loss = 0.5 * (new_values - b_returns[idx].to(device)).pow(2).mean()
                loss = policy_loss + args.vf_coef * value_loss - ent_coef * entropy

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(actor.parameters()) + list(critic.parameters()), args.max_grad_norm
                )
                optimizer.step()

                with torch.no_grad():
                    stats["policy_loss"].append(policy_loss.item())
                    stats["value_loss"].append(value_loss.item())
                    stats["entropy"].append(entropy.item())
                    stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                    stats["clip_frac"].append(((ratio - 1).abs() > args.clip).float().mean().item())

        # ---- 4. Log and save ----
        mean_reward = float(np.mean(recent_rewards)) if recent_rewards else 0.0
        mean_soups = float(np.mean(recent_soups)) if recent_soups else 0.0
        # Unweighted bonus points per game: shows progress before any soup is served.
        mean_bonus = float(np.mean(recent_bonus)) if recent_bonus else 0.0
        row = {
            "update": update,
            "steps": global_step,
            "episode_reward": mean_reward,
            "episode_soups": mean_soups,
            "episode_bonus": mean_bonus,
            "shaping_weight": max(0.0, 1.0 - global_step / shaping_horizon),
            "steps_per_sec": (global_step - start_step) / (time.time() - start),
            **{k: float(np.mean(v)) for k, v in stats.items()},
        }
        history.append(row)
        print(
            f"update {update:4d}/{n_updates} | steps {global_step:>9,} | reward {mean_reward:6.1f} "
            f"| soups {mean_soups:5.2f} | bonus {mean_bonus:5.1f} | shaping {row['shaping_weight']:.2f} "
            f"| entropy {row['entropy']:.3f} | kl {row['approx_kl']:.4f} | {row['steps_per_sec']:.0f} steps/s",
            flush=True,
        )

        meta = {"layout": args.layout, "critic": args.critic, "steps": global_step, "seed": args.seed}
        # Only trust the "best" score once the bonus reward no longer inflates behavior.
        if row["shaping_weight"] == 0.0 and recent_rewards and mean_reward > best_reward:
            best_reward = mean_reward
            save_policy(actor, actor_type, actor_kwargs, obs_shape, out_dir / "best_actor.pt",
                        {**meta, "train_episode_reward": mean_reward})
        if global_step >= next_save:
            save_policy(actor, actor_type, actor_kwargs, obs_shape, out_dir / f"actor_{global_step}.pt", meta)
            next_save += args.save_every
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        if update % args.checkpoint_every == 0 or update == n_updates:
            atomic_save(
                {
                    "actor": actor.state_dict(),
                    "critic": critic.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "update": update,
                    "global_step": global_step,
                    "history": history,
                    "best_reward": best_reward,
                    "next_save": next_save,
                    "recent_rewards": list(recent_rewards),
                    "recent_bonus": list(recent_bonus),
                    "recent_soups": list(recent_soups),
                    "rng_python": random.getstate(),
                    "rng_numpy": np.random.get_state(),
                    "rng_torch": torch.get_rng_state(),
                },
                checkpoint_path,
            )

    torch.save(critic.state_dict(), out_dir / "final_critic.pt")
    # final_actor.pt is written last: its presence marks the run as finished.
    save_policy(actor, actor_type, actor_kwargs, obs_shape, out_dir / "final_actor.pt",
                {"layout": args.layout, "critic": args.critic, "steps": global_step, "seed": args.seed})
    print(f"Done in {(time.time() - start) / 60:.1f} min. Saved to {out_dir}")


if __name__ == "__main__":
    main()
