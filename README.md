# Overcooked-AI: Human-Agent / Behavioral Cloning Starter

This starter implements the **human imitation partner** described in the CS495 proposal. It deliberately focuses on the supervised-learning side first. The resulting policy is intended to be loaded as a **test/evaluation partner** for an RL-controlled agent; it is not silently inserted into PPO/MAPPO training.

## What this implements

1. Load a cleaned Overcooked human-gameplay DataFrame (`.pickle`, `.pkl`, or `.csv`).
2. Split by `trial_id` before expanding rows into player-specific samples, avoiding frame-level leakage.
3. For each row, create two supervised examples:
   - input: state encoded from player 0's perspective; target: player 0's action;
   - input: state encoded from player 1's perspective; target: player 1's action.
4. Train a PyTorch policy using cross-entropy.
5. Report accuracy and macro-F1 on validation/test trajectories.
6. Load the trained policy as a partner that maps an Overcooked state to an action.

The encoder/action mapping is isolated behind an adapter because the exact import paths and function signatures must match the checkout of `overcooked_ai` / `human_aware_rl` that your team installs.

## 1. Environment

Use a Python environment compatible with your pinned Overcooked-AI checkout. Install the dependencies:

```bash
pip install -r requirements.txt
```

Also install the Overcooked repositories according to their own setup instructions. Keep the repository commit/hash in your report so the results are reproducible.

## 2. Implement the repository adapter

Copy `adapters/overcooked_adapter_template.py` to (for example) `adapters/my_overcooked_adapter.py` and complete the TODOs.

The adapter must implement:

```python
class OvercookedAdapter:
    def encode_state(self, state, player_idx: int):
        """Return a NumPy array, e.g. (width, height, 26) or (96,)."""

    def action_to_index(self, action) -> int:
        """Use the repository's Action.ACTION_TO_INDEX mapping; do not assume order."""

    def index_to_action(self, index: int):
        """Convert a predicted class index back to the repository's Action value."""
```

Important: for player 1, `encode_state` must represent player 1 as the ego player and player 0 as the partner if the selected encoding is ego-relative. Do not just reuse player 0's tensor unchanged. Verify the actual output shape and channel semantics in your installed checkout.

## 3. Prepare the imitation dataset

Point `--input` at a **cleaned** DataFrame, not raw browser event logs:

```bash
python -m human_agent.prepare_dataset \
  --input /path/to/clean_2019_hh_trials_train.pickle \
  --adapter adapters.my_overcooked_adapter:OvercookedAdapter \
  --output data/human_bc.npz \
  --test-frac 0.15 --val-frac 0.15 --seed 42
```

If the repository already provides an official train/test split, the best practice is to preserve its test file untouched and split the official training trials into train/validation. Do not merge official train and test files and randomly split individual frames.

Expected columns are `state`, `joint_action`, and `trial_id`. The data specification also lists `reward`, `time_left`, `score`, `time_elapsed`, `cur_gameloop`, and `layout_name`; these can be retained for analysis, but BC does not need them as targets. The `joint_action` value must contain two actions, one for each player.

Pickle files can execute code when loaded. Only load pickle files from a source you trust.

## 4. Train the human imitation policy

```bash
python -m human_agent.train_bc \
  --data data/human_bc.npz \
  --output-dir runs/human_bc \
  --epochs 60 --batch-size 128 --lr 3e-4 --patience 10
```

Model selection is based on validation macro-F1. The best checkpoint and metadata are saved to `runs/human_bc/`.

- A 1-D observation shape (for example `(96,)`) selects an MLP.
- A 3-D observation shape (for example `(width, height, 26)`) selects a CNN.
- The CNN expects channels-last arrays from the adapter and converts them to PyTorch channels-first format internally.

The default loss is ordinary cross-entropy. The script supports optional class weighting (`--class-weight balanced`), but compare it against the unweighted model: weighting can improve rare-action recall while making the partner less representative of human action frequencies.

## 5. Use it as an evaluation partner

```python
from adapters.my_overcooked_adapter import OvercookedAdapter
from human_agent.partner import HumanImitationPartner

adapter = OvercookedAdapter()
human_partner = HumanImitationPartner(
    checkpoint_path="runs/human_bc/best_policy.pt",
    adapter=adapter,
    device="cpu",
    deterministic=False,  # argmax gets stuck on STAY in real games; sample instead
)

# At each environment step, from the state seen by this player:
action_for_player_1 = human_partner.act(overcooked_state, player_idx=1)
```

The exact point where this action is inserted depends on your rollout wrapper. In a two-player environment, pair the learned RL agent with this policy in the other player slot and step the environment with the joint action expected by your installed API.

## 6. Evaluation that matters

Do not judge the human partner only by classification accuracy. Report both:

- **Imitation quality:** held-out action accuracy, macro-F1, per-action precision/recall, confusion matrix, and action-frequency comparison.
- **Cooperation quality:** soups delivered / final score when the RL agent is paired with the BC partner, over the same layouts and random seeds used for other partners.

Keep the BC partner fixed across RL methods. Evaluate the RL agent with (a) its training/self-play partner, (b) independently trained partners, and (c) this held-out human-BC partner. Report mean and standard deviation across seeds.

## 7. Play full games (`rl.play`)

`rl/env.py` (`OvercookedGame`) runs the repository's game rules and returns both players' observations in the same padded `(11, 5, 26)` encoding as the BC dataset, so BC models and RL agents read identical inputs. Agents are given as specs: `random`, `stay`, `sample:PATH` (sample from a checkpoint's action probabilities) or `greedy:PATH` (always the most likely action).

```powershell
python -m rl.play --layout counter_circuit --episodes 10 `
  --agent-a sample:runs/2020_human_bc_baseline/best_policy.pt `
  --agent-b sample:runs/2020_human_bc_baseline/best_policy.pt
```

Seats alternate between games. The output reports mean score, soups delivered, and each agent's action frequencies.

Use `sample:` for BC partners. With `greedy:`, two BC agents score 0 on every layout, because the most likely human action is almost always STAY. In sampled games, the baseline BC model stays still 54–71% of the time and presses INTERACT 5–11% of the time, close to the human data (about 66% and 7%). The class-balanced model stays still only 20–33% of the time and presses INTERACT about 33% of the time. The baseline is therefore used as the fixed human partner (`human_bc`).

## 8. Train RL agents (`rl.ppo`)

One script trains all three methods by self-play: one shared actor controls both players, each from its own point of view.

| Method | Flags | Critic |
|---|---|---|
| PPO | `--critic local --arch cnn` | Sees the player's own view |
| MAPPO | `--critic central --arch cnn` | Sees both players' views, stacked into 52 channels (training only) |
| MAPPO + attention | `--critic central --arch attention` | As MAPPO; the actor uses one self-attention layer over grid cells (each cell is a token) |

```powershell
python -m rl.ppo --layout soup_coordination --critic central --output-dir runs/rl/soup_coordination/mappo_s0 --seed 0
```

Outputs: `final_actor.pt` (same checkpoint keys as the BC models, so `rl.play`, `rl.evaluate` and `HumanImitationPartner` can load it), `best_actor.pt`, periodic `actor_<steps>.pt`, `history.json` (learning curve), `config.json` and `checkpoint.pt`. Default model sizes are small CNNs (24 channels), similar to the original Overcooked PPO; the BC-sized network trained about 4× slower on CPU.

`checkpoint.pt` holds the full training state and is rewritten about every 10 updates. It is written to a temporary file and then renamed, so a crash never corrupts it. Rerunning the same command with `--resume` continues from it. `final_actor.pt` is written last, so its presence means the run finished.

**Reward shaping.** The real reward (soups delivered) is too rare for agents that start out random. During training, each player also earns bonus rewards; their weight decays from 1 to 0 over the first 75% of training, so the final agent optimizes the real score.
In these 2020 layouts a soup that matches no order is worth 0, so every bonus is tied to soups that can score:
- The repository's bonuses: ingredient into a pot (+3), useful dish pickup (+3), filling a dish with soup (+5). The ingredient bonus is paid only when the pot can still make a soup worth points (the repository's own "viable potting" test). The +5 is paid only when the soup matches an order. Without these limits, agents on `counter_circuit` farmed bonuses by cooking worthless one-onion soups.
- Starting to cook a soup that matches an order (+3). The 2020 layouts need an explicit interact to start cooking, which the repository does not reward.
- Carrying items toward where they are needed: about +1 per step closer, −1 per step away.
  - Soup is carried toward a serving counter.
  - An ingredient is carried toward the nearest pot that can still use it: not full, not cooking, and still able to make a soup that matches an order.
  - Dropping the item, or potting it uselessly, takes the gain back; viable potting and delivering keep it.
  - This is potential-based shaping (F = γΦ(s′) − Φ(s), γ = 0.99), so it cannot be farmed, and standing still while holding an item costs a little every step.

  Without it, agents on `cramped_corridor` picked soups up but never carried them to the counter, and agents on `counter_circuit` never carried ingredients around the ring to the pots. Earlier versions also taught agents to park next to a pot holding a dish, or an ingredient for a full pot, instead of starting to cook. That is why dishes get no carrying bonus and ingredients only count toward pots that can use them.

**Exploration.** The entropy bonus starts high (0.1) and anneals to 0.01. With a constant 0.01, agents on `cramped_corridor` stopped exploring and delivered no soups at all.

## 9. Cross-play evaluation (`rl.evaluate`)

Plays every pair of agents (both seats) and groups results by method. Name trained agents `method/seed`. Names without `/` are fixed partners.

```powershell
python -m rl.evaluate --layout soup_coordination --episodes 10 --output-dir runs/rl/soup_coordination/eval --agents `
  ppo/s0=sample:runs/rl/soup_coordination/ppo_s0/final_actor.pt `
  ppo/s1=sample:runs/rl/soup_coordination/ppo_s1/final_actor.pt `
  human_bc=sample:runs/2020_human_bc_baseline/best_policy.pt
```

For each method, the summary reports mean score with: `self` (its training partner), `cross-seed` (same method, different seed: an unfamiliar AI) and each fixed partner such as `human_bc`. The drop from `self` to `human_bc` measures how well the method generalizes to a human-like partner.

## 10. Run all experiments (`rl.run_queue`)

The plan is 10 training runs of 2M steps each, then cross-play evaluation per layout:
- PPO and MAPPO on `cramped_corridor` and `soup_coordination`, 2 seeds each;
- MAPPO + attention with 2 seeds on `cramped_corridor` only, to fit a ~10 hour CPU budget.

`counter_circuit` is left out by default. Its valid orders all need an onion *and* a tomato, fetched from the far side of a ring, and with the final reward shaping its agents did not learn at all: the policy was unchanged after 350k steps. Earlier shaping versions got stuck in useless loops there. Add it back with `--layouts cramped_corridor counter_circuit soup_coordination`.

```powershell
.\scripts\start_training.ps1                        # starts the queue in a minimized window
.\.venv\Scripts\python.exe -m rl.run_queue --list    # what is finished / in progress
```

- Runs 2 jobs at a time (`--workers`), with 4 PyTorch threads each (`--threads`).
- **Safe to interrupt.** After a crash, a shutdown or closing the window, run `start_training.ps1` again. Finished runs are skipped and interrupted runs resume from their last checkpoint. A run that crashes is retried twice automatically.
- Keeps Windows from sleeping while it runs. It cannot prevent a shutdown from closing the lid or a flat battery, so keep the laptop plugged in.
- `runs/rl/queue.log` records what started, finished or failed. Each run's progress is in `runs/rl/<layout>/<method>_s<seed>/train.log`.
- Results: `runs/rl/<layout>/eval/summary.json` and `matrix_reward.csv`.

## 11. Play with a trained agent (`rl.demo`)

A browser demo where you cook together with any trained agent or with the human-like BC model.

```powershell
python -m rl.demo --open        # http://127.0.0.1:7860
```

- **Instructions:** a "How to play" window opens on first load. It explains the goal, the six cooking steps (illustrated with the game's own sprites), scoring and controls. Reopen it with **H**; a real-time game pauses while it is open.
- **Setup:** pick a kitchen, a partner and which chef you play, then press **New game**. The partner list shows every finished run in `runs/rl/<layout>/` plus the BC model, so `counter_circuit` only offers the BC partner.
- **Real-time mode (default):** the game ticks on its own at 3, 5 or 8 steps per second. Your latest key press is your move for the next tick (otherwise you stay), holding an arrow keeps walking, and the partner keeps working while you think. **P** pauses.
- **Step-by-step mode:** the game waits for you, and every key press is one step.
- **Controls:** arrow keys move, **Space** interacts, **S** stays; the on-screen buttons do the same.
- **Partner's intentions:** "Show partner's next-move probabilities" draws the partner's action probabilities on the board. The partner samples its move from exactly these probabilities.
- **End of game:** the final score is shown next to the partner's cross-play evaluation scores. Each finished game is saved to `runs/demo_games/` (layout, partner, mode, speed, both players' moves, score), which can be used to report results with real human players.
- **Smooth display:** the board is sent as an inline image (about 11 KB, built in about 15 ms) with Gradio's loading overlay turned off, so frames swap without flicker.
- **Sharing:** `--share` creates a temporary public link so others can play over the internet; anyone with the link can use your computer's CPU while it is open.

### Version 2: browser-rendered game (`rl.web`)

A rebuilt demo with much smoother, higher-quality graphics. Version 1 above is kept unchanged.

```powershell
python -m rl.web --open         # http://127.0.0.1:8000
```

- **How it works:** the browser draws and animates the kitchen itself, at the screen's frame rate. The server (`rl/web/server.py`, FastAPI) only runs the game rules and the AI at a fixed tick rate, and streams each new state over a WebSocket.
- **Visuals:** chefs glide between tiles instead of jumping. The art is crisp vector graphics at any screen size. Pots show their ingredients, a cooking-progress ring with a countdown and steam, and glow green when ready. Deliveries show a floating score (or "+0 not an order") with confetti and a chime.
- **Screens:** a start menu with kitchen previews, a "How to play" screen, a pause overlay, a 3-2-1 countdown, and a game-over screen that compares your score with the agent's evaluation scores.
- **Modes:** play as the blue or green chef, or **watch two AIs** (any pair of trained agents or the BC model), which is useful in a presentation.
- **Controls:** arrows or WASD move (hold to keep walking), Space/E interacts, P/Esc pauses, I shows the AI's next-move probabilities, M toggles sound, H shows the help. On-screen buttons work with mouse or touch.
- **Logs:** games are saved to `runs/demo_games/` like version 1, with `"version": "web"` and both players' moves.
- **Shared code:** `rl/demo_core.py` holds the logic both versions use (partner list, model loading, evaluation scores, orders, game logs).
- **Other devices:** `--host 0.0.0.0` lets phones or laptops on the same network play at `http://<your-ip>:8000`.

Version 1's board is drawn with the repository's own `StateVisualizer` (pygame). Its module imports IPython and ipywidgets for Jupyter helpers that the demo does not use, so the demo registers empty stand-ins when those packages are not installed.


