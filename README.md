<<<<<<< HEAD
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
    deterministic=True,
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

## Suggested first milestone

Before training PPO or MAPPO, make one short human trajectory pass this entire pipeline: load -> inspect -> encode both player perspectives -> train BC -> produce one legal action in the environment. Then scale to the full dataset and layouts.
=======
# Projet_ML
>>>>>>> 53f3407ccf6a56965e8f304dda508abe6c7b19a8
