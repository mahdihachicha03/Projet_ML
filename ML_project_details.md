# Cooperative AI Agents on Overcooked-AI: Human-Agent / Behavioral Cloning

**Course:** CS495 Deep Learning, Fall 2026  
**Project theme:** Robotics, Simulation & Gaming AI  
**Current focus:** Learning a human-like partner from recorded Overcooked gameplay  
**Implementation:** Python, PyTorch, NumPy, Pandas, and the original HumanCompatibleAI Overcooked-AI repository

---

## 1. Project overview

Overcooked-AI is a two-player cooperative cooking game. Both players share a kitchen and must coordinate movement and interactions to prepare and deliver soups. The project studies whether an AI agent trained to cooperate with other agents can also work effectively with an unfamiliar partner, including a partner whose behavior imitates human gameplay.

The overall project proposed by the team has four main learning components:

1. **Actor / policy:** maps an agent's observation to an action.
2. **Critic / value function:** estimates the value of a state for reinforcement learning.
3. **Attention encoder:** represents relevant kitchen entities and relationships for the policy.
4. **Human imitation policy:** learns human actions from recorded human-human gameplay and serves as a human-like evaluation partner.

The work completed so far concentrates on the fourth component: **Behavioral Cloning (BC)**. This gives the project a data-driven partner that can later be paired with PPO/MAPPO agents. The human imitation model is currently an evaluation partner; it is not part of PPO/MAPPO training.

### High-level pipeline

```mermaid
flowchart TD
    A[Cleaned human-human gameplay pickles] --> B[Load and inspect trials]
    B --> C[Filter selected kitchen layouts]
    C --> D[Deserialize Overcooked states and joint actions]
    D --> E[Original repository lossless state encoder]
    E --> F[One player-relative observation per player]
    F --> G[Trial-level train / validation / test split]
    G --> H[PyTorch CNN Behavioral Cloning]
    H --> I[Human imitation checkpoint]
    I --> J[Inference partner wrapper]
    J --> K[Future: play and evaluate with PPO / MAPPO partners]
```

---

## 2. Repository and local folder structure

The development setup is Windows 10/11 with VS Code and PowerShell. The original Overcooked-AI repository is cloned **inside** the starter project directory.

Expected project structure (some generated files appear only after the corresponding commands have been run):

```text
overcooked_human_agent_starter/
│
├── .venv/                                  # Local Python virtual environment
├── adapters/
│   ├── overcooked_adapter.py               # Adapter for the real repository API
│   └── ...
├── human_agent/
│   ├── __init__.py
│   ├── model.py                            # CNN / MLP policy definitions
│   ├── dataset.py                          # Generic BC dataset utilities
│   ├── prepare_dataset.py                  # Generic dataset preparation
│   ├── real_data.py                        # Real Overcooked pickle + API integration
│   ├── prepare_real_dataset.py             # Real-data preprocessing CLI
│   ├── train_bc.py                         # Behavioral Cloning training and evaluation
│   └── partner.py                           # Checkpoint-to-Overcooked action wrapper
├── scripts/
│   ├── make_toy_npz.py                      # Synthetic pipeline smoke test
│   └── test_human_partner.py                # Optional held-out inference smoke test
├── data/
│   ├── toy_human_bc.npz                     # Synthetic data for pipeline testing only
│   ├── 2020_bc_smoke.npz                    # Small real-data smoke dataset
│   ├── 2020_bc_smoke.metadata.json
│   ├── 2020_human_bc_3layouts.npz           # Full three-layout BC dataset
│   └── 2020_human_bc_3layouts.metadata.json
├── runs/
│   ├── toy_test/
│   ├── 2020_bc_smoke/
│   ├── 2020_human_bc_baseline/
│   └── 2020_human_bc_balanced/
├── overcooked_ai/                           # Original HumanCompatibleAI repository
│   └── src/
│       ├── human_aware_rl/
│       │   └── static/human_data/cleaned/   # Human gameplay pickles
│       └── overcooked_ai_py/
├── requirements.txt
└── README.md
```

The exact files present in your working copy depend on which integration and inference patches have been extracted. Keep `.venv/`, `data/`, and `runs/` out of version control if they make the repository large; the pickle datasets and model checkpoints should not normally be committed to Git.

### Original repository

The original project code is from:

- Repository: <https://github.com/HumanCompatibleAI/overcooked_ai>
- Human data directory in the checkout: `overcooked_ai/src/human_aware_rl/static/human_data/cleaned/`

The implementation uses the local checkout under `overcooked_ai/src`, rather than reimplementing Overcooked state transitions or inventing an action mapping.

For reproducibility, record the exact source revision used in experiments:

```powershell
git -C .\overcooked_ai rev-parse HEAD
```

---

## 3. Development environment

### Hardware used

- CPU: AMD Ryzen 7 7000 series
- RAM: 16 GB
- GPU: no NVIDIA GPU
- Training device: CPU (`--device cpu`)

The current BC experiments are small enough to run on this laptop. CUDA is not required.

### Python environment used

- Python: 3.12.2
- PyTorch: 2.16.0+cpu
- NumPy: 2.5.5
- Pandas: 3.1.2
- Gymnasium: 1.4.0
- Cloudpickle: 3.1.3
- Farama Notifications: 0.0.6

These are the versions observed in the development terminal when the initial training pipeline was set up. They are not necessarily the only compatible versions.

### Windows / PowerShell setup

Open the project root in VS Code, then open a PowerShell terminal. Create and activate the virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If script activation is blocked for the current PowerShell process:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Install the CPU version of PyTorch and the project requirements:

```powershell
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install gymnasium
```

The `gymnasium` installation also installed `cloudpickle` and `farama-notifications` in the development environment. If the local Overcooked checkout reports another missing dependency, install the dependency requested by the error and rerun the repository check.

Verify the main packages:

```powershell
python -c "import torch, numpy, pandas, gymnasium; print('PyTorch:', torch.__version__); print('NumPy:', numpy.__version__); print('Pandas:', pandas.__version__); print('Gymnasium:', gymnasium.__version__); print('CUDA:', torch.cuda.is_available())"
```

Expected CUDA output on the laptop used for development is `False`.

---

## 4. Human gameplay data

The cloned repository contains cleaned human-human gameplay recordings for 2019 and 2020. The available files include:

```text
2019_hh_trials_all.pickle
2019_hh_trials_train.pickle
2019_hh_trials_test.pickle
2020_hh_trials_all.pickle
2020_hh_trials_train.pickle
2020_hh_trials_test.pickle
```

They are located under:

```text
overcooked_ai/src/human_aware_rl/static/human_data/cleaned/
```

The current experiments use the **2020 training and test pickles**. The 2019 files are available for future cross-year or additional-data experiments, but were not used for the results reported below.

### DataFrame fields used

The preprocessing code requires these columns:

| Field | Use |
|---|---|
| `state` | Serialized or decoded Overcooked state at a timestep |
| `joint_action` | Simultaneous action for player 0 and player 1 |
| `trial_id` | Unique session identifier; used to split by complete trial |
| `layout_name` | Kitchen layout identifier; used to filter the three layouts |

Other fields in the recordings, such as reward, score, time remaining, or elapsed time, may be useful for later analyses. The current supervised policy uses the state as input and the two player actions as labels.

### Why the `_all` files are not used for the current experiment

The official training and test pickles are loaded separately. The `_all` files should not be mixed into training because they may include the held-out trials. The official test set is kept untouched; a validation set is created by splitting complete trial IDs from the official training file.

### Serialization compatibility

The real recordings contain serialized values. The real-data loader:

- Loads Pandas DataFrames from `.pickle` / `.pkl` files (and supports CSV input).
- Deserializes JSON strings, with Python-literal parsing as a fallback.
- Converts state dictionaries through the original `OvercookedState.from_dict()` implementation.
- Parses a two-player `joint_action` and normalizes the `interact` action string.
- Uses the repository's action mapping to convert an action to its class index.

Only load pickle files from a trusted source. Python pickle files can execute code during deserialization.

---

## 5. Action representation

The action classes are taken from `overcooked_ai_py.mdp.actions.Action`. The verified order in the checked-out repository is:

| Class index | Repository action | Meaning |
|---:|---|---|
| 0 | `(0, -1)` | NORTH |
| 1 | `(0, 1)` | SOUTH |
| 2 | `(1, 0)` | EAST |
| 3 | `(-1, 0)` | WEST |
| 4 | `(0, 0)` | STAY |
| 5 | `"interact"` | INTERACT |

The code reads `Action.INDEX_TO_ACTION` and `Action.ACTION_TO_INDEX` from the actual repository. It does not rely solely on a separately hard-coded mapping.

A recorded joint action contains two actions:

```python
joint_action = [player_0_action, player_1_action]
```

Each source timestep therefore creates **two supervised examples**:

```text
(player-0-relative observation, player-0 action)
(player-1-relative observation, player-1 action)
```

The policy predicts one player's action, not the two-player joint action.

---

## 6. State encoding and player perspectives

The original repository implements `OvercookedGridworld.lossless_state_encoding()` in:

```text
overcooked_ai/src/overcooked_ai_py/mdp/overcooked_mdp.py
```

The method returns a tuple containing two observations, one for each player. Each observation is player-relative: the selected player is ordered as the primary / ego player, and the teammate is ordered as the other player.

Each observation has 26 channels and shape:

```text
(width, height, 26)
```

The encoder includes player locations and orientations, static kitchen map features, pot and soup state, objects, and an urgency indicator. The exact channel ordering is defined by the original repository's `lossless_state_encoding()` function.

### Selected layouts and shapes

The current experiment uses these three layouts:

| Layout | Original shape |
|---|---:|
| `cramped_corridor` | `(9, 5, 26)` |
| `counter_circuit` | `(9, 5, 26)` |
| `soup_coordination` | `(11, 5, 26)` |

To batch different layouts in one CNN dataset, smaller observations are zero-padded to the largest selected shape:

```text
(11, 5, 26)
```

The arrays are stored channels-last and as `uint8`. The CNN converts batches to PyTorch channels-first format internally.

**Important:** the encoder returns two distinct player-relative observations. Do not use `encoding[0]` or `encoding[1]` as if they were player indices on a single shared spatial array; the returned tuple itself is indexed by player.

---

## 7. Real-data preprocessing pipeline

The repository integration is implemented in:

- `human_agent/real_data.py`
- `human_agent/prepare_real_dataset.py`
- `adapters/overcooked_adapter.py`

The preparation command loads the official 2020 training and test pickles, filters the selected layouts, initializes those layouts using `OvercookedGridworld.from_layout_name()`, and checks that real states can be deserialized and encoded.

### Selected layouts

```text
cramped_corridor
counter_circuit
soup_coordination
```

### Train / validation / test split

1. The official 2020 training file is filtered to the selected layouts.
2. Unique `trial_id` values from that filtered training file are split into training and validation groups.
3. Every frame belonging to a trial stays in the same split.
4. The official test pickle is filtered to the same layouts and retained as the test set.
5. The code explicitly checks for train/validation/test trial overlap.

This prevents leakage that would occur if individual frames from one recorded human session were randomly distributed across train and validation.

### Full dataset generated

The successful full preprocessing run produced:

| Split | Source timesteps | Player samples | Observation array |
|---|---:|---:|---|
| Train | 26,112 | 52,224 | `(52,224, 11, 5, 26)` |
| Validation | 4,754 | 9,508 | `(9,508, 11, 5, 26)` |
| Official test | 11,976 | 23,952 | `(23,952, 11, 5, 26)` |

Each timestep contributes one sample for player 0 and one for player 1.

The output is:

```text
data/2020_human_bc_3layouts.npz
data/2020_human_bc_3layouts.metadata.json
```

The NPZ contains:

```text
X_train   y_train
X_val     y_val
X_test    y_test
metadata_json
```

`X_*` arrays contain the encoded observations (`uint8`). `y_*` arrays contain action class indices (`int64`). The metadata JSON records the source pickles, layouts, observation shapes, action order, trial counts, and action counts.

---

## 8. How to reproduce preprocessing

Run commands from the project root with `.venv` activated.

### A. Check the real repository integration without writing data

```powershell
python -m human_agent.prepare_real_dataset --check-only
```

This command was successfully run. It confirmed:

- The expected 2020 train and test files were found.
- The three selected layouts could be initialized.
- The six action classes matched the repository action order.
- Real states could be deserialized.
- The encoder returned two player-relative observations.
- The resulting player observation shapes were correct.

### B. Run a small real-data smoke preprocessing pass

```powershell
python -m human_agent.prepare_real_dataset --max-trials-per-split 5 --output data/2020_bc_smoke.npz
```

The successful run generated:

| Split | Source rows | Player samples |
|---|---:|---:|
| Train | 1,981 | 3,962 |
| Validation | 1,979 | 3,958 |
| Official test | 1,977 | 3,954 |

The generated smoke dataset was:

```text
data/2020_bc_smoke.npz
data/2020_bc_smoke.metadata.json
```

The five-trial limit is intended only for quickly checking preprocessing and training. It is not the full experiment.

### C. Prepare the full three-layout dataset

```powershell
python -m human_agent.prepare_real_dataset --output data/2020_human_bc_3layouts.npz
```

The command completed successfully and verified trial-level separation.

### D. Inspect NPZ array shapes

```powershell
python -c "import numpy as np; d=np.load('data/2020_human_bc_3layouts.npz'); [print(k, d[k].shape, d[k].dtype) for k in d.files if k.startswith(('X_','y_'))]"
```

---

## 9. Behavioral Cloning model

The policy implementation is in `human_agent/model.py`:

- A CNN (`GridPolicy`) is selected for 3-D spatial observations.
- An MLP (`VectorPolicy`) is available for vector observations.
- The current real-data experiment uses the CNN because observations have shape `(11, 5, 26)`.
- The CNN outputs six action logits.
- Training uses supervised cross-entropy loss.

The training and evaluation CLI is `human_agent/train_bc.py`.

It reports training loss, validation loss, validation accuracy and validation macro-F1. It saves the best checkpoint selected by validation macro-F1, then evaluates the selected checkpoint on the held-out official test set. The test confusion matrix is saved as a CSV file.

### Baseline training command

```powershell
python -m human_agent.train_bc --data data/2020_human_bc_3layouts.npz --output-dir runs/2020_human_bc_baseline --epochs 40 --batch-size 64 --patience 8 --device cpu --class-weight none
```

### Class-weighted training command

```powershell
python -m human_agent.train_bc --data data/2020_human_bc_3layouts.npz --output-dir runs/2020_human_bc_balanced --epochs 40 --batch-size 64 --patience 8 --device cpu --class-weight balanced
```

The balanced option derives class weights from the training labels. It gives less frequent classes more influence on the loss. This can improve rare-action recall, but may reduce the natural frequency of STAY predictions and therefore alter how human-like the policy behaves.

---

## 10. Experiments completed and results

### A. Synthetic pipeline smoke test

Before using the real dataset, a small synthetic dataset was generated with:

```powershell
python scripts/make_toy_npz.py
python -m human_agent.train_bc --data data/toy_human_bc.npz --output-dir runs/toy_test --epochs 3 --batch-size 64 --device cpu
```

This confirmed that the original training code could read an NPZ dataset, train a network and write a checkpoint. These synthetic results are **not** evidence of human imitation performance and should not be included as real-data results.

### B. Real-data smoke model

The first small real-data model was trained for three epochs on `data/2020_bc_smoke.npz`:

| Metric | Result |
|---|---:|
| Test accuracy | 0.6826 |
| Test macro-F1 | 0.1352 |
| Test loss | 1.1322 |

The confusion matrix showed that this model predicted STAY for all 3,954 test samples. Its accuracy was therefore misleadingly high because STAY dominates the dataset. This experiment demonstrated why accuracy alone is not enough for this task.

### C. Full-data standard (unweighted) BC

Training command:

```powershell
python -m human_agent.train_bc --data data/2020_human_bc_3layouts.npz --output-dir runs/2020_human_bc_baseline --epochs 40 --batch-size 64 --patience 8 --device cpu --class-weight none
```

Held-out test results:

| Metric | Result |
|---|---:|
| Accuracy | 0.6153 |
| Macro-F1 | 0.3595 |
| Test loss | 1.0156 |

### D. Full-data balanced BC

Training command:

```powershell
python -m human_agent.train_bc --data data/2020_human_bc_3layouts.npz --output-dir runs/2020_human_bc_balanced --epochs 40 --batch-size 64 --patience 8 --device cpu --class-weight balanced
```

Training stopped early at epoch 22; the best validation macro-F1 occurred at epoch 14 (0.3782).

Held-out test results:

| Metric | Result |
|---|---:|
| Accuracy | 0.3853 |
| Macro-F1 | 0.3761 |
| Test loss | 1.3003 |

### E. Per-action test performance

The confusion-matrix analysis produced these class-level scores:

| Action | Baseline precision | Baseline recall | Baseline F1 | Balanced precision | Balanced recall | Balanced F1 |
|---|---:|---:|---:|---:|---:|---:|
| NORTH | 0.347 | 0.169 | 0.227 | 0.247 | 0.641 | 0.356 |
| SOUTH | 0.375 | 0.135 | 0.199 | 0.208 | 0.608 | 0.310 |
| EAST | 0.384 | 0.374 | 0.379 | 0.317 | 0.673 | 0.431 |
| WEST | 0.332 | 0.296 | 0.313 | 0.280 | 0.580 | 0.378 |
| STAY | 0.699 | 0.798 | 0.745 | 0.871 | 0.257 | 0.396 |
| INTERACT | 0.370 | 0.243 | 0.293 | 0.270 | 0.668 | 0.385 |
| **Macro-F1** |  |  | **0.3595** |  |  | **0.3761** |

### Interpretation

- The baseline has higher overall accuracy and performs much better on STAY.
- Balanced training improves F1 for NORTH, SOUTH, EAST, WEST, and INTERACT.
- Balanced training increases recall for the less frequent actions, but reduces STAY recall substantially.
- Balanced test macro-F1 is 0.3761 compared with 0.3595 for the baseline: an absolute increase of 0.0166.
- Neither model has yet been proven to be the better *cooperative partner*. That requires running complete Overcooked episodes and measuring team reward and soups delivered.

The two checkpoints are both retained as experimental alternatives:

```text
runs/2020_human_bc_baseline/best_policy.pt
runs/2020_human_bc_balanced/best_policy.pt
```

Other generated training outputs include `history.json`, `metadata.json`, and `test_confusion_matrix.csv` inside each run directory.

---

## 11. Confusion matrix analysis

The comparison script `compare_bc_confusions.py` reads the test confusion matrices for the baseline and balanced runs. Rows represent true classes; columns represent predicted classes.

To inspect the model's raw confusion matrix:

```powershell
python -c "import numpy as np; cm=np.loadtxt('runs/2020_human_bc_baseline/test_confusion_matrix.csv',delimiter=',',dtype=int); print(cm); print('Predicted:',cm.sum(axis=0)); print('True:',cm.sum(axis=1))"
```

To recreate the per-class comparison, create or use `compare_bc_confusions.py` in the project root. It computes precision, recall and F1 from the two saved confusion matrices.

Always inspect per-class metrics and predicted action frequencies together with accuracy. Because STAY is common, a model can appear accurate while learning to predict STAY for nearly every state.

---

## 12. Human imitation inference partner

The generic runtime wrapper is in `human_agent/partner.py`. It:

1. Loads a saved checkpoint.
2. Rebuilds the matching CNN or MLP architecture using the checkpoint's observation shape and action count.
3. Encodes a supplied Overcooked state for a selected player through the adapter.
4. Runs model inference.
5. Selects an action with either deterministic `argmax` or stochastic sampling.
6. Converts the predicted class index back to the repository's `Action` object.

The real repository adapter is in `adapters/overcooked_adapter.py`.

### Optional held-out inference smoke test

An additional script was prepared in the inference patch. After extracting the script into the project's `scripts/` directory, run:

```powershell
python scripts/test_human_partner.py --checkpoint runs/2020_human_bc_balanced/best_policy.pt --layout counter_circuit --samples 5
```

Compare with the standard checkpoint:

```powershell
python scripts/test_human_partner.py --checkpoint runs/2020_human_bc_baseline/best_policy.pt --layout counter_circuit --samples 5
```

To sample actions stochastically instead of using `argmax`, add `--stochastic`.

This script is intended to test checkpoint loading, player-relative encoding and conversion back to valid repository actions on held-out states. It is **not** a full game rollout. The inference smoke test has been prepared but its execution result has not yet been recorded in the project log.

---

## 13. Current status

| Component | Status | Notes |
|---|---|---|
| Windows / Python / CPU PyTorch setup | Completed | Python 3.12.2; CPU-only PyTorch |
| Original Overcooked repository cloned | Completed | Nested under project root |
| Real 2020 train/test pickles located | Completed | Cleaned dataset directory |
| Repository dependencies for API check | Completed | Gymnasium installed after initial import error |
| Repository action mapping verified | Completed | Six actions, indices 0–5 |
| Original state deserialization verified | Completed | `OvercookedState.from_dict()` |
| Player-relative 26-channel encoding verified | Completed | Two distinct observations returned |
| Three-layout padded encoding verified | Completed | `(11, 5, 26)` |
| Trial-level preprocessing | Completed | Train/validation/test overlap checks passed |
| Real-data smoke preprocessing | Completed | 5-trial-per-split run |
| Full 2020 three-layout dataset | Completed | 85,684 player samples |
| Standard BC model | Completed | Test macro-F1 0.3595 |
| Balanced BC model | Completed | Test macro-F1 0.3761 |
| Per-action confusion analysis | Completed | Both models compared |
| Inference partner wrapper | Implemented | Needs runtime smoke test confirmation |
| Full Overcooked game rollout with BC partner | Not yet completed | Next implementation milestone |
| PPO baseline | Not yet implemented in this work log | Planned |
| MAPPO / centralized critic | Not yet implemented in this work log | Planned |
| Attention-based actor encoder | Not yet implemented in this work log | Planned |
| Gradio human-play demo | Not yet implemented in this work log | Planned |

---

## 14. Next steps

Recommended implementation order:

1. **Run the inference smoke test** with both checkpoints. Confirm the adapter produces valid Overcooked actions from real held-out states.
2. **Build a complete game runner.** Put the imitation policy in one player slot and a random or scripted agent in the other. Step the actual environment with the joint action format required by the installed repository.
3. **Evaluate both imitation partners in gameplay.** Use the same layouts, partner policies and random seeds. Record final score, soups delivered, episode length, and action frequencies.
4. **Choose the BC partner based on cooperation results**, not classification accuracy alone. Retain both standard and balanced versions for an ablation.
5. **Implement the independent PPO baseline.** Establish a reproducible self-play baseline.
6. **Implement MAPPO.** Add a centralized critic and compare it with independent PPO.
7. **Add the attention encoder.** Evaluate whether entity-focused representations improve coordination and partner generalization.
8. **Evaluate partner generalization.** Test trained RL agents with self-play, independently trained agents, and the frozen human-BC partner.
9. **Build the Gradio demo.** Allow a human user to play alongside the trained RL agent.

### Cooperation metrics to report

In addition to imitation metrics, report:

- Team score / reward per episode.
- Number of soups delivered.
- Episode length and completion behavior.
- Performance across the selected kitchen layouts.
- Mean and standard deviation across random seeds.
- Performance with different partner types (self-play, separately trained partner, human-BC partner).

The human imitation partner should be held fixed when comparing RL methods so that the partner condition is consistent.

---

## 15. Reproducibility notes

For every reported experiment, record:

- Git revision of the nested `overcooked_ai` repository.
- Python and package versions.
- Dataset pickle filenames and selected layouts.
- Train / validation / test trial split and random seed.
- Model type, epochs, batch size, learning rate, weight decay, patience and class-weight option.
- Checkpoint path and test metrics.
- Random seeds and partner configuration for gameplay rollouts.

The `.metadata.json` written alongside the prepared NPZ records many preprocessing details. Keep it with the dataset artifact.

---

## 16. Important limitations

- The current results are supervised action-prediction results, not yet cooperation results.
- The balanced model's higher macro-F1 does not automatically mean it is the more human-like or more useful teammate.
- The selected three layouts are the current BC experiment scope; the full proposal's remaining RL and attention components are future work.
- The current CPU setup is suitable for the BC experiments performed so far. Large-scale parallel RL may require smaller environments, reduced model sizes, or a more powerful machine.
- Pickle files should only be loaded when obtained from a trusted repository.

---

## 17. Quick command reference

Run from the project root, with `.venv` activated:

```powershell
# Repository and encoder check
python -m human_agent.prepare_real_dataset --check-only

# Small real-data smoke dataset
python -m human_agent.prepare_real_dataset --max-trials-per-split 5 --output data/2020_bc_smoke.npz

# Train the smoke model
python -m human_agent.train_bc --data data/2020_bc_smoke.npz --output-dir runs/2020_bc_smoke --epochs 3 --batch-size 64 --patience 3 --device cpu

# Full three-layout dataset
python -m human_agent.prepare_real_dataset --output data/2020_human_bc_3layouts.npz

# Standard BC
python -m human_agent.train_bc --data data/2020_human_bc_3layouts.npz --output-dir runs/2020_human_bc_baseline --epochs 40 --batch-size 64 --patience 8 --device cpu --class-weight none

# Balanced BC
python -m human_agent.train_bc --data data/2020_human_bc_3layouts.npz --output-dir runs/2020_human_bc_balanced --epochs 40 --batch-size 64 --patience 8 --device cpu --class-weight balanced

# Optional inference smoke tests (after extracting the script into scripts/)
python scripts/test_human_partner.py --checkpoint runs/2020_human_bc_baseline/best_policy.pt --layout counter_circuit --samples 5
python scripts/test_human_partner.py --checkpoint runs/2020_human_bc_balanced/best_policy.pt --layout counter_circuit --samples 5
```

---

**Current project milestone:** the real 2020 human demonstrations have been converted into player-relative CNN inputs, and two Behavioral Cloning models have been trained and evaluated on the held-out test trials. The next milestone is to validate the inference wrapper and run the imitation policy inside complete Overcooked episodes.
