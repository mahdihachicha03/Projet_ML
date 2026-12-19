# Real human gameplay quickstart (Windows / PowerShell)

Run commands from `overcooked_human_agent_starter`, with `.venv` activated.

1. Check the original Overcooked repository and real dataset:

```powershell
python -m human_agent.prepare_real_dataset --check-only
```

2. If imports fail because a package dependency is missing, install the cloned repository's package into the active virtual environment:

```powershell
python -m pip install -e .\overcooked_ai
```

3. Run a small smoke preparation before preprocessing the full set:

```powershell
python -m human_agent.prepare_real_dataset --max-trials-per-split 5 --output data/2020_bc_smoke.npz
```

4. Prepare the full default three-layout set:

```powershell
python -m human_agent.prepare_real_dataset --output data/2020_human_bc_3layouts.npz
```

5. Train:

```powershell
python -m human_agent.train_bc --data data/2020_human_bc_3layouts.npz --output-dir runs/2020_human_bc --epochs 40 --batch-size 64 --patience 8 --device cpu
```

Default pickle paths:

```text
overcooked_ai/src/human_aware_rl/static/human_data/cleaned/2020_hh_trials_train.pickle
overcooked_ai/src/human_aware_rl/static/human_data/cleaned/2020_hh_trials_test.pickle
```

Override paths when the files are stored elsewhere:

```powershell
python -m human_agent.prepare_real_dataset `
  --train-pickle "PATH_TO_TRAIN_PICKLE" `
  --test-pickle "PATH_TO_TEST_PICKLE" `
  --repo-src "overcooked_ai/src" `
  --output data/2020_human_bc_3layouts.npz
```

The small smoke preparation is only an integration test; do not report its
metrics as final experimental results.
