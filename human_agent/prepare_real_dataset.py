from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np

from .real_data import (
    OvercookedRepository,
    load_human_dataframe,
    parse_joint_action,
)


def filter_layouts(df, layouts):
    available = sorted(str(x) for x in df["layout_name"].dropna().unique())
    if layouts:
        missing = sorted(set(layouts) - set(available))
        if missing:
            raise ValueError(
                f"Requested layouts missing from this DataFrame: {missing}. "
                f"Available layouts: {available}"
            )
        df = df[df["layout_name"].astype(str).isin(layouts)].copy()
    return df, available


def split_trial_ids(df, val_frac: float, seed: int):
    trial_ids = np.array(sorted(df["trial_id"].astype(str).unique()), dtype=object)
    if len(trial_ids) < 2:
        raise ValueError(
            "Need at least two distinct training trials to create train/validation splits."
        )
    rng = np.random.default_rng(seed)
    rng.shuffle(trial_ids)
    n_val = max(1, int(round(len(trial_ids) * val_frac)))
    n_val = min(n_val, len(trial_ids) - 1)
    val_ids = set(trial_ids[:n_val].tolist())
    train_ids = set(trial_ids[n_val:].tolist())
    return train_ids, val_ids


def limit_trials(df, max_trials: int | None, seed: int):
    if not max_trials or max_trials <= 0:
        return df
    ids = np.array(sorted(df["trial_id"].astype(str).unique()), dtype=object)
    if len(ids) > max_trials:
        rng = np.random.default_rng(seed)
        chosen = set(rng.choice(ids, size=max_trials, replace=False).tolist())
        df = df[df["trial_id"].astype(str).isin(chosen)].copy()
    return df


def encode_dataframe(df, repo: OvercookedRepository, split_name: str):
    if df.empty:
        raise ValueError(f"{split_name} split contains no rows after filtering.")

    observations: list[np.ndarray] = []
    labels: list[int] = []
    action_counts = Counter()
    skipped = 0

    # itertuples is substantially faster than iterrows for these 80k-row recordings.
    for row in df[["state", "joint_action", "trial_id", "layout_name"]].itertuples(index=False):
        try:
            joint_labels = parse_joint_action(row.joint_action, repo.Action)
            for player_idx in (0, 1):
                obs = repo.encode_state(row.state, str(row.layout_name), player_idx)
                # The repository encoder produces integer-valued feature maps.
                if np.any(obs < 0) or np.any(obs > 255):
                    raise ValueError(
                        f"Lossless encoding values outside uint8 range in trial {row.trial_id}"
                    )
                observations.append(obs.astype(np.uint8, copy=False))
                label = int(joint_labels[player_idx])
                labels.append(label)
                action_counts[label] += 1
        except Exception as exc:
            skipped += 1
            if skipped <= 3:
                print(
                    f"[{split_name}] Skipping row from trial {row.trial_id}: "
                    f"{type(exc).__name__}: {exc}"
                )

    if not observations:
        raise RuntimeError(
            f"No usable observations produced for {split_name}. "
            "Check layout names, state serialization, and repository imports."
        )
    if skipped:
        print(f"[{split_name}] Skipped {skipped:,} source rows due to errors.")
    X = np.stack(observations, axis=0)
    y = np.asarray(labels, dtype=np.int64)
    if len(X) != len(y):
        raise AssertionError("Observation/label count mismatch")
    print(
        f"[{split_name}] {len(df):,} source rows -> {len(X):,} player samples; "
        f"X={X.shape}, dtype={X.dtype}"
    )
    return X, y, action_counts


def action_count_dict(counter):
    # Index order is supplied by Action.INDEX_TO_ACTION.
    return {str(k): int(v) for k, v in sorted(counter.items())}


def main():
    parser = argparse.ArgumentParser(
        description="Prepare real Overcooked human gameplay for Behavioral Cloning."
    )
    parser.add_argument("--repo-src", default="overcooked_ai/src")
    parser.add_argument(
        "--train-pickle",
        default="overcooked_ai/src/human_aware_rl/static/human_data/cleaned/2020_hh_trials_train.pickle",
    )
    parser.add_argument(
        "--test-pickle",
        default="overcooked_ai/src/human_aware_rl/static/human_data/cleaned/2020_hh_trials_test.pickle",
    )
    parser.add_argument("--output", default="data/2020_human_bc_3layouts.npz")
    parser.add_argument(
        "--layouts",
        nargs="+",
        default=["cramped_corridor", "counter_circuit", "soup_coordination"],
    )
    parser.add_argument("--horizon", type=int, default=400)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-trials-per-split",
        type=int,
        default=0,
        help="Optional small smoke test limit; 0 means use all selected trials.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Load real data and verify imports, layout encoders, action mapping and state decoding; do not write NPZ.",
    )
    args = parser.parse_args()

    if not (0 < args.val_frac < 1):
        raise ValueError("--val-frac must be between 0 and 1")

    train_df = load_human_dataframe(args.train_pickle)
    test_df = load_human_dataframe(args.test_pickle)

    train_df, train_available = filter_layouts(train_df, args.layouts)
    test_df, test_available = filter_layouts(test_df, args.layouts)

    print("Repository-backed human dataset")
    print(f"Train file: {args.train_pickle}")
    print(f"Test file : {args.test_pickle}")
    print(f"Selected layouts: {args.layouts}")
    print(f"Train source rows: {len(train_df):,}; trials: {train_df.trial_id.nunique():,}")
    print(f"Test source rows : {len(test_df):,}; trials: {test_df.trial_id.nunique():,}")

    repo = OvercookedRepository(args.repo_src, args.layouts, horizon=args.horizon)
    print("Action order from repository:")
    for idx, action in enumerate(repo.Action.INDEX_TO_ACTION):
        print(f"  {idx}: {action}")
    print("Player-relative observation shapes:")
    for layout, shape in sorted(repo.layout_shapes.items()):
        print(f"  {layout}: {shape}")
    print(f"Padded observation shape: {repo.target_shape}")

    # Validate that the source-level API, JSON state deserialization, and 2-perspective
    # encoder all work before doing a full preprocessing pass.
    sample = train_df.iloc[0]
    sample_layout = str(sample["layout_name"])
    sample_state = repo.deserialize_state(sample["state"])
    encoded = repo.mdps[sample_layout].lossless_state_encoding(
        sample_state, horizon=args.horizon
    )
    if len(encoded) != 2:
        raise RuntimeError(f"Expected two player observations; got {len(encoded)}")
    action_labels = parse_joint_action(sample["joint_action"], repo.Action)
    print(
        f"Smoke check OK: layout={sample_layout}, "
        f"player shapes={[np.asarray(x).shape for x in encoded]}, "
        f"joint labels={action_labels}"
    )

    if args.check_only:
        print("Check-only complete. No training dataset was written.")
        return

    train_ids, val_ids = split_trial_ids(train_df, args.val_frac, args.seed)
    train_part = train_df[train_df["trial_id"].astype(str).isin(train_ids)].copy()
    val_part = train_df[train_df["trial_id"].astype(str).isin(val_ids)].copy()
    test_part = test_df.copy()

    train_part = limit_trials(train_part, args.max_trials_per_split, args.seed + 1)
    val_part = limit_trials(val_part, args.max_trials_per_split, args.seed + 2)
    test_part = limit_trials(test_part, args.max_trials_per_split, args.seed + 3)

    # Explicitly verify no trial leakage.
    train_trial_set = set(train_part.trial_id.astype(str).unique())
    val_trial_set = set(val_part.trial_id.astype(str).unique())
    test_trial_set = set(test_part.trial_id.astype(str).unique())
    if train_trial_set & val_trial_set:
        raise AssertionError("Train/validation trial leakage detected")
    if train_trial_set & test_trial_set or val_trial_set & test_trial_set:
        raise AssertionError("Official train/test trial overlap detected")

    X_train, y_train, counts_train = encode_dataframe(train_part, repo, "train")
    X_val, y_val, counts_val = encode_dataframe(val_part, repo, "validation")
    X_test, y_test, counts_test = encode_dataframe(test_part, repo, "official test")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source_train_pickle": str(Path(args.train_pickle)),
        "source_test_pickle": str(Path(args.test_pickle)),
        "layouts": args.layouts,
        "horizon": args.horizon,
        "observation_shape": list(repo.target_shape),
        "layout_shapes": {k: list(v) for k, v in repo.layout_shapes.items()},
        "action_order": [str(a) for a in repo.Action.INDEX_TO_ACTION],
        "train_trials": len(train_trial_set),
        "validation_trials": len(val_trial_set),
        "test_trials": len(test_trial_set),
        "train_action_counts": action_count_dict(counts_train),
        "validation_action_counts": action_count_dict(counts_val),
        "test_action_counts": action_count_dict(counts_test),
        "notes": (
            "Inputs are uint8 lossless-state encodings from the repository. "
            "Each source timestep contributes one sample per human player. "
            "Validation was split by trial_id from the official training pickle; "
            "the official test pickle was kept separate."
        ),
    }
    np.savez_compressed(
        output,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        metadata_json=np.asarray(json.dumps(metadata)),
    )
    meta_path = output.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nDataset written successfully:")
    print(f"  {output.resolve()}")
    print(f"  Metadata: {meta_path.resolve()}")
    print(f"  X_train: {X_train.shape} ({X_train.nbytes / 1e6:.1f} MB uncompressed)")
    print(f"  X_val  : {X_val.shape} ({X_val.nbytes / 1e6:.1f} MB uncompressed)")
    print(f"  X_test : {X_test.shape} ({X_test.nbytes / 1e6:.1f} MB uncompressed)")
    print("Trial-level train/validation/test separation: verified.")


if __name__ == "__main__":
    main()
