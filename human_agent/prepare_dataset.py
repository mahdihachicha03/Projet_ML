from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np

from .dataset import build_split_arrays, load_dataframe, split_trial_ids


def load_adapter(spec: str):
    if ":" not in spec:
        raise ValueError("--adapter must look like package.module:ClassName")
    module_name, class_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls()


def main():
    parser = argparse.ArgumentParser(description="Prepare player-perspective BC samples from cleaned Overcooked data")
    parser.add_argument("--input", required=True)
    parser.add_argument("--adapter", required=True, help="Python import path: module:ClassName")
    parser.add_argument("--output", required=True)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load_dataframe(args.input)
    if "trial_id" not in df:
        raise KeyError("DataFrame has no 'trial_id' column; cannot prevent trial-level leakage")
    adapter = load_adapter(args.adapter)
    train_ids, val_ids, test_ids = split_trial_ids(
        df["trial_id"].dropna().tolist(), args.val_frac, args.test_frac, args.seed
    )

    X_train, y_train = build_split_arrays(df, train_ids, adapter, "train")
    arrays = {"X_train": X_train, "y_train": y_train}
    if val_ids:
        arrays["X_val"], arrays["y_val"] = build_split_arrays(df, val_ids, adapter, "validation")
    if test_ids:
        arrays["X_test"], arrays["y_test"] = build_split_arrays(df, test_ids, adapter, "test")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "input_file": str(Path(args.input).resolve()),
        "observation_shape": list(X_train.shape[1:]),
        "action_dim": 6,
        "samples": {k: int(v.shape[0]) for k, v in arrays.items() if k.startswith("X_")},
        "trial_counts": {"train": len(train_ids), "validation": len(val_ids), "test": len(test_ids)},
        "trial_ids": {"train": sorted(train_ids), "validation": sorted(val_ids), "test": sorted(test_ids)},
        "seed": args.seed,
    }
    arrays["metadata_json"] = np.asarray(json.dumps(meta))
    np.savez_compressed(out, **arrays)
    print(json.dumps(meta, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
