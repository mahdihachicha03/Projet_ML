from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model import build_policy


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 6) -> float:
    scores = []
    for c in range(n_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        scores.append((2 * tp / denom) if denom else 0.0)
    return float(np.mean(scores))


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    all_y, all_pred = [], []
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            all_y.append(yb.cpu().numpy())
            all_pred.append(logits.argmax(dim=1).cpu().numpy())
    y = np.concatenate(all_y)
    pred = np.concatenate(all_pred)
    return {
        "loss": total_loss / len(y),
        "accuracy": float((y == pred).mean()),
        "macro_f1": macro_f1(y, pred),
        "y_true": y,
        "y_pred": pred,
    }


def main():
    parser = argparse.ArgumentParser(description="Train a human Behavioral Cloning policy")
    parser.add_argument("--data", required=True, help="NPZ created by human_agent.prepare_dataset")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    data = np.load(args.data, allow_pickle=False)
    required = {"X_train", "y_train"}
    if not required.issubset(data.files):
        raise KeyError(f"NPZ needs {sorted(required)}; found {data.files}")
    if "X_val" not in data.files or "y_val" not in data.files:
        raise ValueError("Validation arrays are required for checkpoint selection; prepare with --val-frac > 0")

    X_train = np.asarray(data["X_train"], dtype=np.float32)
    y_train = np.asarray(data["y_train"], dtype=np.int64)
    X_val = np.asarray(data["X_val"], dtype=np.float32)
    y_val = np.asarray(data["y_val"], dtype=np.int64)
    if X_train.shape[1:] != X_val.shape[1:]:
        raise ValueError("Train and validation observation shapes do not match")
    obs_shape = tuple(X_train.shape[1:])
    model, model_type = build_policy(obs_shape, action_dim=6)

    device = torch.device(args.device)
    model.to(device)
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    class_weights = None
    if args.class_weight == "balanced":
        counts = np.bincount(y_train, minlength=6).astype(np.float32)
        weights = np.zeros(6, dtype=np.float32)
        present = counts > 0
        weights[present] = len(y_train) / (present.sum() * counts[present])
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)

        val = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / len(train_ds),
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d} | train_loss={row['train_loss']:.4f} "
            f"| val_loss={row['val_loss']:.4f} | val_acc={row['val_accuracy']:.4f} "
            f"| val_macro_f1={row['val_macro_f1']:.4f}"
        )

        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "obs_shape": obs_shape,
                    "action_dim": 6,
                    "model_type": model_type,
                    "best_val_macro_f1": best_f1,
                    "best_epoch": best_epoch,
                },
                out_dir / "best_policy.pt",
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
                break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    meta = {
        "model_type": model_type,
        "observation_shape": list(obs_shape),
        "action_dim": 6,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "seed": args.seed,
        "class_weight": args.class_weight,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

    checkpoint = torch.load(out_dir / "best_policy.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = None
    if "X_test" in data.files and "y_test" in data.files:
        X_test = np.asarray(data["X_test"], dtype=np.float32)
        y_test = np.asarray(data["y_test"], dtype=np.int64)
        test_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
            batch_size=args.batch_size,
            shuffle=False,
        )
        test = evaluate(model, test_loader, device)
        test_metrics = {k: test[k] for k in ("loss", "accuracy", "macro_f1")}
        cm = np.zeros((6, 6), dtype=np.int64)
        for yt, yp in zip(test["y_true"], test["y_pred"]):
            cm[int(yt), int(yp)] += 1
        np.savetxt(out_dir / "test_confusion_matrix.csv", cm, delimiter=",", fmt="%d")
        print("Test:", json.dumps(test_metrics))
    if test_metrics is not None:
        meta["test_metrics"] = test_metrics
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
