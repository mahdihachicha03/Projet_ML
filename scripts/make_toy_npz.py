"""Create synthetic data only to smoke-test the PyTorch training script."""
import numpy as np
from pathlib import Path

rng = np.random.default_rng(7)
X_train = rng.normal(size=(800, 96)).astype(np.float32)
y_train = rng.integers(0, 6, size=(800,), dtype=np.int64)
X_val = rng.normal(size=(180, 96)).astype(np.float32)
y_val = rng.integers(0, 6, size=(180,), dtype=np.int64)
X_test = rng.normal(size=(180, 96)).astype(np.float32)
y_test = rng.integers(0, 6, size=(180,), dtype=np.int64)
Path("data").mkdir(exist_ok=True)
np.savez_compressed("data/toy_human_bc.npz", X_train=X_train, y_train=y_train,
                    X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test)
print("Wrote data/toy_human_bc.npz (synthetic smoke-test data, NOT gameplay data).")
