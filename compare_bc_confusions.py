import numpy as np

actions = ["NORTH", "SOUTH", "EAST", "WEST", "STAY", "INTERACT"]

experiments = {
    "Baseline": "runs/2020_human_bc_baseline/test_confusion_matrix.csv",
    "Balanced": "runs/2020_human_bc_balanced/test_confusion_matrix.csv",
}

for name, path in experiments.items():
    cm = np.loadtxt(path, delimiter=",", dtype=int)

    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)

    precision = np.divide(
        tp, predicted,
        out=np.zeros(6, dtype=float),
        where=predicted > 0
    )

    recall = np.divide(
        tp, support,
        out=np.zeros(6, dtype=float),
        where=support > 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(6, dtype=float),
        where=(precision + recall) > 0
    )

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)
    print(f"{'Action':<12}{'Precision':>12}{'Recall':>12}{'F1':>12}{'Support':>12}")

    for i, action in enumerate(actions):
        print(
            f"{action:<12}"
            f"{precision[i]:>12.3f}"
            f"{recall[i]:>12.3f}"
            f"{f1[i]:>12.3f}"
            f"{support[i]:>12}"
        )

    print(f"\nMacro F1: {f1.mean():.4f}")
