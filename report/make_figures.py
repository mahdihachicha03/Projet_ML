"""
Build every figure and results table of the report from the saved runs.

    python report/make_figures.py

Reads data/, runs/2020_human_bc_*, runs/bc_games, runs/rl and runs/demo_games;
writes report/figures/*.pdf and report/generated/*.tex. Nothing is typed in by hand.
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
GEN = ROOT / "report" / "generated"
LAYOUTS = ["cramped_corridor", "soup_coordination"]
LAYOUT_TITLES = {"cramped_corridor": "Cramped corridor", "soup_coordination": "Soup coordination",
                 "counter_circuit": "Counter circuit"}
ACTIONS = ["North", "South", "East", "West", "Stay", "Interact"]
METHODS = ["ppo", "mappo", "mappo_attn"]
METHOD_NAMES = {"ppo": "PPO", "mappo": "MAPPO", "mappo_attn": "MAPPO + attention"}
SHORT_METHOD = {"ppo": "PPO", "mappo": "MAPPO", "mappo_attn": "+attn"}

# Reference categorical palette (light mode), validated for color-vision deficiency.
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
METHOD_COLORS = {"ppo": "#2a78d6", "mappo": "#eb6834", "mappo_attn": "#1baf7a"}
BC_COLORS = {"human": "#8a8984", "baseline": "#2a78d6", "balanced": "#eb6834"}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f5f9fe", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.labelsize": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load(path):
    return json.loads(Path(path).read_text())


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("figure:", name)


def write_table(name, text):
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / f"{name}.tex").write_text(text, encoding="utf-8")
    print("table:", name)


def confusion(run):
    return np.loadtxt(ROOT / "runs" / run / "test_confusion_matrix.csv", delimiter=",", dtype=int)


def per_class(cm):
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(6), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros(6), where=cm.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(6), where=(precision + recall) > 0)
    return precision, recall, f1


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def dataset_table():
    md = load(ROOT / "data" / "2020_human_bc_3layouts.metadata.json")
    rows = []
    for split, label in [("train", "Train"), ("validation", "Validation"), ("test", "Test (official)")]:
        counts = md[f"{split}_action_counts"]
        total = sum(counts.values())
        rows.append(f"{label} & {md[f'{split}_trials']} & {total // 2:,} & {total:,} & "
                    f"{100 * counts['4'] / total:.1f}\\% & {100 * counts['5'] / total:.1f}\\% \\\\")
    write_table("dataset", "\n".join(rows).replace(",", "{,}"))


# ---------------------------------------------------------------------------
# Behavioral cloning
# ---------------------------------------------------------------------------

def bc_training_figure():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.2))
    for key, run, label in [("baseline", "2020_human_bc_baseline", "Unweighted"),
                            ("balanced", "2020_human_bc_balanced", "Class-balanced")]:
        history = load(ROOT / "runs" / run / "history.json")
        best = load(ROOT / "runs" / run / "metadata.json")["best_epoch"]
        epochs = [h["epoch"] for h in history]
        for ax, metric in zip(axes, ["val_macro_f1", "val_accuracy"]):
            values = [h[metric] for h in history]
            ax.plot(epochs, values, color=BC_COLORS[key], lw=1.6, label=label)
            ax.plot(best, values[best - 1], "o", ms=5, color=BC_COLORS[key], mec="white", mew=1.2)
            ax.annotate(label, (epochs[-1], values[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=TEXT_2)
    axes[0].set_title("Validation macro-F1"); axes[1].set_title("Validation accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch"); ax.set_xlim(0, 52)
    axes[0].legend(loc="lower right")
    save(fig, "bc_training")


def bc_confusion_figure():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.75))
    for ax, run, title in [(axes[0], "2020_human_bc_baseline", "Unweighted (baseline)"),
                           (axes[1], "2020_human_bc_balanced", "Class-balanced")]:
        cm = confusion(run)
        rates = cm / cm.sum(1, keepdims=True)
        ax.imshow(rates, cmap=BLUES, vmin=0, vmax=1)
        ax.grid(False)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{100 * rates[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if rates[i, j] > 0.5 else TEXT)
        ax.set_xticks(range(6), ACTIONS, rotation=40, ha="right")
        ax.set_yticks(range(6), ACTIONS if ax is axes[0] else [""] * 6)
        ax.set_title(title); ax.set_xlabel("Predicted action")
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("Human action")
    save(fig, "bc_confusion")


def bc_metrics_table():
    lines = []
    results = {}
    for run in ["2020_human_bc_baseline", "2020_human_bc_balanced"]:
        results[run] = per_class(confusion(run))
    for i, action in enumerate(ACTIONS):
        cells = []
        for run in results:
            p, r, f = (m[i] for m in results[run])
            cells.append(f"{p:.2f} & {r:.2f} & {f:.2f}")
        lines.append(f"{action} & {' & '.join(cells)} \\\\")
    lines.append("\\midrule")
    overall = []
    for run in results:
        m = load(ROOT / "runs" / run / "metadata.json")["test_metrics"]
        overall.append(m)
    lines.append("Accuracy & \\multicolumn{3}{c}{" + f"{overall[0]['accuracy']:.3f}" + "} & \\multicolumn{3}{c}{"
                 + f"{overall[1]['accuracy']:.3f}" + "} \\\\")
    lines.append("Macro-F1 & \\multicolumn{3}{c}{" + f"\\textbf{{{overall[0]['macro_f1']:.3f}}}" + "} & \\multicolumn{3}{c}{"
                 + f"\\textbf{{{overall[1]['macro_f1']:.3f}}}" + "} \\\\")
    lines.append("Cross-entropy & \\multicolumn{3}{c}{" + f"{overall[0]['loss']:.3f}" + "} & \\multicolumn{3}{c}{"
                 + f"{overall[1]['loss']:.3f}" + "} \\\\")
    write_table("bc_metrics", "\n".join(lines))


def bc_game_results():
    """Self-play games between BC models (10 games per cell, 400 steps, seats alternating)."""
    games = {}
    for path in glob.glob(str(ROOT / "runs" / "bc_games" / "*.json")):
        g = load(path)
        a, b = g["agent_a"], g["agent_b"]

        def kind(spec):
            if spec == "random":
                return "random"
            mode = "greedy" if spec.startswith("greedy") else "sample"
            return f"{mode}-{'balanced' if 'balanced' in spec else 'baseline'}"
        games[(g["layout"], kind(a), kind(b))] = g
    return games


def bc_actions_figure(games):
    md = load(ROOT / "data" / "2020_human_bc_3layouts.metadata.json")
    counts = md["test_action_counts"]
    human = np.array([counts[str(i)] for i in range(6)], float)
    human /= human.sum()
    series = {"human": human}
    for key in ["baseline", "balanced"]:
        freqs = [games[(layout, f"sample-{key}", f"sample-{key}")]["action_freq_a"]
                 for layout in ["cramped_corridor", "counter_circuit", "soup_coordination"]]
        series[key] = np.array([[f[a.upper()] for a in ["NORTH", "SOUTH", "EAST", "WEST", "STAY", "INTERACT"]]
                                for f in freqs]).mean(0)
    labels = {"human": "Humans (test data)", "baseline": "Unweighted BC (in game)",
              "balanced": "Class-balanced BC (in game)"}
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
    width = 0.26
    x = np.arange(6)
    for k, key in enumerate(series):
        bars = ax.bar(x + (k - 1) * (width + 0.02), 100 * series[key], width, color=BC_COLORS[key],
                      label=labels[key])
        for i in (4, 5):
            ax.text(bars[i].get_x() + width / 2, 100 * series[key][i] + 1.2, f"{100 * series[key][i]:.0f}",
                    ha="center", fontsize=7, color=TEXT_2)
    ax.set_xticks(x, ACTIONS); ax.set_ylabel("Share of actions (%)"); ax.set_ylim(0, 75)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save(fig, "bc_actions")
    return series


def bc_games_table(games):
    rows = []
    cells = [("sample-baseline", "sample-baseline", "Unweighted BC $\\times$ itself (sampled)"),
             ("sample-balanced", "sample-balanced", "Class-balanced BC $\\times$ itself (sampled)"),
             ("greedy-baseline", "greedy-baseline", "Unweighted BC $\\times$ itself (arg max)"),
             ("sample-baseline", "random", "Unweighted BC $\\times$ random agent"),
             ("random", "random", "Random $\\times$ random")]
    for a, b, label in cells:
        vals = []
        for layout in ["cramped_corridor", "counter_circuit", "soup_coordination"]:
            g = games[(layout, a, b)]
            vals.append(f"{g['reward_mean']:.0f} ({g['soups_mean']:.1f})")
        rows.append(f"{label} & {' & '.join(vals)} \\\\")
    write_table("bc_games", "\n".join(rows))


# ---------------------------------------------------------------------------
# Reinforcement learning
# ---------------------------------------------------------------------------

def run_histories(layout, method):
    runs = sorted(glob.glob(str(ROOT / "runs" / "rl" / layout / f"{method}_s*" / "history.json")))
    return [load(r) for r in runs]


def label_line_ends(ax, ends, x):
    """Direct labels right of the lines, nudged apart so they never overlap."""
    ends.sort(key=lambda e: e[0])
    low, high = ax.get_ylim()
    gap = 0.08 * (high - low)
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
    for y, name, color in ends:
        ax.annotate(name, (x, y), xycoords="data", fontsize=7, color=TEXT_2, va="center", annotation_clip=False)


def rl_curves_figure():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=False, gridspec_kw={"wspace": 0.6})
    for ax, layout in zip(axes, LAYOUTS):
        ends = []
        for method in METHODS:
            histories = run_histories(layout, method)
            if not histories:
                continue
            steps = np.array([h["steps"] for h in histories[0]]) / 1e6
            rewards = np.array([[h["episode_reward"] for h in run] for run in histories])
            mean = rewards.mean(0)
            ax.fill_between(steps, rewards.min(0), rewards.max(0), color=METHOD_COLORS[method], alpha=0.15, lw=0)
            ax.plot(steps, mean, color=METHOD_COLORS[method], lw=1.6, label=METHOD_NAMES[method])
            ends.append([mean[-1], SHORT_METHOD[method], METHOD_COLORS[method]])
        label_line_ends(ax, ends, x=2.04)
        ax.axvline(1.5, color=TEXT_2, lw=0.8, ls=(0, (3, 3)))
        ax.text(1.53, ax.get_ylim()[1] * 0.04, "bonus\nreward off", fontsize=7, color=TEXT_2, va="bottom")
        ax.set_title(LAYOUT_TITLES[layout]); ax.set_xlabel("Environment steps (millions)")
        ax.set_xlim(0, 2.0)
    axes[0].set_ylabel("Real reward per game\n(self-play, last 50 games)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    save(fig, "rl_curves")


def rl_final_table():
    rows = []
    for layout in LAYOUTS:
        for method in METHODS:
            histories = run_histories(layout, method)
            if not histories:
                continue
            final = [h[-1] for h in histories]
            rewards = [f["episode_reward"] for f in final]
            soups = [f["episode_soups"] for f in final]
            speed = np.mean([f["steps_per_sec"] for f in final])
            rows.append(f"{LAYOUT_TITLES[layout]} & {METHOD_NAMES[method]} & "
                        f"{' / '.join(f'{r:.0f}' for r in rewards)} & {' / '.join(f'{s:.1f}' for s in soups)} & "
                        f"{speed:.0f} & {2e6 / speed / 60:.0f} \\\\")
    write_table("rl_final", "\n".join(rows))


SHORT = {"ppo/s0": "PPO 0", "ppo/s1": "PPO 1", "mappo/s0": "MAPPO 0", "mappo/s1": "MAPPO 1",
         "mappo_attn/s0": "Attn 0", "mappo_attn/s1": "Attn 1", "human_bc": "BC", "human_bc_balanced": "BC-bal"}


def crossplay_matrix(layout):
    with open(ROOT / "runs" / "rl" / layout / "eval" / "matrix_reward.csv") as f:
        rows = list(csv.reader(f))
    names = rows[0][1:]
    values = np.array([[float(v) for v in r[1:]] for r in rows[1:]])
    return names, values


def crossplay_figure():
    sizes = [len(crossplay_matrix(l)[0]) for l in LAYOUTS]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.3), gridspec_kw={"width_ratios": sizes, "wspace": 0.42})
    for ax, layout in zip(axes, LAYOUTS):
        names, values = crossplay_matrix(layout)
        vmax = values.max()  # each kitchen on its own scale: their score ranges differ
        ax.imshow(values, cmap=BLUES, vmin=0, vmax=vmax)
        ax.grid(False)
        for i in range(len(names)):
            for j in range(len(names)):
                r, g, b, _ = BLUES(values[i, j] / vmax)
                dark_cell = 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5
                ax.text(j, i, f"{values[i, j]:.0f}", ha="center", va="center", fontsize=6.6,
                        color="white" if dark_cell else TEXT)
        labels = [SHORT[n] for n in names]
        ax.set_xticks(range(len(names)), labels, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), labels)
        ax.set_title(LAYOUT_TITLES[layout])
        for side in ax.spines.values():
            side.set_visible(False)
    save(fig, "crossplay")


def crossplay_summary(layout):
    return {(r["method"], r["partner"]): r for r in load(ROOT / "runs" / "rl" / layout / "eval" / "summary.json")["summary"]}


# Distinct games behind each summary cell: 10 per agent pair; the cross-seed cell
# lists the same 10 games once from each agent's side.
UNIQUE_GAMES = {"self": 20, "cross-seed": 10, "human_bc": 20, "human_bc_balanced": 20}


def generalization_figure():
    conditions = [("self", "Itself"), ("cross-seed", "Other\nseed"), ("human_bc", "Human-like\nBC")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    for ax, layout in zip(axes, LAYOUTS):
        summary = crossplay_summary(layout)
        methods = [m for m in METHODS if (m, "self") in summary]
        width = 0.8 / len(methods)
        for k, method in enumerate(methods):
            xs, means, errs = [], [], []
            for c, (cond, _) in enumerate(conditions):
                row = summary[(method, cond)]
                xs.append(c + (k - (len(methods) - 1) / 2) * width)
                means.append(row["mean"]); errs.append(row["std"] / np.sqrt(UNIQUE_GAMES[cond]))
            ax.bar(xs, means, width * 0.9, color=METHOD_COLORS[method], label=METHOD_NAMES[method])
            ax.errorbar(xs, means, yerr=errs, fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=2)
            for x, m, e in zip(xs, means, errs):
                ax.text(x, m + e + 12, f"{m:.0f}", ha="center", fontsize=6.5, color=TEXT_2)
        ax.set_xticks(range(3), [c[1] for c in conditions])
        ax.set_title(LAYOUT_TITLES[layout]); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean reward per 400-step game")
    axes[0].legend(loc="upper right", fontsize=7.5)
    save(fig, "generalization")


def crossplay_table():
    rows = []
    for layout in LAYOUTS:
        summary = crossplay_summary(layout)
        names, values = crossplay_matrix(layout)
        bc_pair = values[names.index("human_bc"), names.index("human_bc")]
        first = True
        for method in METHODS:
            if (method, "self") not in summary:
                continue
            cells = []
            for cond in ["self", "cross-seed", "human_bc", "human_bc_balanced"]:
                r = summary[(method, cond)]
                cells.append(f"{r['mean']:.0f} $\\pm$ {r['std']:.0f}")
            drop = 100 * (1 - summary[(method, "human_bc")]["mean"] / summary[(method, "self")]["mean"])
            prefix = f"\\multirow{{{sum((m, 'self') in summary for m in METHODS)}}}{{*}}{{{LAYOUT_TITLES[layout]}}}" if first else ""
            rows.append(f"{prefix} & {METHOD_NAMES[method]} & {' & '.join(cells)} & $-${drop:.0f}\\% \\\\")
            first = False
        rows.append(f" & \\textit{{BC $\\times$ BC (reference)}} & \\multicolumn{{4}}{{c}}{{\\textit{{{bc_pair:.0f}}}}} & \\\\")
        rows.append("\\midrule")
    write_table("crossplay", "\n".join(rows[:-1]))


# ---------------------------------------------------------------------------
# Demo games played by a team member
# ---------------------------------------------------------------------------

# v2 games finished before this time were played with an input bug (one key press
# could move the chef two tiles), so they are not a fair measure of play.
V2_INPUT_FIX = "2026-12-21 16:04:00"


def human_pilot_table():
    rows = []
    for path in sorted(glob.glob(str(ROOT / "runs" / "demo_games" / "*.json"))):
        g = load(path)
        if g.get("human_seat") is None:
            continue  # a "watch two AIs" game
        if g.get("version") == "web" and g.get("finished_at", "") < V2_INPUT_FIX:
            continue
        version = "v2 (web)" if g.get("version") == "web" else "v1 (Gradio)"
        per400 = g["score"] * 400 / g["length"]
        rows.append((g["layout"], g["partner"], version, g["length"], g["score"], per400))
    rows.sort(key=lambda r: (r[0], r[1]))
    lines = [f"{LAYOUT_TITLES[l]} & {p} & {v} & {n} & {s:.0f} & {q:.0f} \\\\" for l, p, v, n, s, q in rows]
    write_table("human_pilot", "\n".join(lines))


def main():
    dataset_table()
    bc_training_figure()
    bc_confusion_figure()
    bc_metrics_table()
    games = bc_game_results()
    bc_actions_figure(games)
    bc_games_table(games)
    rl_curves_figure()
    rl_final_table()
    crossplay_figure()
    generalization_figure()
    crossplay_table()
    human_pilot_table()


if __name__ == "__main__":
    main()
