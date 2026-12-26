"""Rebuild the LunarLander comparison from saved returns without loading a model."""

import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
POLICIES = {
    "ppo_expert": "PPO · deterministic",
    "bc_expert": "Behavioral cloning",
    "dt_expert": "Decision Transformer",
    "ppo_medium_stochastic": "PPO · stochastic",
    "ppo_medium_deterministic": "PPO · deterministic",
    "bc_medium": "Behavioral cloning",
    "dt_medium": "Decision Transformer",
}
PAIRS = [
    ("dt_expert", "bc_expert"),
    ("dt_expert", "ppo_expert"),
    ("bc_expert", "ppo_expert"),
    ("dt_medium", "bc_medium"),
    ("dt_medium", "ppo_medium_stochastic"),
    ("bc_medium", "ppo_medium_stochastic"),
    ("ppo_medium_deterministic", "ppo_medium_stochastic"),
]


def load_returns(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    count = data["meta"]["n_episodes"]
    returns = {}
    for key in POLICIES:
        policy = data["policies"][key]
        values = np.asarray(policy["returns"], dtype=float)
        if values.shape != (count,) or not np.isfinite(values).all():
            raise ValueError(f"{key}: expected {count} finite episode returns")
        expected = [policy[k] for k in ("mean", "std", "negative_returns", "successful_returns")]
        observed = [values.mean(), values.std(), sum(values < 0), sum(values >= 200)]
        np.testing.assert_allclose(observed, expected, err_msg=key)
        returns[key] = values

    # Sorting one policy's scores would preserve its mean but break seed pairing.
    for label, saved in data["paired_comparisons"].items():
        a, b = label.split("_minus_")
        if b == "stochastic":  # Short form used by the PPO action-selection comparison.
            b = "ppo_medium_stochastic"
        delta = returns[a] - returns[b]
        observed = [delta.mean(), delta.std(ddof=1) / np.sqrt(count), sum(delta > 0), sum(delta == 0)]
        expected = [saved[k] for k in ("mean_difference", "sem_difference", "first_wins", "ties")]
        np.testing.assert_allclose(observed, expected, err_msg=label)
    return returns


def policy_rows(returns):
    yield "policy", "episodes", "mean", "median", "std", "below_zero", "at_least_200"
    for name, x in returns.items():
        yield (
            name, len(x), f"{x.mean():.2f}", f"{np.median(x):.2f}",
            f"{x.std():.2f}", sum(x < 0), sum(x >= 200),
        )


def paired_rows(returns):
    """Resample matched episode indices, keeping each pair on the same environment seed."""
    n = len(returns["ppo_expert"])
    indices = np.random.default_rng(42).integers(0, n, size=(10_000, n))
    yield "policy_a", "policy_b", "episodes", "mean_a_minus_b", "ci95_low", "ci95_high", "a_wins", "ties"
    for a, b in PAIRS:
        delta = returns[a] - returns[b]
        means = delta[indices].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        yield a, b, n, f"{delta.mean():.2f}", f"{low:.2f}", f"{high:.2f}", sum(delta > 0), sum(delta == 0)


def plot_returns(returns, filename):
    fig = Figure(figsize=(12, 6.1), dpi=160, facecolor="white")
    ax = fig.add_axes((0.245, 0.13, 0.475, 0.74))
    ink, muted, line = "#162C42", "#4A6073", "#DCE5EB"
    teal, blue = "#00796E", "#305EA7"
    count = len(returns["ppo_expert"])
    fig.text(0.026, 0.93, "LunarLander-v3", fontsize=18, color=ink, weight="bold")
    fig.text(0.026, 0.88, f"Each dot is one episode  ·  Diamonds mark mean returns  ·  {count} seeds per policy",
             fontsize=11, color=muted)
    ax.set(xlim=(-200, 325), ylim=(-0.7, 8.6), xticks=range(-200, 301, 100), yticks=[])
    ax.set_xlabel("Episode return", color=muted, fontsize=11, labelpad=6)
    ax.tick_params(length=0, colors=muted, labelsize=10, pad=5)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=line, linewidth=0.8)
    ax.axvline(200, color="#647989", linestyle="--", linewidth=1.1)

    def label(x, y, text, color, bold=False, align="left"):
        ax.text(x, y, text, transform=ax.get_yaxis_transform(), va="center", ha=align,
                color=color, fontsize=11, weight="bold" if bold else "normal")

    columns = (1.145, 1.275, 1.44)
    for x, name in zip(columns, ["Mean", "< 0", "≥ 200"]):
        label(x, 8.12, name, ink, True, "right")
    label(-0.46, 8.12, "Expert", teal, True)
    label(-0.46, 4.12, "Medium", blue, True)
    for y in [7.71, 3.71]:
        ax.axhline(y, xmin=-0.46, xmax=1.44, color=line, clip_on=False)

    # Offset points vertically for legibility. Horizontal position is the exact return.
    offsets = np.random.default_rng(42).uniform(-0.27, 0.27, count)
    for (name, values), y in zip(returns.items(), [7, 6, 5, 3, 2, 1, 0]):
        color = teal if y > 4 else blue
        label(-0.46, y, POLICIES[name], ink)
        ax.scatter(values, y + offsets, color=color, s=14, alpha=0.52, linewidths=0, zorder=2)
        ax.scatter(values.mean(), y, marker="D", s=68, color=ink, edgecolor="white", zorder=3)
        metrics = (f"{values.mean():.2f}", sum(values < 0), sum(values >= 200))
        for x, value in zip(columns, metrics):
            label(x, y, value, ink, x == columns[0], "right")
    fig.savefig(filename)


def main():
    returns = load_returns(ROOT / "Lab6" / "results.json")
    target = ROOT / "results"
    target.mkdir(exist_ok=True)
    for name, rows in [("policies", policy_rows(returns)), ("paired", paired_rows(returns))]:
        with (target / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            csv.writer(file, lineterminator="\n").writerows(rows)
    plot_returns(returns, target / "lunarlander.png")


if __name__ == "__main__":
    main()
