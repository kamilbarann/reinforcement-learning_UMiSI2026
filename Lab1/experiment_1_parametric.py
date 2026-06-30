"""
Eksperyment 1: Studium parametryczne.

Dla kazdego algorytmu z parametrami badamy, jak koncowa skumulowana nagroda
(po TIME_STEPS krokach) zalezy od wartosci parametru.

Algorytmy:
- ETC: m in {1, 5, 10, 25, 50, 100, 200}
- Greedy eps: eps in {0.0, 0.01, 0.05, 0.1, 0.2, 0.5}
- Greedy q0: q0 in {0.0, 0.5, 1.0, 2.0, 5.0}
- UCB1: c in {0.0, 0.25, 0.5, 1.0, sqrt(2), 2.0, 4.0}
- Gradient: alpha in {0.01, 0.05, 0.1, 0.2, 0.5, 1.0}
"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bandits import (
    POTENTIAL_HITS,
    TIME_STEPS,
    TRIALS_PER_LEARNER,
    RANDOM_SEED,
    ExploreThenCommitLearner,
    GradientBanditLearner,
    GreedyLearner,
    ThompsonSamplingLearner,
    TopHitBandit,
    UCB1Learner,
    run_trials,
    seed_everything,
)


BANDIT_FACTORY = lambda: TopHitBandit(POTENTIAL_HITS)


def sweep(make_learner, parameter_values):
    """For each parameter value, returns (mean_final_reward, std_final_reward)."""
    means, stds = [], []
    for p in parameter_values:
        learner = make_learner(p)
        runs = run_trials(learner, BANDIT_FACTORY, TIME_STEPS, TRIALS_PER_LEARNER)
        finals = runs[:, -1]
        means.append(np.mean(finals))
        stds.append(np.std(finals))
    return np.array(means), np.array(stds)


def plot_sweep(ax, xs, means, stds, xlabel, title, color, log_x=False):
    ax.plot(xs, means, marker="o", color=color, linewidth=1.5)
    ax.fill_between(xs, means - stds, means + stds, color=color, alpha=0.2)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Koncowa skumulowana nagroda")
    ax.set_title(title)
    ax.grid(alpha=0.3)


def rounded_dict(keys, values):
    return {key: round(float(value), 1) for key, value in zip(keys, values)}


def main():
    seed_everything(RANDOM_SEED + 1)
    Path("figures").mkdir(exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    # --- ETC: m ---
    m_values = [1, 5, 10, 25, 50, 100, 200]
    means, stds = sweep(lambda m: ExploreThenCommitLearner(m=m), m_values)
    plot_sweep(
        axes[0, 0],
        m_values,
        means,
        stds,
        xlabel="m (kroki na ramie w fazie eksploracji)",
        title="Explore-Then-Commit: wplyw m",
        color="tab:blue",
        log_x=True,
    )
    print("ETC", rounded_dict(m_values, means))

    # --- Greedy: epsilon ---
    eps_values = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]
    means, stds = sweep(lambda e: GreedyLearner(epsilon=e), eps_values)
    plot_sweep(
        axes[0, 1],
        eps_values,
        means,
        stds,
        xlabel="epsilon",
        title="eps-Greedy: wplyw epsilon",
        color="tab:brown",
    )
    print("Greedy eps", rounded_dict(eps_values, means))

    # --- Optimistic: q0 ---
    q0_values = [0.0, 0.5, 1.0, 2.0, 5.0]
    means, stds = sweep(
        lambda q: GreedyLearner(epsilon=0.0, initial_value=q), q0_values
    )
    plot_sweep(
        axes[0, 2],
        q0_values,
        means,
        stds,
        xlabel="q0 (poczatkowa estymata)",
        title="Optymistyczny Greedy: wplyw q0",
        color="gold",
    )
    print("Optimistic q0", rounded_dict(q0_values, means))

    # --- UCB1: c ---
    c_values = [0.0, 0.25, 0.5, 1.0, math.sqrt(2), 2.0, 4.0]
    means, stds = sweep(lambda c: UCB1Learner(c=c), c_values)
    plot_sweep(
        axes[1, 0],
        c_values,
        means,
        stds,
        xlabel="c (sila eksploracji)",
        title="UCB1: wplyw c",
        color="tab:green",
    )
    print("UCB1 c", rounded_dict([round(c, 3) for c in c_values], means))

    # --- Gradient: alpha ---
    alpha_values = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
    means, stds = sweep(lambda a: GradientBanditLearner(alpha=a), alpha_values)
    plot_sweep(
        axes[1, 1],
        alpha_values,
        means,
        stds,
        xlabel="alpha (learning rate)",
        title="Gradient: wplyw alpha",
        color="tab:red",
        log_x=True,
    )
    print("Gradient alpha", rounded_dict(alpha_values, means))

    # --- Thompson: pokaz pojedyncza wartosc dla porownania ---
    ts_runs = run_trials(
        ThompsonSamplingLearner(), BANDIT_FACTORY, TIME_STEPS, TRIALS_PER_LEARNER
    )
    ts_mean = float(np.mean(ts_runs[:, -1]))
    ts_std = float(np.std(ts_runs[:, -1]))

    axes[1, 2].axhline(ts_mean, color="tab:purple", linewidth=2, label="Thompson (mean)")
    axes[1, 2].axhspan(
        ts_mean - ts_std, ts_mean + ts_std, color="tab:purple", alpha=0.2
    )
    axes[1, 2].set_xlim(0, 1)
    axes[1, 2].set_ylim(0, TIME_STEPS)
    axes[1, 2].set_title(f"Thompson Sampling (bez parametru): {ts_mean:.0f} +/- {ts_std:.0f}")
    axes[1, 2].axhline(
        max(POTENTIAL_HITS.values()) * TIME_STEPS,
        color="gray",
        linestyle="--",
        label="Oracle",
    )
    axes[1, 2].legend()
    axes[1, 2].set_xticks([])
    axes[1, 2].grid(alpha=0.3)
    print(f"Thompson: {ts_mean:.1f} +/- {ts_std:.1f}")

    # zaznacz oracle na kazdym subplocie z parametrem
    optimal = max(POTENTIAL_HITS.values()) * TIME_STEPS
    for ax in axes.flat[:5]:
        ax.axhline(optimal, color="gray", linestyle="--", linewidth=1, alpha=0.6)

    fig.suptitle(
        f"Eksperyment 1: Studium parametryczne (T={TIME_STEPS}, {TRIALS_PER_LEARNER} prob)",
        fontsize=14,
    )
    plt.tight_layout()
    plt.savefig("figures/exp1_parametric.png", dpi=150)
    print("\nSaved figures/exp1_parametric.png")


if __name__ == "__main__":
    main()
