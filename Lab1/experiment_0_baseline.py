"""
Eksperyment 0: Baseline.

Uruchamia wszystkie zaimplementowane algorytmy na stacjonarnym problemie
TopHitBandit (5 utworow z ustalonymi prawdopodobienstwami) i rysuje
skumulowana nagrode w czasie usredniona po wielu probach.

Wynik:
- figures/exp0_baseline.png  -- wykres skumulowanej nagrody
- konsola: tabela koncowych wartosci kazdego algorytmu
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bandits import (
    POTENTIAL_HITS,
    TIME_STEPS,
    TRIALS_PER_LEARNER,
    RANDOM_SEED,
    ExploreThenCommitLearner,
    GradientBanditLearner,
    GreedyLearner,
    RandomLearner,
    ThompsonSamplingLearner,
    TopHitBandit,
    UCB1Learner,
    evaluate_learner,
    seed_everything,
)


def main():
    seed_everything(RANDOM_SEED)
    Path("figures").mkdir(exist_ok=True)

    learners = [
        RandomLearner(),
        ExploreThenCommitLearner(m=50),
        GreedyLearner(epsilon=0.0),
        GreedyLearner(epsilon=0.1),
        GreedyLearner(epsilon=0.0, initial_value=1.0),
        UCB1Learner(c=2.0),
        GradientBanditLearner(alpha=0.1),
        ThompsonSamplingLearner(),
    ]

    bandit_factory = lambda: TopHitBandit(POTENTIAL_HITS)

    plt.figure(figsize=(12, 7))

    print(f"{'Algorithm':<32} {'Final reward (mean ± std)':<30}")
    print("-" * 62)

    for learner in learners:
        final_mean, final_std = evaluate_learner(
            learner, bandit_factory, TIME_STEPS, TRIALS_PER_LEARNER
        )
        print(f"{learner.name:<32} {final_mean:>8.1f} ± {final_std:.1f}")

    optimal = max(POTENTIAL_HITS.values()) * TIME_STEPS
    plt.axhline(
        optimal,
        color="gray",
        linestyle="--",
        linewidth=1,
        label=f"Oracle (mu*={max(POTENTIAL_HITS.values())})",
    )

    plt.xlabel("Czas")
    plt.ylabel("Suma uzyskanych nagrod")
    plt.title("Eksperyment 0: Skumulowana nagroda dla wszystkich algorytmow")
    plt.xlim(0, TIME_STEPS)
    plt.ylim(0, TIME_STEPS)
    plt.legend(loc="upper left", fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/exp0_baseline.png", dpi=150)
    print("\nSaved figures/exp0_baseline.png")


if __name__ == "__main__":
    main()
