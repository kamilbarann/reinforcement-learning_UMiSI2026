"""
Eksperyment 2: Losowe instancje + regret.

Zamiast jednej ustalonej instancji TopHitBandit, dla kazdego runu losujemy
nowy problem (k=5 ramion, p_i ~ Uniform(0,1)). Ze wzgledu na nieporownywalnosc
surowych nagrod (jeden problem moze miec mu*=0.95, drugi mu*=0.4), agregujemy
przez regret:

    R_t = t * mu* - sum_{s<=t} mu(A_s)

(uzywamy "pseudo-regretu" - zamiast surowej nagrody wstawiamy mu(A_s),
co redukuje wariancje wynikajaca z losowosci samej nagrody).

Wartosci parametrow brane sa z eksperymentu 1 (przyblizone optima).
"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bandits import (
    TIME_STEPS,
    RANDOM_SEED,
    ExploreThenCommitLearner,
    GradientBanditLearner,
    GreedyLearner,
    RandomLearner,
    ThompsonSamplingLearner,
    UCB1Learner,
    make_random_bernoulli_bandit,
    run_trials_regret,
    seed_everything,
)


N_TRIALS = 200
K_ARMS = 5


def main():
    seed_everything(RANDOM_SEED + 2)
    Path("figures").mkdir(exist_ok=True)

    bandit_factory = lambda: make_random_bernoulli_bandit(K_ARMS)

    learners = [
        RandomLearner(),
        ExploreThenCommitLearner(m=10),
        GreedyLearner(epsilon=0.0),
        GreedyLearner(epsilon=0.1),
        GreedyLearner(epsilon=0.0, initial_value=1.0),
        UCB1Learner(c=0.5),
        GradientBanditLearner(alpha=0.2),
        ThompsonSamplingLearner(),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    print(f"{'Algorithm':<32} {'Final regret (mean ± std)':<30}")
    print("-" * 62)

    for learner in learners:
        runs = run_trials_regret(learner, bandit_factory, TIME_STEPS, N_TRIALS)
        mean = np.mean(runs, axis=0)
        std = np.std(runs, axis=0)

        axes[0].plot(mean, label=learner.name, color=learner.color, linewidth=1.5)
        axes[0].fill_between(
            range(len(mean)), mean - std, mean + std, color=learner.color, alpha=0.12
        )

        axes[1].plot(mean, label=learner.name, color=learner.color, linewidth=1.5)

        print(f"{learner.name:<32} {mean[-1]:>8.1f} ± {std[-1]:.1f}")

    # Lewy subplot: skala liniowa, pelny zakres (pokazuje jak dramatycznie zly jest Random)
    axes[0].set_xlabel("Czas")
    axes[0].set_ylabel("Skumulowany regret")
    axes[0].set_title("Skala liniowa")
    axes[0].set_xlim(0, TIME_STEPS)
    axes[0].set_ylim(bottom=0)
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].grid(alpha=0.3)

    # Prawy subplot: skala log-log, lepiej rozroznia algorytmy o niskim regrecie
    axes[1].set_xlabel("Czas (skala log)")
    axes[1].set_ylabel("Skumulowany regret (skala log)")
    axes[1].set_title("Skala log-log (wyrazniej widac roznice miedzy najlepszymi)")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlim(1, TIME_STEPS)
    axes[1].grid(alpha=0.3, which="both")

    fig.suptitle(
        f"Eksperyment 2: Skumulowany regret na losowych instancjach "
        f"(k={K_ARMS}, T={TIME_STEPS}, {N_TRIALS} prob)",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig("figures/exp2_regret.png", dpi=150)
    print("\nSaved figures/exp2_regret.png")


if __name__ == "__main__":
    main()
