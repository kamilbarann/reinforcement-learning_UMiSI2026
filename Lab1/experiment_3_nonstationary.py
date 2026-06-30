"""
Eksperyment 3: Bandyci niestacjonarni.

Prawdopodobienstwa wyboru utworu zmieniaja sie w czasie wedlug random walk:
    p_a(t+1) = clip(p_a(t) + N(0, sigma), 0, 1)

Klasyczny Greedy uzywa sredniej arytmetycznej (waga 1/n), wiec po setkach
krokow nowa obserwacja prawie nie wplywa na Q(a) - algorytm 'pamieta' za
dlugo. ExpAvgGreedy uzywa stalej alpha (wykladnicza srednia wazona):
starsze obserwacje zanikaja wykladniczo, wiec algorytm sie dostosowuje.

Jednak czy zawsze warto 'zapominac'? Porownujemy dwa scenariusze:
    A) oryginalne POTENTIAL_HITS {0.1, 0.3, 0.5, 0.8, 0.9} - duze luki
       miedzy ramionami; nawet po mocnym dryfie najlepsze ramie zazwyczaj
       pozostaje najlepsze.
    B) wszystkie p_a = 0.5 - symetryczna instancja, kazdy dryf realnie
       moze zmienic ranking. Tu 'zapominanie' powinno sie oplacic.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bandits import (
    POTENTIAL_HITS,
    RANDOM_SEED,
    TIME_STEPS,
    ExploreThenCommitLearner,
    ExpAvgGreedyLearner,
    GradientBanditLearner,
    GreedyLearner,
    NonStationaryBernoulliBandit,
    RandomLearner,
    ThompsonSamplingLearner,
    UCB1Learner,
    run_trials_regret,
    seed_everything,
)


N_TRIALS = 200
DRIFT_STD = 0.05

SYMMETRIC_HITS = {f"arm_{i}": 0.5 for i in range(5)}

SCENARIOS = [
    ("Roznorodne ramiona\n(oryginalne POTENTIAL_HITS)", POTENTIAL_HITS),
    ("Symetryczne ramiona\n(wszystkie p=0.5)", SYMMETRIC_HITS),
]


def make_learners():
    expavg_005 = ExpAvgGreedyLearner(alpha=0.05, epsilon=0.1)
    expavg_005.color = "tab:cyan"
    expavg_02 = ExpAvgGreedyLearner(alpha=0.2, epsilon=0.1)
    expavg_02.color = "tab:olive"

    return [
        RandomLearner(),
        ExploreThenCommitLearner(m=10),
        GreedyLearner(epsilon=0.1),
        GreedyLearner(epsilon=0.0, initial_value=1.0),
        UCB1Learner(c=0.5),
        GradientBanditLearner(alpha=0.2),
        ThompsonSamplingLearner(),
        expavg_005,
        expavg_02,
    ]


def main():
    seed_everything(RANDOM_SEED + 3)
    Path("figures").mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=False)

    for ax_idx, (title, initial_probs) in enumerate(SCENARIOS):
        ax = axes[ax_idx]
        bandit_factory = lambda probs=initial_probs: NonStationaryBernoulliBandit(
            probs, drift_std=DRIFT_STD
        )

        print(f"\n=== Scenariusz: {title.replace(chr(10), ' ')} ===")
        print(f"{'Algorithm':<40} {'Final regret':<25}")
        print("-" * 65)

        for learner in make_learners():
            runs = run_trials_regret(learner, bandit_factory, TIME_STEPS, N_TRIALS)
            mean = np.mean(runs, axis=0)
            std = np.std(runs, axis=0)

            ax.plot(mean, label=learner.name, color=learner.color, linewidth=1.3)
            ax.fill_between(
                range(len(mean)),
                mean - std,
                mean + std,
                color=learner.color,
                alpha=0.10,
            )

            print(f"{learner.name:<40} {mean[-1]:>7.1f} ± {std[-1]:.1f}")

        ax.set_xlabel("Czas")
        if ax_idx == 0:
            ax.set_ylabel("Skumulowany regret")
        ax.set_title(title)
        ax.set_xlim(0, TIME_STEPS)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle(
        f"Eksperyment 3: Bandyci niestacjonarni (sigma={DRIFT_STD}, "
        f"T={TIME_STEPS}, {N_TRIALS} prob)",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig("figures/exp3_nonstationary.png", dpi=150)
    print("\nSaved figures/exp3_nonstationary.png")


if __name__ == "__main__":
    main()
