"""
Eksperyment 4: bonusowy problem playlistowy.

Akcja nie jest juz pojedynczy utwor, tylko cala playlista. Nagroda to liczba
utworow przesluchanych do konca przed pierwszym porzuceniem playlisty.

Porownujemy klasyczne algorytmy traktujace kazda playliste jak osobne ramie z
dwoma wariantami "playlist-aware". Te drugie aktualizuja estymaty na poziomie
utworow: jesli sluchacz dotarl do r-tego miejsca, wiemy, ze poprzednie utwory
byly sukcesami, a pierwszy nieprzesluchany utwor byl porazka.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bandits import (
    RANDOM_SEED,
    GreedyLearner,
    PlaylistBandit,
    PlaylistEpsilonGreedyLearner,
    PlaylistUCBLearner,
    RandomLearner,
    UCB1Learner,
    seed_everything,
)


TIME_STEPS = 1000
N_TRIALS = 50
N_SONGS = 50
N_PLAYLISTS = 200
PLAYLIST_LENGTH = 10


def make_playlist_bandit() -> PlaylistBandit:
    return PlaylistBandit(
        n_songs=N_SONGS,
        n_playlists=N_PLAYLISTS,
        playlist_length=PLAYLIST_LENGTH,
    )


def run_playlist_regret(make_learner, time_steps: int, trials: int) -> np.ndarray:
    runs = []

    for trial in range(trials):
        seed_everything(RANDOM_SEED + 4000 + trial)
        bandit = make_playlist_bandit()
        expected = bandit.expected_rewards()
        mu_star = max(expected.values())
        learner = make_learner(bandit)
        learner.reset(bandit.arms(), time_steps)

        cumulative = 0.0
        regrets = []

        for _ in range(time_steps):
            arm = learner.pick_arm()
            cumulative += mu_star - expected[arm]
            reward = bandit.reward(arm)
            learner.acknowledge_reward(arm, reward)
            regrets.append(cumulative)

        runs.append(regrets)

    return np.array(runs)


def main():
    Path("figures").mkdir(exist_ok=True)

    learner_factories = [
        ("Random", lambda bandit: RandomLearner()),
        ("Arm eps-greedy", lambda bandit: GreedyLearner(epsilon=0.1)),
        ("Arm UCB1", lambda bandit: UCB1Learner(c=1.0)),
        (
            "Playlist eps-greedy",
            lambda bandit: PlaylistEpsilonGreedyLearner(
                bandit.playlist_compositions(), epsilon=0.1
            ),
        ),
        (
            "Playlist UCB",
            lambda bandit: PlaylistUCBLearner(
                bandit.playlist_compositions(), c=0.25
            ),
        ),
    ]

    plt.figure(figsize=(12, 7))

    print(f"{'Algorithm':<28} {'Final regret (mean ± std)':<30}")
    print("-" * 58)

    for label, make_learner in learner_factories:
        runs = run_playlist_regret(make_learner, TIME_STEPS, N_TRIALS)
        mean = np.mean(runs, axis=0)
        std = np.std(runs, axis=0)

        learner_for_style = make_learner(make_playlist_bandit())
        plt.plot(
            mean,
            label=learner_for_style.name,
            color=learner_for_style.color,
            linewidth=1.5,
        )
        plt.fill_between(
            range(len(mean)),
            mean - std,
            mean + std,
            color=learner_for_style.color,
            alpha=0.12,
        )

        print(f"{label:<28} {mean[-1]:>8.1f} ± {std[-1]:.1f}")

    plt.xlabel("Czas")
    plt.ylabel("Skumulowany regret")
    plt.title(
        "Eksperyment 4: bonusowy problem playlistowy "
        f"({N_SONGS} utworow, {N_PLAYLISTS} playlist)"
    )
    plt.xlim(0, TIME_STEPS)
    plt.ylim(bottom=0)
    plt.legend(loc="upper left", fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/exp4_playlist.png", dpi=150)
    print("\nSaved figures/exp4_playlist.png")


if __name__ == "__main__":
    main()
