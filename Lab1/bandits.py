import matplotlib.pyplot as plt
import numpy as np

from abc import abstractmethod
from itertools import accumulate
import random
from typing import Protocol


class KArmedBandit(Protocol):
    @abstractmethod
    def arms(self) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def reward(self, arm: str) -> float:
        raise NotImplementedError


class BanditLearner(Protocol):
    name: str
    color: str

    @abstractmethod
    def reset(self, arms: list[str], time_steps: int):
        raise NotImplementedError

    @abstractmethod
    def pick_arm(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def acknowledge_reward(self, arm: str, reward: float) -> None:
        pass


class BanditProblem:
    def __init__(self, time_steps: int, bandit: KArmedBandit, learner: BanditLearner):
        self.time_steps: int = time_steps
        self.bandit: KArmedBandit = bandit
        self.learner: BanditLearner = learner
        self.learner.reset(self.bandit.arms(), self.time_steps)

    def run(self) -> list[float]:
        rewards = []
        for _ in range(self.time_steps):
            arm = self.learner.pick_arm()
            reward = self.bandit.reward(arm)
            self.learner.acknowledge_reward(arm, reward)
            rewards.append(reward)
        return rewards


POTENTIAL_HITS = {
    "In Praise of Dreams": 0.8,
    "We Built This City": 0.9,
    "April Showers": 0.5,
    "Twenty Four Hours": 0.3,
    "Dirge for November": 0.1,
}


class TopHitBandit(KArmedBandit):
    def __init__(self, potential_hits: dict[str, float]):
        self.potential_hits: dict[str, float] = potential_hits

    def arms(self) -> list[str]:
        return list(self.potential_hits)

    def reward(self, arm: str) -> float:
        thumb_up_probability = self.potential_hits[arm]
        return 1.0 if random.random() <= thumb_up_probability else 0.0

    def expected_rewards(self) -> dict[str, float]:
        return dict(self.potential_hits)


def make_random_bernoulli_bandit(k: int = 5) -> TopHitBandit:
    arm_names = [f"arm_{i}" for i in range(k)]
    probs = {name: random.random() for name in arm_names}
    return TopHitBandit(probs)


class PlaylistBandit(KArmedBandit):
    """Bandit kaskadowy: nagroda to liczba utworow przesluchanych z playlisty przed pierwszym pominieciem."""

    def __init__(
        self,
        n_songs: int = 50,
        n_playlists: int = 200,
        playlist_length: int = 10,
        song_probs: list[float] | None = None,
    ):
        self.n_songs = n_songs
        self.playlist_length = playlist_length
        if song_probs is None:
            song_probs = [random.random() for _ in range(n_songs)]
        self.song_probs: list[float] = list(song_probs)
        self.playlists: list[list[int]] = [
            random.sample(range(n_songs), playlist_length) for _ in range(n_playlists)
        ]

    def arms(self) -> list[str]:
        return [f"playlist_{i}" for i in range(len(self.playlists))]

    def _index(self, arm: str) -> int:
        return int(arm.removeprefix("playlist_"))

    def playlist_compositions(self) -> dict[str, list[int]]:
        return {
            f"playlist_{i}": list(playlist) for i, playlist in enumerate(self.playlists)
        }

    def reward(self, arm: str) -> float:
        playlist = self.playlists[self._index(arm)]
        count = 0
        for song_idx in playlist:
            if random.random() <= self.song_probs[song_idx]:
                count += 1
            else:
                break
        return float(count)

    def expected_rewards(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for i, playlist in enumerate(self.playlists):
            cumulative = 1.0
            expected = 0.0
            for song_idx in playlist:
                cumulative *= self.song_probs[song_idx]
                expected += cumulative
            out[f"playlist_{i}"] = expected
        return out


class NonStationaryBernoulliBandit(KArmedBandit):
    """Bandit Bernoulliego, ktorego prawdopodobienstwa dryfuja w czasie
    (random walk z krokiem ~ N(0, drift_std)). Po kazdym kroku p_a sa
    przycinane do [0, 1]."""

    def __init__(self, initial_probs: dict[str, float], drift_std: float = 0.01):
        self.probs: dict[str, float] = dict(initial_probs)
        self.drift_std: float = drift_std

    def arms(self) -> list[str]:
        return list(self.probs)

    def reward(self, arm: str) -> float:
        r = 1.0 if random.random() <= self.probs[arm] else 0.0
        for a in self.probs:
            self.probs[a] = float(
                np.clip(self.probs[a] + np.random.normal(0.0, self.drift_std), 0.0, 1.0)
            )
        return r

    def expected_rewards(self) -> dict[str, float]:
        return dict(self.probs)


class RandomLearner(BanditLearner):
    def __init__(self):
        self.name = "Random"
        self.color = "black"
        self.arms: list[str] = []

    def reset(self, arms: list[str], time_steps: int):
        self.arms = arms

    def pick_arm(self) -> str:
        return random.choice(self.arms)

    def acknowledge_reward(self, arm: str, reward: float) -> None:
        pass


class BaseValueLearner(BanditLearner):
    def reset(self, arms: list[str], time_steps: int):
        self.arms = arms
        self.time_steps = time_steps
        self.t = 0
        self.counts = {arm: 0 for arm in arms}
        self.values = {arm: 0.0 for arm in arms}

    def _random_argmax(self, scores: dict[str, float]) -> str:
        best_value = max(scores.values())
        best_arms = [arm for arm, value in scores.items() if value == best_value]
        return random.choice(best_arms)

    def acknowledge_reward(self, arm: str, reward: float) -> None:
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n
        self.t += 1


class ExploreThenCommitLearner(BaseValueLearner):
    def __init__(self, m: int):
        self.m = m
        self.name = f"Explore-Then-Commit (m={m})"
        self.color = "tab:blue"

    def reset(self, arms: list[str], time_steps: int):
        super().reset(arms, time_steps)
        self.exploration_steps = self.m * len(arms)

    def pick_arm(self) -> str:
        if self.t < self.exploration_steps:
            arm_index = self.t % len(self.arms)
            return self.arms[arm_index]
        return self._random_argmax(self.values)


class GreedyLearner(BaseValueLearner):
    def __init__(self, epsilon: float, initial_value: float = 0.0):
        self.epsilon = epsilon
        self.initial_value = initial_value
        self.name = f"Greedy eps={epsilon}, q0={initial_value}"
        if epsilon == 0.0 and initial_value == 0.0:
            self.color = "tab:orange"
        elif epsilon > 0.0:
            self.color = "tab:brown"
        else:
            self.color = "gold"

    def reset(self, arms: list[str], time_steps: int):
        super().reset(arms, time_steps)
        self.values = {arm: self.initial_value for arm in arms}

    def pick_arm(self) -> str:
        if random.random() < self.epsilon:
            return random.choice(self.arms)
        return self._random_argmax(self.values)


class ExpAvgGreedyLearner(BaseValueLearner):
    """Greedy z wykladnicza srednia wazona (constant step-size alpha).
    Pozwala 'zapominac' stare obserwacje - dziala lepiej w problemach
    niestacjonarnych. eps > 0 dodaje epsilon-greedy eksploracje."""

    def __init__(self, alpha: float, epsilon: float = 0.1):
        self.alpha = alpha
        self.epsilon = epsilon
        self.name = f"ExpAvgGreedy alpha={alpha}, eps={epsilon}"
        self.color = "tab:cyan"

    def pick_arm(self) -> str:
        if random.random() < self.epsilon:
            return random.choice(self.arms)
        return self._random_argmax(self.values)

    def acknowledge_reward(self, arm: str, reward: float) -> None:
        self.counts[arm] += 1
        self.values[arm] += self.alpha * (reward - self.values[arm])
        self.t += 1


class UCB1Learner(BaseValueLearner):
    def __init__(self, c: float):
        self.c = c
        self.name = f"UCB1 c={c}"
        self.color = "tab:green"

    def pick_arm(self) -> str:
        untried = [arm for arm in self.arms if self.counts[arm] == 0]
        if untried:
            return random.choice(untried)

        total_pulls = sum(self.counts.values())
        scores = {}

        for arm in self.arms:
            bonus = self.c * np.sqrt(np.log(total_pulls) / self.counts[arm])
            scores[arm] = self.values[arm] + bonus

        return self._random_argmax(scores)


class GradientBanditLearner(BanditLearner):
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.name = f"Gradient alpha={alpha}"
        self.color = "tab:red"

    def reset(self, arms: list[str], time_steps: int):
        self.arms = arms
        self.time_steps = time_steps
        self.t = 0
        self.preferences = {arm: 0.0 for arm in arms}
        self.avg_reward = 0.0
        self.last_probabilities = {arm: 1.0 / len(arms) for arm in arms}

    def _softmax_probabilities(self) -> dict[str, float]:
        pref_array = np.array([self.preferences[arm] for arm in self.arms], dtype=float)
        pref_array = pref_array - np.max(pref_array)
        exp_values = np.exp(pref_array)
        probs = exp_values / np.sum(exp_values)
        return {arm: prob for arm, prob in zip(self.arms, probs)}

    def pick_arm(self) -> str:
        probabilities = self._softmax_probabilities()
        self.last_probabilities = probabilities

        probs_array = np.array([probabilities[arm] for arm in self.arms], dtype=float)
        chosen_index = np.random.choice(len(self.arms), p=probs_array)
        return self.arms[chosen_index]

    def acknowledge_reward(self, arm: str, reward: float) -> None:
        self.t += 1
        baseline = self.avg_reward
        self.avg_reward += (reward - self.avg_reward) / self.t

        advantage = reward - baseline

        for candidate_arm in self.arms:
            if candidate_arm == arm:
                self.preferences[candidate_arm] += (
                    self.alpha
                    * advantage
                    * (1.0 - self.last_probabilities[candidate_arm])
                )
            else:
                self.preferences[candidate_arm] -= (
                    self.alpha * advantage * (self.last_probabilities[candidate_arm])
                )


class ThompsonSamplingLearner(BanditLearner):
    def __init__(self):
        self.name = "Thompson Sampling"
        self.color = "tab:purple"

    def reset(self, arms: list[str], time_steps: int):
        self.arms = arms
        self.time_steps = time_steps
        self.alpha_params = {arm: 1.0 for arm in arms}
        self.beta_params = {arm: 1.0 for arm in arms}

    def pick_arm(self) -> str:
        sampled_scores = {
            arm: np.random.beta(self.alpha_params[arm], self.beta_params[arm])
            for arm in self.arms
        }
        best_value = max(sampled_scores.values())
        best_arms = [
            arm for arm, value in sampled_scores.items() if value == best_value
        ]
        return random.choice(best_arms)

    def acknowledge_reward(self, arm: str, reward: float) -> None:
        self.alpha_params[arm] += reward
        self.beta_params[arm] += 1.0 - reward


class BasePlaylistAwareLearner(BanditLearner):
    """Wspolna baza dla algorytmow playlist-aware: uczy sie wartosci na poziomie utworow, nie calych playlist."""

    def __init__(
        self,
        playlist_compositions: dict[str, list[int]],
        initial_song_value: float = 0.5,
    ):
        self.playlist_compositions = {
            arm: list(songs) for arm, songs in playlist_compositions.items()
        }
        self.initial_song_value = initial_song_value
        self.song_ids = sorted(
            {song for songs in self.playlist_compositions.values() for song in songs}
        )

    def reset(self, arms: list[str], time_steps: int):
        missing = [arm for arm in arms if arm not in self.playlist_compositions]
        if missing:
            raise ValueError(f"Missing playlist compositions for arms: {missing}")

        self.arms = arms
        self.time_steps = time_steps
        self.t = 0
        self.song_to_index = {song: i for i, song in enumerate(self.song_ids)}
        self.playlist_song_indices = np.array(
            [
                [self.song_to_index[song] for song in self.playlist_compositions[arm]]
                for arm in arms
            ],
            dtype=int,
        )
        self.song_count_array = np.zeros(len(self.song_ids), dtype=float)
        self.song_value_array = np.full(
            len(self.song_ids), self.initial_song_value, dtype=float
        )

    def _random_argmax_array(self, scores: np.ndarray) -> str:
        best_value = np.max(scores)
        best_indices = np.flatnonzero(scores == best_value)
        return self.arms[int(np.random.choice(best_indices))]

    def _playlist_scores_from_probabilities(
        self, song_probabilities: np.ndarray
    ) -> np.ndarray:
        playlist_probabilities = song_probabilities[self.playlist_song_indices]
        survival_probabilities = np.cumprod(playlist_probabilities, axis=1)
        return np.sum(survival_probabilities, axis=1)

    def _update_song(self, song: int, outcome: float) -> None:
        idx = self.song_to_index[song]
        self.song_count_array[idx] += 1.0
        n = self.song_count_array[idx]
        self.song_value_array[idx] += (outcome - self.song_value_array[idx]) / n

    def acknowledge_reward(self, arm: str, reward: float) -> None:
        playlist = self.playlist_compositions[arm]
        listened_count = min(int(reward), len(playlist))

        for song in playlist[:listened_count]:
            self._update_song(song, 1.0)

        if listened_count < len(playlist):
            self._update_song(playlist[listened_count], 0.0)

        self.t += 1


class PlaylistEpsilonGreedyLearner(BasePlaylistAwareLearner):
    def __init__(
        self,
        playlist_compositions: dict[str, list[int]],
        epsilon: float = 0.1,
        initial_song_value: float = 0.5,
    ):
        super().__init__(playlist_compositions, initial_song_value)
        self.epsilon = epsilon
        self.name = f"Playlist eps-greedy eps={epsilon}"
        self.color = "tab:pink"

    def pick_arm(self) -> str:
        if random.random() < self.epsilon:
            return random.choice(self.arms)

        scores = self._playlist_scores_from_probabilities(self.song_value_array)
        return self._random_argmax_array(scores)


class PlaylistUCBLearner(BasePlaylistAwareLearner):
    def __init__(
        self,
        playlist_compositions: dict[str, list[int]],
        c: float = 1.0,
        initial_song_value: float = 0.5,
    ):
        super().__init__(playlist_compositions, initial_song_value)
        self.c = c
        self.name = f"Playlist UCB c={c}"
        self.color = "tab:olive"

    def _optimistic_song_probabilities(self) -> np.ndarray:
        probabilities = np.ones_like(self.song_value_array)
        tried = self.song_count_array > 0
        bonuses = self.c * np.sqrt(np.log(self.t + 1.0) / self.song_count_array[tried])
        probabilities[tried] = np.minimum(1.0, self.song_value_array[tried] + bonuses)
        return probabilities

    def pick_arm(self) -> str:
        scores = self._playlist_scores_from_probabilities(
            self._optimistic_song_probabilities()
        )
        return self._random_argmax_array(scores)


TIME_STEPS = 1000
TRIALS_PER_LEARNER = 50
RANDOM_SEED = 42


def seed_everything(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def run_trials(
    learner: BanditLearner,
    bandit_factory,
    time_steps: int = TIME_STEPS,
    trials: int = TRIALS_PER_LEARNER,
) -> np.ndarray:
    runs = []
    for _ in range(trials):
        bandit = bandit_factory()
        problem = BanditProblem(time_steps=time_steps, bandit=bandit, learner=learner)
        rewards = problem.run()
        runs.append(list(accumulate(rewards)))
    return np.array(runs)


def run_trials_regret(
    learner: BanditLearner,
    bandit_factory,
    time_steps: int = TIME_STEPS,
    trials: int = TRIALS_PER_LEARNER,
) -> np.ndarray:
    """Jak run_trials, ale zwraca skumulowany pseudo-regret (mu* - mu(A_t)) zamiast nagrody."""
    runs = []
    for _ in range(trials):
        bandit = bandit_factory()
        problem = BanditProblem(time_steps=time_steps, bandit=bandit, learner=learner)
        regrets = []
        cumulative = 0.0
        for _ in range(time_steps):
            expected = problem.bandit.expected_rewards()
            mu_star = max(expected.values())
            arm = problem.learner.pick_arm()
            cumulative += mu_star - expected[arm]
            reward = problem.bandit.reward(arm)
            problem.learner.acknowledge_reward(arm, reward)
            regrets.append(cumulative)
        runs.append(regrets)
    return np.array(runs)


def evaluate_learner(
    learner: BanditLearner,
    bandit_factory=lambda: TopHitBandit(POTENTIAL_HITS),
    time_steps: int = TIME_STEPS,
    trials: int = TRIALS_PER_LEARNER,
) -> tuple[float, float]:
    """Rysuje skumulowana nagrode learnera i zwraca jej koncowa srednia oraz odchylenie."""
    runs = run_trials(learner, bandit_factory, time_steps, trials)
    mean = np.mean(runs, axis=0)
    std = np.std(runs, axis=0)
    plt.plot(mean, label=learner.name, color=learner.color, linewidth=1.5)
    plt.fill_between(
        range(len(mean)),
        mean - std,
        mean + std,
        color=learner.color,
        alpha=0.12,
    )
    return float(mean[-1]), float(std[-1])
