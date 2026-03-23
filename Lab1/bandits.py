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

        self.arms: list[str] = []
        self.t = 0
        self.exploration_steps = 0
        self.counts: dict[str, int] = {}
        self.values: dict[str, float] = {}

    def reset(self, arms: list[str], time_steps: int):
        super().reset(arms, time_steps)
        self.exploration_steps = self.m * len(arms)

    def pick_arm(self) -> str:
        if self.t < self.exploration_steps:
            arm_index = self.t % len(self.arms)
            return self.arms[arm_index]

        best_value = max(self.values.values())
        best_arms = [arm for arm, value in self.values.items() if value == best_value]
        return random.choice(best_arms)

    def acknowledge_reward(self, arm: str, reward: float) -> None:
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n
        self.t += 1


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
        self.arms = arms
        self.time_steps = time_steps
        self.t = 0
        self.counts = {arm: 0 for arm in arms}
        self.values = {arm: self.initial_value for arm in arms}

    def pick_arm(self) -> str:
        if random.random() < self.epsilon:
            return random.choice(self.arms)
        return self._random_argmax(self.values)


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


TIME_STEPS = 1000
TRIALS_PER_LEARNER = 50


def evaluate_learner(learner: BanditLearner) -> None:
    runs_results = []
    for _ in range(TRIALS_PER_LEARNER):
        bandit = TopHitBandit(POTENTIAL_HITS)
        problem = BanditProblem(time_steps=TIME_STEPS, bandit=bandit, learner=learner)
        rewards = problem.run()
        accumulated_rewards = list(accumulate(rewards))
        runs_results.append(accumulated_rewards)

    runs_results = np.array(runs_results)
    mean_accumulated_rewards = np.mean(runs_results, axis=0)
    std_accumulated_rewards = np.std(runs_results, axis=0)
    plt.plot(mean_accumulated_rewards, label=learner.name, color=learner.color)
    plt.fill_between(
        range(len(mean_accumulated_rewards)),
        mean_accumulated_rewards - std_accumulated_rewards,
        mean_accumulated_rewards + std_accumulated_rewards,
        color=learner.color,
        alpha=0.2,
    )


def main():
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
    for learner in learners:
        evaluate_learner(learner)

    plt.xlabel("Czas")
    plt.ylabel("Suma uzyskanych nagród")
    plt.xlim(0, TIME_STEPS)
    plt.ylim(0, TIME_STEPS)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
