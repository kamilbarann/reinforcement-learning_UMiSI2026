from __future__ import annotations
import collections
import random

import numpy as np
import sklearn.preprocessing as skl_preprocessing

from problem import Action, available_actions, Corner, Driver, Experiment, Environment, State

ALMOST_INFINITE_STEP = 100000
MAX_LEARNING_STEPS = 500

BEHAVIOUR_EPSILON_GREEDY = 'epsilon_greedy'
BEHAVIOUR_RUSH_FORWARD = 'rush_forward'


class RandomDriver(Driver):
    def __init__(self):
        self.current_step: int = 0

    def start_attempt(self, state: State) -> Action:
        self.current_step = 0
        return random.choice(available_actions(state))

    def control(self, state: State, last_reward: int) -> Action:
        self.current_step += 1
        return random.choice(available_actions(state))

    def finished_learning(self) -> bool:
        return self.current_step > MAX_LEARNING_STEPS


class GreedyDriver(Driver):
    def __init__(self, q: dict[tuple[State, Action], float]) -> None:
        self.q = q
        self.current_step: int = 0
        self.finished: bool = False

    def start_attempt(self, state: State) -> Action:
        self.current_step = 0
        self.finished = False
        return self._select_action(state)

    def control(self, state: State, last_reward: int) -> Action:
        self.current_step += 1
        if last_reward == 0 or self.current_step >= MAX_LEARNING_STEPS:
            self.finished = True
            return Action(0, 0)
        return self._select_action(state)

    def finished_learning(self) -> bool:
        return self.finished

    def _select_action(self, state: State) -> Action:
        actions = available_actions(state)
        values = np.array([self.q.get((state, action), 0.0) for action in actions])
        best_actions = [action for action, value in zip(actions, values) if value == np.max(values)]
        return random.choice(best_actions)


class OffPolicyNStepSarsaDriver(Driver):
    def __init__(
            self,
            step_size: float,
            step_no: int,
            experiment_rate: float,
            discount_factor: float,
            behaviour_policy: str = BEHAVIOUR_EPSILON_GREEDY,
            use_importance_sampling: bool = True,
    ) -> None:
        self.step_size: float = step_size
        self.step_no: int = step_no
        self.experiment_rate: float = experiment_rate
        self.discount_factor: float = discount_factor
        self.behaviour_policy_name: str = behaviour_policy
        self.use_importance_sampling: bool = use_importance_sampling
        self.q: dict[tuple[State, Action], float] = collections.defaultdict(float)
        self.current_step: int = 0
        self.final_step: int = ALMOST_INFINITE_STEP
        self.finished: bool = False
        self.states: dict[int, State] = dict()
        self.actions: dict[int, Action] = dict()
        self.rewards: dict[int, int] = dict()
        self.behaviour_probabilities: dict[int, dict[Action, float]] = dict()

    def start_attempt(self, state: State) -> Action:
        self.current_step = 0
        self.final_step = ALMOST_INFINITE_STEP
        self.finished = False
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.behaviour_probabilities.clear()

        self.states[self._access_index(self.current_step)] = state
        probabilities = self.behaviour_policy(state, available_actions(state))
        action = self._select_action(probabilities)
        self.actions[self._access_index(self.current_step)] = action
        self.behaviour_probabilities[self._access_index(self.current_step)] = probabilities
        return action

    def control(self, state: State, last_reward: int) -> Action:
        action = Action(0, 0)

        if self.current_step < self.final_step:
            next_step = self.current_step + 1
            self.rewards[self._access_index(next_step)] = last_reward
            self.states[self._access_index(next_step)] = state

            if self.final_step == ALMOST_INFINITE_STEP and (
                    last_reward == 0 or next_step >= MAX_LEARNING_STEPS
            ):
                self.final_step = next_step

            if next_step < self.final_step:
                probabilities = self.behaviour_policy(state, available_actions(state))
                action = self._select_action(probabilities)
                self.actions[self._access_index(next_step)] = action
                self.behaviour_probabilities[self._access_index(next_step)] = probabilities

        update_step = self.current_step - self.step_no + 1
        if update_step >= 0:
            return_value_weight = self._return_value_weight(update_step)
            return_value = self._return_value(update_step)
            state_t = self.states[self._access_index(update_step)]
            action_t = self.actions[self._access_index(update_step)]
            current_q_value = self.q[state_t, action_t]
            self.q[state_t, action_t] = current_q_value + self.step_size * return_value_weight * (
                return_value - current_q_value
            )

        if update_step == self.final_step - 1:
            self.finished = True

        self.current_step += 1
        return action

    def _return_value(self, update_step):
        return_value = 0.0
        upper_step = min(update_step + self.step_no, self.final_step)
        for step in range(update_step + 1, upper_step + 1):
            reward = self.rewards[self._access_index(step)]
            return_value += self.discount_factor ** (step - update_step - 1) * reward

        if update_step + self.step_no < self.final_step:
            state = self.states[self._access_index(update_step + self.step_no)]
            action = self.actions[self._access_index(update_step + self.step_no)]
            return_value += self.discount_factor ** self.step_no * self.q[state, action]

        return return_value

    def _return_value_weight(self, update_step):
        if not self.use_importance_sampling:
            return 1.0

        return_value_weight = 1.0
        upper_step = min(update_step + self.step_no, self.final_step - 1)
        for step in range(update_step + 1, upper_step + 1):
            state = self.states[self._access_index(step)]
            action = self.actions[self._access_index(step)]
            actions = available_actions(state)
            target_probability = self.greedy_policy(state, actions)[action]
            behaviour_probability = self.behaviour_probabilities[self._access_index(step)][action]
            return_value_weight *= target_probability / behaviour_probability
        return return_value_weight

    def finished_learning(self) -> bool:
        return self.finished

    def _access_index(self, index: int) -> int:
        return index % (self.step_no + 1)

    @staticmethod
    def _select_action(actions_distribution: dict[Action, float]) -> Action:
        actions = list(actions_distribution.keys())
        probabilities = list(actions_distribution.values())
        i = np.random.choice(list(range(len(actions))), p=probabilities)
        return actions[i]

    def epsilon_greedy_policy(self, state: State, actions: list[Action]) -> dict[Action, float]:
        probabilities = (
            (1 - self.experiment_rate) * self._greedy_probabilities(state, actions)
            + self.experiment_rate * self._random_probabilities(actions)
        )
        return {action: probability for action, probability in zip(actions, probabilities)}

    def rush_forward_policy(self, state: State, actions: list[Action]) -> dict[Action, float]:
        probabilities = (
            (1 - self.experiment_rate) * self._greedy_probabilities(state, actions)
            + self.experiment_rate * self._rush_forward_probabilities(actions)
        )
        return {action: probability for action, probability in zip(actions, probabilities)}

    def behaviour_policy(self, state: State, actions: list[Action]) -> dict[Action, float]:
        if self.behaviour_policy_name == BEHAVIOUR_EPSILON_GREEDY:
            return self.epsilon_greedy_policy(state, actions)
        if self.behaviour_policy_name == BEHAVIOUR_RUSH_FORWARD:
            return self.rush_forward_policy(state, actions)
        raise ValueError(f'Unknown behaviour policy: {self.behaviour_policy_name}')

    def greedy_policy(self, state: State, actions: list[Action]) -> dict[Action, float]:
        probabilities = self._greedy_probabilities(state, actions)
        return {action: probability for action, probability in zip(actions, probabilities)}

    def _greedy_probabilities(self, state: State, actions: list[Action]) -> np.ndarray:
        values = np.array([self.q[state, action] for action in actions])
        maximal_spots = (values == np.max(values)).astype(float)
        return self._normalise(maximal_spots)

    @staticmethod
    def _random_probabilities(actions: list[Action]) -> np.ndarray:
        probabilities = np.array([1.0 for _ in actions])
        return OffPolicyNStepSarsaDriver._normalise(probabilities)

    @staticmethod
    def _rush_forward_probabilities(actions: list[Action]) -> np.ndarray:
        maximal_acceleration = max(action.a_x for action in actions)
        forward_actions = [action for action in actions if action.a_x == maximal_acceleration]
        minimal_y_change = min(abs(action.a_y) for action in forward_actions)
        probabilities = np.array([
            1.0 if action.a_x == maximal_acceleration and abs(action.a_y) == minimal_y_change else 0.0
            for action in actions
        ])
        return OffPolicyNStepSarsaDriver._normalise(probabilities)

    @staticmethod
    def _normalise(probabilities: np.ndarray) -> np.ndarray:
        return skl_preprocessing.normalize(probabilities.reshape(1, -1), norm='l1')[0]


def main() -> None:
    experiment = Experiment(
        environment=Environment(
            corner=Corner(
                name='corner_b'
            ),
            steering_fail_chance=0.01,
        ),
        driver=RandomDriver(),
        number_of_episodes=100,
    )

    # experiment = Experiment(
    #     environment=Environment(
    #         corner=Corner(
    #             name='corner_b'
    #         ),
    #         steering_fail_chance=0.01,
    #     ),
    #     driver=OffPolicyNStepSarsaDriver(
    #         step_no=5,
    #         step_size=0.3,
    #         experiment_rate=0.05,
    #         discount_factor=1.00,
    #     ),
    #     number_of_episodes=30000,
    # )

    # Wariant z wredna polityka behawioralna i wylaczonym importance sampling:
    # experiment = Experiment(
    #     environment=Environment(
    #         corner=Corner(
    #             name='corner_c'
    #         ),
    #         steering_fail_chance=0.01,
    #     ),
    #     driver=OffPolicyNStepSarsaDriver(
    #         step_no=5,
    #         step_size=0.3,
    #         experiment_rate=0.05,
    #         discount_factor=1.00,
    #         behaviour_policy=BEHAVIOUR_RUSH_FORWARD,
    #         use_importance_sampling=False,
    #     ),
    #     number_of_episodes=2000,
    # )

    experiment.run()


if __name__ == '__main__':
    main()
