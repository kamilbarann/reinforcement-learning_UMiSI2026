from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np

import problem
from problem import Corner, Environment, Experiment
from solution import (
    BEHAVIOUR_EPSILON_GREEDY,
    BEHAVIOUR_RUSH_FORWARD,
    GreedyDriver,
    OffPolicyNStepSarsaDriver,
    RandomDriver,
)

os.chdir(Path(__file__).resolve().parent)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run racetrack reinforcement-learning experiments.')
    parser.add_argument('--corner', default='corner_b', choices=['corner_b', 'corner_c', 'corner_d'])
    parser.add_argument('--episodes', type=int, default=3000)
    parser.add_argument('--alpha', type=float, default=0.3)
    parser.add_argument('--n', type=int, default=5)
    parser.add_argument('--epsilon', type=float, default=0.05)
    parser.add_argument('--gamma', type=float, default=1.0)
    parser.add_argument('--steering-fail-chance', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--eval-episodes', type=int, default=30)
    parser.add_argument(
        '--behaviour',
        default=BEHAVIOUR_EPSILON_GREEDY,
        choices=[BEHAVIOUR_EPSILON_GREEDY, BEHAVIOUR_RUSH_FORWARD],
    )
    parser.add_argument('--no-importance-sampling', action='store_true')
    parser.add_argument('--random-driver', action='store_true')
    parser.add_argument('--no-draw', action='store_true')
    return parser.parse_args()


def mean_last(values: list[int], count: int) -> float:
    return float(np.mean(values[-count:])) if values else float('nan')


def run() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.no_draw:
        problem.Experiment._draw_episode = lambda self, positions: None

    problem.tqdm = lambda iterable: iterable
    started = time.time()

    if args.random_driver:
        driver = RandomDriver()
    else:
        driver = OffPolicyNStepSarsaDriver(
            step_size=args.alpha,
            step_no=args.n,
            experiment_rate=args.epsilon,
            discount_factor=args.gamma,
            behaviour_policy=args.behaviour,
            use_importance_sampling=not args.no_importance_sampling,
        )

    experiment = Experiment(
        environment=Environment(
            corner=Corner(args.corner),
            steering_fail_chance=args.steering_fail_chance,
        ),
        driver=driver,
        number_of_episodes=args.episodes,
    )
    experiment.run()

    print(f'corner={args.corner}')
    print(f'episodes={args.episodes}')
    print(f'train_mean={np.mean(experiment.penalties):.2f}')
    print(f'train_last_100={mean_last(experiment.penalties, 100):.2f}')
    print(f'train_last_500={mean_last(experiment.penalties, min(500, args.episodes)):.2f}')

    if not args.random_driver:
        eval_experiment = Experiment(
            environment=Environment(
                corner=Corner(args.corner),
                steering_fail_chance=args.steering_fail_chance,
            ),
            driver=GreedyDriver(driver.q),
            number_of_episodes=args.eval_episodes,
        )
        eval_experiment.run()
        print(f'eval_episodes={args.eval_episodes}')
        print(f'eval_mean={np.mean(eval_experiment.penalties):.2f}')
        print(f'eval_min={np.min(eval_experiment.penalties)}')
        print(f'eval_max={np.max(eval_experiment.penalties)}')
        print(f'q_size={len(driver.q)}')

    print(f'seconds={time.time() - started:.1f}')


if __name__ == '__main__':
    run()
