from __future__ import annotations

import json
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

import problem
import utils
from problem import Corner, Environment, Experiment, Position
from solution import (
    BEHAVIOUR_EPSILON_GREEDY,
    BEHAVIOUR_RUSH_FORWARD,
    GreedyDriver,
    OffPolicyNStepSarsaDriver,
    RandomDriver,
)

os.chdir(Path(__file__).resolve().parent)

PLOTS_DIR = Path('plots')
RESULTS_PATH = PLOTS_DIR / 'report_results.json'
STEERING_FAIL_CHANCE = 0.01
EPSILON = 0.05
GAMMA = 1.0

SWEEP_ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SWEEP_NS = [1, 2, 4, 8, 16]
SWEEP_SEEDS = [21, 22, 23]
SWEEP_EPISODES = 500
RUSH_SEEDS = [40, 41, 42]


def disable_automatic_drawing() -> None:
    problem.Experiment._draw_episode = lambda self, positions: None
    problem.tqdm = lambda iterable: iterable


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def run_episode(environment: Environment, driver: GreedyDriver) -> tuple[int, list[Position]]:
    car = environment.spawn_car(driver)
    positions: list[Position] = []
    while True:
        positions.append(car.position())
        car.drive()
        if car.driver.finished_learning():
            positions.append(car.position())
            return car.total_penalties, positions


def draw_learning_curve(penalties: list[int], output_path: Path, title: str, window: int = 25) -> None:
    means = [np.mean(penalties[i:i + window]) for i in range(len(penalties) - window)]
    plt.figure(figsize=(8, 4.5))
    plt.plot(means)
    plt.xlabel('Epizod')
    plt.ylabel(f'Srednia kara, okno {window}')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def draw_sweep_plot(sweep_rows: list[dict], output_path: Path) -> None:
    plt.figure(figsize=(8, 4.5))
    for n in SWEEP_NS:
        rows = sorted((row for row in sweep_rows if row['n'] == n), key=lambda row: row['alpha'])
        plt.plot(
            [row['alpha'] for row in rows],
            [row['train_steps_avg'] for row in rows],
            marker='o',
            label=f'n={n}',
        )
    plt.xlabel('alpha')
    plt.ylabel(f'Srednia liczba krokow na epizod ({SWEEP_EPISODES} epizodow uczenia)')
    plt.title(f'Corner C - studium parametryczne (srednia z {len(SWEEP_SEEDS)} seedow)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def train_sarsa(
        corner_name: str,
        episodes: int,
        alpha: float,
        step_no: int,
        seed: int,
        behaviour_policy: str = BEHAVIOUR_EPSILON_GREEDY,
        use_importance_sampling: bool = True,
) -> tuple[OffPolicyNStepSarsaDriver, Experiment]:
    set_seed(seed)
    driver = OffPolicyNStepSarsaDriver(
        step_size=alpha,
        step_no=step_no,
        experiment_rate=EPSILON,
        discount_factor=GAMMA,
        behaviour_policy=behaviour_policy,
        use_importance_sampling=use_importance_sampling,
    )
    experiment = Experiment(
        environment=Environment(Corner(corner_name), STEERING_FAIL_CHANCE),
        driver=driver,
        number_of_episodes=episodes,
    )
    experiment.run()
    return driver, experiment


def evaluate_greedy(
        corner_name: str,
        driver: OffPolicyNStepSarsaDriver,
        episodes: int,
        seed: int,
) -> tuple[list[int], list[list[Position]]]:
    set_seed(seed)
    penalties = []
    routes = []
    environment = Environment(Corner(corner_name), STEERING_FAIL_CHANCE)
    for _ in range(episodes):
        penalty, route = run_episode(environment, GreedyDriver(driver.q))
        penalties.append(penalty)
        routes.append(route)
    return penalties, routes


def summarise(penalties: list[int], eval_penalties: list[int]) -> dict[str, float]:
    return {
        'train_mean': round(float(np.mean(penalties)), 2),
        'train_last_100': round(float(np.mean(penalties[-100:])), 2),
        'eval_mean': round(float(np.mean(eval_penalties)), 2),
        'eval_min': int(np.min(eval_penalties)),
        'eval_max': int(np.max(eval_penalties)),
    }


def run_random_baseline() -> dict[str, float]:
    set_seed(10)
    experiment = Experiment(
        environment=Environment(Corner('corner_b'), STEERING_FAIL_CHANCE),
        driver=RandomDriver(),
        number_of_episodes=300,
    )
    experiment.run()
    return {'mean': round(float(np.mean(experiment.penalties)), 2)}


def save_routes(corner_name: str, routes: list[list[Position]], prefix: str, count: int = 3) -> None:
    corner = Corner(corner_name)
    for index, route in enumerate(routes[:count], start=1):
        utils.draw_episode(corner.image, route, 10000 + index)
        Path(f'plots/track_{10000 + index}.png').replace(PLOTS_DIR / f'{prefix}_{index}.png')


def save_results(results: dict[str, object]) -> None:
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding='utf-8')


def run_sweep(results: dict[str, object]) -> tuple[float, int]:
    # Policzone juz punkty siatki sa odtwarzane z report_results.json
    # (seedy sa ustalone, wiec ponowne liczenie daloby te same wartosci).
    # Zeby przeliczyc wszystko od zera, trzeba usunac plots/report_results.json.
    cached_rows = {
        (row['alpha'], row['n']): row
        for row in results.get('corner_c_sweep', [])
        if 'train_steps_avg' in row
    }
    sweep_rows = []
    for n in SWEEP_NS:
        for alpha in SWEEP_ALPHAS:
            if (alpha, n) in cached_rows:
                sweep_rows.append(cached_rows[alpha, n])
                print(f'sweep alpha={alpha} n={n} (z cache)')
                continue
            train_steps = []
            eval_means = []
            for seed in SWEEP_SEEDS:
                driver_c, experiment_c = train_sarsa('corner_c', SWEEP_EPISODES, alpha, n, seed)
                train_steps.append(-float(np.mean(experiment_c.penalties)))
                eval_c, _ = evaluate_greedy('corner_c', driver_c, 10, seed=seed + 100)
                eval_means.append(float(np.mean(eval_c)))
            row = {
                'alpha': alpha,
                'n': n,
                'train_steps': [round(value, 2) for value in train_steps],
                'train_steps_avg': round(float(np.mean(train_steps)), 2),
                'eval_means': [round(value, 2) for value in eval_means],
                'eval_mean_avg': round(float(np.mean(eval_means)), 2),
            }
            sweep_rows.append(row)
            print(f'sweep alpha={alpha} n={n} train_steps_avg={row["train_steps_avg"]}')
            results['corner_c_sweep'] = sweep_rows
            save_results(results)

    results['corner_c_sweep'] = sweep_rows
    # Najlepsza konfiguracje wybieram po koncowej jakosci polityki (ewaluacja
    # greedy), a nie po metryce treningowej z wykresu - srednia z treningu
    # premiuje szybki start (np. alpha=1.0 na samym brzegu siatki), ktory
    # niekoniecznie daje najlepsza koncowa polityke.
    best_row = max(sweep_rows, key=lambda row: row['eval_mean_avg'])
    results['corner_c_sweep_best'] = best_row
    save_results(results)
    draw_sweep_plot(sweep_rows, PLOTS_DIR / 'report_corner_c_sweep.png')
    return best_row['alpha'], best_row['n']


def main() -> None:
    PLOTS_DIR.mkdir(exist_ok=True)
    disable_automatic_drawing()

    results: dict[str, object] = {}
    if RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text(encoding='utf-8'))
    results['random_baseline_corner_b'] = run_random_baseline()
    save_results(results)
    print('random baseline done')

    driver_b, experiment_b = train_sarsa('corner_b', 3000, 0.3, 5, seed=10)
    eval_b, routes_b = evaluate_greedy('corner_b', driver_b, 30, seed=100)
    results['corner_b'] = summarise(experiment_b.penalties, eval_b)
    save_results(results)
    draw_learning_curve(
        experiment_b.penalties,
        PLOTS_DIR / 'report_corner_b_learning.png',
        'Corner B - przebieg uczenia',
    )
    save_routes('corner_b', routes_b, 'report_corner_b_greedy_route', count=3)
    print('corner_b done')

    best_alpha, best_n = run_sweep(results)
    print(f'sweep done, best alpha={best_alpha} n={best_n}')

    driver_c_long, experiment_c_long = train_sarsa('corner_c', 3000, best_alpha, best_n, seed=23)
    eval_c_long, routes_c_long = evaluate_greedy('corner_c', driver_c_long, 20, seed=123)
    results['corner_c_long_best'] = {
        'alpha': best_alpha,
        'n': best_n,
        'episodes': 3000,
        **summarise(experiment_c_long.penalties, eval_c_long),
        'train_last_500': round(float(np.mean(experiment_c_long.penalties[-500:])), 2),
    }
    save_results(results)
    draw_learning_curve(
        experiment_c_long.penalties,
        PLOTS_DIR / 'report_corner_c_learning.png',
        'Corner C - przebieg uczenia',
    )
    save_routes('corner_c', routes_c_long, 'report_corner_c_greedy_route', count=1)
    print('corner_c long done')

    # Najtrudniejszy zakret potrzebuje duzo wiekszego budzetu epizodow.
    driver_d, experiment_d = train_sarsa('corner_d', 25000, best_alpha, best_n, seed=31)
    eval_d, routes_d = evaluate_greedy('corner_d', driver_d, 20, seed=300)
    results['corner_d'] = {
        'alpha': best_alpha,
        'n': best_n,
        'episodes': 25000,
        **summarise(experiment_d.penalties, eval_d),
        'train_last_500': round(float(np.mean(experiment_d.penalties[-500:])), 2),
    }
    save_results(results)
    draw_learning_curve(
        experiment_d.penalties,
        PLOTS_DIR / 'report_corner_d_learning.png',
        'Corner D - przebieg uczenia',
        window=100,
    )
    save_routes('corner_d', routes_d, 'report_corner_d_greedy_route', count=1)
    print('corner_d done')

    rush_results = []
    for use_importance_sampling in (True, False):
        train_last_100 = []
        eval_means = []
        eval_mins = []
        eval_maxes = []
        for seed in RUSH_SEEDS:
            driver_rush, experiment_rush = train_sarsa(
                'corner_c',
                2000,
                best_alpha,
                best_n,
                seed=seed,
                behaviour_policy=BEHAVIOUR_RUSH_FORWARD,
                use_importance_sampling=use_importance_sampling,
            )
            eval_rush, _ = evaluate_greedy('corner_c', driver_rush, 10, seed=seed + 400)
            train_last_100.append(float(np.mean(experiment_rush.penalties[-100:])))
            eval_means.append(float(np.mean(eval_rush)))
            eval_mins.append(int(np.min(eval_rush)))
            eval_maxes.append(int(np.max(eval_rush)))
        summary = {
            'importance_sampling': use_importance_sampling,
            'alpha': best_alpha,
            'n': best_n,
            'episodes': 2000,
            'seeds': RUSH_SEEDS,
            'train_last_100': [round(value, 2) for value in train_last_100],
            'train_last_100_avg': round(float(np.mean(train_last_100)), 2),
            'eval_means': [round(value, 2) for value in eval_means],
            'eval_mean_avg': round(float(np.mean(eval_means)), 2),
            'eval_min': min(eval_mins),
            'eval_max': max(eval_maxes),
        }
        rush_results.append(summary)
        results['rush_forward_corner_c'] = rush_results
        save_results(results)
        print(f'rush IS={use_importance_sampling} eval_mean_avg={summary["eval_mean_avg"]}')
    print('rush_forward done')

    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
