"""
Etap 2: Nagrywanie demonstracji i zapis w formacie Minari.

Skrypt nagrywa epizody zadanego modelu PPO i zapisuje je jako lokalny dataset
Minari (laduje w ~/.minari/datasets/). Uruchamiamy go dwa razy:

- zbior optymalny z finalnej polityki eksperta:
    python collect_demos.py --model models/ppo_expert.zip \
        --dataset-id lunarlander/expert-v0 --deterministic \
        --min-return 200 --seed 20000
- zbior srednio-optymalny (checkpoint 350k wybrany wg krzywej uczenia):
    python collect_demos.py --model models/checkpoints/ppo_lunar_350000_steps.zip \
        --dataset-id lunarlander/medium-v0 --seed 30000

Zbior expert uzywa akcji deterministycznych i przyjmuje tylko trajektorie
z wynikiem co najmniej 200. Zbior medium probkuje akcje z polityki, co daje
wieksza roznorodnosc stanow.
"""
import argparse
import os
from pathlib import Path

import gymnasium as gym
import minari
import numpy as np
import torch
from minari.data_collector.episode_buffer import EpisodeBuffer
from stable_baselines3 import PPO
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.setdefault("MINARI_DATASETS_PATH", str(ROOT / "datasets"))

ENV_ID = "LunarLander-v3"
SEED = 20_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect PPO demonstrations into a Minari dataset.")
    parser.add_argument("--model", required=True, help="sciezka do modelu PPO (.zip)")
    parser.add_argument("--dataset-id", required=True, help="np. lunarlander/expert-v0")
    parser.add_argument("--n-episodes", type=int, default=500)
    parser.add_argument("--deterministic", action="store_true",
                        help="bierz argmax polityki zamiast probkowac")
    parser.add_argument("--min-return", type=float,
                        help="zapisz tylko epizody z co najmniej takim zwrotem")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="pierwszy seed puli demonstracji")
    parser.add_argument("--max-attempts", type=int, default=10_000,
                        help="maksymalna liczba prob przy filtrowaniu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    env = gym.make(ENV_ID)
    model = PPO.load(args.model)

    buffers, returns, lengths, truncated_episodes = [], [], [], []
    attempts = 0
    progress = tqdm(total=args.n_episodes, desc="zaakceptowane epizody")
    while len(buffers) < args.n_episodes:
        if attempts >= args.max_attempts:
            raise RuntimeError(
                f"Nie zebrano {args.n_episodes} epizodow w {args.max_attempts} probach."
            )

        episode_seed = args.seed + attempts
        obs, _ = env.reset(seed=episode_seed)
        observations = [np.asarray(obs, dtype=np.float32)]
        actions, rewards, terminations, truncations = [], [], [], []
        done = False
        ep_return, ep_length = 0.0, 0
        while not done:
            action, _ = model.predict(obs, deterministic=args.deterministic)
            obs, reward, terminated, truncated, _ = env.step(action)
            observations.append(np.asarray(obs, dtype=np.float32))
            actions.append(int(np.asarray(action).item()))
            rewards.append(float(reward))
            terminations.append(bool(terminated))
            truncations.append(bool(truncated))
            ep_return += reward
            ep_length += 1
            done = terminated or truncated
        attempts += 1

        if args.min_return is not None and ep_return < args.min_return:
            continue

        buffers.append(
            EpisodeBuffer(
                id=len(buffers),
                seed=episode_seed,
                observations=observations,
                actions=actions,
                rewards=rewards,
                terminations=terminations,
                truncations=truncations,
            )
        )
        returns.append(ep_return)
        lengths.append(ep_length)
        truncated_episodes.append(bool(truncations[-1]))
        progress.update(1)
    progress.close()
    env.close()

    if args.dataset_id in minari.list_local_datasets():
        print(f"Dataset {args.dataset_id} juz istnieje - nadpisuje.")
        minari.delete_dataset(args.dataset_id)

    dataset = minari.create_dataset_from_buffers(
        dataset_id=args.dataset_id,
        buffer=buffers,
        env=ENV_ID,
        algorithm_name=f"PPO ({Path(args.model).stem})",
        author="Kamil Baran",
        description=(
            f"{args.n_episodes} trajektorii PPO; deterministic={args.deterministic}; "
            f"min_return={args.min_return}; seed_start={args.seed}"
        ),
    )

    returns = np.array(returns)
    print(f"\nDataset {args.dataset_id}: {dataset.total_episodes} epizodow, "
          f"{dataset.total_steps} krokow")
    print(f"Zaakceptowano {len(buffers)} z {attempts} prob")
    print(f"Zwrot: srednia {returns.mean():.1f} +/- {returns.std():.1f}, "
          f"min {returns.min():.1f}, max {returns.max():.1f}")
    print(f"Dlugosc epizodu: srednia {np.mean(lengths):.0f}, max {np.max(lengths)}")
    print(f"Epizody uciete limitem: {sum(truncated_episodes)}")


if __name__ == "__main__":
    main()
