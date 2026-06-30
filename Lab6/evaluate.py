"""
Etap 4: Ewaluacja i porownanie wszystkich polityk.

Porownujemy (kazda polityka na tych samych seedach srodowiska):
- PPO ekspert (demonstrator zbioru z polityki eksperta)
- PPO medium stochastic (dokladny tryb uzyty do zebrania zbioru medium)
- PPO medium deterministic (dodatkowy pomiar jakosci tej samej sieci)
- DT trenowany na zbiorze z polityki eksperta
- DT trenowany na zbiorze srednio-optymalnym
- BC trenowany na obu zbiorach (baseline)

Dodatkowo dla obu DT sweep po docelowym zwrocie (target return): DT jest
warunkowany na pozadanym wyniku, wiec sprawdzamy, jak zadany cel przeklada
sie na faktycznie osiagany zwrot (krzywa kalibracji).

Uwaga: nanoDT trenuje na RTG podzielonym przez reward_scale, wiec do
agent.reset() podajemy target_return / reward_scale.

Wyniki laduja w results.json, wykresy robi osobno report_plots.py.
"""
import argparse
import json
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from nanodt.agent import NanoDTAgent
from stable_baselines3 import PPO
from tqdm import tqdm

from train_bc import BCPolicy

os.chdir(Path(__file__).resolve().parent)

ENV_ID = "LunarLander-v3"
EVAL_SEED = 10_000  # inne seedy niz trening (42), eval PPO (1042), dane (20k/30k)
POLICY_SEED = 1_234  # reprodukowalne probkowanie akcji PPO medium
DT_TARGET_EXPERT = 250.0  # wewnatrz typowego zakresu zbioru expert
DT_TARGET_MEDIUM = 100.0  # blisko sredniej zbioru medium (93.2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and compare all policies.")
    parser.add_argument("--n-episodes", type=int, default=100)
    parser.add_argument("--sweep-episodes", type=int, default=20)
    parser.add_argument("--sweep-targets", type=float, nargs="+",
                        default=[0, 50, 100, 150, 200, 250, 300, 350])
    parser.add_argument("--policy-seed", type=int, default=POLICY_SEED,
                        help="seed probkowania akcji stochastycznego PPO medium")
    parser.add_argument("--out", default="results.json")
    return parser.parse_args()


def eval_ppo(model_path: str, n_episodes: int, deterministic: bool,
             policy_seed: int = POLICY_SEED, desc: str | None = None) -> list[float]:
    env = gym.make(ENV_ID)
    model = PPO.load(model_path, device="cpu")
    model.set_random_seed(policy_seed)
    returns = []
    label = desc or f"PPO {Path(model_path).stem}"
    for ep in tqdm(range(n_episodes), desc=label):
        # Dla polityki stochastycznej kazdy epizod ma osobny, reprodukowalny
        # strumien losowania akcji. Wynik nie zalezy wtedy od dlugosci
        # poprzednich epizodow.
        if not deterministic:
            model.set_random_seed(policy_seed + ep)
        obs, _ = env.reset(seed=EVAL_SEED + ep)
        done, ep_return = False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward
            done = terminated or truncated
        returns.append(ep_return)
    env.close()
    return returns


def eval_bc(model_path: str, n_episodes: int) -> list[float]:
    env = gym.make(ENV_ID)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = BCPolicy(obs_dim=checkpoint["obs_dim"], n_actions=checkpoint["n_actions"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    mean, std = checkpoint["obs_mean"], checkpoint["obs_std"]
    returns = []
    for ep in tqdm(range(n_episodes), desc=f"BC {Path(model_path).stem}"):
        obs, _ = env.reset(seed=EVAL_SEED + ep)
        done, ep_return = False, 0.0
        while not done:
            x = torch.tensor((obs - mean) / std, dtype=torch.float32)
            with torch.no_grad():
                action = int(model(x).argmax().item())
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward
            done = terminated or truncated
        returns.append(ep_return)
    env.close()
    return returns


def eval_dt(model_path: str, target_return: float, n_episodes: int,
            seed_offset: int = 0, desc: str | None = None) -> list[float]:
    env = gym.make(ENV_ID)
    # inferencja krok po kroku (batch=1) - na CPU szybciej niz na MPS
    agent = NanoDTAgent.load(model_path, device="cpu")
    # NanoDTAgent.load() pozostawia model w trybie treningowym, dlatego bez
    # jawnego eval() dropout losowo zmienialby akcje podczas ewaluacji.
    agent.model.eval()
    scaled_target = target_return / agent.reward_scale_
    returns = []
    label = desc or f"DT {Path(model_path).stem} (target {target_return:.0f})"
    for ep in tqdm(range(n_episodes), desc=label):
        obs, _ = env.reset(seed=EVAL_SEED + seed_offset + ep)
        agent.reset(scaled_target)
        # nanoDT 17aa99c inicjalizuje historie jednym sztucznym stanem zerowym,
        # ktory maska traktuje jak prawdziwy token. Usuwamy go przed pierwsza akcja.
        agent._ep_states = torch.empty(
            (0, agent.model_config.state_dim),
            device=agent.device,
            dtype=torch.float32,
        )
        done, ep_return = False, 0.0
        reward = None
        while not done:
            action = agent.act(obs, reward)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward
            done = terminated or truncated
        returns.append(ep_return)
    env.close()
    return returns


def stats(returns: list[float]) -> dict:
    arr = np.array(returns)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "sem": float(arr.std(ddof=1) / np.sqrt(len(arr))),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "negative_returns": int((arr < 0).sum()),
        "successful_returns": int((arr >= 200).sum()),
        "returns": [float(r) for r in arr],
    }


def paired_stats(first: list[float], second: list[float]) -> dict:
    differences = np.asarray(first) - np.asarray(second)
    return {
        "mean_difference": float(differences.mean()),
        "sem_difference": float(differences.std(ddof=1) / np.sqrt(len(differences))),
        "first_wins": int((differences > 0).sum()),
        "ties": int((differences == 0).sum()),
        "n_episodes": int(len(differences)),
    }


def main() -> None:
    args = parse_args()
    results = {
        "meta": {
            "env": ENV_ID,
            "n_episodes": args.n_episodes,
            "sweep_episodes": args.sweep_episodes,
            "eval_seed": EVAL_SEED,
            "policy_seed": args.policy_seed,
            "dt_targets": {
                "dt_expert": DT_TARGET_EXPERT,
                "dt_medium": DT_TARGET_MEDIUM,
            },
        },
        "policies": {},
        "paired_comparisons": {},
        "dt_target_sweep": {},
    }

    results["policies"]["ppo_expert"] = stats(
        eval_ppo(
            "models/ppo_expert.zip",
            args.n_episodes,
            deterministic=True,
            policy_seed=args.policy_seed,
            desc="PPO expert deterministic",
        )
    )
    results["policies"]["ppo_medium_stochastic"] = stats(
        eval_ppo(
            "models/checkpoints/ppo_lunar_350000_steps.zip",
            args.n_episodes,
            deterministic=False,
            policy_seed=args.policy_seed,
            desc="PPO medium stochastic",
        )
    )
    results["policies"]["ppo_medium_deterministic"] = stats(
        eval_ppo(
            "models/checkpoints/ppo_lunar_350000_steps.zip",
            args.n_episodes,
            deterministic=True,
            policy_seed=args.policy_seed,
            desc="PPO medium deterministic",
        )
    )
    results["policies"]["bc_expert"] = stats(
        eval_bc("models/bc_expert.pth", args.n_episodes))
    results["policies"]["bc_medium"] = stats(
        eval_bc("models/bc_medium.pth", args.n_episodes))
    results["policies"]["dt_expert"] = stats(
        eval_dt("models/dt_expert.pth", DT_TARGET_EXPERT, args.n_episodes))
    results["policies"]["dt_medium"] = stats(
        eval_dt("models/dt_medium.pth", DT_TARGET_MEDIUM, args.n_episodes))

    paired_pairs = {
        "dt_expert_minus_ppo_expert": ("dt_expert", "ppo_expert"),
        "bc_expert_minus_ppo_expert": ("bc_expert", "ppo_expert"),
        "dt_medium_minus_ppo_medium_stochastic": (
            "dt_medium", "ppo_medium_stochastic"
        ),
        "bc_medium_minus_ppo_medium_stochastic": (
            "bc_medium", "ppo_medium_stochastic"
        ),
        "dt_medium_minus_bc_medium": ("dt_medium", "bc_medium"),
        "ppo_medium_deterministic_minus_stochastic": (
            "ppo_medium_deterministic", "ppo_medium_stochastic"
        ),
    }
    for comparison, (first, second) in paired_pairs.items():
        results["paired_comparisons"][comparison] = paired_stats(
            results["policies"][first]["returns"],
            results["policies"][second]["returns"],
        )

    for name, path in [("dt_expert", "models/dt_expert.pth"),
                       ("dt_medium", "models/dt_medium.pth")]:
        sweep = {"targets": [], "means": [], "stds": []}
        for target in args.sweep_targets:
            # Te same seedy dla kazdego targetu pozwalaja porownywac punkty parami.
            returns = np.array(eval_dt(
                path, target, args.sweep_episodes,
                seed_offset=1000,
                desc=f"sweep {name} target {target:.0f}"))
            sweep["targets"].append(float(target))
            sweep["means"].append(float(returns.mean()))
            sweep["stds"].append(float(returns.std()))
        results["dt_target_sweep"][name] = sweep

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'polityka':<14} {'srednia':>8} {'std':>7} {'min':>8} {'max':>8}")
    for name, s in results["policies"].items():
        print(f"{name:<14} {s['mean']:>8.1f} {s['std']:>7.1f} "
              f"{s['min']:>8.1f} {s['max']:>8.1f}")
    print(f"\nWyniki zapisane do {args.out}")


if __name__ == "__main__":
    main()
