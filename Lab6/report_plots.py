"""
Wykresy do raportu (czyta results.json z evaluate.py + logi treningu PPO).

1. krzywa uczenia eksperta PPO z zaznaczonymi checkpointami uzytymi do zbiorow
2. histogramy zwrotow w obu zbiorach demonstracji
3. porownanie wszystkich polityk (slupki, srednia +/- std)
4. sweep po docelowym zwrocie dla obu DT (zadany vs osiagniety)

Wyjscie: plots/*.png
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import minari
import numpy as np

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.setdefault("MINARI_DATASETS_PATH", str(ROOT / "datasets"))

PLOTS = Path("plots")
PLOTS.mkdir(exist_ok=True)


def plot_learning_curve() -> None:
    data = np.load("logs/eval/evaluations.npz")
    timesteps = data["timesteps"]
    means = data["results"].mean(axis=1)
    stds = data["results"].std(axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(timesteps, means, color="tab:blue", label="PPO (eval, 20 epizodow)")
    ax.fill_between(timesteps, means - stds, means + stds, alpha=0.2, color="tab:blue")
    ax.axvline(350_000, color="tab:orange", linestyle="--",
               label="checkpoint 350k (zbior medium)")
    ax.axvline(1_000_000, color="tab:green", linestyle="--",
               label="model finalny (zbior expert)")
    ax.axhline(200, color="gray", linestyle=":", linewidth=1, label="prog 'rozwiazane' (200)")
    ax.set_xlabel("kroki treningu")
    ax.set_ylabel("sredni zwrot")
    ax.set_title("Krzywa uczenia eksperta PPO na LunarLander-v3")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "ppo_learning_curve.png", dpi=150)
    plt.close(fig)


def episode_returns(dataset_id: str) -> np.ndarray:
    dataset = minari.load_dataset(dataset_id)
    return np.array([ep.rewards.sum() for ep in dataset.iterate_episodes()])


def plot_dataset_histograms() -> None:
    expert = episode_returns("lunarlander/expert-v0")
    medium = episode_returns("lunarlander/medium-v0")

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(-250, 350, 49)
    ax.hist(medium, bins=bins, alpha=0.6, label=f"medium (srednia {medium.mean():.0f})",
            color="tab:orange")
    ax.hist(expert, bins=bins, alpha=0.6, label=f"expert (srednia {expert.mean():.0f})",
            color="tab:green")
    ax.set_xlabel("zwrot epizodu")
    ax.set_ylabel("liczba epizodow")
    ax.set_title("Rozklad zwrotow w zbiorach demonstracji (po 500 epizodow)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "dataset_histograms.png", dpi=150)
    plt.close(fig)


def plot_policy_comparison(results: dict) -> None:
    order = ["ppo_expert", "dt_expert", "bc_expert",
             "ppo_medium_stochastic", "dt_medium", "bc_medium",
             "ppo_medium_deterministic"]
    labels = ["PPO\nekspert", "DT\n(expert)", "BC\n(expert)",
              "PPO medium\nstochastic", "DT\n(medium)", "BC\n(medium)",
              "PPO medium\ndeterministic"]
    colors = ["tab:green", "tab:blue", "tab:gray",
              "tab:olive", "tab:cyan", "tab:brown", "tab:orange"]
    means = [results["policies"][k]["mean"] for k in order]
    stds = [results["policies"][k]["std"] for k in order]

    fig, ax = plt.subplots(figsize=(10.5, 5))
    bars = ax.bar(labels, means, yerr=stds, capsize=4, color=colors)
    ax.axhline(200, color="gray", linestyle=":", linewidth=1)
    ax.axhline(0, color="black", linewidth=0.8)
    for bar, mean in zip(bars, means):
        ax.annotate(f"{mean:.0f}", (bar.get_x() + bar.get_width() / 2, mean),
                    ha="center", va="bottom" if mean >= 0 else "top",
                    fontweight="bold")
    n_ep = results["meta"]["n_episodes"]
    targets = results["meta"]["dt_targets"]
    ax.set_ylabel(f"sredni zwrot ({n_ep} epizodow)")
    ax.set_title(
        "Porownanie polityk "
        f"(DT expert target {targets['dt_expert']:.0f}; "
        f"DT medium target {targets['dt_medium']:.0f})"
    )
    fig.tight_layout()
    fig.savefig(PLOTS / "policy_comparison.png", dpi=150)
    plt.close(fig)


def plot_target_sweep(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, color, label in [("dt_expert", "tab:blue", "DT (expert)"),
                               ("dt_medium", "tab:cyan", "DT (medium)")]:
        sweep = results["dt_target_sweep"][name]
        targets = np.array(sweep["targets"])
        means = np.array(sweep["means"])
        stds = np.array(sweep["stds"])
        ax.plot(targets, means, "o-", color=color, label=label)
        ax.fill_between(targets, means - stds, means + stds, alpha=0.15, color=color)

    lims = ax.get_xlim()
    ax.plot([lims[0], lims[1]], [lims[0], lims[1]], "k--", linewidth=1,
            label="idealna kalibracja (y = x)")
    ax.set_xlabel("zadany zwrot (target return)")
    ax.set_ylabel("osiagniety zwrot")
    ax.set_title("Warunkowanie DT na docelowym zwrocie")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "dt_target_sweep.png", dpi=150)
    plt.close(fig)


def main() -> None:
    with open("results.json") as f:
        results = json.load(f)

    plot_learning_curve()
    plot_dataset_histograms()
    plot_policy_comparison(results)
    plot_target_sweep(results)
    print(f"Wykresy zapisane w {PLOTS}/")


if __name__ == "__main__":
    main()
