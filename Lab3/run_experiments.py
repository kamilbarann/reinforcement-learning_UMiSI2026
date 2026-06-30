import csv
import os
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import gettempdir
from typing import Callable

os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "matplotlib-lab3"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from isolation import Board, Colour, Game, MCTSPlayer, Player, RandomPlayer


BOARD_WIDTH = 7
BOARD_HEIGHT = 5
GAMES_PER_EXPERIMENT = 100
SEED = 0
RESULTS_DIR = Path("results")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    label: str
    red_factory: Callable[[], Player]
    blue_factory: Callable[[], Player]
    red_player_name: str
    blue_player_name: str
    red_time_limit: float | None
    red_c_coefficient: float | None
    blue_time_limit: float | None
    blue_c_coefficient: float | None


def mcts_factory(time_limit: float, c_coefficient: float) -> Callable[[], Player]:
    return lambda: MCTSPlayer(time_limit, c_coefficient)


EXPERIMENTS = [
    ExperimentConfig(
        "random_vs_random",
        "Random vs Random",
        RandomPlayer,
        RandomPlayer,
        "Random",
        "Random",
        None,
        None,
        None,
        None,
    ),
    ExperimentConfig(
        "mcts_5ms_c05",
        "MCTS 5 ms, c=0.5",
        mcts_factory(0.005, 0.5),
        RandomPlayer,
        "MCTS",
        "Random",
        0.005,
        0.5,
        None,
        None,
    ),
    ExperimentConfig(
        "mcts_10ms_c05",
        "MCTS 10 ms, c=0.5",
        mcts_factory(0.01, 0.5),
        RandomPlayer,
        "MCTS",
        "Random",
        0.01,
        0.5,
        None,
        None,
    ),
    ExperimentConfig(
        "mcts_20ms_c05",
        "MCTS 20 ms, c=0.5",
        mcts_factory(0.02, 0.5),
        RandomPlayer,
        "MCTS",
        "Random",
        0.02,
        0.5,
        None,
        None,
    ),
    ExperimentConfig(
        "mcts_20ms_c01",
        "MCTS 20 ms, c=0.1",
        mcts_factory(0.02, 0.1),
        RandomPlayer,
        "MCTS",
        "Random",
        0.02,
        0.1,
        None,
        None,
    ),
    ExperimentConfig(
        "mcts_20ms_c14",
        "MCTS 20 ms, c=1.4",
        mcts_factory(0.02, 1.4),
        RandomPlayer,
        "MCTS",
        "Random",
        0.02,
        1.4,
        None,
        None,
    ),
    ExperimentConfig(
        "random_vs_mcts_20ms_c05",
        "Random vs MCTS 20 ms, c=0.5",
        RandomPlayer,
        mcts_factory(0.02, 0.5),
        "Random",
        "MCTS",
        None,
        None,
        0.02,
        0.5,
    ),
    ExperimentConfig(
        "mcts_vs_mcts_20ms_c05",
        "MCTS 20 ms vs MCTS 20 ms",
        mcts_factory(0.02, 0.5),
        mcts_factory(0.02, 0.5),
        "MCTS",
        "MCTS",
        0.02,
        0.5,
        0.02,
        0.5,
    ),
    ExperimentConfig(
        "mcts_10ms_vs_mcts_20ms_c05",
        "MCTS 10 ms vs MCTS 20 ms",
        mcts_factory(0.01, 0.5),
        mcts_factory(0.02, 0.5),
        "MCTS",
        "MCTS",
        0.01,
        0.5,
        0.02,
        0.5,
    ),
]


def count_moves(board: Board) -> int:
    return sum(1 for value in board.positions.values() if value != ".")


def run_experiment(config: ExperimentConfig, experiment_index: int) -> dict[str, object]:
    red_wins = 0
    blue_wins = 0
    move_counts = []

    for game_index in range(GAMES_PER_EXPERIMENT):
        random.seed(SEED + experiment_index * 1000 + game_index)
        board = Board(BOARD_WIDTH, BOARD_HEIGHT)
        game = Game(config.red_factory(), config.blue_factory(), board)
        game.run(verbose=False)

        if game.winner == Colour.RED:
            red_wins += 1
        else:
            blue_wins += 1

        move_counts.append(count_moves(board))

    return {
        "experiment": config.name,
        "label": config.label,
        "board": f"{BOARD_WIDTH}x{BOARD_HEIGHT}",
        "games": GAMES_PER_EXPERIMENT,
        "red_player": config.red_player_name,
        "blue_player": config.blue_player_name,
        "red_time_limit": "" if config.red_time_limit is None else config.red_time_limit,
        "red_c_coefficient": ""
        if config.red_c_coefficient is None
        else config.red_c_coefficient,
        "blue_time_limit": ""
        if config.blue_time_limit is None
        else config.blue_time_limit,
        "blue_c_coefficient": ""
        if config.blue_c_coefficient is None
        else config.blue_c_coefficient,
        "red_wins": red_wins,
        "blue_wins": blue_wins,
        "red_win_rate": red_wins / GAMES_PER_EXPERIMENT,
        "blue_win_rate": blue_wins / GAMES_PER_EXPERIMENT,
        "avg_moves": mean(move_counts),
    }


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "experiment",
        "label",
        "board",
        "games",
        "red_player",
        "blue_player",
        "red_time_limit",
        "red_c_coefficient",
        "blue_time_limit",
        "blue_c_coefficient",
        "red_wins",
        "blue_wins",
        "red_win_rate",
        "blue_win_rate",
        "avg_moves",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_percent(rate: float) -> str:
    return f"{100 * rate:.1f}%"


def write_bar_chart(
    rows: list[dict[str, object]],
    labels: list[str],
    title: str,
    path: Path,
) -> None:
    rates = [100 * float(row["red_win_rate"]) for row in rows]
    colors = ["#8a8f98", "#2f80ed", "#22a06b", "#f59e0b", "#7c3aed"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(labels, rates, color=colors[: len(rows)])

    ax.set_title(title)
    ax.set_ylabel("Wygrane czerwonego [%]")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, rate in zip(bars, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 1,
            f"{rate:.1f}%",
            ha="center",
            va="bottom",
        )

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []

    for index, config in enumerate(EXPERIMENTS):
        row = run_experiment(config, index)
        rows.append(row)
        print(
            f'{row["label"]}: {row["red_wins"]}/{row["games"]} '
            f'({format_percent(float(row["red_win_rate"]))})'
        )

    write_csv(rows, RESULTS_DIR / "mcts_results.csv")

    by_name = {str(row["experiment"]): row for row in rows}
    write_bar_chart(
        [
            by_name["random_vs_random"],
            by_name["mcts_5ms_c05"],
            by_name["mcts_10ms_c05"],
            by_name["mcts_20ms_c05"],
        ],
        ["Random", "5 ms", "10 ms", "20 ms"],
        "Wpływ czasu namysłu na skuteczność MCTS",
        RESULTS_DIR / "winrate_by_time.png",
    )
    write_bar_chart(
        [
            by_name["mcts_20ms_c01"],
            by_name["mcts_20ms_c05"],
            by_name["mcts_20ms_c14"],
        ],
        ["c=0.1", "c=0.5", "c=1.4"],
        "Wpływ eksploracji na skuteczność MCTS",
        RESULTS_DIR / "winrate_by_c.png",
    )


if __name__ == "__main__":
    main()
