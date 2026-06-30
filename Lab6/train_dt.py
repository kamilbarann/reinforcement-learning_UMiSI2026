"""
Etap 3: Trening Decision Transformera (nanoDT) na zbiorze Minari.

Uruchamiamy dwa razy:
    python train_dt.py --dataset-id lunarlander/expert-v0 --out models/dt_expert
    python train_dt.py --dataset-id lunarlander/medium-v0 --out models/dt_medium

DT traktuje trajektorie jak sekwencje (return-to-go, stan, akcja) i uczy sie
przewidywac akcje warunkujac na pozadanym zwrocie - jest to uczenie nadzorowane
na danych offline, bez interakcji ze srodowiskiem.

reward_scale=100: zwroty w LunarLander sa rzedu +/-300, wiec RTG na wejsciu
modelu ma po przeskalowaniu rzad ~3. Domyslne 1000 w nanoDT jest pod MuJoCo,
gdzie zwroty sa rzedu tysiecy.

Uwaga na budzet batchy w nanoDT: sampler losuje z gory 2*max_iters*batch_size
probek i z tej puli czerpie tez logowana ewaluacja (2 sploty * eval_iters
batchy co eval_interval), a petla robi max_iters+1 iteracji. Nie jest to
oddzielny held-out split walidacyjny. Przy zmianie parametrow trzeba pilnowac,
zeby konsumpcja nie przekroczyla puli (inaczej StopIteration).
"""
import argparse
import os
from pathlib import Path

import minari
import torch
from nanodt.agent import NanoDTAgent
from nanodt.utils import seed_libraries

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.setdefault("MINARI_DATASETS_PATH", str(ROOT / "datasets"))

SEED = 1234


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Decision Transformer on a Minari dataset.")
    parser.add_argument("--dataset-id", required=True, help="np. lunarlander/expert-v0")
    parser.add_argument("--out", required=True, help="sciezka wyjsciowa modelu (bez .pth)")
    parser.add_argument("--max-iters", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--reward-scale", type=float, default=100.0)
    parser.add_argument("--context-k", type=int, default=20,
                        help="dlugosc kontekstu K (liczba krokow widzianych przez model)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_libraries(SEED)

    dataset = minari.load_dataset(args.dataset_id)
    print(f"Dataset {args.dataset_id}: {dataset.total_episodes} epizodow, "
          f"{dataset.total_steps} krokow")

    device = get_device()
    print(f"Device: {device}")

    agent = NanoDTAgent(K=args.context_k, max_ep_len=1000, device=device)
    agent.learn(
        dataset,
        max_iters=args.max_iters,
        batch_size=args.batch_size,
        reward_scale=args.reward_scale,
        eval_interval=1000,
        eval_iters=50,
        log_interval=200,
    )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    agent.save(args.out)
    print(f"Model zapisany: {args.out}.pth")


if __name__ == "__main__":
    main()
