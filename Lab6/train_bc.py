"""
Baseline: Behavioral Cloning na zbiorze Minari.

Uruchamiamy dwa razy:
    python train_bc.py --dataset-id lunarlander/expert-v0 --out models/bc_expert
    python train_bc.py --dataset-id lunarlander/medium-v0 --out models/bc_medium

BC to najprostsze mozliwe uczenie z demonstracji: klasyfikator stan -> akcja
(MLP, cross-entropy) na wszystkich przejsciach ze zbioru, bez informacji
o nagrodach ani kontekstu sekwencji. Sluzy jako punkt odniesienia dla DT:
pokazuje, ile wnosi warunkowanie na return-to-go i kontekst transformera.

Stany normalizujemy statystykami czesci treningowej i zapisujemy je razem
z modelem - na inferencji trzeba normalizowac tymi samymi liczbami.
"""
import argparse
import os
from pathlib import Path

import minari
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.setdefault("MINARI_DATASETS_PATH", str(ROOT / "datasets"))

SEED = 1234


class BCPolicy(nn.Module):
    def __init__(self, obs_dim: int = 8, n_actions: int = 4, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_transitions(episodes) -> tuple[np.ndarray, np.ndarray]:
    """Sklej pary (stan, akcja) z podanej listy epizodow."""
    obs_list, act_list = [], []
    for ep in episodes:
        obs_list.append(ep.observations[:-1])  # ostatnia obserwacja nie ma akcji
        act_list.append(ep.actions)
    return (
        np.concatenate(obs_list).astype(np.float32),
        np.concatenate(act_list).astype(np.int64),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Behavioral Cloning baseline on a Minari dataset.")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--out", required=True, help="sciezka wyjsciowa modelu (bez .pth)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = get_device()

    dataset = minari.load_dataset(args.dataset_id)
    episodes = list(dataset.iterate_episodes())

    # Dzielimy po calych trajektoriach, zeby sasiednie stany jednego epizodu
    # nie trafialy jednoczesnie do treningu i walidacji.
    perm = rng.permutation(len(episodes))
    n_val_episodes = max(1, len(episodes) // 20)
    val_ids = perm[:n_val_episodes]
    train_ids = perm[n_val_episodes:]
    train_obs, train_acts = load_transitions([episodes[i] for i in train_ids])
    val_obs, val_acts = load_transitions([episodes[i] for i in val_ids])
    print(
        f"Dataset {args.dataset_id}: {len(train_obs) + len(val_obs)} przejsc, "
        f"{len(train_ids)} epizodow train, {len(val_ids)} val"
    )

    # Statystyki normalizacji liczymy wylacznie na czesci treningowej.
    obs_mean = train_obs.mean(axis=0)
    obs_std = train_obs.std(axis=0) + 1e-6
    train_obs = (train_obs - obs_mean) / obs_std
    val_obs = (val_obs - obs_mean) / obs_std

    obs_t = torch.tensor(train_obs, device=device)
    acts_t = torch.tensor(train_acts, device=device)
    obs_v = torch.tensor(val_obs, device=device)
    acts_v = torch.tensor(val_acts, device=device)

    obs_dim = train_obs.shape[1]
    n_actions = int(max(train_acts.max(), val_acts.max())) + 1
    model = BCPolicy(obs_dim=obs_dim, n_actions=n_actions).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    n_train = len(obs_t)
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(n_train, device=device)
        total_loss = 0.0
        for start in range(0, n_train, args.batch_size):
            idx = order[start:start + args.batch_size]
            logits = model(obs_t[idx])
            loss = loss_fn(logits, acts_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            val_logits = model(obs_v)
            val_loss = loss_fn(val_logits, acts_v).item()
            val_acc = (val_logits.argmax(dim=1) == acts_v).float().mean().item()
        print(f"epoka {epoch + 1:2d}: train loss {total_loss / n_train:.4f}, "
              f"val loss {val_loss:.4f}, val acc {val_acc:.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_path = args.out if args.out.endswith(".pth") else args.out + ".pth"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "obs_dim": obs_dim,
            "n_actions": n_actions,
        },
        out_path,
    )
    print(f"Model zapisany: {out_path}")


if __name__ == "__main__":
    main()
