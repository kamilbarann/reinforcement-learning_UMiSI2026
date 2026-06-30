"""
Etap 1: Trening eksperta PPO na LunarLander-v3.

Ekspert posluzy jako zrodlo demonstracji dla Decision Transformera.
W trakcie treningu zapisujemy checkpointy co CHECKPOINT_EVERY krokow -
z jednego z posrednich checkpointow zbudujemy pozniej zbior
"srednio-optymalny" (agent czesciowo wytrenowany), a z finalnego modelu
zbior demonstracji eksperta.

Hiperparametry PPO wziete z rl-baselines3-zoo (strojone pod LunarLander).
Srodowisko uznaje sie za rozwiazane przy sredniej nagrodzie ~200+.
"""
import argparse
import os
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

os.chdir(Path(__file__).resolve().parent)

ENV_ID = "LunarLander-v3"
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO expert on LunarLander-v3.")
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--checkpoint-every", type=int, default=50_000,
                        help="co ile krokow (sumarycznie) zapisac checkpoint")
    parser.add_argument("--eval-every", type=int, default=25_000,
                        help="co ile krokow (sumarycznie) ewaluowac model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 16 srodowisk rownolegle: PPO i tak zbiera dane paczkami (on-policy),
    # wiec rownoleglosc skraca czas zbierania rolloutow
    vec_env = make_vec_env(ENV_ID, n_envs=args.n_envs, seed=SEED)
    eval_env = make_vec_env(ENV_ID, n_envs=1, seed=SEED + 1000)

    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=1024,
        batch_size=64,
        gae_lambda=0.98,
        gamma=0.999,
        n_epochs=4,
        ent_coef=0.01,
        seed=SEED,
        verbose=1,
        tensorboard_log="logs/tb",
    )

    # callbacki licza kroki per srodowisko, stad dzielenie przez n_envs
    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.checkpoint_every // args.n_envs, 1),
        save_path="models/checkpoints",
        name_prefix="ppo_lunar",
    )
    eval_callback = EvalCallback(
        eval_env,
        n_eval_episodes=20,
        eval_freq=max(args.eval_every // args.n_envs, 1),
        log_path="logs/eval",
        best_model_save_path="models/best",
        deterministic=True,
    )

    model.learn(
        total_timesteps=args.total_steps,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True,
    )
    model.save("models/ppo_expert")

    mean_reward, std_reward = evaluate_policy(
        model, eval_env, n_eval_episodes=100, deterministic=True
    )
    print(f"Final ekspert: {mean_reward:.1f} +/- {std_reward:.1f} (100 epizodow)")


if __name__ == "__main__":
    main()
