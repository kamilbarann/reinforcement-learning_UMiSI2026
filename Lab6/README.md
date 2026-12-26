# Offline reinforcement learning on LunarLander

How much does a Decision Transformer (DT) gain over behavioral cloning (BC) when both learn from the same demonstrations? This experiment uses a PPO agent to collect two datasets in `LunarLander-v3`, trains BC and DT on each, and compares them with the policies that generated the data.

[Episode returns](results.json) · [Policy distributions](../results/lunarlander.png) · [Paired comparisons](../results/paired.csv) · [Training curve](plots/ppo_learning_curve.png)

## Demonstrations

| Dataset | PPO policy | Filter | Episodes | Steps |
| --- | --- | --- | ---: | ---: |
| [Expert](datasets/lunarlander/expert-v0/data/metadata.json) | Final checkpoint, deterministic actions | Return ≥ 200 | 500 | 151,695 |
| [Medium](datasets/lunarlander/medium-v0/data/metadata.json) | 350,000-step checkpoint, sampled actions | None | 500 | 425,972 |

The two datasets differ in policy, action sampling, filtering and number of transitions. Compare BC and DT **within each dataset**. The [return histograms](plots/dataset_histograms.png) show which trajectories made it into each training set.

## Evaluation

[The evaluator](evaluate.py) uses the same 100 environment seeds (10,000–10,099) for each policy. The DT target return is 250 for expert data and 100 for medium data. The medium PPO checkpoint is also evaluated deterministically to show how action selection changes its performance.

| Demonstrations | BC mean | DT mean | Mean DT − BC | Paired 95% interval | Higher DT return |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expert | 264.84 | 264.42 | −0.42 | [−1.99, 0.61] | 51/100 |
| Medium | 126.04 | 129.03 | +2.99 | [−14.51, 20.83] | 60/100 |

On medium data, DT had fewer negative episodes than BC (9 vs. 15), while BC more often reached 200 (23 vs. 19). Both intervals include zero. The saved runs leave the ordering of the two methods uncertain.

The [comparison script](../scripts/lunarlander.py) subtracts returns on matching environment seeds and resamples those differences 10,000 times with replacement (random seed 42). The interval endpoints are the 2.5th and 97.5th percentiles of the bootstrap means. This captures variation across evaluation episodes for fixed checkpoints. Training runs were not resampled.

### Does the requested return matter?

The [target sweep](plots/dt_target_sweep.png) uses a separate set of 20 environment seeds per target, shared across targets. Across requests from 0 to 350, the expert DT averaged 259.18–260.45. For the medium DT, mean return rose from 39.84 at target 0 to 132.81 at target 100, then fell to 91.72 at target 350. Asking for a higher return did not reliably produce one.

## Rebuild the comparison without training

From the repository root, follow the [report instructions](../README.md#rebuild-the-results). The chart and CSVs only need [results.json](results.json), NumPy and Matplotlib.

## Train from scratch

The repository includes dataset metadata, evaluation returns and plots. PPO, BC and DT checkpoints and the full Minari trajectories must be generated locally. The commands below use Python 3.12 and a macOS or Linux shell. The [requirements](requirements.txt) include a Git revision of nanoDT with discrete action support.

**Use a fresh working copy for training.** The collector replaces existing datasets with the same IDs. Evaluation and plotting overwrite the saved results. Keep the same shell open to use the isolated dataset directory throughout.

```bash
cd Lab6
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install swig==4.4.1
python -m pip install -r requirements.txt
export MINARI_DATASETS_PATH="$PWD/.minari-run"

python train_expert.py

python collect_demos.py \
  --model models/ppo_expert.zip \
  --dataset-id lunarlander/expert-v0 \
  --deterministic --min-return 200 --seed 20000

python collect_demos.py \
  --model models/checkpoints/ppo_lunar_350000_steps.zip \
  --dataset-id lunarlander/medium-v0 \
  --seed 30000

python train_dt.py --dataset-id lunarlander/expert-v0 --out models/dt_expert
python train_dt.py --dataset-id lunarlander/medium-v0 --out models/dt_medium
python train_bc.py --dataset-id lunarlander/expert-v0 --out models/bc_expert
python train_bc.py --dataset-id lunarlander/medium-v0 --out models/bc_medium

python evaluate.py
python report_plots.py
```

[report_plots.py](report_plots.py) needs the PPO evaluation log and both Minari datasets to rebuild the original figures. A new training run can produce different returns.
