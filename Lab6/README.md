# Lab 6 — Decision Transformer

Implementacja zadania dla środowiska `LunarLander-v3`.

## Zawartość

- `train_expert.py` — trening eksperta PPO,
- `collect_demos.py` — zapis demonstracji w formacie Minari,
- `train_dt.py` — trening Decision Transformera z nanoDT,
- `train_bc.py` — trening Behavioral Cloning,
- `evaluate.py` — ewaluacja wszystkich polityk,
- `report_plots.py` — generowanie wykresów,
- `datasets/` — zbiory Minari `expert-v0` i `medium-v0`,
- `models/` — modele wykorzystane w ewaluacji,
- `results.json` — wyniki ze 100 epizodów,
- `plots/` — wykresy wykorzystane w sprawozdaniu.

## Instalacja

Zalecany Python: 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pakiet nanoDT jest przypięty w `requirements.txt` do commita obsługującego
dyskretne przestrzenie akcji.

## Uruchamianie

Skrypty automatycznie korzystają z datasetów umieszczonych w lokalnym katalogu
`datasets/`.

Pełna kolejność odtwarzania eksperymentu:

```bash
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

Gotowe modele i wyniki są już dołączone, dlatego do sprawdzenia rezultatów nie
trzeba ponownie wykonywać treningu.
