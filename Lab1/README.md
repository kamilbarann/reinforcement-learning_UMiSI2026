# Lab 1 - Bandyci k-recy

Projekt porownuje strategie rozwiazywania problemu k-rekich bandytow w
scenariuszu rekomendowania utworow. Wariant podstawowy wybiera pojedynczy
utwor, a wariant bonusowy wybiera cala playliste.

## Zawartosc

- `bandits.py` - implementacja srodowisk i algorytmow.
- `experiment_0_baseline.py` - podstawowe porownanie skumulowanej nagrody.
- `experiment_1_parametric.py` - studium parametrow algorytmow.
- `experiment_2_regret.py` - losowe instancje i pseudo-regret.
- `experiment_3_nonstationary.py` - dryf preferencji sluchaczy.
- `experiment_4_playlist.py` - bonusowy problem playlistowy.
- `figures/` - wykresy wygenerowane przez eksperymenty.
- `RL_bandits.pdf` - sprawozdanie z wynikami i wnioskami.

## Uruchomienie

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Eksperymenty mozna uruchomic pojedynczo:

```bash
python experiment_0_baseline.py
python experiment_1_parametric.py
python experiment_2_regret.py
python experiment_3_nonstationary.py
python experiment_4_playlist.py
```

Jesli Matplotlib zglasza problem z katalogiem cache, ustaw tymczasowy katalog:

```bash
export MPLCONFIGDIR=/tmp/mpl
mkdir -p /tmp/mpl
```

Kazdy skrypt zapisuje swoj wykres do `figures/` i wypisuje w konsoli koncowe
wartosci metryk uzyte w sprawozdaniu.
