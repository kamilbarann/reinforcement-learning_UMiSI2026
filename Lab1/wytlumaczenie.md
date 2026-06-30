# Lab 1 — pełne wytłumaczenie: bandyci k-ręcy

Ten dokument tłumaczy **dokładnie**, co się dzieje w Labie 1, krok po kroku.
Zaczyna od koncepcji (czym w ogóle jest problem k-rękich bandytów),
przechodzi przez kod i każdą klasę z osobna, a na końcu pokazuje, jak działa
matematyka stojąca za algorytmami. Wzory są — ale każdy ma intuicyjne
tłumaczenie obok.

---

## Spis treści

1. [Czym jest problem k-rękich bandytów?](#1-czym-jest-problem-k-rękich-bandytów)
2. [Nasz konkretny problem](#2-nasz-konkretny-problem)
3. [Wspólny szkielet kodu](#3-wspólny-szkielet-kodu)
4. [Środowiska (bandyci)](#4-środowiska-bandyci)
5. [Algorytmy (uczniowie)](#5-algorytmy-uczniowie)
6. [Algorytmy do problemu playlistowego](#6-algorytmy-do-problemu-playlistowego)
7. [Metryki: nagroda i regret](#7-metryki-nagroda-i-regret)
8. [Eksperymenty — co się tam dzieje](#8-eksperymenty--co-się-tam-dzieje)
9. [Słowniczek pojęć matematycznych](#9-słowniczek-pojęć-matematycznych)

---

## 1. Czym jest problem k-rękich bandytów?

### Intuicja

Wyobraź sobie kasyno z **k automatami do gry** (z ang. „one-armed bandits” —
stąd nazwa „bandyci”). Każdy automat ma jakieś ukryte prawdopodobieństwo
wypłaty: jeden płaci średnio 30%, inny 80%, jeszcze inny 10%. Ty tych liczb
**nie znasz**. W każdej rundzie możesz pociągnąć **jedną** dźwignię i dostać
wypłatę. Twój cel: po N rundach zarobić jak najwięcej.

Gdybyś znał prawdopodobieństwa, problem byłby trywialny — zawsze ciągnąłbyś
najlepszą dźwignię. Cała trudność polega na tym, że **musisz się ich nauczyć
w trakcie gry**, a każda runda przeznaczona na uczenie się to runda, w której
nie zarabiasz tyle, ile mógłbyś.

To dało nazwę głównemu dylematowi:

> **Eksploracja vs eksploatacja**
> - **Eksploatacja** — ciągnij ramię, które *na podstawie obecnej wiedzy*
>   wygląda najlepiej. Krótkoterminowo zysk, długoterminowo ryzyko zatrzaśnięcia
>   się na czymś, co tylko *wydaje się* dobre.
> - **Eksploracja** — pociągnij ramię, którego nie znasz dobrze, żeby się o
>   nim czegoś dowiedzieć. Krótkoterminowo strata, długoterminowo lepsza wiedza.

### Formalnie

W każdym kroku czasowym `t = 1, 2, ..., T`:
1. Wybierasz akcję `A_t ∈ {1, 2, ..., k}` (które ramię pociągnąć).
2. Środowisko zwraca nagrodę `R_t` (wartość rzeczywista — u nas binarna 0/1).

Każde ramię `a` ma jakąś **wartość oczekiwaną** nagrody `μ(a)` — średnią,
jaką byś dostał, gdybyś ciągnął tylko to ramię w nieskończoność.
Najlepsze ramię ma wartość `μ* = max_a μ(a)`.

Cel: zmaksymalizować `Σ R_t` (sumę nagród).

---

## 2. Nasz konkretny problem

W laboratorium nie ciągniemy dźwigni, tylko **rekomendujemy utwory** kolejnym
słuchaczom serwisu streamingowego.

- **Akcja** = wybór utworu, który puścimy.
- **Nagroda** = `1`, jeśli słuchacz przesłuchał utwór do końca; `0`, jeśli pominął.

Każdy utwór ma jakieś prawdziwe (nieznane nam) prawdopodobieństwo `p_a`, że
losowy słuchacz dosłucha go do końca. To są **bandyci Bernoulliego** —
nagroda pochodzi z rozkładu Bernoulliego (jak rzut nieuczciwą monetą o
prawdopodobieństwie sukcesu `p_a`).

Wartość oczekiwana nagrody dla ramienia `a` to po prostu `μ(a) = p_a`.

W bonusowym wariancie (eksperyment 4) akcją jest wybór **całej playlisty**, a
nagrodą — liczba utworów, których słuchacz wysłuchał, zanim porzucił.

---

## 3. Wspólny szkielet kodu

Cały kod produkcyjny mieszka w pliku `bandits.py`. Eksperymenty (`experiment_*.py`)
używają go i dodają wykresy + tabele.

### 3.1 Protokoły — kontrakty między częściami systemu

[bandits.py:10-34](bandits.py#L10-L34)

```python
class KArmedBandit(Protocol):
    @abstractmethod
    def arms(self) -> list[str]: ...

    @abstractmethod
    def reward(self, arm: str) -> float: ...


class BanditLearner(Protocol):
    name: str
    color: str

    @abstractmethod
    def reset(self, arms: list[str], time_steps: int): ...

    @abstractmethod
    def pick_arm(self) -> str: ...

    @abstractmethod
    def acknowledge_reward(self, arm: str, reward: float) -> None: pass
```

**Co to są protokoły?** To Pythonowy odpowiednik „interfejsu” z innych języków.
Klasa nie musi formalnie dziedziczyć po `KArmedBandit`, wystarczy że ma metody
`arms()` i `reward()` — i już może być traktowana jak bandyta.

**Dwa kontrakty:**
- `KArmedBandit` — to **środowisko**. Mówi, jakie ma ramiona (`arms`) i jak
  generuje nagrodę za pociągnięcie ramienia (`reward`).
- `BanditLearner` — to **uczeń** (algorytm). Potrafi się zresetować na
  początku eksperymentu (`reset`), wybrać ramię (`pick_arm`) i zaktualizować
  swoją wiedzę po otrzymaniu nagrody (`acknowledge_reward`).

Pola `name` i `color` są używane tylko do rysowania wykresów — żeby każdy
algorytm miał stały kolor i etykietę.

### 3.2 BanditProblem — orkiestrator

[bandits.py:37-51](bandits.py#L37-L51)

```python
class BanditProblem:
    def __init__(self, time_steps, bandit, learner):
        self.time_steps = time_steps
        self.bandit = bandit
        self.learner = learner
        self.learner.reset(self.bandit.arms(), self.time_steps)

    def run(self) -> list[float]:
        rewards = []
        for _ in range(self.time_steps):
            arm = self.learner.pick_arm()
            reward = self.bandit.reward(arm)
            self.learner.acknowledge_reward(arm, reward)
            rewards.append(reward)
        return rewards
```

To jest **pętla eksperymentu**. Robi dokładnie to, co opisałem w sekcji 1:
1. Uczeń wybiera ramię.
2. Środowisko zwraca nagrodę.
3. Uczeń aktualizuje swoją wiedzę.
4. Powtórz `T` razy.

Konstruktor od razu woła `learner.reset()`, żeby uczeń wiedział, jakimi
ramionami dysponuje.

### 3.3 BaseValueLearner — wspólna baza dla większości algorytmów

[bandits.py:187-204](bandits.py#L187-L204)

```python
class BaseValueLearner(BanditLearner):
    def reset(self, arms: list[str], time_steps: int):
        self.arms = arms
        self.time_steps = time_steps
        self.t = 0
        self.counts = {arm: 0 for arm in arms}
        self.values = {arm: 0.0 for arm in arms}

    def _random_argmax(self, scores: dict[str, float]) -> str:
        best_value = max(scores.values())
        best_arms = [arm for arm, value in scores.items() if value == best_value]
        return random.choice(best_arms)

    def acknowledge_reward(self, arm: str, reward: float) -> None:
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n
        self.t += 1
```

**Po co ta klasa?** Większość algorytmów (greedy, ε-greedy, ETC, UCB1) potrzebuje
tych samych dwóch rzeczy:
- `counts[a]` — ile razy do tej pory wybrałem ramię `a`,
- `values[a]` — moja aktualna estymata średniej nagrody z ramienia `a`.

Zamiast pisać to za każdym razem, dziedziczą po `BaseValueLearner`.

#### Wzór na średnią inkrementalną

Linia `self.values[arm] += (reward - self.values[arm]) / n` to **najważniejszy
wzór w tej klasie**. Wygląda magicznie, ale to po prostu sprytny sposób
obliczania średniej arytmetycznej:

```
Q_n+1 = Q_n + (1/n+1) * (R - Q_n)
```

Gdzie:
- `Q_n` — moja stara estymata średniej (po n obserwacjach),
- `R` — nowa nagroda,
- `n+1` — liczba obserwacji po dodaniu R.

**Skąd ten wzór?** Klasyczna średnia: `Q = (R_1 + R_2 + ... + R_n) / n`.
Łatwo udowodnić, że można ją liczyć inkrementalnie:

```
Q_n+1 = (R_1 + ... + R_n + R_n+1) / (n+1)
      = (n * Q_n + R_n+1) / (n+1)
      = Q_n + (R_n+1 - Q_n) / (n+1)
```

**Po co tak liczyć?** Dwa powody:
1. **Pamięć stała.** Nie musimy pamiętać wszystkich poprzednich nagród —
   wystarczy `Q` i `n`.
2. **Forma „update rule”** — `nowa = stara + krok * (cel - stara)` — pojawia
   się w całym uczeniu maszynowym i dobrze ją znać. Krok `(1/n)` można
   zastąpić stałą `α`, dostając wykładniczo ważoną średnią (więcej w sekcji 5.4).

#### `_random_argmax`

[bandits.py:195-198](bandits.py#L195-L198)

Zwykły `argmax` wybiera **pierwsze** maksimum. Gdy wiele ramion ma identyczną
wartość (np. na początku, gdy wszystkie są zerowe), zawsze wybierałoby to samo
— zazwyczaj pierwsze w słowniku. To wprowadziłoby uprzedzenie.

`_random_argmax` rozwiązuje to: znajduje wszystkie ramiona z najwyższą wartością
i losuje z nich jednostajnie. PDF zadania mówi wprost: „ties in the argmax are
broken arbitrarily”.

### 3.4 seed_everything, run_trials, run_trials_regret

[bandits.py:503-557](bandits.py#L503-L557)

```python
TIME_STEPS = 1000
TRIALS_PER_LEARNER = 50
RANDOM_SEED = 42

def seed_everything(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
```

`seed_everything` ustawia seed dla `random` (Python) i `np.random` (NumPy).
Dzięki temu wyniki są **powtarzalne** — odpalisz ten sam kod jutro i dostaniesz
te same liczby.

```python
def run_trials(learner, bandit_factory, time_steps, trials):
    runs = []
    for _ in range(trials):
        bandit = bandit_factory()
        problem = BanditProblem(time_steps=time_steps, bandit=bandit, learner=learner)
        rewards = problem.run()
        runs.append(list(accumulate(rewards)))
    return np.array(runs)
```

`run_trials` — uruchamia pojedynczy algorytm na wielu instancjach problemu
(`trials` razy) i zwraca **skumulowane nagrody** (krok po kroku).
`accumulate([1,0,1,1,0])` daje `[1,1,2,3,3]`. Wynik to macierz
`(trials, time_steps)`.

```python
def run_trials_regret(learner, bandit_factory, time_steps, trials):
    runs = []
    for _ in range(trials):
        bandit = bandit_factory()
        problem = BanditProblem(time_steps=time_steps, bandit=bandit, learner=learner)
        regrets = []
        cumulative = 0.0
        for _ in range(time_steps):
            expected = problem.bandit.expected_rewards()
            mu_star = max(expected.values())
            arm = problem.learner.pick_arm()
            cumulative += mu_star - expected[arm]
            reward = problem.bandit.reward(arm)
            problem.learner.acknowledge_reward(arm, reward)
            regrets.append(cumulative)
        runs.append(regrets)
    return np.array(runs)
```

`run_trials_regret` — to samo, ale zamiast skumulowanej nagrody zbiera
**skumulowany pseudo-regret**:
- `expected` — słownik prawdziwych wartości oczekiwanych ramion (pobrany **przed**
  wyborem akcji, bo w wariancie niestacjonarnym `bandit.reward()` zmienia
  prawdopodobieństwa).
- `mu_star` — najwyższa wartość oczekiwana w tym kroku (oracle).
- `mu_star - expected[arm]` — strata wartości oczekiwanej za wybór tego, a nie
  najlepszego ramienia.

Więcej o regret w sekcji 7.

---

## 4. Środowiska (bandyci)

### 4.1 TopHitBandit — stacjonarny problem podstawowy

[bandits.py:54-75](bandits.py#L54-L75)

```python
POTENTIAL_HITS = {
    "In Praise of Dreams": 0.8,
    "We Built This City": 0.9,
    "April Showers": 0.5,
    "Twenty Four Hours": 0.3,
    "Dirge for November": 0.1,
}

class TopHitBandit(KArmedBandit):
    def __init__(self, potential_hits: dict[str, float]):
        self.potential_hits = potential_hits

    def arms(self) -> list[str]:
        return list(self.potential_hits)

    def reward(self, arm: str) -> float:
        thumb_up_probability = self.potential_hits[arm]
        return 1.0 if random.random() <= thumb_up_probability else 0.0

    def expected_rewards(self) -> dict[str, float]:
        return dict(self.potential_hits)
```

**Co robi `reward()`?** To jest **rzut nieuczciwą monetą**:
`random.random()` zwraca losową liczbę z `[0, 1)` o jednostajnym rozkładzie.
Jeśli ta liczba ≤ p_a, sukces (1). W przeciwnym wypadku porażka (0).
W długiej serii ramię `a` zwróci `1` w ułamku `p_a` przypadków.

**Stacjonarność** — `p_a` są zawsze te same. Nawet po milionie kroków „We Built
This City” wciąż ma p=0.9. To najprostszy wariant, dobry do porównań bazowych.

**`expected_rewards()`** — zwraca prawdziwe `p_a`. To „cheat code” używany tylko
przez `run_trials_regret` do liczenia regretu, **nigdy** przez algorytmy.
Algorytm musi sam się ich nauczyć.

### 4.2 make_random_bernoulli_bandit — losowe instancje

[bandits.py:78-81](bandits.py#L78-L81)

```python
def make_random_bernoulli_bandit(k: int = 5) -> TopHitBandit:
    arm_names = [f"arm_{i}" for i in range(k)]
    probs = {name: random.random() for name in arm_names}
    return TopHitBandit(probs)
```

Generuje nową losową instancję problemu — `k` ramion, każde z `p_a ~ U(0,1)`.
Używane w eksperymencie 2, gdzie chcemy ocenić algorytmy uśredniając po wielu
różnych problemach.

> **Czemu to ważne?** Pojedyncza instancja może faworyzować dany algorytm.
> Np. jeśli najlepsze ramię ma p=0.95, a wszystkie inne p<0.2, to nawet
> głupkowaty greedy szybko ustawi się na tym dobrym. Uśrednianie po losowych
> instancjach daje **bardziej obiektywną ocenę**.

### 4.3 NonStationaryBernoulliBandit — bandyci niestacjonarni

[bandits.py:147-168](bandits.py#L147-L168)

```python
class NonStationaryBernoulliBandit(KArmedBandit):
    def __init__(self, initial_probs: dict[str, float], drift_std: float = 0.01):
        self.probs = dict(initial_probs)
        self.drift_std = drift_std

    def arms(self) -> list[str]:
        return list(self.probs)

    def reward(self, arm: str) -> float:
        r = 1.0 if random.random() <= self.probs[arm] else 0.0
        for a in self.probs:
            self.probs[a] = float(
                np.clip(self.probs[a] + np.random.normal(0.0, self.drift_std), 0.0, 1.0)
            )
        return r

    def expected_rewards(self) -> dict[str, float]:
        return dict(self.probs)
```

Tu jest najciekawszy bit. Po każdym losowaniu nagrody **zmieniamy
prawdopodobieństwa wszystkich ramion**:

```
p_a ← clip(p_a + ε,  0, 1)    gdzie  ε ~ N(0, σ)
```

- `np.random.normal(0, σ)` — losowa wartość z rozkładu normalnego (Gaussa) o
  średniej 0 i odchyleniu standardowym σ. Zwykle to małe liczby (np. ±0.05).
- `np.clip(x, 0, 1)` — przycina do przedziału [0, 1] (prawdopodobieństwo nie
  może być ujemne ani większe od 1).

To jest **random walk** (błądzenie losowe). Z czasem `p_a` powoli się zmieniają.
Jeśli σ = 0.05, to po 100 krokach standardowe odchylenie sumarycznej zmiany to
`0.05 * √100 = 0.5` — czyli rankingi ramion **mogą** się dramatycznie zmienić.

> **Dlaczego to wyzwanie?** Algorytm zachłanny pamięta wszystkie poprzednie
> obserwacje z wagą `1/n`. Po 500 krokach jedna nowa obserwacja ma wpływ
> 1/500 — algorytm jest zbyt wolny w reagowaniu na zmiany. Rozwiązanie:
> stałe `α` zamiast `1/n` (sekcja 5.4).

### 4.4 PlaylistBandit — bonusowy problem playlist

[bandits.py:84-144](bandits.py#L84-L144)

```python
class PlaylistBandit(KArmedBandit):
    def __init__(self, n_songs=50, n_playlists=200, playlist_length=10, song_probs=None):
        self.n_songs = n_songs
        self.playlist_length = playlist_length
        if song_probs is None:
            song_probs = [random.random() for _ in range(n_songs)]
        self.song_probs = list(song_probs)
        self.playlists = [
            random.sample(range(n_songs), playlist_length) for _ in range(n_playlists)
        ]
```

W konstruktorze:
- Generujemy `n_songs` utworów, każdy z losowym `p_i`.
- Tworzymy `n_playlists` playlist. Każda playlista to lista 10 utworów wybranych
  bez powtórzeń z puli wszystkich utworów. **Ten sam utwór może pojawiać się
  w wielu playlistach** — tu kryje się cała sztuczka problemu.

```python
    def reward(self, arm: str) -> float:
        playlist = self.playlists[self._index(arm)]
        count = 0
        for song_idx in playlist:
            if random.random() <= self.song_probs[song_idx]:
                count += 1
            else:
                break
        return float(count)
```

**Mechanika nagrody (kaskadowy feedback):**
- Idziemy po utworach playlisty po kolei.
- Każdy utwór sukces lub porażka (jak rzut monetą o p = `song_probs[song_idx]`).
- Pierwszy utwór, który nie wyjdzie → słuchacz **porzuca całą playlistę**
  (`break`).
- Nagroda = liczba utworów wysłuchanych do końca **przed** porzuceniem.

```python
    def expected_rewards(self) -> dict[str, float]:
        out = {}
        for i, playlist in enumerate(self.playlists):
            cumulative = 1.0
            expected = 0.0
            for song_idx in playlist:
                cumulative *= self.song_probs[song_idx]
                expected += cumulative
            out[f"playlist_{i}"] = expected
        return out
```

**Wartość oczekiwana playlisty.** Niech `p_1, p_2, ..., p_L` to
prawdopodobieństwa kolejnych utworów. Wartość oczekiwana liczby przesłuchanych:

```
E[reward] = p_1 + p_1·p_2 + p_1·p_2·p_3 + ... + p_1·p_2·...·p_L
```

Skąd ten wzór? Liczba przesłuchanych = liczba utworów `i`, dla których
*wszystkie* utwory `1..i` były sukcesem. Więc to jest:

```
E[reward] = Σ_{i=1..L} P(pierwsze i utworów to sukces)
         = Σ_{i=1..L} ∏_{j=1..i} p_j
```

W kodzie `cumulative` to właśnie iloczyn skumulowany `p_1 · p_2 · ... · p_i`.

---

## 5. Algorytmy (uczniowie)

### 5.1 RandomLearner — baseline

[bandits.py:171-184](bandits.py#L171-L184)

```python
class RandomLearner(BanditLearner):
    def __init__(self):
        self.name = "Random"
        self.color = "black"
        self.arms: list[str] = []

    def reset(self, arms, time_steps):
        self.arms = arms

    def pick_arm(self) -> str:
        return random.choice(self.arms)

    def acknowledge_reward(self, arm, reward) -> None:
        pass
```

Najprostszy z możliwych. Wybiera ramię losowo, ignoruje feedback. Służy jako
punkt odniesienia — każdy „inteligentny” algorytm powinien być od niego lepszy.

Wartość oczekiwana nagrody Randoma to `(1/k) Σ p_a` — średnia z prawdopodobieństw.

### 5.2 ExploreThenCommitLearner — najprostsza eksploracja

[bandits.py:207-221](bandits.py#L207-L221)

```python
class ExploreThenCommitLearner(BaseValueLearner):
    def __init__(self, m: int):
        self.m = m
        self.name = f"Explore-Then-Commit (m={m})"
        self.color = "tab:blue"

    def reset(self, arms, time_steps):
        super().reset(arms, time_steps)
        self.exploration_steps = self.m * len(arms)

    def pick_arm(self) -> str:
        if self.t < self.exploration_steps:
            arm_index = self.t % len(self.arms)
            return self.arms[arm_index]
        return self._random_argmax(self.values)
```

Algorytm 1 z PDF. Strategia:
1. **Faza eksploracji** (kroki 0 do `mk - 1`): ciągnij ramiona po kolei
   round-robin, każde dokładnie `m` razy.
2. **Faza eksploatacji** (od kroku `mk`): wybierz ramię z najwyższą średnią
   nagrodą i ciągnij je już zawsze.

`self.t % len(self.arms)` daje indeks ramienia w cyklu `0,1,2,...,k-1,0,1,...`.

**Trade-off parametru `m`:**
- Małe `m` → mało wiedzy → ryzyko, że wybierzesz złe ramię na całą resztę
  eksperymentu.
- Duże `m` → tracisz dużo kroków na eksplorację i mało zostaje na zbieranie
  zysków.

Z eksperymentu 1: optimum było wokół `m=5`.

### 5.3 GreedyLearner — wariant zachłanny

[bandits.py:224-243](bandits.py#L224-L243)

```python
class GreedyLearner(BaseValueLearner):
    def __init__(self, epsilon: float, initial_value: float = 0.0):
        self.epsilon = epsilon
        self.initial_value = initial_value
        self.name = f"Greedy eps={epsilon}, q0={initial_value}"
        # ...

    def reset(self, arms, time_steps):
        super().reset(arms, time_steps)
        self.values = {arm: self.initial_value for arm in arms}

    def pick_arm(self) -> str:
        if random.random() < self.epsilon:
            return random.choice(self.arms)
        return self._random_argmax(self.values)
```

To w jednej klasie **trzy warianty**:

#### Wariant A — czysty greedy (`ε=0`, `q₀=0`)

`pick_arm()` zawsze zwraca ramię z najwyższym `values`. Na początku wszystkie
są 0 → losuje pierwsze. Dostaje nagrodę, aktualizuje `values[wybrane ramię]` do
średniej dotychczasowych nagród.

**Problem:** jeśli pierwszy strzał na dobre ramię dał akurat 0, algorytm
oceni je jako gorsze od ramion, których jeszcze nie próbował (te mają wciąż 0).
Może już nigdy do niego nie wrócić, jeśli inne ramię szybko zwróci 1.
Stąd ogromna wariancja w eksperymencie 0.

#### Wariant B — ε-greedy (`ε>0`)

```python
if random.random() < self.epsilon:
    return random.choice(self.arms)
return self._random_argmax(self.values)
```

Z prawdopodobieństwem ε wybiera **losowe ramię** (eksploracja), w pozostałych
przypadkach robi to, co czysty greedy. Gwarantuje, że każde ramię będzie
ciągnięte nieskończenie wiele razy w długim biegu.

**Trade-off ε:**
- Małe ε → mało eksploracji, ryzyko zatrzasku.
- Duże ε → za często losowe wybory zamiast wykorzystywania wiedzy.

#### Wariant C — optymistyczna inicjalizacja (`q₀ > 0`)

W `reset()` widać:
```python
self.values = {arm: self.initial_value for arm in arms}
```

Zamiast startować z `Q(a) = 0`, startujemy z `Q(a) = q₀ = 1.0` (lub większe).
Każde ramię na początku wygląda jak super-dobre.

**Co się dzieje?** Pierwsze ciągnięcie jakiegoś ramienia dostaje nagrodę
najwyżej 1. Wzór `Q ← Q + (R - Q)/n` daje:
`Q ← 1.0 + (1 - 1.0) = 1.0` (jeśli sukces) albo `Q ← 1.0 + (0 - 1.0) = 0.0` (porażka).

Po pierwszym ciągnięciu wartość spada do prawdziwej średniej, więc inne ramiona
(które wciąż mają `q₀ = 1.0`) wyglądają lepiej. Algorytm „przechodzi po wszystkich
po kolei” — bez jawnego mechanizmu eksploracji.

**Zaleta:** zero parametrów losujących. Eksploracja deterministyczna na początku.
**Wada:** działa tylko w stacjonarnych środowiskach. W niestacjonarnym `q₀`
„zużywa się” raz i nie pomaga ponownie.

### 5.4 ExpAvgGreedyLearner — wariant na niestacjonarnych

[bandits.py:246-265](bandits.py#L246-L265)

```python
class ExpAvgGreedyLearner(BaseValueLearner):
    def __init__(self, alpha: float, epsilon: float = 0.1):
        self.alpha = alpha
        self.epsilon = epsilon
        self.name = f"ExpAvgGreedy alpha={alpha}, eps={epsilon}"
        self.color = "tab:cyan"

    def pick_arm(self) -> str:
        if random.random() < self.epsilon:
            return random.choice(self.arms)
        return self._random_argmax(self.values)

    def acknowledge_reward(self, arm, reward) -> None:
        self.counts[arm] += 1
        self.values[arm] += self.alpha * (reward - self.values[arm])
        self.t += 1
```

Identyczny jak `GreedyLearner` — z **jedną kluczową różnicą** w
`acknowledge_reward()`:

```python
self.values[arm] += self.alpha * (reward - self.values[arm])
```

Zamiast `(reward - values[arm]) / n` mamy `α * (reward - values[arm])` ze stałym `α`.

#### Dlaczego to się nazywa „wykładnicza średnia ważona”?

Rozwińmy iteracyjnie:
```
Q_n = Q_{n-1} + α(R_n - Q_{n-1})
    = (1-α)·Q_{n-1} + α·R_n
    = (1-α)·[(1-α)·Q_{n-2} + α·R_{n-1}] + α·R_n
    = (1-α)²·Q_{n-2} + α(1-α)·R_{n-1} + α·R_n
    = ...
    = (1-α)ⁿ·Q_0 + Σ_{i=1..n} α·(1-α)^(n-i)·R_i
```

Każda nagroda `R_i` ma wagę `α·(1-α)^(n-i)`. Im starsza nagroda, tym mniejsza
waga (bo `(1-α) < 1`, więc rośnie potęga w dół).

> **Intuicja:** algorytm „zapomina” stare obserwacje **wykładniczo**. To dlatego
> nazywa się exponential weighted moving average. Im większe α, tym szybsze
> zapominanie.

**Dla porównania:** klasyczna średnia daje każdej obserwacji wagę `1/n` —
wszystkie tak samo ważne, niezależnie od tego, czy są świeże, czy z czasów
prehistorii. Stąd jej problem w niestacjonarnych środowiskach.

### 5.5 UCB1Learner — Upper Confidence Bound

[bandits.py:268-286](bandits.py#L268-L286)

```python
class UCB1Learner(BaseValueLearner):
    def __init__(self, c: float):
        self.c = c
        self.name = f"UCB1 c={c}"
        self.color = "tab:green"

    def pick_arm(self) -> str:
        untried = [arm for arm in self.arms if self.counts[arm] == 0]
        if untried:
            return random.choice(untried)

        total_pulls = sum(self.counts.values())
        scores = {}
        for arm in self.arms:
            bonus = self.c * np.sqrt(np.log(total_pulls) / self.counts[arm])
            scores[arm] = self.values[arm] + bonus
        return self._random_argmax(scores)
```

Kluczowy wzór:

```
score(a) = Q(a) + c · √(ln(t) / N(a))
            ↑          ↑
        estymata    bonus eksploracji
```

#### Trzy części wzoru:

1. **`Q(a)`** — moja aktualna estymata średniej nagrody. To **eksploatacja**.
2. **`c`** — parametr regulujący siłę eksploracji.
3. **`√(ln(t) / N(a))`** — bonus za niepewność. Im rzadziej ciągnąłem ramię `a`,
   tym większy bonus.

#### Dlaczego akurat `√(ln(t) / N(a))`?

To bonus pochodzi z **nierówności Hoeffdinga**, która mówi (w skrócie):

> Jeśli pociągnąłem ramię `n` razy, to z dużym prawdopodobieństwem prawdziwa
> średnia `μ` leży w przedziale `[Q − √(ln(...)/n), Q + √(ln(...)/n)]`.

Czyli `Q + √(ln(t)/N)` to **górna granica wiarygodnego przedziału** dla `μ`.
Stąd nazwa „Upper Confidence Bound”.

UCB jest „optymistyczny w obliczu niepewności”: nie wybiera ramienia o
najwyższej *średniej*, tylko o najwyższym *możliwym do uwierzenia*.
Dzięki temu rzadko-próbowane ramiona dostają szansę.

#### Dynamika `√(ln(t) / N(a))`

- `ln(t)` rośnie z czasem (wolno — logarytm). Bonus rośnie dla *wszystkich* ramion.
- `1/√N(a)` maleje, gdy ciągniesz `a`. Im więcej obserwacji, tym mniejsza niepewność.

W rezultacie bonus zachęca do eksploracji rzadkich ramion, ale w miarę zbierania
obserwacji robi się coraz mniej istotny — i wzór sprowadza się do greedy.

#### Specjalny przypadek

```python
untried = [arm for arm in self.arms if self.counts[arm] == 0]
if untried:
    return random.choice(untried)
```

Jeśli `N(a) = 0`, to we wzorze byłoby dzielenie przez zero. Dlatego najpierw
ciągniemy każde ramię chociaż raz.

### 5.6 GradientBanditLearner — algorytm gradientowy

[bandits.py:289-335](bandits.py#L289-L335)

```python
class GradientBanditLearner(BanditLearner):
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.name = f"Gradient alpha={alpha}"
        self.color = "tab:red"

    def reset(self, arms, time_steps):
        self.arms = arms
        self.time_steps = time_steps
        self.t = 0
        self.preferences = {arm: 0.0 for arm in arms}
        self.avg_reward = 0.0
        self.last_probabilities = {arm: 1.0 / len(arms) for arm in arms}
```

Tu **nie pamiętamy estymat wartości** ramion. Pamiętamy **preferencje** `H(a)`.
Liczbowo to dowolne wartości rzeczywiste — same w sobie nic nie znaczą.
Sens dopiero pojawia się przy zamianie na prawdopodobieństwa.

#### Softmax — zamiana preferencji na prawdopodobieństwa

```python
    def _softmax_probabilities(self):
        pref_array = np.array([self.preferences[arm] for arm in self.arms])
        pref_array = pref_array - np.max(pref_array)
        exp_values = np.exp(pref_array)
        probs = exp_values / np.sum(exp_values)
        return {arm: prob for arm, prob in zip(self.arms, probs)}
```

Wzór:

```
π(a) = exp(H(a)) / Σ_b exp(H(b))
```

**Co to robi?** Zamienia wektor liczb rzeczywistych na rozkład prawdopodobieństwa.

- `exp(x)` jest zawsze dodatnie i rośnie szybko.
- Dzielenie przez sumę zapewnia, że suma prawdopodobieństw = 1.
- Im większe `H(a)` w stosunku do innych, tym większe `π(a)`.

**Mała sztuczka numeryczna:** `pref_array - np.max(pref_array)` przesuwa
wszystkie preferencje tak, by największa była zerem. To nie zmienia wyniku
matematycznie (bo `exp(x-c)/Σ exp(y-c) = exp(x)/Σ exp(y)`), ale chroni przed
przepełnieniem `exp` dla dużych wartości.

#### Wybór ramienia

```python
    def pick_arm(self) -> str:
        probabilities = self._softmax_probabilities()
        self.last_probabilities = probabilities
        probs_array = np.array([probabilities[arm] for arm in self.arms])
        chosen_index = np.random.choice(len(self.arms), p=probs_array)
        return self.arms[chosen_index]
```

Losuje ramię **zgodnie z rozkładem π**. Zapamiętuje rozkład, bo będzie
potrzebny do aktualizacji.

#### Aktualizacja preferencji

```python
    def acknowledge_reward(self, arm, reward) -> None:
        self.t += 1
        baseline = self.avg_reward
        self.avg_reward += (reward - self.avg_reward) / self.t
        advantage = reward - baseline

        for candidate_arm in self.arms:
            if candidate_arm == arm:
                self.preferences[candidate_arm] += (
                    self.alpha * advantage * (1.0 - self.last_probabilities[candidate_arm])
                )
            else:
                self.preferences[candidate_arm] -= (
                    self.alpha * advantage * (self.last_probabilities[candidate_arm])
                )
```

Wzory (Sutton & Barto):

```
H(A_t) ← H(A_t) + α · (R_t − R̄_t) · (1 − π(A_t))             # dla wybranego ramienia
H(a)   ← H(a)   − α · (R_t − R̄_t) · π(a)             dla a≠A_t   # dla pozostałych
```

#### Co to znaczy intuicyjnie?

- **`R_t − R̄_t` to advantage** — czy ta nagroda była lepsza niż średnia
  dotychczasowa.
- **Jeśli advantage > 0** (nagroda lepsza niż średnia): zwiększ preferencję
  wybranego ramienia, zmniejsz preferencje pozostałych. Czyli „bardziej tu
  wracaj”.
- **Jeśli advantage < 0** (nagroda gorsza niż średnia): zmniejsz preferencję
  wybranego, zwiększ pozostałe. „Mniej tu wracaj”.

#### Po co `(1 − π(A_t))` i `π(a)`?

To pochodzi z **wyprowadzenia gradientowego**. Aktualizacja jest gradientem
oczekiwanej nagrody względem preferencji. Dla nas wystarczy intuicja:
- Ramiona, których preferencja jest *już* wysoka (`π(a)` blisko 1), mają
  mniejszą zmianę — nie ma sensu pchać ich jeszcze wyżej.
- Ramiona z niską preferencją mogą szybko skoczyć w górę.

#### Po co baseline `R̄_t`?

Bez baseline algorytm aktualizowałby się przy *każdej* dodatniej nagrodzie,
co prowadziłoby do dużej wariancji. Baseline (średnia z dotychczasowych nagród)
powoduje, że aktualizacja jest dodatnia tylko, gdy ramię było *lepsze niż
średnia*, a nie tylko *dodatnie*. Mniej szumu.

### 5.7 ThompsonSamplingLearner — próbkowanie Thompsona

[bandits.py:338-362](bandits.py#L338-L362)

```python
class ThompsonSamplingLearner(BanditLearner):
    def __init__(self):
        self.name = "Thompson Sampling"
        self.color = "tab:purple"

    def reset(self, arms, time_steps):
        self.arms = arms
        self.time_steps = time_steps
        self.alpha_params = {arm: 1.0 for arm in arms}
        self.beta_params = {arm: 1.0 for arm in arms}

    def pick_arm(self) -> str:
        sampled_scores = {
            arm: np.random.beta(self.alpha_params[arm], self.beta_params[arm])
            for arm in self.arms
        }
        best_value = max(sampled_scores.values())
        best_arms = [arm for arm, value in sampled_scores.items() if value == best_value]
        return random.choice(best_arms)

    def acknowledge_reward(self, arm, reward) -> None:
        self.alpha_params[arm] += reward
        self.beta_params[arm] += 1.0 - reward
```

To algorytm z innej rodziny — **bayesowskiej**. Idea: dla każdego ramienia
utrzymuj **rozkład prawdopodobieństwa** opisujący Twoje *przekonanie* o tym,
ile wynosi prawdziwe `p_a`.

#### Rozkład Beta — tłumaczenie krok po kroku

Rozkład Beta(α, β) to rozkład prawdopodobieństwa **na przedziale [0, 1]**.
Idealny do modelowania prawdopodobieństw (które same z definicji są w [0,1]).

**Intuicja parametrów:**
- `α` = (liczba sukcesów) + 1
- `β` = (liczba porażek) + 1

Średnia rozkładu: `α / (α + β)`.

**Przykłady:**
- Beta(1, 1) — rozkład jednostajny na [0, 1]. „Nie wiem nic, każde p jest tak samo prawdopodobne”.
- Beta(2, 1) — jeden sukces, brak porażek. Średnia = 2/3. Rozkład pochylony w
  prawo, ale jeszcze szeroki.
- Beta(50, 50) — 49 sukcesów, 49 porażek. Średnia = 0.5. Rozkład wąski wokół 0.5.
- Beta(80, 20) — 79 sukcesów, 19 porażek. Średnia = 0.8. Wąski rozkład wokół 0.8.

> **Kluczowa obserwacja:** im więcej obserwacji, tym **węższy** rozkład.
> To dokładnie modeluje rosnącą pewność.

#### Po co prior Beta(1,1)?

W `reset()`:
```python
self.alpha_params = {arm: 1.0 for arm in arms}
self.beta_params = {arm: 1.0 for arm in arms}
```

To **prior** (przekonanie a priori). Beta(1,1) = jednostajny — „o każdym ramieniu
zakładam, że jego p może być dowolne z [0,1] z równym prawdopodobieństwem”.

#### Update — sprzężoność

W `acknowledge_reward`:
```python
self.alpha_params[arm] += reward       # +1 jeśli sukces, +0 jeśli porażka
self.beta_params[arm] += 1.0 - reward  # +0 jeśli sukces, +1 jeśli porażka
```

To jest **magia matematyczna** zwana **conjugacy** (sprzężoność).

> **Twierdzenie:** jeśli prior to Beta(α, β), a obserwacja to wynik
> Bernoulli(p), to posterior (przekonanie po obserwacji) jest też Beta:
> - Po sukcesie: Beta(α+1, β)
> - Po porażce: Beta(α, β+1)

Dzięki temu nie musimy używać żadnych skomplikowanych metod aproksymacyjnych
typu MCMC. Wystarczy zwiększyć licznik.

#### Algorytm 4 z PDF

```
1. for t = 1, 2, ... do
2.     # sample model:
3.     Sample θ̂_k ~ Beta(α_k, β_k) dla każdego k
4.
5.     # select and apply action:
6.     A_t ← argmax_k θ̂_k
7.     Apply A_t and observe r_t
8.
9.     # update distribution:
10.    (α_{A_t}, β_{A_t}) ← (α_{A_t} + r_t, β_{A_t} + 1 − r_t)
11. end for
```

W kodzie linijka 6 to:
```python
sampled_scores = {arm: np.random.beta(α[arm], β[arm]) for arm in self.arms}
return random.choice([arm for arm, v in sampled_scores.items() if v == max(...)])
```

#### Dlaczego to działa?

To trzeba zrozumieć jako **dwie rzeczy jednocześnie**:

1. **Eksploracja** — gdy o ramieniu wiem mało, jego rozkład Beta jest szeroki.
   Czasem wylosuję wysokie θ̂, a wtedy pociągnę to ramię i zdobędę informację.
2. **Eksploatacja** — gdy o ramieniu wiem już dużo, jego rozkład jest wąski
   wokół prawdziwego `p_a`. Najlepsze ramię będzie systematycznie miało
   najwyższe próbki.

To „losowanie z posteriora” daje **probabilistycznie zoptymalizowany balans**
między eksploracją a eksploatacją — bez parametrów do strojenia.

> **Ciekawostka:** Thompson Sampling jest w teorii optymalny (lub bliski
> optymalnemu) dla wielu klas problemów. W praktyce konkuruje na równi z UCB1
> i jest zwykle prostszy do zaimplementowania.

---

## 6. Algorytmy do problemu playlistowego

### 6.1 BasePlaylistAwareLearner — wspólna baza

[bandits.py:365-454](bandits.py#L365-L454)

```python
class BasePlaylistAwareLearner(BanditLearner):
    def __init__(self, playlist_compositions, initial_song_value=0.5):
        self.playlist_compositions = {
            arm: list(songs) for arm, songs in playlist_compositions.items()
        }
        self.initial_song_value = initial_song_value
        self.song_ids = sorted(
            {song for songs in self.playlist_compositions.values() for song in songs}
        )
```

**Kluczowa idea:** zamiast utrzymywać estymaty per playlista (200 ramion),
utrzymujemy estymaty per **utwór** (50 utworów). Każdy utwór ma swoje
`song_count` (ile razy został przetestowany) i `song_value` (estymata `p_i`).

`playlist_compositions` to mapa „nazwa playlisty → lista indeksów utworów”.
Z niej wynika cała struktura zadania.

#### `reset()`

```python
    def reset(self, arms, time_steps):
        # ... walidacja ...
        self.song_to_index = {song: i for i, song in enumerate(self.song_ids)}
        self.playlist_song_indices = np.array(
            [
                [self.song_to_index[song] for song in self.playlist_compositions[arm]]
                for arm in arms
            ],
            dtype=int,
        )
        self.song_count_array = np.zeros(len(self.song_ids), dtype=float)
        self.song_value_array = np.full(
            len(self.song_ids), self.initial_song_value, dtype=float
        )
```

Buduje:
- `song_to_index` — mapa „id utworu → indeks w wektorze”.
- `playlist_song_indices` — macierz `(n_playlists, playlist_length)` z indeksami
  utworów dla każdej playlisty. To pozwala szybko liczyć score'y wektorowo.
- `song_value_array` — wektor estymat `p_i` (start = 0.5, czyli „nie wiem”).

#### Liczenie wartości oczekiwanej playlisty (wektorowo)

```python
    def _playlist_scores_from_probabilities(self, song_probabilities):
        playlist_probabilities = song_probabilities[self.playlist_song_indices]
        survival_probabilities = np.cumprod(playlist_probabilities, axis=1)
        return np.sum(survival_probabilities, axis=1)
```

Krok po kroku, dla pojedynczej playlisty z prawdopodobieństwami `[p_1, p_2, ..., p_L]`:
- `cumprod` → `[p_1, p_1·p_2, p_1·p_2·p_3, ..., p_1·...·p_L]` (prawdopodobieństwa
  „przetrwania” do `i`-tego utworu).
- `sum` → `p_1 + p_1·p_2 + ... + p_1·...·p_L` — wartość oczekiwana playlisty.

Ten sam wzór, co w `PlaylistBandit.expected_rewards()`, tylko teraz używamy
*estymowanych* prawdopodobieństw zamiast prawdziwych.

`np.cumprod(..., axis=1)` robi to dla wszystkich playlist naraz w jednym
zawołaniu numpy — o rzędy wielkości szybciej niż w pętli Pythona.

#### Aktualizacja po feedbacku

```python
    def acknowledge_reward(self, arm, reward) -> None:
        playlist = self.playlist_compositions[arm]
        listened_count = min(int(reward), len(playlist))

        for song in playlist[:listened_count]:
            self._update_song(song, 1.0)

        if listened_count < len(playlist):
            self._update_song(playlist[listened_count], 0.0)

        self.t += 1
```

To **najważniejsza linijka logiczna** w playlist-aware:
- Słuchacz wysłuchał `r` utworów → pierwsze `r` utworów to **sukces** (`update_song(song, 1.0)`).
- Jeśli `r < długość_playlisty`, to `r+1` utwór był **porażką** (`update_song(song, 0.0)`).
- Jeśli `r = długość_playlisty`, słuchacz dotarł do końca → nie ma porażki do
  zarejestrowania.

To działa jak **„rozkładanie nagrody na pojedyncze utwory”**. Gdyby ten sam
utwór znalazł się w innej playliście, używałbym tej samej zaktualizowanej
estymaty. To sprytniejsze niż patrzenie na każdą playlistę z osobna.

```python
    def _update_song(self, song, outcome):
        idx = self.song_to_index[song]
        self.song_count_array[idx] += 1.0
        n = self.song_count_array[idx]
        self.song_value_array[idx] += (outcome - self.song_value_array[idx]) / n
```

Klasyczna średnia inkrementalna — taka jak w `BaseValueLearner`, tylko na
poziomie utworów.

### 6.2 PlaylistEpsilonGreedyLearner

[bandits.py:457-474](bandits.py#L457-L474)

```python
class PlaylistEpsilonGreedyLearner(BasePlaylistAwareLearner):
    def __init__(self, playlist_compositions, epsilon=0.1, initial_song_value=0.5):
        super().__init__(playlist_compositions, initial_song_value)
        self.epsilon = epsilon
        self.name = f"Playlist eps-greedy eps={epsilon}"
        self.color = "tab:pink"

    def pick_arm(self) -> str:
        if random.random() < self.epsilon:
            return random.choice(self.arms)
        scores = self._playlist_scores_from_probabilities(self.song_value_array)
        return self._random_argmax_array(scores)
```

Strategia ε-greedy zastosowana na poziomie playlist:
- Z prawdopodobieństwem ε wybierz losową playlistę.
- W pozostałych przypadkach wybierz playlistę o najwyższej **estymowanej wartości
  oczekiwanej** (liczonej z aktualnych estymat utworów).

### 6.3 PlaylistUCBLearner

[bandits.py:477-500](bandits.py#L477-L500)

```python
class PlaylistUCBLearner(BasePlaylistAwareLearner):
    def __init__(self, playlist_compositions, c=1.0, initial_song_value=0.5):
        super().__init__(playlist_compositions, initial_song_value)
        self.c = c
        # ...

    def _optimistic_song_probabilities(self):
        probabilities = np.ones_like(self.song_value_array)
        tried = self.song_count_array > 0
        bonuses = self.c * np.sqrt(np.log(self.t + 1.0) / self.song_count_array[tried])
        probabilities[tried] = np.minimum(1.0, self.song_value_array[tried] + bonuses)
        return probabilities

    def pick_arm(self) -> str:
        scores = self._playlist_scores_from_probabilities(
            self._optimistic_song_probabilities()
        )
        return self._random_argmax_array(scores)
```

UCB zastosowany **na poziomie utworów**:
1. Dla każdego utworu liczymy „optymistyczną” estymatę: `p̂_i + c·√(ln(t)/N_i)`,
   przyciętą do 1.
2. Utwory niewypróbowane dostają `p_i = 1.0` (super-optymistyczne).
3. Z tych optymistycznych prawdopodobieństw liczymy wartość oczekiwaną każdej
   playlisty (`_playlist_scores_from_probabilities`).
4. Wybieramy playlistę o najwyższej wartości oczekiwanej.

To bardzo dobrze działa, bo:
- Niewypróbowane utwory są pchane do przodu (eksploracja).
- Im playlista zawiera więcej dobrze poznanych dobrych utworów, tym wyższy jej score.
- Im więcej obserwacji, tym mniejszy bonus → algorytm konwerguje do zachłannego.

To właśnie ten algorytm w eksperymencie 4 wygrywa o rząd wielkości.

---

## 7. Metryki: nagroda i regret

### 7.1 Skumulowana nagroda

Najprostsza metryka: `Σ_t R_t` po t = 1, ..., T. Ile w sumie zarobił algorytm.

Łatwa do interpretacji, ale ma wady:
- **Niemożliwa do porównania między instancjami** — instancja z μ*=0.95 da
  zawsze wyższą nagrodę niż instancja z μ*=0.4, niezależnie od algorytmu.
- **Brak punktu odniesienia** — czy 800 to dobrze? Zależy od T i μ*.

### 7.2 Regret

Definicja:
```
R(T) = T · μ* − E[Σ_t R_t]
```

Gdzie `μ* = max_a μ(a)` to wartość najlepszego ramienia.

**Co to znaczy?** Ile **stracił** algorytm w stosunku do idealnej strategii,
która zawsze wybierała najlepsze ramię.
- Jeśli `R(T) = 0` → algorytm jest doskonały.
- Jeśli `R(T) = T · (μ* − μ_avg)` → algorytm jest jak Random.

**Dlaczego to lepsze?**
- Nie zależy od skali nagród (instancja z trudnymi p też może mieć regret 17).
- Można porównywać między różnymi problemami.

### 7.3 Pseudo-regret vs realized regret

W kodzie używamy **pseudo-regret**:

```
R_t = Σ_{s≤t} (μ* − μ(A_s))
```

To jest oczekiwana strata, używamy *prawdziwej wartości oczekiwanej* wybranego
ramienia, a nie *zrealizowanej* nagrody.

**Realized regret** byłby: `R_t = t·μ* − Σ R_s`. Ale `Σ R_s` ma dużą wariancję
z powodu losowości samego losowania nagrody (nawet najlepsze ramię z p=0.9
zwróci czasem 0).

> **Pseudo-regret jest gładszy.** Eliminuje szum samego losowania nagrody i
> pokazuje czysto, jak dobrze algorytm wybierał akcje.

### 7.4 Niestacjonarny regret

W eksperymencie 3 prawdopodobieństwa zmieniają się. W każdym kroku
`μ_s* = max_a μ_s(a)` jest inne. Pseudo-regret bierze `μ_s*` *właściwe dla
danego kroku*. Stąd w `run_trials_regret`:

```python
expected = problem.bandit.expected_rewards()  # AKTUALNE μ
mu_star = max(expected.values())
arm = problem.learner.pick_arm()
cumulative += mu_star - expected[arm]
```

Wywołanie `expected_rewards()` jest **przed** `bandit.reward()`, bo `reward`
aktualizuje prawdopodobieństwa. Dzięki temu używamy μ z momentu, w którym
rzeczywiście podejmowana jest decyzja.

---

## 8. Eksperymenty — co się tam dzieje

Każdy eksperyment ma docstring na początku pliku. Tu krótkie podsumowanie
+ co konkretnie kod robi.

### Eksperyment 0 — [`experiment_0_baseline.py`](experiment_0_baseline.py)

Stacjonarny `TopHitBandit`. Wszystkie algorytmy ze sztywnymi parametrami.
Mierzy skumulowaną nagrodę uśrednioną po 50 próbach. Rysuje krzywe + tabela
końcowych wartości.

### Eksperyment 1 — [`experiment_1_parametric.py`](experiment_1_parametric.py)

Studium parametryczne: dla każdego algorytmu z parametrami, sweep po wartościach
parametru. Funkcja `sweep` uruchamia `run_trials` dla każdej wartości i bierze
końcową nagrodę. Każdy panel wykresu pokazuje, jak nagroda zależy od jednego
parametru (m, ε, q₀, c, α).

### Eksperyment 2 — [`experiment_2_regret.py`](experiment_2_regret.py)

Każda z 200 prób ma nową losową instancję (`make_random_bernoulli_bandit`).
Mierzymy regret. Dwa subploty: skala liniowa (pokazuje, jak dramatycznie zły
jest Random) i skala log-log (rozróżnia algorytmy o niskim regrecie).

### Eksperyment 3 — [`experiment_3_nonstationary.py`](experiment_3_nonstationary.py)

`NonStationaryBernoulliBandit` z σ=0.05. Dwa scenariusze:
- A) różnorodne ramiona — najlepsze pozostaje najlepsze nawet po dryfie,
- B) symetryczne ramiona (wszystkie p=0.5) — dryf łatwo zmienia ranking.

`ExpAvgGreedy` z dwoma α (0.05 i 0.2) jako kandydat na najlepszy w niestacjonarnym.

### Eksperyment 4 — [`experiment_4_playlist.py`](experiment_4_playlist.py)

Bonus playlistowy. 50 utworów, 200 playlist. Porównanie:
- Klasyczne algorytmy traktujące każdą playlistę jak ramię (Random, ε-greedy, UCB1).
- Playlist-aware (`PlaylistEpsilonGreedyLearner`, `PlaylistUCBLearner`).

Funkcja `run_playlist_regret` obsługuje to, że każda próba ma własną losową
instancję problemu (różne playlisty i różne `song_probs`).

---

## 9. Słowniczek pojęć matematycznych

### `argmax_x f(x)`
„To `x`, dla którego `f(x)` jest największe”. Np. `argmax_a Q(a)` = ramię o
najwyższej estymacie wartości.

### Wartość oczekiwana `E[X]`
Średnia, jakiej spodziewasz się w długiej serii prób. Dla rzutu monetą o p=0.7:
`E[X] = 0.7 · 1 + 0.3 · 0 = 0.7`. Dla zmiennej z rozkładu Bernoulli(p) wartość
oczekiwana to po prostu `p`.

### Rozkład Bernoulliego(p)
Jedyne możliwe wyniki: 0 lub 1. Prawdopodobieństwo wyniku 1 to `p`. To rzut
nieuczciwą monetą. U nas każde słuchanie utworu to taki rzut.

### Rozkład normalny `N(μ, σ)`
„Krzywa dzwonowa Gaussa”. Środek (najbardziej prawdopodobna wartość) to `μ`,
„szerokość” (typowy rozrzut) to `σ`. W kodzie używamy go do losowych
przesunięć w random walk.

### Rozkład Beta(α, β)
Rozkład na [0, 1] z parametrami α, β > 0. Idealny do modelowania
prawdopodobieństw. Średnia: α/(α+β). Im większe α+β, tym węższy.

### Softmax
Wzór `π(a) = exp(H(a)) / Σ_b exp(H(b))`. Zamienia dowolne liczby rzeczywiste na
prawdopodobieństwa, które sumują się do 1.

### Random walk (błądzenie losowe)
Sekwencja `x_0, x_1, x_2, ...` taka, że każde `x_{t+1} = x_t + ε_t`, gdzie
`ε_t` to mały losowy szok. Po dłuższym czasie `x_t` może oddalić się daleko
od `x_0`.

### Logarytm `ln(x)` (logarytm naturalny)
Funkcja rosnąca, ale **bardzo wolno**. `ln(10) ≈ 2.3`, `ln(1000) ≈ 6.9`.
Zwykła „wskazówka”, że ile trzeba dłubać, żeby dostać jakiś wzrost.

### Pierwiastek `√x`
Też funkcja rosnąca, ale wolniej niż liniowa. `√100 = 10`, `√10000 = 100`.

### `cumsum`, `cumprod`
- `cumsum([1, 2, 3])` = `[1, 3, 6]` — sumy częściowe.
- `cumprod([2, 3, 4])` = `[2, 6, 24]` — iloczyny częściowe.

### Posterior i prior (bayesowsko)
- **Prior** — Twoje przekonanie o czymś **przed** zobaczeniem danych.
- **Posterior** — Twoje przekonanie **po** zobaczeniu danych.
W Thompson Samplingu prior to Beta(1,1), a posterior to Beta(α + sukcesy, β + porażki).

### Conjugate prior (sprzężoność)
Para rozkładów (prior, likelihood) taka, że posterior ma tę samą rodzinę co
prior. Beta i Bernoulli są sprzężone — dlatego update to tylko zwiększanie
liczników.

### Pseudo-regret
Strata wartości oczekiwanej. Liczy `μ* − μ(wybrane)` zamiast `μ* − R_t`. Mniej
szumu niż regret zrealizowany.
