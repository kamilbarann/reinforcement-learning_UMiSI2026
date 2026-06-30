# Lab 2 — pełne wytłumaczenie: off-policy n-step SARSA

Ten dokument tłumaczy **dokładnie**, co się dzieje w Labie 2: koncepcje (czym
różni się to zadanie od bandytów z Laba 1), środowisko, sam algorytm, każdą
klasę i metodę w kodzie, a na końcu wzory wraz z intuicyjnym wytłumaczeniem.

---

## Spis treści

1. [Krok od bandytów do pełnoprawnego RL](#1-krok-od-bandytów-do-pełnoprawnego-rl)
2. [Problem zakrętów — opis środowiska](#2-problem-zakrętów--opis-środowiska)
3. [Klucz do RL: funkcja Q i polityka](#3-klucz-do-rl-funkcja-q-i-polityka)
4. [TD learning, SARSA, n-step SARSA](#4-td-learning-sarsa-n-step-sarsa)
5. [On-policy vs off-policy](#5-on-policy-vs-off-policy)
6. [Importance sampling — dlaczego i jak](#6-importance-sampling--dlaczego-i-jak)
7. [Polityki: greedy, ε-zachłanna, rush_forward](#7-polityki-greedy-ε-zachłanna-rush_forward)
8. [Implementacja — `problem.py`](#8-implementacja--problempy)
9. [Implementacja — `solution.py`](#9-implementacja--solutionpy)
10. [Pętla eksperymentu i ewaluacja](#10-pętla-eksperymentu-i-ewaluacja)
11. [Eksperymenty zrealizowane](#11-eksperymenty-zrealizowane)
12. [Słowniczek pojęć](#12-słowniczek-pojęć)

---

## 1. Krok od bandytów do pełnoprawnego RL

W Labie 1 mieliśmy **bandytów**: pojedyncza decyzja → nagroda → koniec. Kolejna
decyzja była niezależna od poprzedniej. Stan świata nie istniał lub był jeden.

Tu jest inaczej. Mamy **proces decyzyjny w czasie**:
- Agent (samochód) jest w jakimś **stanie** (pozycja + prędkość).
- Wybiera **akcję** (zmianę prędkości).
- Przechodzi do **nowego stanu**.
- Dostaje **nagrodę** (u nas zawsze `-1`, oprócz wjazdu na metę).
- I tak dalej, aż do końca **epizodu**.

Cel: nauczyć się polityki (czyli reguły „w stanie X wybierz akcję Y”), która
**maksymalizuje sumę przyszłych nagród**. U nas to oznacza: minimalizuj liczbę
kroków do mety.

To jest **proces decyzyjny Markowa** (MDP) — formalna ramka, w której:
- jest skończony zbiór stanów `S`,
- jest skończony zbiór akcji `A`,
- jest funkcja przejścia `p(s', r | s, a)` — prawdopodobieństwo trafienia w `s'`
  z nagrodą `r` po wykonaniu akcji `a` w stanie `s`,
- nagroda od stanu zależy tylko od bieżącego (s, a) — nie od przeszłości.

W bandytach mieliśmy „MDP z jednym stanem”. Tu mamy MDP z **mnóstwem stanów**
(każda kombinacja pozycji i prędkości to inny stan).

### Dyskontowanie i zwrot

Suma nagród od kroku `t` do końca epizodu:

```
G_t = R_{t+1} + γ R_{t+2} + γ² R_{t+3} + ...
```

`γ ∈ [0, 1]` to **współczynnik dyskontowania**. Im niższy, tym bardziej liczy
się tylko najbliższa przyszłość. Dla `γ = 1` wszystkie przyszłe nagrody są tak
samo ważne — i tak właśnie ustawiamy w tym labie.

W kodzie odpowiada temu pole `discount_factor = 1.0` w `OffPolicyNStepSarsaDriver`.

---

## 2. Problem zakrętów — opis środowiska

W [problem.py](zakrety/problem.py) definiowane są wszystkie klasy zadania.

### Stany i akcje

```python
class State(NamedTuple):
    x: int
    y: int
    v_x: int
    v_y: int
```

Stan to czwórka: pozycja `(x, y)` + prędkość `(v_x, v_y)`. Pozycja zmienia się
co krok zgodnie z `pos += v`. Prędkość zmienia się tylko przez akcje gracza.

```python
class Action(NamedTuple):
    a_x: int
    a_y: int
```

Akcja = zmiana prędkości w obu osiach. Każdy z `a_x, a_y` to `-1`, `0` lub `+1`.
Daje to 9 możliwych akcji (3 × 3).

### `available_actions` — które akcje są dozwolone w danym stanie

[problem.py:40-47](zakrety/problem.py#L40-L47)

```python
def available_actions(state: State) -> list[Action]:
    return [
        action for action in Car.POTENTIAL_ACTIONS if (
                MIN_VX <= state.v_x + action.a_x <= MAX_VX and
                MIN_VY <= state.v_y + action.a_y <= MAX_VY and
                (state.v_x + action.a_x != 0 or state.v_y + action.a_y != 0)
        )
    ]
```

Akcja jest dozwolona, jeśli:
- po jej wykonaniu prędkość X mieści się w `[0, 3]`,
- prędkość Y mieści się w `[-3, 3]`,
- **nowa prędkość nie jest jednocześnie zerowa w obu osiach** (samochód nie
  może stanąć).

Wyjątek dla pozycji startowej (gdzie prędkość = 0) jest obsłużony w
`Car.drive()` osobno.

### `Corner` — wczytanie mapy

[problem.py:50-72](zakrety/problem.py#L50-L72)

Mapa jest obrazkiem PNG w katalogu `corners/`. Z kanałów RGB dekodujemy:
- pola białe (R+G > 0, ale niekoniecznie 1.0) — asfalt, dozwolone do ruchu,
- pola zielone (G − B = 1.0) — linia startu,
- pola czerwone (R − B = 1.0) — strefa końcowa.

`Corner.contains(position)` mówi, czy dana pozycja jest na asfalcie.
`starting_positions` i `terminal_positions` to zbiory pozycji odpowiednio
startowych i końcowych.

### `Environment` — silnik fizyki

[problem.py:127-145](zakrety/problem.py#L127-L145)

```python
def time_step(self, car: Car, action: Action) -> int:
    action = Action(0, 0) if random.random() < self.steering_fail_chance else action
    car.v_x, car.v_y = car.v_x + action.a_x, car.v_y + action.a_y
    next_position = car.next_position()
    if not self.corner.contains(next_position):
        next_position = self._random_start()
        car.v_x, car.v_y = 0, 0
    car.x, car.y = next_position.x, next_position.y
    return 0 if next_position in self.corner.terminal_positions else -1
```

Krok środowiska wykonuje:
1. **Awaria sterowania** — z prawdopodobieństwem `steering_fail_chance` akcja
   jest ignorowana (zamieniana na `Action(0, 0)`). To wprowadza losowość, którą
   agent musi tolerować.
2. **Aktualizacja prędkości** — `v ← v + a` (jeśli akcja nie zawiodła).
3. **Próba ruchu** — nowa pozycja = stara + prędkość.
4. **Kara za wyjazd** — jeśli nowa pozycja jest poza torem, samochód wraca na
   losowy start z zerową prędkością. To jest istotna kara: tracisz całą
   nagromadzoną prędkość i zaczynasz od początku.
5. **Nagroda** — `0` jeśli wjechałeś w czerwoną strefę, inaczej `-1`.

### `Car` — stan agenta

[problem.py:75-109](zakrety/problem.py#L75-L109)

Klasa `Car` przechowuje aktualną pozycję, prędkość, sumę kar oraz referencję
do drivera (algorytmu) i środowiska. Metoda `drive()` to jedna iteracja:
- jeśli już była nagroda, woła `driver.control(state, last_reward)`,
- jeśli to początek epizodu, woła `driver.start_attempt(state)`.

Mały detal: `if self.last_penalty == 0` ustawia akcję na `(0,0)` i zeruje
prędkość. To jest „wjazd na metę finalizuje epizod” — driver dostaje
informację, że nagroda była 0, a sam Car przestaje się ruszać.

### `Experiment` — runner pojedynczego eksperymentu

[problem.py:148-178](zakrety/problem.py#L148-L178)

`Experiment.run()` odpala N epizodów. Każdy epizod:
- spawnuje samochód na losowej pozycji startowej,
- woła w pętli `car.drive()`, aż driver powie `finished_learning() = True`,
- zbiera kary z całego epizodu do `self.penalties`.

Co `DRAWING_FREQUENCY` (=50) epizodów rysuje aktualną trasę i wykres kar.
Te obrazki lądują w `plots/` i pozwalają obserwować postęp.

---

## 3. Klucz do RL: funkcja Q i polityka

### Funkcja wartości Q

`Q(s, a)` to **przewidywana suma przyszłych nagród**, jeśli będąc w stanie `s`
wybierzemy akcję `a`, a potem będziemy działać zgodnie z naszą polityką.

Formalnie: `Q^π(s, a) = E_π[G_t | S_t = s, A_t = a]`

Cel uczenia: znaleźć `Q` możliwie bliską `Q^*` — wartości optymalnej polityki.

W kodzie:
```python
self.q: dict[tuple[State, Action], float] = collections.defaultdict(float)
```

To słownik mapujący `(stan, akcja) → wartość`. `defaultdict(float)` zwraca `0.0`
dla nieznanych kluczy — to jest nasz „prior”: zanim cokolwiek się nauczymy,
zakładamy `Q = 0`.

### Polityka

**Polityka** `π(a|s)` to rozkład prawdopodobieństwa nad akcjami w stanie `s`.
W praktyce to reguła „co robić w jakim stanie”.

W tym labie używamy dwóch **różnych** polityk jednocześnie:
- **Polityka docelowa** `π` (target policy) — to to, czego się uczymy, czyli
  zachłanna względem aktualnego Q.
- **Polityka behawioralna** `b` (behaviour policy) — to ta, która decyduje, co
  faktycznie robić podczas uczenia. Tu używamy ε-zachłannej (lub `rush_forward`).

Różnica między `π` i `b` jest istotą **off-policy learning** — uczymy się
optymalnej polityki, ale dane zbieramy zachowując się trochę inaczej (eksplorując).

---

## 4. TD learning, SARSA, n-step SARSA

### Idea: ucz się z różnicy

Klasyczna metoda Monte Carlo: zagraj cały epizod, policz `G_t` dla każdego
kroku, zaktualizuj `Q ← Q + α(G − Q)`. Działa, ale czeka się do końca epizodu.

**TD (Temporal Difference) learning** mówi: zamiast czekać na pełne `G`, użyj
estymaty z aktualnej wiedzy:

```
G_t ≈ R_{t+1} + γ Q(S_{t+1}, A_{t+1})
```

Czyli: nagroda w jednym kroku + dyskontowana wartość kolejnego stanu-akcji.

### SARSA (jednokrokowe)

Nazwa od pięciu liter w aktualizacji: **S**, **A**, **R**, **S**, **A** —
stan, akcja, nagroda, kolejny stan, kolejna akcja.

Update:
```
Q(S_t, A_t) ← Q(S_t, A_t) + α [R_{t+1} + γ Q(S_{t+1}, A_{t+1}) − Q(S_t, A_t)]
```

Intuicja: jeśli nagroda + dyskontowana wartość kolejnego stanu-akcji jest
**większa** niż obecna estymata, podnieś Q. Jeśli mniejsza — opuść.

### n-step SARSA

Jednokrokowy SARSA bardzo szybko się uczy, ale tylko z lokalnej informacji.
Monte Carlo z kolei czeka do końca. n-step SARSA to **kompromis**:

```
G_{t:t+n} = R_{t+1} + γ R_{t+2} + ... + γ^{n-1} R_{t+n} + γ^n Q(S_{t+n}, A_{t+n})
```

To „pełna nagroda przez n kroków + bootstrapping z Q”.

Dla `n = 1` mamy zwykłe SARSA. Dla `n = ∞` mamy MC. Pomiędzy — różne kompromisy.

W kodzie [solution.py:138-150](zakrety/solution.py#L138-L150):

```python
def _return_value(self, update_step):
    return_value = 0.0
    upper_step = min(update_step + self.step_no, self.final_step)
    for step in range(update_step + 1, upper_step + 1):
        reward = self.rewards[self._access_index(step)]
        return_value += self.discount_factor ** (step - update_step - 1) * reward

    if update_step + self.step_no < self.final_step:
        state = self.states[self._access_index(update_step + self.step_no)]
        action = self.actions[self._access_index(update_step + self.step_no)]
        return_value += self.discount_factor ** self.step_no * self.q[state, action]

    return return_value
```

Krok po kroku:
- `update_step` to τ z pseudokodu.
- Pętla `for step in range(update_step + 1, upper_step + 1)` iteruje od τ+1 do
  `min(τ+n, T)` włącznie. Sumuje `γ^{step-τ-1} R_step`. Dla step = τ+1 mamy
  γ^0·R_{τ+1} = R_{τ+1}; dla step = τ+n mamy γ^{n-1}·R_{τ+n}.
- Jeśli `τ + n < T` (czyli epizod jeszcze nie zakończył się przed bootstrapem),
  dodajemy `γ^n · Q(S_{τ+n}, A_{τ+n})`. Inaczej (gdy τ+n >= T) pomijamy
  bootstrapping — sama suma nagród już dochodzi do końca.

### Cyrkularny bufor — `_access_index`

[solution.py:170-171](zakrety/solution.py#L170-L171)

```python
def _access_index(self, index: int) -> int:
    return index % (self.step_no + 1)
```

Aby aktualizować τ, potrzebujemy danych z `n+1` ostatnich kroków
(τ, τ+1, ..., τ+n). Zamiast trzymać całą historię epizodu, używamy
**cyrkularnego bufora** o rozmiarze `n+1`. Indeks `i` mapowany jest na
`i mod (n+1)`. Dane sprzed `n+1` kroków są nadpisywane przez nowe — i to jest
OK, bo nigdy ich już nie potrzebujemy.

---

## 5. On-policy vs off-policy

**On-policy:** uczysz się polityki, której używasz do zbierania danych. Jeśli
chcesz dobrze poznać politykę, musisz nią grać — a to oznacza, że nigdy nie
możesz pełni eksploatować, bo musisz cały czas eksplorować.

**Off-policy:** masz dwie polityki:
- **target policy** `π` — ta, której się uczysz. U nas: greedy względem Q.
- **behaviour policy** `b` — ta, którą faktycznie grasz. U nas: ε-zachłanna
  (czyli czasami ruchy losowe).

Zaleta off-policy: możesz **uczyć się polityki optymalnej (greedy) używając
danych z polityki eksplorującej**. Twój agent się uczy „co byłoby optymalne”,
a jednocześnie zbiera dane z czymś bardziej zróżnicowanym.

Wada: dane są z **innego rozkładu** niż polityka, której się uczysz. Trzeba to
skorygować — i tu wchodzi importance sampling.

---

## 6. Importance sampling — dlaczego i jak

### Problem

Chcemy oszacować `E_π[G]` (oczekiwaną sumę nagród pod polityką `π`), ale
mamy próbki z `b`. Naiwne `(1/N) Σ G_i` da nam `E_b[G]`, nie `E_π[G]`.

### Rozwiązanie

Dla każdej próbki przeskaluj jej wagę przez stosunek `π/b`:

```
E_π[G] = E_b[ (π(trajektoria) / b(trajektoria)) · G ]
```

Stosunek `ρ = π(trajektoria) / b(trajektoria)` to **importance sampling
ratio**.

W naszym przypadku trajektoria w epizodzie składa się z akcji A_{τ+1},
A_{τ+2}, ..., A_{τ+n} (akcje w kolejnych krokach po τ — bez akcji w τ, bo
ją już zrobiliśmy i ją chcemy ocenić; ostatnia, A_{τ+n}, to akcja
bootstrapująca, której Q wchodzi do zwrotu G). Każda akcja ma
prawdopodobieństwa pod obiema politykami, więc:

```
ρ_{τ+1:τ+n} = ∏_{i=τ+1}^{min(τ+n, T-1)} π(A_i|S_i) / b(A_i|S_i)
```

Update Q to:
```
Q(S_τ, A_τ) ← Q(S_τ, A_τ) + α ρ [G − Q(S_τ, A_τ)]
```

> **Uwaga implementacyjna:** kod liczy `ρ_{τ+1:τ+n}` z górnym ograniczeniem
> `min(τ+n, T-1)` — dokładnie tak, jak w pseudokodzie z PDF instrukcji.
> W literaturze krąży też wariant `ρ_{τ+1:τ+n-1}` (boks w wydaniu książkowym
> Suttona & Barto), który pomija czynnik dla akcji bootstrapującej `A_{τ+n}`,
> traktując Q(S_{τ+n}, A_{τ+n}) jako oszacowanie wartości pod π. Różnica to
> dokładnie ten jeden czynnik; implementacja trzyma się wersji z instrukcji.

### Kod ρ

[solution.py:152-165](zakrety/solution.py#L152-L165)

```python
def _return_value_weight(self, update_step):
    if not self.use_importance_sampling:
        return 1.0

    return_value_weight = 1.0
    upper_step = min(update_step + self.step_no, self.final_step - 1)
    for step in range(update_step + 1, upper_step + 1):
        state = self.states[self._access_index(step)]
        action = self.actions[self._access_index(step)]
        actions = available_actions(state)
        target_probability = self.greedy_policy(state, actions)[action]
        behaviour_probability = self.behaviour_probabilities[self._access_index(step)][action]
        return_value_weight *= target_probability / behaviour_probability
    return return_value_weight
```

Krok po kroku:
- Jeśli wyłączono IS (eksperyment z PDF), zwraca 1.0.
- Inaczej: dla każdego kroku τ+1, τ+2, ..., min(τ+n, T-1) wylicza
  `π(A_i|S_i) / b(A_i|S_i)` i mnoży.
- `target_probability` = `greedy_policy(...)[action]` — prawdopodobieństwo
  akcji pod polityką docelową (greedy).
- `behaviour_probability` = zapamiętane z czasu, gdy akcja była wybierana.
  Trzymamy je w `self.behaviour_probabilities`, bo polityka behawioralna
  zmienia się w czasie (Q się aktualizuje, więc ε-greedy wybiera inaczej).

### Co w skrajnym przypadku?

Jeśli `b` wybrała akcję, której `π` nigdy by nie wybrała (np. losową, podczas
gdy greedy wybiera coś innego), to `π(A|S) = 0`, więc `ρ = 0`. Cały update
zniknie — ta próbka nie wpłynie na Q. To zachowanie jest poprawne: jeśli
greedy nigdy by nie zrobiła tego ruchu, doświadczenie z tego ruchu jest
nieinformatywne dla niej.

W praktyce, gdy często ρ wpada w 0 lub w bardzo duże liczby, **wariancja
estymatora rośnie**. Stąd obserwacja z eksperymentu: czasem off-policy bez IS
działa lepiej w praktyce, choć teoretycznie jest obciążony.

---

## 7. Polityki: greedy, ε-zachłanna, rush_forward

### Greedy

[solution.py:201-208](zakrety/solution.py#L201-L208)

```python
def greedy_policy(self, state, actions):
    probabilities = self._greedy_probabilities(state, actions)
    return {action: probability for action, probability in zip(actions, probabilities)}

def _greedy_probabilities(self, state, actions):
    values = np.array([self.q[state, action] for action in actions])
    maximal_spots = (values == np.max(values)).astype(float)
    return self._normalise(maximal_spots)
```

Liczy wartości Q dla wszystkich dostępnych akcji, znajduje maksimum, zaznacza
1.0 przy każdej akcji o tej wartości, normalizuje (suma do 1). Jeśli kilka
akcji ma maksymalną wartość, każda dostaje równe prawdopodobieństwo.

### ε-zachłanna

[solution.py:180-185](zakrety/solution.py#L180-L185)

```python
def epsilon_greedy_policy(self, state, actions):
    probabilities = (
        (1 - self.experiment_rate) * self._greedy_probabilities(state, actions)
        + self.experiment_rate * self._random_probabilities(actions)
    )
    return {action: probability for action, probability in zip(actions, probabilities)}
```

Mieszanka: z prawdopodobieństwem `1 - ε` greedy, z prawdopodobieństwem `ε`
losowo (uniform). Wszystkie akcje dostępne dostają niezerowe prawdopodobieństwo,
co jest **wymagane** dla off-policy: behaviour `b(a|s) > 0` dla wszystkich
akcji, które `π` mogłaby wybrać.

### `rush_forward`

[solution.py:187-224](zakrety/solution.py#L187-L224)

```python
@staticmethod
def _rush_forward_probabilities(actions):
    maximal_acceleration = max(action.a_x for action in actions)
    forward_actions = [action for action in actions if action.a_x == maximal_acceleration]
    minimal_y_change = min(abs(action.a_y) for action in forward_actions)
    probabilities = np.array([
        1.0 if action.a_x == maximal_acceleration and abs(action.a_y) == minimal_y_change else 0.0
        for action in actions
    ])
    return OffPolicyNStepSarsaDriver._normalise(probabilities)
```

W części eksploracyjnej wybierz akcję z **maksymalnym `a_x`** (najmocniejsze
przyspieszenie do przodu), a wśród nich akcje z **najmniejszą `|a_y|`** (czyli
0 jeśli to możliwe, inaczej 1). Pozostałym akcjom dajemy prawdopodobieństwo 0.

Stąd `rush_forward_policy`:
```python
def rush_forward_policy(self, state, actions):
    probabilities = (
        (1 - self.experiment_rate) * self._greedy_probabilities(state, actions)
        + self.experiment_rate * self._rush_forward_probabilities(actions)
    )
    return {action: probability for action, probability in zip(actions, probabilities)}
```

Mieszanka: `(1-ε)` greedy + `ε` „pchaj do przodu”. To bardziej „wredna”
behaviour policy — agent regularnie próbuje przyspieszać, nawet gdy to nie ma
sensu z perspektywy nauczonej polityki. Stąd presja na algorytm uczący się.

> **Uwaga:** zauważ, że `rush_forward` może ustawić prawdopodobieństwo akcji
> na 0 (jeśli akcja nie jest „pcha do przodu” i nie jest greedy). Wtedy w IS
> mielibyśmy `ρ = π / 0 = nieskończoność`. W praktyce greedy też pokrywa
> niektóre akcje (1-ε)·greedy_prob > 0, więc prawdopodobieństwo behaviour jest
> dodatnie, gdy greedy jest dodatnie. Dlatego ρ = π/b dla niezerowych π
> pozostaje skończone.

---

## 8. Implementacja — `problem.py`

Większość już omówiłem powyżej. Krótka rekapitulacja klas:

- `Position`, `Action`, `State` — `NamedTuple`. Niezmienne tuple z nazwanymi
  polami. Można porównywać i hashować, więc nadają się na klucze słownika
  (np. `q[state, action]`).
- `Corner` — wczytuje mapę PNG, dekoduje pola startowe, końcowe i asfalt.
- `Car` — stan agenta (pozycja + prędkość) + sume kar. Metoda `drive()` to
  jedna iteracja interakcji.
- `Driver` (Protocol) — interfejs algorytmu. Każdy algorytm musi mieć
  `start_attempt`, `control`, `finished_learning`.
- `Environment` — silnik fizyki (`time_step`).
- `Experiment` — runner: `run()` odpala N epizodów.

Ważne: `Experiment._draw_episode` co `DRAWING_FREQUENCY = 50` epizodów rysuje
trasę i wykres kar. W `run_experiments.py` i `report_experiments.py` ta metoda
jest **patchowana** na `lambda: None`, żeby nie zapisywać setek obrazków
podczas batchowych runów.

---

## 9. Implementacja — `solution.py`

Tu siedzą trzy drivery: `RandomDriver`, `GreedyDriver`, `OffPolicyNStepSarsaDriver`.

### `RandomDriver`

[solution.py:17-30](zakrety/solution.py#L17-L30)

Wybiera losową akcję z dostępnych. Służy jako baseline — pokazuje, jak źle
„nikłej polityce” idzie ten problem (~`-70` na `corner_b`).

### `GreedyDriver`

[solution.py:33-58](zakrety/solution.py#L33-L58)

```python
class GreedyDriver(Driver):
    def __init__(self, q):
        self.q = q
        ...

    def _select_action(self, state):
        actions = available_actions(state)
        values = np.array([self.q[state, action] for action in actions])
        best_actions = [action for action, value in zip(actions, values) if value == np.max(values)]
        return random.choice(best_actions)
```

Bierze gotowe Q (z wytrenowanego SARSA-drivera) i zawsze wybiera akcję z
najwyższym Q. Używany do **ewaluacji** — sprawdzamy, jak dobrze wytrenowana
polityka radzi sobie bez eksploracji. Punkt z PDF: „w trakcie uczenia do wyboru
akcji używana jest nieoptymalna polityka eksplorująca”, więc do oceny używamy
osobnego, czysto greedy drivera.

### `OffPolicyNStepSarsaDriver` — główny algorytm

[solution.py:61-228](zakrety/solution.py#L61-L228)

#### Konstruktor

```python
def __init__(
    self,
    step_size: float,
    step_no: int,
    experiment_rate: float,
    discount_factor: float,
    behaviour_policy: str = BEHAVIOUR_EPSILON_GREEDY,
    use_importance_sampling: bool = True,
):
    self.step_size = step_size           # α
    self.step_no = step_no               # n
    self.experiment_rate = experiment_rate  # ε
    self.discount_factor = discount_factor  # γ
    self.behaviour_policy_name = behaviour_policy
    self.use_importance_sampling = use_importance_sampling
    self.q = collections.defaultdict(float)
    self.current_step = 0
    self.final_step = ALMOST_INFINITE_STEP
    self.finished = False
    self.states = dict()
    self.actions = dict()
    self.rewards = dict()
    self.behaviour_probabilities = dict()
```

Pola:
- `q` — tablica Q jako słownik. Persistent przez epizody.
- `final_step` — sztuczne T (gdy epizod się skończy, ustalamy `T = t+1`).
- `states`, `actions`, `rewards` — cyrkularne bufory.
- `behaviour_probabilities` — cyrkularny bufor zapisywanych rozkładów `b`,
  potrzebny do liczenia ρ.

#### `start_attempt(state)`

[solution.py:86-100](zakrety/solution.py#L86-L100)

Odpalany na początku każdego epizodu. Czyści bufory, zapisuje stan startowy,
losuje pierwszą akcję z `b(·|S_0)` i ją zwraca.

#### `control(state, last_reward)`

[solution.py:102-136](zakrety/solution.py#L102-L136)

To jest **serce pętli algorytmu**, wywoływane co krok. Robi trzy rzeczy:

**1. Zapis nowego stanu i nagrody**
```python
if self.current_step < self.final_step:
    next_step = self.current_step + 1
    self.rewards[self._access_index(next_step)] = last_reward
    self.states[self._access_index(next_step)] = state

    if self.final_step == ALMOST_INFINITE_STEP and (
            last_reward == 0 or next_step >= MAX_LEARNING_STEPS
    ):
        self.final_step = next_step
```

Zapamiętuje S_{t+1} i R_{t+1}. Jeśli epizod się skończył (nagroda 0 = wjazd na
metę, lub wyczerpany budżet kroków), ustawia T = t+1.

**2. Wybór kolejnej akcji (jeśli epizod jeszcze trwa)**
```python
if next_step < self.final_step:
    probabilities = self.behaviour_policy(state, available_actions(state))
    action = self._select_action(probabilities)
    self.actions[self._access_index(next_step)] = action
    self.behaviour_probabilities[self._access_index(next_step)] = probabilities
```

Wybiera A_{t+1} ~ b(·|S_{t+1}) i zapisuje. Zapamiętuje cały rozkład `b`,
żeby później móc policzyć `b(A_{t+1}|S_{t+1})` w ρ.

**3. Aktualizacja Q dla kroku τ = t − n + 1**
```python
update_step = self.current_step - self.step_no + 1
if update_step >= 0:
    return_value_weight = self._return_value_weight(update_step)
    return_value = self._return_value(update_step)
    state_t = self.states[self._access_index(update_step)]
    action_t = self.actions[self._access_index(update_step)]
    current_q_value = self.q[state_t, action_t]
    self.q[state_t, action_t] = current_q_value + self.step_size * return_value_weight * (
        return_value - current_q_value
    )

if update_step == self.final_step - 1:
    self.finished = True

self.current_step += 1
return action
```

Update wykonywany jest tylko, jeśli τ ≥ 0 (czyli minęło już co najmniej n
kroków). Liczy ρ, G, bierze (S_τ, A_τ) z bufora i robi standardowy update:

```
Q(S_τ, A_τ) ← Q(S_τ, A_τ) + α ρ (G − Q(S_τ, A_τ))
```

Jeśli zaktualizowaliśmy ostatni krok epizodu (τ = T−1), oznaczamy
`finished = True` — `Experiment` zakończy ten epizod i przejdzie do następnego.

#### `_select_action(distribution)`

[solution.py:173-178](zakrety/solution.py#L173-L178)

```python
@staticmethod
def _select_action(actions_distribution):
    actions = list(actions_distribution.keys())
    probabilities = list(actions_distribution.values())
    i = np.random.choice(list(range(len(actions))), p=probabilities)
    return actions[i]
```

Po prostu próbkuje akcję zgodnie z rozkładem prawdopodobieństw. Standardowe
zastosowanie `np.random.choice`.

---

## 10. Pętla eksperymentu i ewaluacja

W `run_experiments.py` [run_experiments.py:50-105](zakrety/run_experiments.py#L50-L105)
mamy pełen flow:

1. Parsuj argumenty (corner, alpha, n, epsilon, gamma, behaviour, no-IS, ...).
2. Stwórz drivera (Random albo SARSA).
3. Stwórz `Experiment` i odpal `experiment.run()`.
4. Wypisz statystyki uczenia (średnia kara, średnia z ostatnich 100/500).
5. Jeśli to nie był RandomDriver, zrób ewaluację:
   ```python
   eval_experiment = Experiment(
       environment=Environment(Corner(args.corner), STEERING_FAIL_CHANCE),
       driver=GreedyDriver(driver.q),
       number_of_episodes=args.eval_episodes,
   )
   eval_experiment.run()
   ```
   `GreedyDriver(driver.q)` korzysta z **tej samej** tablicy Q nauczonego
   drivera — ale zachowuje się bez eksploracji.

W `report_experiments.py` jest pełny pipeline produkujący wszystkie tabele i
wykresy do sprawozdania — funkcje `train_sarsa`, `evaluate_greedy`,
`draw_learning_curve`, `save_routes`. Każdy eksperyment ma swój seed, więc
wyniki są powtarzalne.

---

## 11. Eksperymenty zrealizowane

Krótki przegląd, co konkretnie sprawdzaliśmy:

**Corner B (3000 epizodów, α=0.3, n=5).** Najprostszy zakręt; cel: pokazać, że
algorytm w ogóle się uczy. Wynik: średnia kara z ostatnich 100 epizodów `-5.77`,
ewaluacja greedy `-4.37`. Wizualizacje 3 tras potwierdzają, że agent znalazł
dobrą politykę.

**Corner C, studium parametryczne (500 epizodów, 3 seedy).** Pełna siatka
n ∈ {1, 2, 4, 8, 16} (potęgi dwójki, jak na figurze z instrukcji) × α od 0.1
do 1.0 co 0.1. Wykres pokazuje średnią liczbę kroków na epizod z całego
treningu (analog metryki z figury - szybkość uczenia); osobno liczona jest
ewaluacja greedy po treningu (jakość końcowa):
- n=4 ma podręcznikowe U z minimum przy α=0.5 (412 kroków; ewaluacja -181.7),
- n=2 opada monotonicznie aż do brzegu siatki (α=1.0: 407 kroków, ale
  ewaluacja -192.1 - gorzej niż n=4),
- n=1 — najwolniejsza propagacja nagrody, wyraźnie odstaje,
- n=8 i n=16 — nie ruszyły na żadnym seedzie; długi horyzont = częste zerowanie ρ.

Najlepszą konfigurację wybieramy po ewaluacji greedy (jakość końcowej
polityki), nie po metryce treningowej, która premiuje szybki start i
wskazałaby brzegowe α=1.0: wybór pada na **α=0.5, n=4**.

**Corner C, pełen budżet (3000 epizodów, α=0.5, n=4).** Najlepsze parametry
ze studium uruchomione dłużej. Średnia z ostatnich 100: `-28.68`.
Ewaluacja greedy: `-21.2`.

**Corner D (25000 epizodów, α=0.5, n=4).** Najtrudniejszy. W budżecie 3000
epizodów nie ruszał, po wydłużeniu treningu nauczył się: ewaluacja greedy
`-44.45`. Krzywa uczenia: płasko do ~3000 epizodu, szybki wzrost do ~8000,
plateau ~-55 od ~10000.

**Rush_forward + IS na/bez (corner C, 2000 epizodów, α=0.5, n=4, 3 seedy).**
Test bardziej agresywnej behaviour policy. Z IS: ewaluacja `-29.6` (seedy
zgodne: -25.2/-30.9/-32.8). Bez IS: `-51.9` z ogromnym rozrzutem między
seedami (-23.3/-94.9/-37.6). Wniosek: bez ρ algorytm uczy się wartości
polityki behawioralnej, a rush_forward w 5% kroków celowo psuje przejazd,
więc obciążenie robi się duże i w zależności od seeda potrafi zepsuć
politykę greedy; korekta ρ (zerowanie skażonych aktualizacji) działa tu
stabilizująco. Uwaga metodologiczna: na pojedynczym seedzie wyglądało to
na remis - różnicę pokazało dopiero uśrednienie po seedach.

---

## 12. Słowniczek pojęć

### MDP (Markov Decision Process)
Formalny model środowiska RL: stany, akcje, prawdopodobieństwa przejść,
nagrody. Markowowski znaczy „stan teraźniejszy zawiera całą potrzebną informację
o przeszłości”.

### Stan (state)
Pełen opis sytuacji w danym momencie. U nas: (x, y, v_x, v_y).

### Akcja (action)
Decyzja agenta. U nas: zmiana prędkości w obu osiach, 9 wariantów.

### Nagroda (reward)
Skalar wypłacany przez środowisko po wykonaniu akcji. U nas: -1 za każdy krok,
0 za wjazd na metę. Cel: maksymalizować sumę nagród.

### Polityka (policy)
Reguła „co robić w danym stanie”. Formalnie rozkład `π(a|s)` —
prawdopodobieństwo akcji w stanie.

### Funkcja wartości V, Q
- `V(s)` — przewidywana suma nagród zaczynając od stanu s.
- `Q(s, a)` — przewidywana suma nagród zaczynając od (s, a).
Algorytmy w tej rodzinie uczą się Q.

### Zwrot G
`G_t = R_{t+1} + γR_{t+2} + ...` — suma przyszłych nagród (zdyskontowanych).

### γ (discount factor)
Liczba w [0, 1]. Określa, jak bardzo cenisz odległą przyszłość.

### α (step size, learning rate)
Liczba w (0, 1]. Jak szybko aktualizujesz Q. Małe α = wolne, stabilne uczenie.
Duże α = szybkie ale niestabilne.

### TD (Temporal Difference)
Idea uczenia się z **różnicy** między obecną estymatą a poprawioną estymatą po
zrobieniu kroku. Główny pomysł stojący za SARSA i Q-learning.

### Bootstrapping
Używanie estymaty Q kolejnego stanu zamiast pełnej rzeczywistej sumy nagród.
TD korzysta z bootstrappingu, MC nie.

### On-policy vs off-policy
- **On-policy:** ucz się polityki, którą grasz.
- **Off-policy:** ucz się polityki innej niż ta, którą grasz.

### Importance sampling
Technika korekty estymatora, gdy próbki pochodzą z rozkładu `b`, ale chcesz
oszacować wartość pod rozkładem `π`. Mnoży próbkę przez `π/b`. Daje estymator
nieobciążony, ale o większej wariancji.

### ε-greedy
Polityka: z prob. (1-ε) wybierz greedy, z prob. ε losowo. Klasyczny sposób
zapewnienia eksploracji.

### Episode (epizod)
Sekwencja stanów, akcji i nagród od stanu początkowego do terminalnego.

### Terminal state
Stan końcowy — w nim epizod się kończy. U nas: pole czerwone (meta).

### Pseudokod off-policy n-step SARSA (z PDF)

```
Loop for each episode:
    Initialize and store S_0 ≠ terminal
    Select and store an action A_0 ~ b(·|S_0)
    T ← ∞
    Loop for t = 0, 1, 2, ...:
        If t < T:
            Take action A_t
            Observe and store R_{t+1}, S_{t+1}
            If S_{t+1} terminal: T ← t + 1
            Else: Select and store A_{t+1} ~ b(·|S_{t+1})
        τ ← t − n + 1
        If τ ≥ 0:
            ρ ← ∏ π(A_i|S_i) / b(A_i|S_i)    # i od τ+1 do min(τ+n, T-1)
            G ← Σ γ^(i-τ-1) R_i                # i od τ+1 do min(τ+n, T)
            If τ + n < T: G ← G + γ^n Q(S_{τ+n}, A_{τ+n})
            Q(S_τ, A_τ) ← Q(S_τ, A_τ) + α ρ [G − Q(S_τ, A_τ)]
    Until τ = T − 1
```
