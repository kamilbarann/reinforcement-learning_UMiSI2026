# Lab 3 — pełne wytłumaczenie: Monte Carlo Tree Search

Ten dokument tłumaczy **dokładnie**, co się dzieje w Labie 3: czym jest MCTS,
jak różni się od bandytów (Lab 1) i SARSA (Lab 2), jak działa na grze Isolation,
oraz omawia każdą klasę i metodę w kodzie. Wzory są tłumaczone intuicyjnie,
po polsku.

---

## Spis treści

1. [Krok od bandytów i SARSA do gier dwuosobowych](#1-krok-od-bandytów-i-sarsa-do-gier-dwuosobowych)
2. [Gra: Isolation](#2-gra-isolation)
3. [MCTS — koncepcja i 4 fazy](#3-mcts--koncepcja-i-4-fazy)
4. [UCB w drzewie gry — i kluczowe „1 − value”](#4-ucb-w-drzewie-gry--i-kluczowe-1--value)
5. [Reużywanie drzewa między ruchami](#5-reużywanie-drzewa-między-ruchami)
6. [Implementacja — `Board` i logika gry](#6-implementacja--board-i-logika-gry)
7. [Implementacja — `MCTSNode`](#7-implementacja--mctsnode)
8. [Implementacja — `MCTSPlayer`](#8-implementacja--mctsplayer)
9. [Eksperymenty zrealizowane](#9-eksperymenty-zrealizowane)
10. [Słowniczek pojęć](#10-słowniczek-pojęć)

---

## 1. Krok od bandytów i SARSA do gier dwuosobowych

W Labie 1 mieliśmy **bandytów**: jedna decyzja, nagroda, koniec. Stan świata
nie istniał (lub był jeden).

W Labie 2 mieliśmy **MDP**: kolejne stany, akcje, nagrody w czasie. Środowisko
było w pełni „posłuszne” fizyce (samochód jechał zgodnie ze swoją prędkością).

Tu jest jeszcze inaczej. Mamy **grę dwuosobową o sumie zerowej**:
- Są **dwóch** decydentów: my i przeciwnik.
- Po naszym ruchu **przeciwnik** wybiera, co zrobić — i to on ma własną
  strategię, której my nie kontrolujemy.
- Wygrana jednego = przegrana drugiego (suma zerowa).

To zmienia problem zasadniczo. Nie wystarczy nauczyć się „co robić w stanie X”
(jak Q-funkcja w SARSA), bo *to, co optymalne, zależy od tego, jak zachowa się
przeciwnik*. A jego nie znamy.

### Dlaczego nie SARSA?

SARSA potrzebuje wielu epizodów, w których oba „elementy świata” (my i
środowisko) są stabilne i szybko się ich uczymy. W grze:
- Stanów jest **astronomicznie dużo** (każda kombinacja pozycji pionków +
  zablokowanych pól = inny stan). Nie da się utrzymać tabeli Q dla wszystkich.
- Nagrodę dostajemy dopiero **na końcu partii** (wygrałeś / przegrałeś).
  Sygnał uczący jest bardzo rzadki.
- Przeciwnik nie jest „losowym tłem” — może adaptować się do nas.

### Idea MCTS

Zamiast trzymać Q-tabelę, **w trakcie myślenia rozbudowujemy drzewo gry** i
oceniamy ruchy przez **wielokrotne losowe rozgrywki** od bieżącego stanu. Im
więcej czasu, tym dokładniejsza ocena.

To jest „uczenie online” — nie ma fazy treningu na zestawie partii, jest tylko
budowanie drzewa w czasie myślenia nad konkretnym ruchem. Jak gracz w szachach,
który „wymyśla” ruchy w pamięci, zamiast pamiętać tabelę reakcji.

---

## 2. Gra: Isolation

Reguły z komentarza w kodzie:
- **Dwóch graczy**: czerwony (`R`) i niebieski (`B`). Czerwony zaczyna.
- Każdy gracz ma jeden pionek na planszy.
- Pierwszy ruch gracza to **położenie pionka** na dowolnym pustym polu.
- Kolejne ruchy: pionek **porusza się jak hetman szachowy** (dowolnie wiele
  pól w poziomie, pionie lub po skosie).
- Pole, z którego pionek startował, jest **trwale blokowane** (`#`).
- Pionka przeciwnika ani zablokowanych pól **nie da się przeskoczyć**.
- Gracz, który nie ma żadnego legalnego ruchu, **przegrywa**.

To gra z bardzo szybko rosnącą liczbą zablokowanych pól (każdy ruch dodaje
jedno `#`). Stąd partie są krótkie — na 4×4 trwają ~12 ruchów.

W kodzie mapowanie jest takie:
- `.` — wolne pole (asfalt),
- `R`, `B` — pionek danego gracza,
- `#` — trwale zablokowane pole.

### Reprezentacja stanu

[isolation.py:18-44](isolation.py#L18-L44)

`Board` przechowuje słownik `positions: dict[(x, y) → str]`. Klucze to
współrzędne, wartości to znaki `.`, `R`, `B`, `#`. Pola pozycji pionków są
trzymane osobno (`red_position`, `blue_position`) dla szybkiego dostępu.

Metoda `to_state_str()` serializuje całą planszę do stringa typu
`"4_4_..R..#.B......"`. Kombinacja `to_state_str` + `from_state_str` daje
wygodny sposób kopiowania planszy:

```python
def duplicate(self) -> "Board":
    return self.from_state_str(self.to_state_str())
```

W MCTS to ważne, bo **każda symulacja** modyfikuje swoją kopię planszy, a my
nie chcemy zaburzać oryginału. `duplicate()` daje czystą kopię.

### Generowanie legalnych ruchów

[isolation.py:46-66](isolation.py#L46-L66)

```python
def moves_for(self, current_player: Colour) -> list[tuple[int, int]]:
    result = []
    player_position = self._player_position(current_player)
    if player_position is None:
        # pierwszy ruch — można położyć pionek na dowolnym pustym polu
        for position in self.positions:
            if self.positions[position] == ".":
                result.append(position)
    else:
        # kolejny ruch — hetman szachowy
        directions = list(itertools.product([-1, 0, 1], repeat=2))
        directions.remove((0, 0))
        for dx, dy in directions:
            px, py = player_position
            px, py = px + dx, py + dy
            while 0 <= px < self.width and 0 <= py < self.height:
                potential_position = px, py
                if self.positions[potential_position] == ".":
                    result.append(potential_position)
                    px, py = px + dx, py + dy
                else:
                    break
    return result
```

Algorytm:
1. Jeśli pionek jeszcze nie jest na planszy (pierwszy ruch), wszystkie puste
   pola są dozwolone.
2. Inaczej: dla każdego z 8 kierunków (osiem otaczających pozycji) idź pole po
   polu, dopóki napotkasz `.` (puste). Każde takie pole dodaj jako legalny
   ruch. Kiedy napotkasz `#`, `R` lub `B` — przerwij ten kierunek (nie da się
   przeskoczyć).

### Wykonanie ruchu

[isolation.py:68-73](isolation.py#L68-L73)

```python
def apply_move(self, current_player: Colour, move: tuple[int, int]) -> None:
    player_position = self._player_position(current_player)
    if player_position is not None:
        self.positions[player_position] = "#"
    self.positions[move] = current_player.value
    self._update_player_position(current_player, move)
```

- Stara pozycja pionka zostaje zablokowana (`#`).
- Nowa pozycja oznaczana znakiem gracza.
- Pole `red_position` / `blue_position` jest aktualizowane.

### Pętla gry

[isolation.py:148-175](isolation.py#L148-L175)

```python
def run(self, verbose=False):
    while not self.finished:
        legal_moves = self.board.moves_for(self.current_player)
        if len(legal_moves) == 0:
            self.finished = True
            self.winner = (
                Colour.BLUE if self.current_player == Colour.RED else Colour.RED
            )
            break

        player = self.red if self.current_player == Colour.RED else self.blue
        opponent = self.red if self.current_player == Colour.BLUE else self.blue
        move = player.choose_action(self.board, self.current_player)
        opponent.register_opponent_action(move)
        self.board.apply_move(self.current_player, move)
        self.current_player = self.current_player.flip()
```

W każdej iteracji:
1. Sprawdź, czy bieżący gracz ma ruch. Jeśli nie — koniec gry, zwycięzca to
   przeciwnik.
2. Pobierz aktywnego gracza i przeciwnika.
3. Aktywny wybiera ruch (`choose_action`).
4. Przeciwnik dostaje informację o tym ruchu (`register_opponent_action`) —
   to ważne dla MCTS, żeby mógł przesunąć korzeń drzewa.
5. Plansza zostaje zaktualizowana, ruch przechodzi do drugiego gracza.

---

## 3. MCTS — koncepcja i 4 fazy

MCTS rozbudowuje drzewo gry **w czasie myślenia** nad jednym ruchem. Każdy
**węzeł** drzewa = stan planszy + informacja, kto ma ruch. **Krawędzie** =
możliwe ruchy.

W każdej iteracji wykonujemy **cztery fazy**:

### Faza 1 — Selection (wybór)

Idziemy od korzenia w dół drzewa, w każdym węźle wybierając dziecko zgodnie z
**UCB**, aż dojdziemy do liścia (węzła, który nie ma jeszcze rozwiniętych
dzieci).

> Cel: dotrzeć do „obiecującej, ale słabo zbadanej” części drzewa.

### Faza 2 — Expansion (rozwinięcie)

W liściu generujemy **wszystkie legalne ruchy** i tworzymy dla każdego dziecko
(z odpowiednio zmodyfikowaną planszą i przeciwnikiem jako bieżącym graczem).

> Cel: dodać do drzewa nową informację — obecnie rozważany stan ma teraz znane
> opcje.

### Faza 3 — Simulation (symulacja, rollout)

Z jednego z nowych dzieci uruchamiamy **szybką losową dogrywkę** — obaj gracze
wykonują przypadkowe legalne ruchy do końca gry. To daje konkretny wynik:
ktoś wygrywa.

> Cel: oszacować, jak „dobry” jest stan dziecka — zamiast oceny eksperckiej
> używamy uproszczonej rozgrywki.

### Faza 4 — Backpropagation (propagacja w górę)

Wynik symulacji przekazujemy do góry, aktualizując statystyki **wszystkich
węzłów na ścieżce od dziecka do korzenia**. Inkrementujemy licznik odwiedzin
i dopisujemy do średniej wartości węzła.

> Cel: uaktualnić drzewo o najświeższą informację. Następna iteracja będzie
> już pod jej wpływem.

### Iteracja w kodzie

[isolation.py:326-336](isolation.py#L326-L336)

```python
def _mcts_iteration(self):
    node = self.root_node
    while not node.leaf:                   # Faza 1: Selection
        action = node.select()
        node = node.children[action]
    node.expand()                          # Faza 2: Expansion
    if not node.terminal:
        action = node.select()
        node = node.children[action]
    winner = node.simulate()               # Faza 3: Simulation
    node.backpropagate(winner)             # Faza 4: Backpropagation
```

Krok po kroku:
- Rozpoczynamy od korzenia.
- Schodzimy w dół przez wewnętrzne węzły (`leaf == False`) używając UCB.
- Gdy dotrzemy do liścia, **rozwijamy go** (`expand`). Po rozwinięciu liść ma
  już dzieci, ale jego dzieci są nowymi liśćmi.
- Jeżeli rozwinięty węzeł nie jest terminalny, wybieramy z niego dziecko
  (preferując nieodwiedzone — tu właśnie objawia się "untried preferred"
  z `select`).
- Robimy symulację z tego dziecka.
- Cofamy wynik w górę.

---

## 4. UCB w drzewie gry — i kluczowe „1 − value”

### Klasyczne UCB1

Z Laba 1 znamy formułę:
```
UCB(akcja) = średnia_nagroda + c · √(ln(N_całkowite) / N_akcji)
```

W kontekście MCTS:
- `N_całkowite` = liczba odwiedzin **rodzica**,
- `N_akcji` = liczba odwiedzin **dziecka**,
- `średnia_nagroda` = średni wynik rolloutów przechodzących przez dziecko.

### Dlaczego `1 − child.value`?

To **najważniejsza pułapka** w MCTS dla gier dwuosobowych.

W kodzie [isolation.py:230-235](isolation.py#L230-L235):
```python
for action, child in self.children.items():
    exploitation = 1.0 - child.value
    exploration = self.c_coefficient * math.sqrt(
        math.log(parent_visits) / child.times_chosen
    )
    score = exploitation + exploration
```

Wartość węzła `value` jest oszacowaną szansą wygranej **gracza, który ma w
tym węźle ruch**. Konwencja jest taka:
- W węźle X gracz P ma się ruszyć.
- Po wielu symulacjach `value` w X to ułamek partii wygranych przez P
  (z perspektywy „kto ma teraz ruch”).

Kiedy w rodzicu R liczymy UCB dla dziecka C:
- W R ruch ma gracz P_R.
- W C ruch ma gracz P_C = przeciwnik P_R (bo właśnie wykonaliśmy ruch).
- `child.value` = szansa wygranej P_C w pozycji C.
- Z perspektywy P_R z rodzica chcemy **maksymalizować swoją** szansę wygranej.
- Nasza szansa wygranej (P_R) z poddrzewa zaczynającego się w C =
  **1 − szansa P_C**, bo gra jest o sumie zerowej.

Stąd `exploitation = 1 - child.value`.

> **Bez tego flipu** algorytm byłby kompletnie zepsuty — w każdym węźle
> wybierałby dziecko, w którym **przeciwnik** ma najwyższą szansę wygranej.
> Sam by sobie strzelał w stopę.

### Untried preferred

[isolation.py:221-225](isolation.py#L221-L225)

```python
unvisited_actions = [
    action for action, child in self.children.items() if child.times_chosen == 0
]
if len(unvisited_actions) > 0:
    return random.choice(unvisited_actions)
```

Dzieci, które jeszcze nigdy nie były wybrane, mają w UCB **dzielenie przez
zero** w członie eksploracyjnym (formalnie: nieskończony bonus). Zamiast
liczyć nieskończoności, kod ich preferuje wprost: gdy jakieś dzieci są
nieodwiedzone, wybierz losowo z nich.

Efektywnie to znaczy, że każda akcja zostanie sprawdzona **co najmniej raz**,
zanim algorytm zacznie balansować eksplorację z eksploatacją.

### `parent_visits = max(1, self.times_chosen)`

[isolation.py:227](isolation.py#L227)

`log(0)` to `-∞`. Ta linia broni się przed scenariuszem, w którym rodzic ma
0 odwiedzin (bo np. select wywołane jest na nowo dodanym węźle przed
backpropagacją). W praktyce w głównej pętli to się nie zdarza, ale jest to
defensywna asercja.

### Tryb `final=True`

[isolation.py:210-219](isolation.py#L210-L219)

```python
if final:
    best_visit_count = max(
        child.times_chosen for child in self.children.values()
    )
    best_actions = [
        action
        for action, child in self.children.items()
        if child.times_chosen == best_visit_count
    ]
    return random.choice(best_actions)
```

Kiedy MCTS zakończył iteracje i ma wybrać ruch do faktycznego wykonania,
**nie używa** UCB — używa **najczęściej odwiedzanego dziecka**.

Dlaczego nie UCB? Bo UCB premiuje rzadko sprawdzane akcje (przez bonus
eksploracyjny). To dobre w trakcie eksploracji drzewa, ale na końcu chcemy
najbardziej **wiarygodnej** akcji. Liczba odwiedzin lepiej oddaje pewność
algorytmu — często odwiedzane dziecko to to, w które algorytm „uwierzył”.

### Czemu nie najwyższa średnia wartość?

Mogłoby się wydawać, że na końcu wybierzemy dziecko o najwyższym
`1 - child.value`. W praktyce **ilość odwiedzin** koreluje z wartością (bo UCB
naturalnie pcha tam, gdzie wartość jest wysoka), a jest **bardziej stabilna**
— mniej wrażliwa na pojedynczy „szczęśliwy” rollout. To powszechna
heurystyka w implementacjach MCTS.

---

## 5. Reużywanie drzewa między ruchami

Wyobraź sobie, że MCTS spędził 1 sekundę myśląc nad swoim pierwszym ruchem
i zbudował drzewo z 10000 węzłami. Następnie wykonuje ruch, przeciwnik
odpowiada, i znowu MCTS musi wybrać. Czy zaczynamy od zera?

Nie — możemy **zachować** drzewo i przesunąć jego korzeń.

### `register_opponent_action`

[isolation.py:321-324](isolation.py#L321-L324)

```python
def register_opponent_action(self, action: tuple[int, int]) -> None:
    if self.root_node is not None:
        self.root_node.expand()
        self._step_down(action)
```

Kiedy przeciwnik wykonuje ruch:
1. Jeśli nasz korzeń jeszcze nie jest rozwinięty (np. bo nie zdążyliśmy go
   wybrać przez UCB), rozwiń go.
2. Przesuń korzeń do dziecka odpowiadającego ruchowi przeciwnika.

```python
def _step_down(self, action: tuple[int, int]) -> None:
    new_root = self.root_node.children[action]
    new_root.parent = None
    self.root_node = new_root
```

`new_root.parent = None` — ważne! Inaczej `backpropagate` próbowałaby
propagować wynik w górę nieistniejącej już części drzewa.

### Po naszym ruchu

[isolation.py:317-318](isolation.py#L317-L318)

```python
action = self.root_node.select(final=True)
self._step_down(action)
return action
```

Po wybraniu ruchu robimy ten sam `_step_down` — nasz nowy korzeń to dziecko,
do którego prowadziła wybrana akcja. Tam już rozważa się ruch przeciwnika.

> **Korzyść:** w kolejnej rundzie myślenia algorytm zaczyna z drzewem, które
> już ma trochę wiedzy. To znacząco poprawia jakość decyzji w środku partii,
> gdy budżet czasu jest ten sam, ale liczba „efektywnych” iteracji rośnie.

---

## 6. Implementacja — `Board` i logika gry

Już omówione w sekcji 2, ale dla porządku — kluczowe klasy:

- **`Colour`** ([isolation.py:10-15](isolation.py#L10-L15)) — `Enum` z metodą
  `flip()` zwracającą przeciwnika.
- **`Board`** ([isolation.py:18-109](isolation.py#L18-L109)) — stan planszy +
  metody `moves_for`, `apply_move`, `to_state_str`, `from_state_str`,
  `duplicate`.
- **`Player`** (Protocol, [isolation.py:112-119](isolation.py#L112-L119)) —
  interfejs gracza: `choose_action(board, current_player)` i
  `register_opponent_action(action)`.
- **`RandomPlayer`** ([isolation.py:178-184](isolation.py#L178-L184)) —
  najprostszy gracz, wybiera ruch losowo. Używany jako baseline i jako
  „rollout policy” w symulacjach MCTS.
- **`Game`** ([isolation.py:122-175](isolation.py#L122-L175)) — orkiestrator
  pojedynczej partii.

---

## 7. Implementacja — `MCTSNode`

[isolation.py:187-291](isolation.py#L187-L291)

Każdy węzeł drzewa MCTS przechowuje:

```python
class MCTSNode:
    def __init__(self, board: Board, current_player: Colour, c_coefficient: float):
        self.parent: Optional[MCTSNode] = None         # rodzic (None = korzeń)
        self.leaf: bool = True                          # czy nie ma jeszcze dzieci
        self.terminal: bool = False                     # czy stan końcowy
        self.times_chosen: int = 0                      # licznik odwiedzin
        self.value: float = 0.5                         # średnia wartość (perspektywa current_player)
        self.children: dict[tuple[int, int], MCTSNode] = dict()
        self.board: Board = board
        self.current_player: Colour = current_player
        self.c_coefficient: float = c_coefficient
```

### Dlaczego `value = 0.5` na start?

To jest **prior** algorytmu. Zanim cokolwiek wiemy o węźle, zakładamy, że
szanse są równe (50/50). Gdy zbierzemy obserwacje, wartość się zmieni.

> Mała pułapka: ten prior działa tylko dla wewnętrznych węzłów. Gdy `select`
> sprawdza nieodwiedzone dziecko, używa fast-path'a (preferuje untried), więc
> początkowa wartość 0.5 nie wpływa na wybór.

### `expand()`

[isolation.py:244-257](isolation.py#L244-L257)

```python
def expand(self) -> None:
    if not self.terminal and self.leaf:
        legal_moves = self.board.moves_for(self.current_player)
        if len(legal_moves) > 0:
            self.leaf = False
            oponent = self.current_player.flip()
            for move in legal_moves:
                child_board = self.board.duplicate()
                child_board.apply_move(self.current_player, move)
                child = MCTSNode(child_board, oponent, self.c_coefficient)
                child.parent = self
                self.children[move] = child
        else:
            self.terminal = True
```

Krok po kroku:
1. Jeżeli węzeł jest już rozwinięty albo terminalny, nic nie rób.
2. Wygeneruj wszystkie legalne ruchy.
3. Jeśli nie ma żadnego, węzeł jest **terminalny** (gracz na ruchu przegrywa).
4. Inaczej: dla każdego ruchu stwórz nowe dziecko z **kopiowaną** planszą,
   wykonaną akcją i odwróconym graczem (przeciwnik teraz na ruchu).

`leaf = False` po rozwinięciu — od teraz `select` będzie iterować przez
dzieci, a nie zwracać ten węzeł.

### `simulate()`

[isolation.py:259-275](isolation.py#L259-L275)

```python
def simulate(self) -> Colour:
    if not self.terminal:
        game = Game(
            RandomPlayer(),
            RandomPlayer(),
            self.board.duplicate(),
            self.current_player,
        )
        game.run(verbose=False)
        return game.winner
    else:
        return self.current_player.flip()
```

Dwie ścieżki:
1. **Stan nieterminalny** — uruchom grę z aktualnego stanu planszy
   (`duplicate()` żeby nie zaburzać oryginału!) z dwoma `RandomPlayer`'ami.
   Każdy gracz wybiera ruch losowo. Gra się kończy, kiedy ktoś nie ma legalnego
   ruchu. Zwracamy zwycięzcę.
2. **Stan terminalny** — w nim gracz na ruchu nie ma legalnego ruchu, więc
   przegrywa. Zwycięzca to przeciwnik (`current_player.flip()`).

> **Czemu losowy rollout?** Jest szybki. MCTS opiera się na statystyce z
> *wielu* rolloutów — pojedynczy nie musi być dobry, ważne że jest szybki i
> nieobciążony. Bardziej zaawansowane wersje (np. AlphaGo) zastępują random
> rollout siecią neuronową, ale to inna historia.

### `backpropagate(winner)`

[isolation.py:277-291](isolation.py#L277-L291)

```python
def backpropagate(self, winner: Colour) -> None:
    self.times_chosen += 1
    result = 1.0 if winner == self.current_player else 0.0
    self.value += (result - self.value) / self.times_chosen

    if self.parent is not None:
        self.parent.backpropagate(winner)
```

Krok po kroku:
1. Inkrement licznika odwiedzin.
2. Wynik z perspektywy **gracza, który ma ruch w tym węźle**: 1.0 jeśli
   wygrał, 0.0 jeśli przegrał.
3. Aktualizacja średniej inkrementalnej (jak w Labie 1):
   ```
   Q_n+1 = Q_n + (R_n+1 - Q_n) / (n+1)
   ```
   Wczytaj sobie sekcję 3.3 z wytłumaczenia Laba 1 — to ten sam wzór.
4. Rekurencyjnie wywołaj na rodzicu, jeśli istnieje.

### Subtelność: ten sam zwycięzca, różne wartości

Załóżmy, że Red wygrał symulację. Propagujemy w górę:
- W węźle gdzie Red ma ruch: `result = 1.0` (Red wygrał, jest jego ruch w tym
  węźle, więc dla niego dobry znak).
- W węźle gdzie Blue ma ruch: `result = 0.0` (Red wygrał, więc Blue
  przegrał, a Blue ma tu ruch — zły znak).

To dokładnie ta sama logika jak `1 - child.value` w UCB. Wartość węzła
zawsze jest „z perspektywy aktualnego gracza”, a różne węzły mają różnych
graczy.

> **Komentarz z PDF:** „fakt, iż np. gracz czerwony wygrał partię ma inny
> wpływ na wartościowanie jego węzłów... a inny na wartościowanie węzłów,
> w których ruch musiał wykonać jego przeciwnik”. To dokładnie ten obrót
> perspektyw, który robi linijka `result = 1.0 if winner == self.current_player else 0.0`.

### `select()`

[isolation.py:199-242](isolation.py#L199-L242)

Już omówione w sekcji 4. Trzy ścieżki:
1. `final=True` — zwróć dziecko najczęściej odwiedzane (deterministyczna,
   stabilna decyzja końcowa).
2. Są nieodwiedzone dzieci — losowo wybierz jedno z nich (aby każda akcja
   była sprawdzona przynajmniej raz).
3. Wszystkie dzieci były odwiedzone — wybierz po UCB, używając
   `1 - child.value` jako exploitation.

---

## 8. Implementacja — `MCTSPlayer`

[isolation.py:294-341](isolation.py#L294-L341)

```python
class MCTSPlayer(Player):
    def __init__(self, time_limit: float, c_coefficient: float):
        self.time_limit: float = time_limit
        self.root_node: Optional[MCTSNode] = None
        self.c_coefficient: float = c_coefficient
```

Pola:
- `time_limit` — sekundy na jeden ruch.
- `root_node` — bieżący korzeń drzewa (zachowywany między ruchami).
- `c_coefficient` — parametr eksploracji UCB.

### `choose_action`

[isolation.py:300-319](isolation.py#L300-L319)

```python
def choose_action(self, board: Board, current_player: Colour) -> tuple[int, int]:
    if self.root_node is None:
        self.root_node = MCTSNode(
            board.duplicate(), current_player, self.c_coefficient
        )

    start_time = time.time()
    while True:
        self._mcts_iteration()
        current_time = time.time()
        elapsed_time = current_time - start_time
        if elapsed_time >= self.time_limit:
            break

    action = self.root_node.select(final=True)
    self._step_down(action)
    return action
```

Krok po kroku:
1. Jeśli korzeń nie istnieje (pierwszy ruch w grze), stwórz go.
2. Pętla **iteracji MCTS** dopóki nie minie `time_limit`.
3. Wybierz ruch końcowy (`final=True` → najczęściej odwiedzane dziecko).
4. Przesuń korzeń do tego dziecka (zachowujemy poddrzewo).
5. Zwróć akcję.

Im więcej iteracji, tym lepsza decyzja — ale fundamentalnie ograniczone czasem.

---

## 9. Eksperymenty zrealizowane

W [run_experiments.py](run_experiments.py) zrobione są następujące pojedynki
(każdy 100 partii, plansza 7×5):

- **Random vs Random** — baseline bez planowania.
- **MCTS 5 ms / 10 ms / 20 ms, c=0.5** — porównanie wpływu czasu namysłu.
- **MCTS 20 ms, c=0.1 / 0.5 / 1.4** — porównanie współczynnika eksploracji.
- **Random vs MCTS 20 ms, c=0.5** — sprawdzenie MCTS jako drugiego gracza.
- **MCTS 20 ms vs MCTS 20 ms** — porównanie dwóch agentów MCTS o tych samych parametrach.
- **MCTS 10 ms vs MCTS 20 ms** — sprawdzenie wpływu czasu namysłu w pojedynku dwóch agentów MCTS.

Wyniki zapisane są do [results/mcts_results.csv](results/mcts_results.csv), a
wykresy PNG do `results/winrate_by_time.png` i `results/winrate_by_c.png`.

Statystyka **„średnia liczba ruchów partii”** (`avg_moves`) jest dodatkowym
sygnałem jakości — krótsze partie świadczą o tym, że MCTS znajduje
„zwycięskie sekwencje” szybciej.

---

## 10. Słowniczek pojęć

### Gra dwuosobowa o sumie zerowej
Gra, w której wygrana jednego gracza = przegrana drugiego. Suma wyników wynosi
zero. Przykłady: szachy, Go, Isolation.

### Drzewo gry
Struktura, w której węzły to stany gry, a krawędzie to ruchy. Korzeń =
aktualny stan, liście = stany terminalne.

### MCTS (Monte Carlo Tree Search)
Algorytm wybierania ruchu w grze przez budowanie drzewa i ocenianie ruchów na
podstawie wielu losowych symulacji.

### Cztery fazy MCTS
1. **Selection** — zejście od korzenia przez UCB.
2. **Expansion** — dodanie dzieci do liścia.
3. **Simulation (rollout)** — losowa dogrywka do końca.
4. **Backpropagation** — propagacja wyniku w górę drzewa.

### UCB1
`UCB(a) = średnia + c·√(ln(N) / n)`. Wybór akcji balansujący eksploatację
(wysoka średnia) i eksplorację (mała liczba odwiedzin).

### Rollout
Losowa rozgrywka od bieżącego stanu do końca gry, używana w fazie symulacji
MCTS. Cel: szybko (kosztem dokładności) oszacować, czy stan jest dobry.

### Exploration coefficient `c`
Parametr UCB regulujący siłę eksploracji. Większe `c` = więcej losowych
sprawdzeń. Mniejsze = więcej zaufania do dotychczasowych ocen. Klasyczna
wartość teoretyczna `c = √2 ≈ 1.414`, ale w praktyce częściej `c ∈ [0.1, 1.0]`
działa lepiej.

### Liść drzewa MCTS
Węzeł, który nie ma jeszcze rozwiniętych dzieci (`leaf == True` w kodzie).
Kolejna iteracja MCTS, która do niego dotrze, wykona Expansion + Simulation.

### Węzeł terminalny
Stan końcowy gry — nie ma legalnych ruchów. W kodzie `terminal == True`. Nie
trzeba go rozwijać, bo wynik jest znany.

### Time limit
Budżet czasu na pojedynczą decyzję. MCTS wykonuje tyle iteracji, ile zdąży.
Im dłużej, tym lepsza decyzja, ale wolniejsza gra.

### Final move selection
Sposób wyboru końcowego ruchu (po zakończeniu iteracji MCTS). Standardowo
**najczęściej odwiedzane dziecko** (Robust Child), nie najwyższe UCB ani
najwyższa średnia wartość.
