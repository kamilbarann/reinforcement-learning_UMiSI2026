# Lab 3 - Monte Carlo Tree Search w grze Isolation

## Cel

Celem laboratorium było zaimplementowanie agenta Monte Carlo Tree Search i sprawdzenie, czy planowanie oparte na losowych symulacjach daje przewagę nad wyborem losowym. Testy wykonałem w grze Isolation.

## Zasady gry

W grze bierze udział dwóch graczy: czerwony i niebieski. Czerwony rozpoczyna partię. Pierwszy ruch każdego gracza polega na ustawieniu pionka na dowolnym wolnym polu. W kolejnych turach pionek porusza się jak hetman w szachach, czyli o dowolną liczbę pól poziomo, pionowo albo po skosie.

Po wykonaniu ruchu pole, z którego pionek startował, zostaje trwale zablokowane. Zablokowanych pól ani pionka przeciwnika nie można przeskakiwać. Gracz, który w swojej turze nie ma żadnego legalnego ruchu, przegrywa.

## Implementacja MCTS

Każdy węzeł drzewa przechowuje stan planszy, informację o graczu, który ma teraz ruch, liczbę odwiedzin oraz średnią wartość tego stanu. Wartość węzła interpretuję jako ocenę z perspektywy gracza, który ma ruch w tym węźle.

Jedna iteracja MCTS składa się z czterech etapów:

1. Selection - przejście w dół drzewa przez wybieranie akcji według UCB.
2. Expansion - utworzenie dzieci dla wszystkich legalnych ruchów.
3. Simulation - dogranie partii do końca przy użyciu graczy losowych.
4. Backpropagation - cofnięcie wyniku symulacji po ścieżce do korzenia.

Do wyboru ruchu w drzewie użyłem wzoru:

```text
score = exploitation + exploration
```

gdzie:

```text
exploitation = 1 - child.value
exploration = c * sqrt(log(parent_visits) / child_visits)
```

Składnik `1 - child.value` wynika z tego, że po wykonaniu mojego ruchu w potomku kolej ma przeciwnik. Jeśli potomek ma wysoką wartość dla przeciwnika, to z mojej perspektywy taki ruch jest słabszy.

W ostatnim wyborze ruchu agent nie używa już UCB, tylko wybiera akcję, która była najczęściej odwiedzana. Dzięki temu finalny ruch opiera się na najdokładniej sprawdzonej gałęzi drzewa.

## Konfiguracja eksperymentów

Eksperymenty uruchomiłem na planszy 7x5, czyli na rozmiarze z pliku startowego. W każdym wariancie rozegrano 100 partii. W skrypcie eksperymentalnym ustawiłem ziarno losowości `0`, żeby łatwiej porównywać warianty. Warto jednak pamiętać, że agent MCTS działa na limicie czasu, więc na innym komputerze wyniki mogą minimalnie się różnić.

Dane i wykresy zostały wygenerowane przez `run_experiments.py`. Surowe wyniki są zapisane w `results/mcts_results.csv`, a tabele w sprawozdaniu są przygotowane na podstawie tego pliku.

## Wyniki główne

W głównych eksperymentach czerwony gracz był agentem MCTS, a niebieski był agentem losowym. Dla porównania dodałem też wariant Random vs Random.

| Wariant | Wygrane czerwonego | Skuteczność | Średnia liczba ruchów |
|---|---:|---:|---:|
| Random vs Random | 50/100 | 50.0% | 23.2 |
| MCTS 5 ms, c=0.5 | 90/100 | 90.0% | 22.6 |
| MCTS 10 ms, c=0.5 | 97/100 | 97.0% | 22.1 |
| MCTS 20 ms, c=0.5 | 100/100 | 100.0% | 20.6 |
| MCTS 20 ms, c=0.1 | 99/100 | 99.0% | 22.3 |
| MCTS 20 ms, c=1.4 | 97/100 | 97.0% | 20.9 |

![Wpływ czasu namysłu MCTS](results/winrate_by_time.png)

![Wpływ współczynnika eksploracji c](results/winrate_by_c.png)

## Dodatkowe porównania

Dodałem trzy dodatkowe warianty. Pierwszy sprawdza, czy MCTS radzi sobie również jako drugi gracz. Drugi porównuje dwóch agentów MCTS o takich samych parametrach. Trzeci sprawdza, czy większy budżet czasu pomaga także w pojedynku z drugim agentem MCTS.

| Wariant | Wygrane czerwonego | Wygrane niebieskiego | Średnia liczba ruchów |
|---|---:|---:|---:|
| Random vs MCTS 20 ms, c=0.5 | 5/100 | 95/100 | 21.4 |
| MCTS 20 ms vs MCTS 20 ms | 49/100 | 51/100 | 26.7 |
| MCTS 10 ms vs MCTS 20 ms | 40/100 | 60/100 | 26.0 |

## Interpretacja wyników

Wynik Random vs Random wyniósł 50 zwycięstw czerwonego na 100 partii. To jest dokładnie 50%, więc w grze bez planowania nie widać przewagi żadnej strony.

Warianty MCTS przeciwko graczowi losowemu osiągnęły od 90.0% do 100.0% zwycięstw. Już 5 ms namysłu na ruch wystarczyło, żeby agent MCTS wygrał zdecydowaną większość partii. Przy `c=0.5` widać też wyraźny wpływ czasu: 5 ms dało 90 zwycięstw, 10 ms dało 97 zwycięstw, a 20 ms dało komplet 100 zwycięstw.

Wpływ parametru `c` był mniejszy niż sama różnica między MCTS i graczem losowym. Dla `c=0.1`, `c=0.5` i `c=1.4` wyniki były bardzo wysokie: 99%, 100% i 97%. W tym przebiegu najlepsze było `c=0.5`, ale różnice są na tyle małe, że nie traktowałbym tego jako dowodu na uniwersalnie najlepszą wartość parametru.

Bardzo ważny jest wynik Random vs MCTS. Czerwony gracz losowy wygrał 5 partii, a niebieski MCTS wygrał 95 na 100. To pokazuje, że przewaga MCTS nie wynika tylko z tego, że czerwony zaczyna grę.

W pojedynku MCTS vs MCTS czerwony wygrał 49 partii, a niebieski 51. Wynik jest praktycznie remisowy, co pasuje do intuicji: obaj gracze używają tej samej metody i tych samych parametrów.

W wariancie MCTS 10 ms vs MCTS 20 ms czerwony, czyli agent z krótszym czasem namysłu, wygrał 40 partii. Niebieski agent z budżetem 20 ms wygrał 60 partii mimo tego, że grał jako drugi. Ten eksperyment pokazuje, że dodatkowy czas namysłu może mieć znaczenie, gdy przeciwnik też korzysta z MCTS.

## Wnioski

Implementacja MCTS spełniła cel laboratorium. Agent oparty na przeszukiwaniu drzewa Monte Carlo zdecydowanie pokonał gracza losowego na planszy 7x5. Najważniejszy wynik to nie pojedyncza najlepsza konfiguracja, ale sama różnica między RandomPlayer i MCTSPlayer.

Zwiększenie czasu namysłu z 5 ms do 10 ms i 20 ms poprawiło wynik przeciwko graczowi losowemu przy stałym `c=0.5`. Na tej planszy już najkrótszy testowany budżet był wystarczająco dobry, żeby agent wygrywał większość partii, ale dłuższy namysł dawał lepszą skuteczność. Różnica między 10 ms i 20 ms była widoczna także w pojedynku MCTS 10 ms vs MCTS 20 ms.

Dodatkowe eksperymenty potwierdziły, że MCTS jest silniejszy od gracza losowego także wtedy, gdy gra jako drugi. Pojedynek MCTS vs MCTS dał wynik bliski 50%, co jest dobrym testem kontrolnym dla implementacji.

Gdybym miał rozwijać eksperyment dalej, sprawdziłbym większą liczbę partii, większe plansze oraz wariant z limitem liczby iteracji zamiast limitu czasu. Limit iteracji ułatwiłby dokładniejsze porównywanie wyników między różnymi komputerami.
