# Lab 4 - Actor-Critic TD(0)

## Cel

Celem laboratorium było uzupełnienie algorytmu Actor-Critic z aktualizacją TD(0), a następnie sprawdzenie go w środowiskach CartPole i LunarLander. Kod startowy zostawiłem możliwie bez zmian. W pliku solution.py uzupełniłem tylko miejsca oznaczone jako TODO: wybór akcji, funkcję straty oraz budowę wariantu z osobnymi trzonami aktora i krytyka.

Środowisko uruchamiałem przez uv na Pythonie 3.12. Keras działał na backendzie torch.

## Implementacja

Wybór akcji polega na obliczeniu softmaxa z logitów aktora, konwersji rozkładu do NumPy, normalizacji i wylosowaniu akcji. Dzięki temu agent podczas treningu korzysta z polityki stochastycznej, a nie wybiera zawsze największego prawdopodobieństwa.

Strata jest liczona z użyciem jednego kroku TD. Dla stanu terminalnego celem jest sama nagroda. Dla zwykłego przejścia celem jest nagroda plus zdyskontowana wartość następnego stanu. Różnica między celem a wartością obecnego stanu daje błąd TD. Krytyk minimalizuje kwadrat tego błędu, a aktor używa go jako sygnału, czy wybrana akcja była lepsza czy gorsza od oczekiwań. Gradient odcinam w dwóch miejscach. W celu TD odcinam wartość następnego stanu, żeby krytyk traktował ją jako stały punkt odniesienia, a nie obniżał jej zamiast podnosić wartość stanu obecnego. W stracie aktora odcinam sam błąd TD, żeby aktor poprawiał się przez zmianę własnego zachowania, a nie przez manipulowanie krytykiem.

Dodałem też składnik entropii. Dla LunarLandera domyślne beta wynosiło 0.01, a w ostatnim eksperymencie zostało ustawione na 0. Osobne trzony sieci zbudowałem jako dwa niezależne tory: jeden dla aktora i jeden dla krytyka. Każdy ma dwie warstwy ukryte z aktywacją tanh.

Zanim puściłem dłuższe treningi, odpaliłem kod na kilku krokach CartPole, żeby zobaczyć, czy w ogóle się liczy i czy strata oraz gradienty wychodzą sensowne, a nie NaN. Dopiero potem ruszyłem z właściwymi eksperymentami.

## Zestawienie wyników

Dwie miary, których używam niżej. Średnia treningowa to średnia krocząca nagrody z okna 100 epizodów, liczona na bieżąco podczas uczenia (to ona decyduje o progu rozwiązania). Ocena zachłanna to test już zapisanego modelu: wczytuję go, wybieram akcję przez argmax bez losowania i uśredniam nagrodę z 10 epizodów na seedach od 0 do 9.

| Eksperyment | Wynik |
| --- | --- |
| CartPole, wspólny trzon | najlepszy checkpoint ep200 dawał 500.0 w ocenie zachłannej, ale model finalny spadł do 9.4 |
| CartPole, osobne trzony | model finalny dawał 500.0 w ocenie zachłannej |
| CartPole, sieć 32 i 32 | checkpoint ep600 dawał 500.0 w ocenie zachłannej, ale model finalny spadł do 9.4 |
| CartPole, krok uczenia 0.01 | model finalny miał 9.4 w ocenie zachłannej, uczenie praktycznie się nie udało |
| LunarLander, beta 0.01 | rozwiązany w epizodzie 2504, średnia treningowa 202.0 |
| LunarLander, beta 0 | rozwiązany w epizodzie 2380, średnia treningowa 201.9 |

## CartPole

Pierwszy trening uruchomiłem dla standardowej konfiguracji: wspólny trzon sieci, warstwy 128 i 128, krok uczenia 0.001. Potem powtarzałem go ze zmianami: osobne trzony aktora i krytyka, mniejsza sieć 32 i 32 oraz większy krok uczenia 0.01.

Od razu ważne zastrzeżenie. Żaden wariant CartPole nie przekroczył formalnego progu rozwiązania, czyli średniej treningowej 475 w oknie 100 epizodów. Na wykresach średnia krocząca nagrody nigdzie nie dochodzi do tej linii, w baseline maksima to około 440. Wartości 500 w tabeli pochodzą z oceny zachłannej pojedynczych checkpointów, a nie ze średniej treningowej.

![CartPole baseline](experiments/cartpole_baseline/plots_cartpole/learning_01975.png)

Baseline dość szybko nauczył się dobrej polityki. Checkpoint z epizodu 200 dawał 500 punktów w każdym z 10 epizodów oceny zachłannej. Później trening nie był stabilny i model finalny spadł do średniej 9.4. To dobrze pokazuje, że w prostym Actor-Critic dobra polityka może zostać zepsuta przez dalsze aktualizacje.

Na tym wykresie najlepiej widać też zależność między błędem TD a nagrodą. Kiedy między epizodami 1100 a 1500 polityka się zapada i nagroda spada do około 15 punktów, średni błąd TD jednocześnie spada prawie do zera. To ma sens, bo zapadnięta polityka robi w kółko to samo i krytyk bez trudu przewiduje jej niskie wartości. Duży błąd pojawia się natomiast w okresach niestabilności i przejść, a na samym końcu treningu, gdy wagi znowu się rozjeżdżają, MSE skacze do około 180. Sam niski błąd TD nie oznacza więc dobrej polityki, tylko tyle, że krytyk jest zgodny z tym, co aktualnie robi aktor.

![CartPole osobne trzony](experiments/cartpole_separate/plots_cartpole/learning_01975.png)

Wariant z osobnymi trzonami aktora i krytyka wypadł najlepiej pod względem modelu końcowego. Finalny model dawał 500 punktów w każdym z 10 epizodów oceny zachłannej, czyli jego polityka nie zapadła się tak jak w baseline. W tym sensie rozdzielenie reprezentacji pomogło na stabilność końcówki, choć sam przebieg treningu nadal był skokowy.

![CartPole mała sieć](experiments/cartpole_small/plots_cartpole/learning_01975.png)

Mniejsza sieć 32 i 32 też potrafiła nauczyć się zadania, checkpoint z epizodu 600 dawał 500 punktów w ocenie zachłannej. Model finalny znowu jednak spadł do 9.4. Duża pojemność nie jest więc konieczna do nauczenia CartPole, ale nie rozwiązuje to problemu stabilności.

![CartPole duży krok uczenia](experiments/cartpole_high_lr/plots_cartpole/learning_01975.png)

Wariant z krokiem uczenia 0.01 praktycznie się nie udał. Agent zostawał przy bardzo krótkich epizodach, a finalny wynik w ocenie zachłannej to około 9.4. Większy krok nie przyspieszył uczenia, tylko rozwalił aktualizacje.

Na koniec probe krytyka. Dla dobrego checkpointu baseline (ep200) stan z pionowym kijkiem i zerowymi prędkościami dostał wartość 83.489, stan z kijkiem szybko przechylającym się w prawo 42.826, a stan z wagonikiem blisko prawej krawędzi 52.637. Dla modelu z osobnymi trzonami (finalnego) było to odpowiednio 87.900, 17.455 i 59.290. Porównuję tu najlepszy checkpoint baseline z finalnym modelem osobnych trzonów, bo to akurat te modele, które realnie działały. W obu stabilny stan jest oceniany wyżej niż stan z szybkim przechyleniem, co jest zgodne z intuicją. Przy wagoniku blisko prawej krawędzi model z osobnymi trzonami wybierał ruch w lewo, czyli od krawędzi.

## LunarLander

Dla LunarLandera użyłem warstw 256 i 256, kroku uczenia 0.0003 i współczynnika entropii 0.01. To środowisko jest wyraźnie trudniejsze od CartPole i potrzebowało dłuższego treningu.

![LunarLander beta 0.01](experiments/lunar_entropy/plots_lunar/learning_02500.png)

Wariant z entropią rozwiązał środowisko w epizodzie 2504, ze średnią treningową 202.0. Tutaj próg 200 został przekroczony naprawdę, inaczej niż w CartPole. Początek był słaby, potem agent stopniowo przechodził do dodatnich wyników, choć po drodze zdarzały się spadki. W ocenie zachłannej na 10 epizodach dał średnią 180.5, najlepszy epizod 277.8, najgorszy 20.1.

Co do strategii: agent używał wszystkich akcji. Główny silnik odpalał głównie podczas opadania, czyli gdy trzeba było wyhamować prędkość pionową, i dla modelu z entropią stanowił około 32.7% akcji. Silniki boczne służyły do korekty przechyłu. Dla ręcznie dobranych stanów tuż przed lądowaniem, z nogami na podłożu, model wybierał brak akcji, przy silnym przechyleniu w prawo prawy silnik boczny, a przy stanie wymagającym korekty w lewo lewy silnik boczny. Wartości krytyka dla tych stanów były dodatnie: 57.756, 63.355 i 40.373.

![LunarLander beta 0](experiments/lunar_no_entropy/plots_lunar/learning_02350.png)

Na końcu ustawiłem entropię na 0 i powtórzyłem trening. Ten wariant też rozwiązał środowisko, w epizodzie 2380, ze średnią treningową 201.9. W ocenie zachłannej finalny model dał nawet wyższą średnią, 255.4, najgorszy epizod 201.6, najlepszy 302.8. Mimo lepszego wyniku końcowego przebieg bez entropii był bardziej poszarpany. Średnia krocząca spadła w okolicach epizodu 500 nawet do około -550, a potem kilka razy wracała do dobrych wyników i znowu się cofała. Model bez entropii częściej sięgał po główny silnik, około 43.5% akcji, ale dla tych samych ręcznie dobranych stanów reagował tak samo jak model z entropią.

W tym konkretnym przebiegu brak entropii nie doprowadził do trwałego zapadnięcia polityki ani do gorszego wyniku końcowego. Nie traktuję tego jednak jako dowodu, że entropia jest zbędna, bo oba treningi miały inne losowania, a prosty Actor-Critic ma dużą wariancję.

## Wnioski

Implementacja Actor-Critic TD(0) działa dla obu środowisk. W CartPole agent potrafił szybko dojść do polityki dającej 500 punktów w ocenie zachłannej, ale żaden wariant nie utrzymał średniej treningowej 475 w oknie 100 epizodów, bo dobra polityka raz po raz była psuta przez kolejne aktualizacje. Najlepiej końcówkę zniósł wariant z osobnymi trzonami, którego model finalny zachował 500 punktów. Mniejsza sieć 32 i 32 wystarczyła do nauczenia zadania, więc 128 i 128 nie było konieczne, a krok uczenia 0.01 całkowicie rozwalił trening.

W LunarLanderze oba warianty przekroczyły próg 200. Brak entropii nie przeszkodził, a w ocenie zachłannej dał nawet lepszy model, choć jego trening był bardziej niestabilny. Najważniejszy wniosek jest taki, że ten prosty Actor-Critic działa, ale jest bardzo wrażliwy na hiperparametry i na losowy przebieg treningu.
