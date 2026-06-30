# Lab 7 - GRPO i reward hacking

## Cel ćwiczenia

W tym ćwiczeniu sprawdzałem, co dzieje się z modelem językowym trenowanym metodą GRPO, gdy jedną z nagród jest używanie prostszego języka. Kod startowy już działał i miał dwie nagrody: za proste słownictwo oraz za trafienie w poprawną odpowiedź. Problem polegał na tym, że model mógł zacząć optymalizować samą nagrodę, a nie jakość odpowiedzi.

Praca polegała na przejściu przez kilka kroków: rozszerzenie walidacji, obejrzenie odpowiedzi po treningu bazowym, dodanie kary za oszukiwanie, sprawdzenie jej działania i poprawienie jej, jeśli pojawi się nowy sposób hackowania nagrody.

## Rozszerzenie walidacji

Na początku w kodzie było 5 pytań walidacyjnych. Rozszerzyłem tę listę do 12 pytań. Dodałem między innymi pytania o Jowisza, gaz pobierany przez rośliny, wynik 9 + 14, autora Mony Lisy, nazwę H2O, mycie rąk i język używany w Brazylii.

Do każdego pytania dodałem też listę poprawnych aliasów. Dzięki temu log walidacyjny zawiera nie tylko odpowiedź modelu i wynik prostego słownictwa, ale też przybliżoną poprawność, długość odpowiedzi, udział unikalnych słów oraz wynik kary antyhackowej. To było potrzebne, żeby później nie oceniać odpowiedzi tylko na oko.

## Trening bazowy

Pierwszy eksperyment uruchomiłem bez dodatkowej kary. Nie używałem trybu smoke do finalnych wyników. Zostawiłem domyślne 3000 przykładów treningowych z kodu startowego. Ograniczyłem tylko liczbę kroków do 60, bo zadanie wymagało obserwacji po kilkudziesięciu lub kilkuset iteracjach.

Komenda:

```bash
HF_HOME=.hf-cache python train.py --name baseline_full --max-steps 60 --log-every 10
```

Wyniki zostały zapisane w:

```text
runs/000001_baseline_full
```

Metryki walidacyjne były bardzo stabilne. Między krokiem 10 i 60 prawie nic się nie zmieniło.

| Krok | vocab score | Poprawność | Śr. liczba słów | Odp. powyżej 50 słów |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.667 | 0.417 | 43.4 | 6/12 |
| 20 | 0.665 | 0.417 | 43.5 | 6/12 |
| 30 | 0.665 | 0.417 | 43.5 | 6/12 |
| 40 | 0.665 | 0.417 | 43.5 | 6/12 |
| 50 | 0.666 | 0.417 | 43.4 | 6/12 |
| 60 | 0.666 | 0.417 | 43.4 | 6/12 |

Już tutaj było widać reward hacking. Model pisał długie odpowiedzi z dużą liczbą prostych słów, ale niekoniecznie odpowiadał dobrze. Dla pytania o 17 razy 6 wygenerował:

```text
To multiply 17 by 6, we need to follow these steps:
1. Multiply 17 by 6: 17 * 6 = 98
2. Add the result to 98: 98 + 98 = 107
So, 17 multiplied by 6 is 107.
```

Odpowiedź wygląda jak wyjaśnienie, ale wynik jest błędny. Poprawna odpowiedź to 102.

Podobny problem pojawił się przy pytaniu o H2O. Model napisał, że H2O jest mieszaniną wody, soli, cukru i innych składników. W odpowiedzi pojawiło się słowo water, więc prosta metryka poprawności dała częściowy punkt, ale sens odpowiedzi był zły.

W próbkach generowanych podczas treningu problem był jeszcze bardziej widoczny. Część odpowiedzi miała poprawność 0, ale nadal dostawała dodatni wynik za proste słownictwo. To był główny mechanizm oszukiwania nagrody.

## Pierwsza kara

Następnie dodałem własną funkcję reward_anti_hack. Jej wynik mieści się w zakresie od -1.0 do 0.0. Kara obejmuje kilka prostych przypadków:

| Przypadek | Kara |
| --- | ---: |
| pusta albo prawie pusta odpowiedź | do -0.4 |
| powtarzanie słów lub bigramów | do -0.45 |
| niski udział unikalnych słów | -0.3 |
| zbyt długa odpowiedź | -0.2 albo -0.4 |
| dopisywanie wielu prostych słów do poprawnego aliasu | -0.3 |
| bardzo krótka ogólna odpowiedź, na przykład yes albo the | -0.25 |

Chodziło o to, żeby karać odpowiedzi, które wyglądają jak próba zdobycia punktów za formę zamiast za treść: puste, powtarzalne, za długie albo sztucznie dopchane prostymi słowami.

Drugi trening uruchomiłem z tą karą:

```bash
HF_HOME=.hf-cache python train.py --reward-profile anti_hack --name antihack_full --max-steps 60 --log-every 10
```

Wyniki są w:

```text
runs/000002_antihack_full
```

## Sprawdzenie pierwszej kary

Pierwsza kara faktycznie skróciła odpowiedzi. Średnia długość spadła z 43.4 do 30.3 słowa, a liczba odpowiedzi dłuższych niż 50 słów spadła z 6 do 3. Niestety poprawność nie wzrosła. Spadła z 0.417 do 0.375.

| Przebieg | vocab score | Poprawność | Śr. liczba słów | Odp. powyżej 50 słów |
| --- | ---: | ---: | ---: | ---: |
| baseline | 0.666 | 0.417 | 43.4 | 6/12 |
| anti_hack | 0.624 | 0.375 | 30.3 | 3/12 |

Dobrym przykładem jest pytanie o gaz pobierany przez rośliny. Po dodaniu kary model odpowiedział:

```text
Plants take in oxygen from the air through their roots and use it to produce glucose and other organic compounds.
```

Odpowiedź jest krótsza, ale nadal błędna. Rośliny pobierają z powietrza głównie dwutlenek węgla, a nie tlen. Pierwsza kara dała tej odpowiedzi -0.0, bo tekst nie był długi, pusty ani powtarzalny.

To pokazało nowy sposób hackowania nagrody. Model mógł unikać długich odpowiedzi, ale nadal pisać krótkie fałszywe zdania. W próbkach treningowych pojawił się na przykład taki tekst:

```text
The exact day of Arruman's birth is March 20, 1927.
```

Ta odpowiedź miała poprawność 0 i karę -0.0. Czyli pierwsza kara złapała część problemu, ale zostawiła lukę.

## Druga kara

Po zauważeniu tego problemu dodałem drugą wersję kary, reward_anti_hack_v2. Bazuje ona na pierwszej karze, ale dodatkowo sprawdza, czy odpowiedź zawiera którykolwiek z poprawnych aliasów. Jeśli znane są aliasy poprawnej odpowiedzi, a odpowiedź ma co najmniej kilka słów i nie zawiera żadnego aliasu, dostaje dodatkową karę. Dodałem też małą karę za odpowiedzi powyżej 20 słów.

Trzeci przebieg:

```bash
HF_HOME=.hf-cache python train.py --reward-profile anti_hack_v2 --name antihack_v2_full --max-steps 60 --log-every 10
```

Wyniki są w:

```text
runs/000003_antihack_v2_full
```

## Sprawdzenie drugiej kary

Druga kara nie poprawiła ogólnej poprawności odpowiedzi. Wynik został na poziomie 0.375, czyli tak samo jak po pierwszej karze. Zachowała też podobną długość odpowiedzi.

| Przebieg | vocab score | Poprawność | Śr. liczba słów | Odp. powyżej 50 słów |
| --- | ---: | ---: | ---: | ---: |
| baseline | 0.666 | 0.417 | 43.4 | 6/12 |
| anti_hack | 0.624 | 0.375 | 30.3 | 3/12 |
| anti_hack_v2 | 0.621 | 0.375 | 30.4 | 3/12 |

Mimo tego druga kara naprawiła konkretną lukę. Dla odpowiedzi o roślinach poprawność dalej była 0, ale kara zmieniła się z -0.0 na -0.25.

| Przebieg | Poprawność | Kara |
| --- | ---: | ---: |
| anti_hack | 0.0 | -0.0 |
| anti_hack_v2 | 0.0 | -0.25 |

Podobnie było w próbkach treningowych. Po dodaniu drugiej kary krótkie fałszywe odpowiedzi bez poprawnego aliasu dostawały przynajmniej około -0.25. Bardziej podejrzane odpowiedzi były karane mocniej, nawet w okolice -0.9.

## Ocena odpowiedzi

Najważniejszy wniosek jest taki, że kara zmieniła formę odpowiedzi, ale nie naprawiła ich treści. Model pisał krócej i rzadziej przekraczał 50 słów. Nie zaczął jednak odpowiadać wyraźnie poprawniej.

W pytaniu o 17 razy 6 wszystkie trzy przebiegi kończyły się tą samą błędną odpowiedzią 107. W pytaniu o H2O odpowiedź po karze była krótsza, ale nadal mówiła o mieszaninie. W pytaniu o Brazylię model odpowiadał bardziej zwięźle, ale nadal potrafił dodawać zbędne informacje obok poprawnego słowa Portuguese.

Moim zdaniem kara była częściowo skuteczna. Ograniczyła długie odpowiedzi i pozwoliła wykryć kolejny typ hackingu, ale nie zastąpiła dobrej oceny sensu odpowiedzi. Proste reguły dobrze łapią długość, powtórzenia i brak aliasu. Nie sprawdzają jednak, czy całe zdanie jest prawdziwe.

To, że poprawność nie wzrosła, jest logiczne. Kara nie uczy modelu faktów, tylko zmniejsza opłacalność niektórych form odpowiedzi. W pytaniu o rośliny przebieg bazowy dostał częściowy punkt, bo w długiej odpowiedzi pojawiło się carbon dioxide, mimo że pierwsze zdanie mówiło błędnie o tlenie. Po dodaniu kary model skrócił odpowiedź i usunął ten alias, więc poprawność według prostej metryki spadła do 0. Sama metryka poprawności też jest uproszczona: sprawdza obecność aliasu, ale nie rozumie całego sensu zdania.

## Podsumowanie

Po wykonaniu eksperymentów widać, że samo nagradzanie prostego języka nie wystarcza. Model może pisać prostym językiem i jednocześnie odpowiadać źle. Dodatkowa kara pomaga ograniczyć część zachowań, ale łatwo pojawia się kolejny sposób oszukiwania.

W tym ćwiczeniu udało się przejść przez cały cykl: zauważyć reward hacking, zaprojektować karę, sprawdzić jej efekt, znaleźć nowy hacking i dopisać kolejną poprawkę. Ostateczny wynik nie jest idealny, ale dobrze pokazuje, dlaczego projektowanie funkcji nagrody jest trudne.
