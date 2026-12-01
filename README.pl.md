# Syntetyczne uderzenia serca EKG z GAN-ów do augmentacji rzadkich arytmii

[English](README.md) | **Polski**

Kod z mojej pracy magisterskiej: modele generatywne, które na żądanie tworzą realistyczne sygnały EKG pojedynczego uderzenia serca. Celem jest wypełnienie luk, jakie rzadkie arytmie zostawiają w danych treningowych klasyfikatorów uderzeń.

## TL;DR

- **Problem.** Klasyfikatory uderzeń serca dobrze uczą się częstych przypadków, a słabo rzadkich, bo rzadkie arytmie są rzadkie w danych. Prawdziwe zapisy EKG pacjentów trudno też zebrać i udostępnić. Czy model może *wygenerować* realistyczne uderzenia wybranego typu, aby wypełnić te luki?
- **Co zbudowałem.** Potok danych na publicznej bazie MIT-BIH Arrhythmia Database i trzy architektury generatywne, sprawdzane po kolei: rekurencyjny TimeGAN, konwolucyjny WGAN-GP oraz, jako model końcowy, **warunkowy GAN, który na żądanie generuje dowolny z 8 typów uderzeń**.
- **Wynik.** W klasie R (blok prawej odnogi pęczka Hisa) klasyfikator trenowany na danych rzeczywistych osiąga u nowych pacjentów **F1 = 0,07**, a trenowany **wyłącznie na syntetycznych uderzeniach** **F1 = 0,85 (precyzja 0,99)** (najlepsze z trzech ustawień, wybrane na pacjentach testowych; zob. Ograniczenia). Bazowy model warunkowy uzyskał w tej klasie **0,00**, bo ignorował żądany typ. We wszystkich 8 klasach dodanie syntetycznych uderzeń do rzeczywistych danych treningowych podnosi macro F1 z **0,369 do 0,435** (pojedynczy przebieg; zob. Ograniczenia).
- **Równie ważne: ograniczenia.** Zysk znika na grubszym poziomie 5 klas. Zysk Hybrid na 8 klasach nie jest spójny między generatorami (V6 i V7 zyskują, warianty z wagą pomocniczego klasyfikatora 0 i 2 nie), więc nie można go przypisać jakości warunkowania, a przy pojedynczych przebiegach jego źródło jest niepewne; najwyraźniejszym efektem warunkowania jest klasa R. Wszystkie liczby pochodzą z pojedynczych przebiegów. Jedna klasa (L) zawodzi w każdym modelu, także w trenowanym na danych rzeczywistych. W teście dwupróbkowym na bezwarunkowym WGAN-GP (tylko uderzenia prawidłowe) głęboki klasyfikator odróżniał uderzenia syntetyczne od rzeczywistych z dokładnością około 99 %; końcowego modelu warunkowego nie testowano w ten sposób. Kolejne sekcje wyjaśniają to wszystko.

## Dlaczego to ważne

Zbiory danych EKG są silnie niezbalansowane. W użytym tu zbiorze testowym uderzenia prawidłowe stanowią 73 % wszystkich uderzeń, a dwie z 8 klas (obie klasy uderzeń zsumowanych, *fusion*) mają po mniej niż 1 %. Model trenowany na takich danych jest trafny „średnio”, a słaby dokładnie tam, gdzie to ważne: na rzadkich, klinicznie istotnych uderzeniach. Dane syntetyczne to jeden ze sposobów na wyrównanie zbioru bez zbierania kolejnych zapisów pacjentów, co jest powolne, drogie i ograniczone przepisami o ochronie prywatności.

Trudność nie polega na *wygenerowaniu* czegoś, co wygląda jak EKG, tylko na wygenerowaniu uderzeń **użytecznych**: muszą nieść kształt charakterystyczny dla swojej klasy, a ten kształt musi przenosić się na pacjentów, których generator nigdy nie widział.

## Słowniczek (po jednej linii)

- **Uderzenie EKG**: mały załamek P, potem ostry szczyt (zespół QRS, którego wierzchołek to załamek R), potem załamek T.
- **Odstęp R-R**: czas między kolejnymi uderzeniami serca (od załamka R do załamka R); opisuje rytm.
- **Odprowadzenie (lead)**: jeden „widok” aktywności elektrycznej serca z elektrod. MIT-BIH ma dwa odprowadzenia w każdym zapisie.
- **Grupy AAMI**: standardowe pogrupowanie typów uderzeń w 5 klas (N, S, V, F, Q), używane do porównywania klasyfikatorów EKG.
- **GAN (Generative Adversarial Network)**: dwie sieci trenowane przeciwko sobie. *Generator* tworzy próbki, a *krytyk* (albo *dyskryminator*) uczy się odróżniać je od prawdziwych.
- **WGAN-GP**: odmiana GAN-a ze stabilniejszym sygnałem uczącym (odległość Wassersteina z karą za gradient, *gradient penalty*).
- **Warunkowy GAN (cGAN)**: GAN, który razem z losowym szumem dostaje etykietę („zrób uderzenie klasy R”).
- **TSTR / TRTR / Hybrid**: trzy sposoby trenowania tego samego klasyfikatora, zawsze **testowanego na danych rzeczywistych innych pacjentów**. TSTR = trening tylko na uderzeniach syntetycznych, TRTR = trening tylko na uderzeniach rzeczywistych (punkt odniesienia), Hybrid = trening na rzeczywistych + syntetycznych.
- **Podział międzypacjentowy (inter-patient split)**: podział według zapisów: uderzenia treningowe i testowe pochodzą z różnych zapisów (pacjentów), z jednym wyjątkiem opisanym w pracy (reguła hybrydowa): zapis 102 należy do zapisów treningowych, ale jego 56 uderzeń klasy f trafia do zbioru testowego. Jest trudniejszy niż podział losowy, ale to uczciwy test uogólniania na nowych pacjentów.
- **Macro F1**: miara F1 uśredniona po klasach z równą wagą, więc rzadkie klasy liczą się tak samo jak częste.
- **Zbalansowana dokładność (balanced accuracy)**: czułość (recall) uśredniona po klasach. **Kappa Cohena (κ)**: zgodność predykcji z prawdziwymi etykietami, skorygowana o zgodność oczekiwaną przypadkowo.

## Co jest w tym repozytorium (a czego nie ma)

| Jest | Nie ma |
|---|---|
| Przygotowanie danych: MIT-BIH → przefiltrowane, wycentrowane na załamku R uderzenia po 256 próbek + cechy rytmu (R-R), podział międzypacjentowy | Wag wytrenowanych modeli: zostały na uczelnianym klastrze GPU |
| Eksperyment A: moja adaptacja TimeGAN-a (dwie przykładowe iteracje z wielu: najwcześniejsza zachowana i końcowa; historia git od oryginału) | Eksperymentów pośrednich (WGAN-GP V1–V4, warunkowy V6, warianty ablacji) jako osobnych plików |
| Eksperyment B: bezwarunkowy WGAN-GP V5 + narzędzia diagnostyczne | Pełnego tekstu pracy (dostępny na prośbę, zob. koniec tego README) |
| Model końcowy: warunkowy GAN V7 + ewaluacja TSTR/TRTR/Hybrid + metryki rozkładów | |
| Oryginalne logi, tabele wyników i wykresy z przebiegów do pracy (`results/`, `figures/`) | |

Kod to **oryginalny kod badawczy**, pozostawiony w takiej postaci, w jakiej powstał. Na potrzeby publikacji tylko go uporządkowałem: przetłumaczyłem komentarze i komunikaty konsoli na angielski, usunąłem zakomentowany martwy kod i zmieniłem ścieżki plików na układ `data/` / `outputs/`. Prosty test oparty na AST potwierdził, że logika każdej funkcji jest niezmieniona. Tytuły wykresów i komunikaty w logach w `results/` i `figures/` to oryginalne wyniki, po polsku. Opublikowane skrypty to ostatnie zachowane wersje kodu z pracy; niektóre szczegóły mogą nieznacznie różnić się od końcowego opisu w pracy.

## Przegląd potoku

```mermaid
flowchart LR
    A["MIT-BIH<br/>48 zapisów, 2 odprowadzenia, 360 Hz"] --> B["Filtracja<br/>pasmowoprzepustowa 1,2–120 Hz<br/>pasmowozaporowa 49–61 Hz"]
    B --> C["Wycinanie uderzeń<br/>256 próbek ~0,71 s<br/>wycentrowane na załamku R<br/>(100 próbek przed, 156 po)<br/>+ cechy rytmu R-R"]
    C --> D["Podział międzypacjentowy<br/>24 zapisy treningowe / 22 testowe<br/>(z 48, 2 nieużyte)<br/>uderzenia klasy f z zapisu 102 → test"]
    D --> E["Zbiór treningowy<br/>N i paced ograniczone do 5000<br/>rzadkie A/F/f powielone 3–5x<br/>(małe przesunięcia, ±5 % amplitudy)<br/>28 094 uderzenia"]
    D --> F["Zbiór testowy<br/>nietknięty, tylko rzeczywiste<br/>48 877 uderzeń"]
    E --> G["Model generatywny<br/>cGAN V7"]
    G --> H["Syntetyczne uderzenia<br/>5000 na klasę"]
    H --> I["Klasyfikator: TSTR / Hybrid"]
    E --> J["Klasyfikator: TRTR"]
    I --> K["Ewaluacja na rzeczywistych pacjentach testowych"]
    J --> K
    F --> K
```

Ta ścieżka (zbiór treningowy → model → syntetyczne uderzenia → TSTR) dotyczy modelu warunkowego. TimeGAN i WGAN-GP trenowano na osobnym zbiorze uderzeń prawidłowych ze wszystkich 48 zapisów (`data_preparation/dataset_new.py`), bez podziału na zbiór treningowy i testowy.

8 klas uderzeń odpowiada adnotacjom MIT-BIH: **N** prawidłowe, **L** blok lewej / **R** blok prawej odnogi pęczka Hisa, **A** przedwczesne przedsionkowe, **V** przedwczesne komorowe, **F** zsumowane komorowe z prawidłowym, **/** ze stymulatora (paced), **f** zsumowane stymulowane z prawidłowym. Wyniki podaję też dla 5 standardowych grup AAMI (N, S, V, F, Q).

## Przebieg badań: problem → hipoteza → eksperyment → decyzja

Mapa wersji: V1–V5 = bezwarunkowy WGAN-GP (tylko uderzenia prawidłowe), V6 = pierwszy model warunkowany klasą, V7 = model końcowy.

### 1. Rekurencyjny TimeGAN: ślepa uliczka i dlaczego

**Hipoteza.** EKG to szereg czasowy, więc model zbudowany dla szeregów czasowych (TimeGAN, rekurencyjne komórki GRU) powinien pasować.

**Co się stało.** Pierwszym celem był 5,6-sekundowy fragment (2048 próbek). Nawet na A100 z 80 GB pamięci było to tak pamięciożerne, że batch size musiał spaść do 32 (typowe GAN-y używają 128–256), a jeden przebieg 20 000 iteracji trwał **12,8 godziny**. Na wyjściu był szum wysokiej częstotliwości: przez tysiące kroków sieć rekurencyjna „zapominała” ostry zespół QRS (zanikające gradienty). Skróciłem okno do 512, a potem do 256 próbek i naprawiałem kolejne usterki, ale trening **nigdy nie stał się stabilny**.

<details><summary>Dziennik debugowania</summary>

- **Artefakty „szachownicy”.** Warstwy upsamplingu tworzyły okresowe schodki i przez nie weryfikacyjna sieć CNN rozpoznawała syntetyczne uderzenia z dokładnością 99 %. Poprawka: konwolucje transponowane z rozmiarem jądra podzielnym przez krok (stride).
- **Stępione załamki R.** Funkcja aktywacji na wyjściu ściskała wartości szczytowe. Jej usunięcie odsłoniło eksplodujące gradienty: strata generatora skakała z około 1–2 do ponad 14 w ciągu około 100 iteracji.
- **Niestabilny trening.** Poprawki: osobne optymalizatory dla embeddera, generatora i dyskryminatora (wolniejszy dla dyskryminatora), przycinanie gradientów (gradient clipping) i pomijanie aktualizacji dyskryminatora, gdy już „wygrywał”.

</details>

**Wynik.** Między 2025-12-31 a 2026-04-28 wykonałem **31 przebiegów treningowych w 13 konfiguracjach**. Model wytwarzał zaszumione sygnały przypominające EKG, ale nie odtwarzał ich przy ponownym treningu, a po około 32 000 iteracji zawsze zapadał się w prostokątne oscylacje.

**Decyzja.** Zamknąłem tę ścieżkę. Skrócenie okna z 2048 do 256 próbek usunęło tę samą zaletę, która uzasadniała model rekurencyjny (pamięć długiego zasięgu), a opublikowane ewaluacje TimeGAN-a na sygnałach fizjologicznych opisują ten sam problem. *W gicie:* na niezmienionej oryginalnej implementacji `timegan/` pokazuje **dwie przykładowe iteracje** mojej adaptacji, które wciąż mogę udostępnić: najwcześniejszą zachowaną (2048 próbek, jeden kanał) i końcową. To nie jest pełna historia zmian. Pomiędzy nimi powstało wiele kolejnych wersji (wspomniane 13 konfiguracji), które nigdy nie trafiły do systemu kontroli wersji. Opisuje je praca, a nazwy przebiegów przetrwały w logach klastra.

### 2. Konwolucyjny WGAN-GP: właściwy kształt, ale „odcisk palca”

**Nowa hipoteza.** Uderzenie o długości 256 próbek to nie tyle sekwencja, ile **wzorzec przestrzenny**: ostry zespół QRS na płaskim tle. Konwolucje naturalnie radzą sobie z takimi wzorcami. Generator zwiększa rozdzielczość długimi jądrami (15 próbek), a krytyk patrzy na sygnał w trzech skalach naraz (jądra 5, 9, 15).

**Wynik na uderzeniach prawidłowych.** Morfologia się zgadza. NeuroKit2, standardowa biblioteka do analizy EKG, znajduje charakterystyczne załamki w uderzeniach syntetycznych z podobną lub wyższą częstością niż w rzeczywistych:

| Załamek | R | P | Q | S | T |
|---|---|---|---|---|---|
| Uderzenia rzeczywiste | 100,0 % | 98,4 % | 93,9 % | 99,9 % | 85,6 % |
| Uderzenia syntetyczne | 100,0 % | 99,6 % | 96,1 % | 100,0 % | 93,3 % |

Średnie widmo i autokorelacja również odpowiadają danym rzeczywistym:

<p align="center"><img src="figures/wgan_gp/spectrum_ch0.png" width="80%" alt="Średnie widmo FFT, rzeczywiste vs syntetyczne"></p>

**Ale.** Niezależny klasyfikator CNN, trenowany do odróżniania uderzeń rzeczywistych od syntetycznych (test dwupróbkowy), nadal rozdzielał je niemal bezbłędnie. Dlaczego to ważne: detektor z dokładnością 50 % oznacza, że oba zbiory są nieodróżnialne, a blisko 100 % oznacza, że syntetyczne uderzenia łatwo wykryć. Obawa jest taka, że klasyfikator trenowany na syntetycznych uderzeniach nauczy się artefaktów generatora zamiast kardiologii.

Bazowa wersja V2 miała już straty widmową i krawędzi segmentu (boundary). V3 dostroiła statystyczne składniki straty, V4 dodała straty dla składowej stałej (DC offset) i pasma filtru 50 Hz (notch), a V5 dodała self-attention i feature matching. Statystyki zbliżyły się do danych rzeczywistych, ale wykrywalność prawie się nie zmieniła:

| Wersja | Zmiana | Dokładność CNN rzeczywiste vs syntetyczne (50 % = nieodróżnialne) |
|---|---|---|
| V2 | bazowa (straty widmowa + brzegowa) | 99,80 % |
| V3 | dostrojone statystyczne składniki straty | 99,60 % |
| V4 | + straty DC i pasma notch | 98,95 % |
| V5 | + self-attention + feature matching | 99,65 % |

**Decyzja.** To znany efekt „odcisku palca GAN-a”: generatory zostawiają wieloskalowe ślady strukturalne, których proste statystyki nie wychwytują, a głęboka sieć tak. Większa pojemność modelu ich nie usunęła. Dlatego **zmieniłem kryterium sukcesu**: z „nieodróżnialne od rzeczywistych” na „**użyteczne w zadaniu docelowym**”, mierzone przez TSTR na rzeczywistych pacjentach.

### 3. Warunkowy GAN: model ignorował żądaną klasę

**Problem.** Bazowy model warunkowy (V6) dostawał etykietę klasy raz, na wejściu, i w głębszych warstwach etykieta była w praktyce „zapomniana”. Dla klas, których kształt tylko subtelnie różni się od uderzeń prawidłowych, generował uśrednione uderzenie prawidłowe niezależnie od etykiety. Klasyfikator trenowany na jego wyjściu uzyskał **F1 = 0,00 w klasie R**. Literatura nazywa to zapaścią przez warunkowanie (*collapse by conditioning*).

**Poprawka (V7).** Prosta idea: wstrzykiwać etykietę w każdej warstwie i kazać krytykowi także zgadywać klasę. Trzy składniki:

1. **Etykieta w każdej warstwie (modulacja FiLM).** W *każdym* bloku generatora etykieta skaluje i przesuwa cechy, więc jej informacja nie może się rozmyć.
2. **Krytyk też zgaduje klasę (pomocnicza głowica klasyfikatora, AC-GAN).** Generator jest nagradzany, gdy jego uderzenie da się rozpoznać jako żądaną klasę.
3. **Najpierw kształt, potem klasy (transitional conditioning).** Waga składników warunkujących rośnie liniowo od 0 do 1 przez pierwsze 15 epok. Model najpierw uczy się ogólnego kształtu EKG ze wszystkich danych, a potem rozróżniania klas. W ostatniej zachowanej wersji skryptu treningowego rozgrzewka obejmuje człony pomocniczego klasyfikatora.

Generator zwraca też 3-liczbowy wektor rytmu (odstępy R-R: poprzedni, następny, lokalna mediana) należący do uderzenia. Krytyk dostaje zarówno uderzenie, jak i jego wektor rytmu, i sprawdza też, czy pasują do żądanej etykiety (projection discriminator).

<p align="center"><img src="figures/cgan_v7/samples_e150.png" width="70%" alt="Syntetyczne uderzenia wszystkich 8 klas wygenerowane przez model końcowy"></p>
<p align="center"><em>Syntetyczne uderzenia z modelu końcowego, po trzy na klasę (wiersze: N, L, R, A, V, F, /, f; niebieski: kanał 1 (MLII w większości zapisów), pomarańczowy: kanał 2 (drugie odprowadzenie, V1 w większości zapisów)).</em></p>

### 4. Ablacja: FiLM a waga pomocniczego klasyfikatora

Moja hipoteza zakładała, że większość pracy wykona pomocniczy klasyfikator. Ablacja pokazała co innego:

| Konfiguracja | Klasa R: precyzja / czułość / F1 (TSTR) | Macro F1, 8 klas (TSTR) | Stosunek TSTR / TRTR |
|---|---|---|---|
| V6 bazowy | 0,000 / 0,000 / 0,000 | 0,286 | 0,77 |
| V7, pomocniczy klasyfikator wyłączony (tylko FiLM) | 0,356 / 0,767 / 0,486 | 0,390 | 1,13 |
| **V7, waga pomocniczego klasyfikatora 1 (końcowy)** | **0,989 / 0,745 / 0,850** | **0,445** | **1,20** |
| V7, waga pomocniczego klasyfikatora 2 | 0,819 / 0,231 / 0,360 | 0,358 | 0,98 |

V6: nie rozpoznał żadnego z 1650 rzeczywistych testowych uderzeń klasy R (wszystkie 7 uderzeń, które przewidział jako R, było błędnych). Ostatnia kolumna to macro F1 treningu tylko na danych syntetycznych (TSTR) podzielone przez macro F1 treningu tylko na rzeczywistych (TRTR); każdy wiersz ma własny punkt odniesienia na danych rzeczywistych.

- **Sam FiLM** przywrócił klasę R z 0 do 0,49. Kluczową poprawką było doprowadzenie etykiety do każdego poziomu rozdzielczości.
- **Waga pomocniczego klasyfikatora.** Bez pomocniczego klasyfikatora (tylko FiLM) czułość w klasie R jest wysoka (0,767), ale precyzja niska (0,356). Umiarkowana waga (1) podnosi precyzję do 0,989, zachowując czułość 0,745 (najlepsze F1, 0,850). Waga 2 obniża zarówno precyzję (0,819), jak i czułość (0,231): zbyt silny nacisk na rozpoznawalność klasy zaburza generowanie. Zależność jest niemonotoniczna, z optimum przy wadze 1 (o tym, jak wybrano tę wagę, zob. Ograniczenia).

### 5. Klasa L: granica danych, nie modelu

Klasa L (blok lewej odnogi pęczka Hisa) pozostała w okolicy F1 = 0, ale tak samo klasyfikator trenowany na danych **rzeczywistych** (TRTR F1 = 0,00). Wyjaśniają to dane: uderzenia L w treningu pochodzą od dwóch pacjentów (zapisy 109, 207), a w teście od dwóch innych (111, 214). Morfologia L jest bardzo indywidualna, więc to, czego model nauczy się od dwóch osób, nie przenosi się na dwie inne: klasyfikator trenowany na rzeczywistych uderzeniach L od dwóch osób oznacza 66 % uderzeń L pozostałych dwóch osób jako prawidłowe (macierz pomyłek TRTR). Klasa R również ma całkowicie rozłącznych pacjentów, a mimo to działa, bo jej kształt jest spójny między ludźmi. Wniosek: ograniczeniem jest tu międzypacjentowa zmienność klasy, a nie generator. Losowy podział (wewnątrzpacjentowy, intra-patient) prawdopodobnie by to ukrył.

## Wyniki modelu końcowego (V7)

Zawsze testowane na 48 877 rzeczywistych uderzeniach, których modele nigdy nie widziały: uderzeniach z 22 zapisów testowych oraz uderzeniach klasy f z treningowego zapisu 102 (reguła hybrydowa z pracy, 56 uderzeń).

**Na co patrzeć najpierw:** macro F1 (rzadkie klasy liczą się tak samo jak częste) i wiersze **Hybrid vs TRTR**.

**Jak czytać TSTR vs TRTR.** Macro F1 dla TSTR jest wyższe niż dla TRTR (0,445 vs 0,369), ale to **nie** znaczy, że dane syntetyczne są „lepsze” od rzeczywistych. Oba zbiory treningowe różnią się zbalansowaniem: zbiór syntetyczny ma dokładnie 5000 uderzeń na klasę, a w rzeczywistym liczności wynoszą od 5000 uderzeń (N i paced, po przycięciu; po 17,8 %) do 1998 (f; 7,1 %). Uczciwszym dowodem użyteczności jest **Hybrid vs TRTR** na tych samych danych rzeczywistych, co obowiązuje na poziomie 8 klas: dokładność rośnie z 0,712 do 0,734, a macro F1 z 0,369 do 0,435. Dla 5 grup AAMI zbiór hybrydowy jest zbudowany inaczej (zob. Ograniczenia).

| Szczegółowość | Scenariusz | Dokładność | Zbalans. dokł. | κ Cohena | Macro F1 | Ważone F1 |
|---|---|---|---|---|---|---|
| 8 klas MIT-BIH | TSTR (tylko syntetyczne) | 0,652 | **0,562** | 0,335 | **0,445** | 0,678 |
| | TRTR (tylko rzeczywiste) | 0,712 | 0,450 | 0,381 | 0,369 | 0,703 |
| | Hybrid (rzeczywiste + syntetyczne) | **0,734** | 0,525 | **0,446** | 0,435 | **0,733** |
| 5 klas AAMI | TSTR | **0,822** | 0,581 | **0,484** | 0,499 | **0,846** |
| | TRTR | 0,785 | **0,650** | 0,448 | **0,526** | 0,830 |
| | Hybrid | 0,799 | 0,622 | 0,464 | 0,514 | 0,836 |

Pogrubienie = najlepsza wartość w kolumnie w obrębie danego poziomu szczegółowości. Zbalansowaną dokładność i kappę Cohena definiuje słowniczek.

<p align="center"><img src="figures/cgan_v7/f1_per_class.png" width="95%" alt="F1 dla każdej klasy w trzech scenariuszach"></p>

Dla skali: macro F1 w okolicy 0,4 to w liczbach bezwzględnych mało. Cztery z ośmiu klas (L, A, F, f) pozostają poniżej 0,2 F1 w każdym scenariuszu, więc średnie zależą od kilku klas.

Odległości statystyczne (MMD², Fréchet, DTW) mierzą, jak bliskie są uderzenia syntetyczne uderzeniom treningowym. Nie przewidują użyteczności: klasa A jest najbliżej ze wszystkich klas według MMD², a mimo to klasyfikator trenowany na niej słabo radzi sobie u nowych pacjentów. Wartości dla każdej klasy są w [`results/metryki_dystrybucyjne_per_klasa.csv`](results/metryki_dystrybucyjne_per_klasa.csv).

Oryginalne logi, z których pochodzą tabele:

| Folder / plik | Konfiguracja |
|---|---|
| `results/tstr_evaluation_v6_vect/` | V6 bazowy |
| `results/tstr_evaluation_v7abl_vect/` | V7, waga pomocniczego klasyfikatora 0 (tylko FiLM) |
| `results/tstr_evaluation_v7_vect/` | V7, waga pomocniczego klasyfikatora 2 |
| `results/tstr_evaluation_v7tun_vect/` | V7, waga pomocniczego klasyfikatora 1 (końcowy) |
| `results/cnn_fooling_wszystkie_wersje.csv` | Dwupróbkowy test CNN, V2–V5 |
| `results/metryki_dystrybucyjne_per_klasa.csv` | Metryki rozkładów |
| `results/cgan_vect_datasets/dataset.log` | Budowa zbioru danych |

## Ograniczenia (wprost)

- **Zysk zależy od szczegółowości.** Na 8 klasach model hybrydowy wygrywa z treningiem tylko na danych rzeczywistych. Na 5 grupach AAMI nie (macro F1 0,514 vs 0,526). W tym scenariuszu zbiór hybrydowy nie dostał syntetycznych uderzeń dla grup N i Q i jest ograniczony do 5000 na grupę (25 000 uderzeń wobec 28 094 rzeczywistych uderzeń w TRTR), więc nie jest trenowany na tych samych danych rzeczywistych.
- **Zysk Hybrid nie jest spójny między generatorami.** Podobnie jak końcowy V7 (macro F1 0,435 vs 0,369), bazowy V6 poprawia swój TRTR (0,447 vs 0,373), a warianty V7 z wagą pomocniczego klasyfikatora 0 i 2 nie dają zysku względem swojego TRTR (0,339 vs 0,346 oraz 0,326 vs 0,365). Dlatego zysku Hybrid nie można przypisać jakości warunkowania, a przy pojedynczych przebiegach jego źródło jest niepewne. Brakuje też dopasowanej próby kontrolnej, która wyrównywałaby same dane rzeczywiste, więc porównanie dotyczy przepisów treningowych. Sama klasa R odpowiada za około 83 % różnicy macro F1 na 8 klasach między Hybrid a TRTR. Najwyraźniejszym efektem warunkowania jest wynik w klasie R (sekcja 4).
- **Wszystkie liczby pochodzą z pojedynczych przebiegów.** TRTR trenowany ponownie na identycznych danych rzeczywistych waha się od 0,346 do 0,373 macro F1, więc różnice rzędu 0,02 mieszczą się w szumie między przebiegami. Stosunek TSTR/TRTR w tabeli ablacji dzieli przez własny TRTR każdego wiersza.
- **Konfigurację końcową wybrano na pacjentach testowych.** Wagę pomocniczego klasyfikatora 1 wybrałem po zobaczeniu wyników wagi 2 na pacjentach testowych (nie było osobnego zbioru walidacyjnego z wydzielonymi pacjentami), więc F1 0,85 w klasie R to optymistyczna estymacja, najlepsza z trzech.
- **Wykrywalność zmierzono tylko dla modelu bezwarunkowego.** Dwupróbkowy test CNN (dokładność około 99 %) przeprowadzono na bezwarunkowym WGAN-GP (wersje V2–V5, uderzenia prawidłowe). Końcowego modelu warunkowego V7 nie testowano w ten sposób. Syntetyczne uderzenia należy traktować jako uzupełnienie danych rzeczywistych, a nie ich zamiennik.
- **Niektóre klasy pozostają słabe.** A/S (przedwczesne pobudzenia przedsionkowe) to znany trudny przypadek w klasyfikacji międzypacjentowej. F i f mają bardzo mało przykładów (klasa f pochodzi głównie z jednego zapisu).
- **Cechy R-R uwzględniają adnotacje niebędące uderzeniami.** Cechy R-R są mierzone między kolejnymi adnotacjami z pliku adnotacji MIT-BIH, także tymi, które nie oznaczają uderzeń (np. znaczniki zmiany rytmu lub szumu). Dotyczy to 4,21 % uderzeń w 8 klasach (4431 ze 105 367), a 470 z nich dostaje sztucznie krótki poprzedni odstęp R-R (< 0,25 s).
- **Wartości MMD² są orientacyjne.** Implementacja MMD² dobiera szerokość jądra (heurystyka mediany) osobno dla każdego z trzech składników, więc wartości MMD² należy traktować jako orientacyjne.
- **Co sprawdzono na potrzeby publikacji, a czego nie uruchamiano ponownie.** Skrypty przygotowania danych uruchomiłem ponownie po uporządkowaniu i dokładnie odtwarzają zbiory z pracy (identyczne liczności klas i statystyki R-R). Każdy model (TimeGAN, WGAN-GP V5, cGAN V7, klasyfikator TSTR) przeszedł test dymny (smoke test) w opisanym środowisku: zbudowany i uruchomiony na jeden krok treningu na losowych danych. Pełnego treningu i ewaluacji nie uruchamiałem ponownie (brak wytrenowanych wag, a pełny przebieg wymaga GPU). Powyższe liczby pochodzą z oryginalnych logów w `results/`.

## Co zrobiłbym inaczej

- Wydzieliłbym osobny zbiór walidacyjny pacjentów do wyboru modelu, tak aby pacjenci testowi służyli tylko do końcowej ewaluacji.
- Pacjentów walidacyjnych do wczesnego zatrzymania (early stopping) klasyfikatora wydzieliłbym przed augmentacją. W kodzie z pracy zbiór walidacyjny do wczesnego zatrzymania był losowany ze zbioru treningowego po augmentacji, więc augmentowane kopie tego samego uderzenia mogą trafić zarówno do treningu, jak i do walidacji.
- Liczyłbym odstępy R-R tylko między adnotacjami uderzeń.
- Uruchamiałbym każdą konfigurację z kilkoma ziarnami losowymi i podawał średnią ± odchylenie standardowe zamiast pojedynczych przebiegów.
- Przeprowadziłbym dwupróbkowy test wykrywalności także dla modelu warunkowego, nie tylko dla bezwarunkowego WGAN-GP.
- Sprawdziłbym podział na poziomie pacjentów z dokumentacją MIT-BIH, a nie tylko na poziomie zapisów.

## Struktura repozytorium

```
data_preparation/   pobieranie MIT-BIH, filtracja, wycinanie uderzeń, zbiory danych, sprawdzenie podziału pacjentów
timegan/            Eksperyment A: zaadaptowany TimeGAN (na bazie mcps5601/TimeGAN-tensorflow2, MIT)
wgan_gp/            Eksperyment B: WGAN-GP V5, dwupróbkowy test CNN, diagnostyka widmowa i NeuroKit2
cgan/               Model końcowy: warunkowy GAN V7, ewaluacja TSTR/TRTR/Hybrid, metryki rozkładów
results/            Oryginalne logi i tabele wyników z przebiegów do pracy
figures/            Wybrane oryginalne wykresy
tests/              Sprawdzenie kompilacji każdego skryptu
```

## Jak uruchomić

Wymagania: Python 3.10–3.12 i [uv](https://docs.astral.sh/uv/). Wszystkie polecenia uruchamia się z katalogu głównego repozytorium.

Wszystkie skrypty uruchamiano ze starszym API Keras 2 (legacy; TensorFlow 2.16 + `tf-keras`), więc przed uruchomieniem dowolnego skryptu ustaw `TF_USE_LEGACY_KERAS=1` (w Windows/PowerShell: `$env:TF_USE_LEGACY_KERAS=1`). Bez tego TimeGAN i ewaluacja TSTR nie działają pod Keras 3.

Skrypty treningowe WGAN-GP V5 i warunkowego GAN-a używają kompilacji XLA (`jit_compile=True`) i są przeznaczone na GPU. Na CPU kompilacja pierwszego kroku treningu może trwać kilkadziesiąt minut. Skrypty przygotowania danych działają bez problemu na CPU.

```bash
export TF_USE_LEGACY_KERAS=1                             # Windows/PowerShell: $env:TF_USE_LEGACY_KERAS=1
uv sync                                                  # CPU; dla GPU NVIDIA: uv sync --extra gpu
uv run python data_preparation/download_mitdb.py         # ~90 MB z PhysioNet
uv run python data_preparation/dataset_cgan_vect.py      # zbiór 8 klas + cechy R-R (~3 min na CPU)
uv run python data_preparation/dataset_new.py            # zbiór uderzeń prawidłowych dla TimeGAN / WGAN-GP
uv run python data_preparation/verify_patient_split.py   # którzy pacjenci dostarczają klas L i R

uv run python cgan/cgan_vect_v7_tuned.py                 # trening modelu końcowego (zalecane GPU; ~1 h na A100)
uv run python cgan/tstr_evaluation_v7_vect_tuned.py      # ewaluacja TSTR / TRTR / Hybrid
uv run python cgan/metryki.py                            # metryki rozkładów dla każdej klasy
uv run python wgan_gp/wgan-gp-V5-self-attention.py       # Eksperyment B
uv run python timegan/train_timegan.py                   # Eksperyment A (długo: godziny)
uv run pytest                                            # sprawdzenie kompilacji wszystkich skryptów
```

Skrypty diagnostyczne `wgan_gp/spectral_diagnostics.py` i `wgan_gp/peaks_detection.py` wczytują generator V4 (wcześniejszą architekturę bez self-attention; jego skrypt treningowy nie jest dołączony). `wgan_gp/cnn_dyskryminator_wgan_V25.py` ocenia checkpointy V2–V5 i pomija brakujące. Zostawiłem je jako narzędzia, które wytworzyły wykresy i tabele z pracy.

Niektóre skrypty zawierają obejście problemu CUDA (`ptxas`) na uczelnianym klastrze A100. Dodaje ono tylko ścieżki bibliotek, jeśli istnieją, i na innych maszynach nic nie robi.

## Technologie i moc obliczeniowa

Python, TensorFlow 2.16 z `tf-keras` (starsze API Keras 2, legacy), WFDB, SciPy, NeuroKit2, scikit-learn. Trening odbywał się na węźle uczelnianego klastra (AMD EPYC 7643, 180 GB RAM, NVIDIA A100 80 GB). Modele konwolucyjne trenowały się około 1 godziny na wariant (150 epok w przypadku warunkowego GAN-a). TimeGAN potrzebował 8,5–12,8 godziny na przebieg.

## O projekcie

To repozytorium to wybrana część mojej pracy magisterskiej o generowaniu syntetycznych sygnałów EKG za pomocą GAN-ów w celu augmentacji mniejszościowych klas arytmii. Praca zawiera pełny opis każdego eksperymentu, iteracji i metryki. Nie jest opublikowana, ale chętnie udostępnię ją na prośbę: [LinkedIn](https://www.linkedin.com/in/jakub-kojlo/).

Kod to mój oryginalny kod badawczy. To README i angielskie tłumaczenie komentarzy w kodzie przygotowałem z pomocą AI.

## Podziękowania i źródła

- **Dane:** MIT-BIH Arrhythmia Database, Moody & Mark (2001), przez PhysioNet ([physionet.org/content/mitdb](https://physionet.org/content/mitdb/)), licencja Open Data Commons Attribution License v1.0. Goldberger i in., *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation 2000.
- **TimeGAN:** Yoon, Jarrett & van der Schaar, *Time-series Generative Adversarial Networks*, NeurIPS 2019. Implementacja w TensorFlow 2: [mcps5601/TimeGAN-tensorflow2](https://github.com/mcps5601/TimeGAN-tensorflow2) (licencja MIT, zob. `timegan/TimeGAN_tensorflow2/LICENSE`). To repozytorium zawiera moją zmodyfikowaną wersję.
- **Metody:** WGAN-GP (Gulrajani i in., 2017); self-attention z SAGAN (Zhang i in., 2019); feature matching (Salimans i in., 2016); warunkowy GAN (Mirza & Osindero, 2014); FiLM (Perez i in., 2018); AC-GAN (Odena i in., 2017); projection discriminator (Miyato & Koyama, 2018); transitional conditioning (Shahbazi i in., 2022); artefakty szachownicy (Odena i in., 2016).

## Licencja

MIT (zob. [LICENSE](LICENSE)). Pliki TimeGAN w `timegan/TimeGAN_tensorflow2/` zachowują swoją oryginalną licencję MIT.
