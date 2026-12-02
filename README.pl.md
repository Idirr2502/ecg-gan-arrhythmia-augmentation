# Syntetyczne pobudzenia EKG z sieci GAN do augmentacji rzadkich klas arytmii

[English](README.md) | **Polski**

Kod z mojej pracy magisterskiej. Modele generatywne tworzą na żądanie realistyczne pojedyncze pobudzenia EKG wskazanej klasy, którymi można uzupełnić rzadkie klasy arytmii w danych treningowych klasyfikatora.

Tytuł pracy: „Zastosowanie sieci GAN do generowania danych medycznych typu »deepfake« ale z pozytywnym przeznaczeniem” (tytuł angielski: *Using GANs to generate medical "deepfake" data for beneficial purposes*). Wojskowa Akademia Techniczna (Military University of Technology), Warszawa, magisterium z informatyki (analiza danych), obrona we wrześniu 2026.

## TL;DR

- **Problem.** Klasyfikatory arytmii dobrze rozpoznają częste typy pobudzeń, a słabo rzadkie, bo w danych treningowych jest ich niewiele. Prawdziwych zapisów EKG pacjentów nie da się też łatwo zebrać ani udostępnić. Czy model generatywny może *wytworzyć* realistyczne pobudzenia wybranej klasy i uzupełnić nimi te braki?
- **Co zbudowałem.** Przygotowanie danych z publicznej bazy MIT-BIH Arrhythmia Database i trzy kolejno sprawdzane architektury generatywne: rekurencyjny TimeGAN, konwolucyjny WGAN-GP oraz, jako model końcowy, **warunkowy GAN, który generuje pobudzenia dowolnej z 8 klas na żądanie**.
- **Wynik.** W klasie R (blok prawej odnogi pęczka Hisa) klasyfikator uczony na danych rzeczywistych osiąga u nowych pacjentów **F1 = 0,07**, a uczony **wyłącznie na pobudzeniach syntetycznych** — **F1 = 0,85 (precyzja 0,99)** (najlepsze z trzech ustawień, wybrane na pacjentach testowych; zob. Ograniczenia). Bazowy model warunkowy uzyskał w tej klasie **0,00**, bo ignorował zadaną klasę. Dla wszystkich 8 klas dodanie syntetyków do rzeczywistych danych treningowych podnosi F1 makro z **0,369 do 0,435** (pojedynczy przebieg; zob. Ograniczenia).
- **Równie ważne: ograniczenia.** Przy grubszej granulacji (5 klas AAMI) zysk znika. Zysk scenariusza hybrydowego dla 8 klas nie powtarza się dla wszystkich generatorów (V6 i V7 zyskują, warianty z wagą głowicy pomocniczej 0 i 2 nie), więc nie można go przypisać jakości warunkowania, a przy pojedynczych przebiegach jego źródło pozostaje niepewne; najwyraźniejszy efekt warunkowania widać w klasie R. Wszystkie liczby pochodzą z pojedynczych przebiegów. Jedna klasa (L) zawodzi w każdym modelu, także w uczonym na danych rzeczywistych. W teście dwupróbkowym bezwarunkowego WGAN-GP (tylko pobudzenia prawidłowe) głęboki klasyfikator odróżniał syntetyki od sygnałów rzeczywistych z dokładnością około 99 %; końcowego modelu warunkowego w ten sposób nie testowano. Szczegóły w kolejnych sekcjach.

## Dlaczego to ważne

Zbiory danych EKG są silnie niezbalansowane. W użytym tu zbiorze testowym pobudzenia prawidłowe stanowią 73 % wszystkich pobudzeń, a dwie z 8 klas (obie klasy pobudzeń zsumowanych) mają po mniej niż 1 %. Model uczony na takich danych ma dobrą trafność „średnio”, ale słabą tam, gdzie jest najbardziej potrzebna: na rzadkich, klinicznie istotnych pobudzeniach. Dane syntetyczne to jeden ze sposobów wyrównania zbioru bez zbierania kolejnych zapisów pacjentów, co jest powolne, kosztowne i ograniczone przepisami o ochronie danych osobowych.

Trudność nie polega na wygenerowaniu czegoś, co przypomina EKG, tylko na wygenerowaniu pobudzeń **użytecznych**: muszą mieć morfologię charakterystyczną dla swojej klasy, a ta morfologia musi przenosić się na pacjentów, których generator nigdy nie widział.

## Słowniczek (po jednej linii)

- **Pobudzenie**: pojedynczy cykl pracy serca w zapisie EKG: załamek P, zespół QRS (jego wierzchołek to załamek R) i załamek T.
- **Odstęp RR**: czas między kolejnymi załamkami R, czyli między kolejnymi pobudzeniami; opisuje rytm.
- **Odprowadzenie**: jeden „widok” elektrycznej aktywności serca, rejestrowany między określonymi elektrodami. Każdy rekord MIT-BIH ma dwa odprowadzenia.
- **Klasy AAMI**: standardowe pogrupowanie typów pobudzeń w 5 klas (N, S, V, F, Q), używane do porównywania klasyfikatorów EKG.
- **GAN (Generative Adversarial Network, generatywna sieć przeciwstawna)**: dwie sieci uczone przeciwko sobie. *Generator* tworzy próbki, a *krytyk* (w klasycznym GAN-ie *dyskryminator*) uczy się odróżniać je od prawdziwych.
- **WGAN-GP**: wariant GAN-a ze stabilniejszym sygnałem uczącym (odległość Wassersteina z karą gradientu, *gradient penalty*).
- **Warunkowy GAN (cGAN)**: GAN, który oprócz losowego szumu dostaje etykietę klasy („wygeneruj pobudzenie klasy R”).
- **TSTR / TRTR / Hybryda**: trzy scenariusze uczenia tego samego klasyfikatora, zawsze **testowanego na rzeczywistych danych innych pacjentów**. TSTR (Train on Synthetic, Test on Real) = trening tylko na syntetykach, TRTR = trening tylko na danych rzeczywistych (punkt odniesienia), Hybryda = trening na danych rzeczywistych i syntetycznych razem.
- **Podział międzypacjentowy (inter-patient)**: pobudzenia treningowe i testowe pochodzą z różnych rekordów (pacjentów). Jedyny wyjątek opisuje praca (reguła hybrydowa): rekord 102 należy do części treningowej, ale jego 56 pobudzeń klasy f trafia do zbioru testowego. Taki podział jest trudniejszy niż losowy, ale uczciwie sprawdza uogólnianie na nowych pacjentów.
- **F1 makro**: miara F1 uśredniona po klasach z równą wagą, więc rzadkie klasy liczą się tak samo jak częste.
- **Dokładność zbalansowana**: czułość (recall) uśredniona po klasach. **Kappa Cohena (κ)**: zgodność predykcji z prawdziwymi etykietami, skorygowana o zgodność przypadkową.

## Co jest w tym repozytorium (a czego nie ma)

| Jest | Nie ma |
|---|---|
| Przygotowanie danych: MIT-BIH → przefiltrowane pobudzenia o długości 256 próbek, wycentrowane na załamku R, + cechy rytmu (odstępy RR), podział międzypacjentowy | Wag wytrenowanych modeli: zostały na uczelnianym klastrze GPU |
| Eksperyment A: moja adaptacja TimeGAN-a (dwie przykładowe iteracje z wielu: najwcześniejsza zachowana i końcowa; historia w gicie od oryginalnej implementacji) | Eksperymentów pośrednich (WGAN-GP V1–V4, warunkowy V6, warianty ablacji) jako osobnych plików |
| Eksperyment B: bezwarunkowy WGAN-GP V5 + narzędzia diagnostyczne | Pełnego tekstu pracy (nieopublikowanej) |
| Model końcowy: warunkowy GAN V7 + ewaluacja TSTR/TRTR/Hybryda + metryki rozkładów | |
| Oryginalne logi, tabele wyników i wykresy z przebiegów wykonanych do pracy (`results/`, `figures/`) | |

Kod jest **oryginalnym kodem badawczym**, w takiej postaci, w jakiej powstał. Przed publikacją tylko go uporządkowałem: przetłumaczyłem komentarze i komunikaty konsoli na angielski, usunąłem zakomentowany martwy kod i dostosowałem ścieżki plików do układu `data/` / `outputs/`. Automatyczne porównanie drzew składniowych (AST) z oryginałami potwierdziło, że logika każdej funkcji jest niezmieniona. Tytuły wykresów i komunikaty w logach w `results/` i `figures/` są oryginalne, po polsku. Opublikowane skrypty to ostatnie zachowane wersje kodu z pracy; niektóre szczegóły mogą nieznacznie odbiegać od końcowego opisu w pracy.

## Przetwarzanie danych w skrócie

```mermaid
flowchart LR
    A["MIT-BIH<br/>48 rekordów, 2 odprowadzenia, 360 Hz"] --> B["Filtracja<br/>pasmowoprzepustowa 1,2–120 Hz<br/>pasmowozaporowa 49–61 Hz"]
    B --> C["Wycinanie pobudzeń<br/>256 próbek ~0,71 s<br/>wycentrowane na załamku R<br/>(100 próbek przed, 156 po)<br/>+ cechy rytmu RR"]
    C --> D["Podział międzypacjentowy<br/>24 rekordy treningowe / 22 testowe<br/>(z 48, 2 nieużyte)<br/>pobudzenia klasy f z rekordu 102 → test"]
    D --> E["Zbiór treningowy<br/>N i stymulowane ograniczone do 5000<br/>rzadkie A/F/f powielone 3–5x<br/>(małe przesunięcia, ±5 % amplitudy)<br/>28 094 pobudzenia"]
    D --> F["Zbiór testowy<br/>nietknięty, tylko dane rzeczywiste<br/>48 877 pobudzeń"]
    E --> G["Model generatywny<br/>cGAN V7"]
    G --> H["Syntetyczne pobudzenia<br/>5000 na klasę"]
    H --> I["Klasyfikator: TSTR / Hybryda"]
    E --> J["Klasyfikator: TRTR"]
    I --> K["Ewaluacja na rzeczywistych pacjentach testowych"]
    J --> K
    F --> K
```

Ten schemat (zbiór treningowy → model → syntetyczne pobudzenia → TSTR) dotyczy modelu warunkowego. TimeGAN (Eksperyment A) uczono na osobnym zbiorze pobudzeń prawidłowych ze wszystkich 48 rekordów, bez podziału na część treningową i testową. Bezwarunkowy WGAN-GP miał kilka wersji o różnej konfiguracji danych; praca opisuje go w schemacie podziału międzypacjentowego, a zachowany skrypt V5 wczytuje ten sam zbiór pobudzeń prawidłowych ze wszystkich rekordów co TimeGAN (`data_preparation/dataset_new.py`).

8 klas pobudzeń odpowiada adnotacjom MIT-BIH: **N** prawidłowe, **L** blok lewej odnogi pęczka Hisa, **R** blok prawej odnogi pęczka Hisa, **A** przedwczesne nadkomorowe (przedsionkowe), **V** przedwczesne komorowe, **F** zsumowane (komorowe z prawidłowym), **/** stymulowane, **f** zsumowane stymulowane (stymulowane z prawidłowym). Wyniki podaję też dla 5 standardowych klas AAMI (N, S, V, F, Q).

## Przebieg badań: problem → hipoteza → eksperyment → decyzja

Oznaczenia wersji: V1–V5 = bezwarunkowy WGAN-GP (tylko pobudzenia prawidłowe), V6 = pierwszy model warunkowany klasą, V7 = model końcowy.

### 1. Rekurencyjny TimeGAN: dlaczego okazał się ślepą uliczką

**Hipoteza.** EKG to szereg czasowy, więc model zaprojektowany dla szeregów czasowych (TimeGAN, rekurencyjne komórki GRU) powinien się sprawdzić.

**Przebieg.** Pierwszym celem był fragment 5,6 s (2048 próbek). Nawet na A100 z 80 GB pamięci model zużywał jej tyle, że rozmiar batcha trzeba było zmniejszyć do 32 (typowe GAN-y używają 128–256), a jeden przebieg 20 000 iteracji trwał **12,8 godziny**. Na wyjściu pojawiał się szum wysokiej częstotliwości: w sekwencji tysięcy kroków sieć rekurencyjna „gubiła” ostry zespół QRS (zanikające gradienty). Skróciłem okno do 512, a potem do 256 próbek i usuwałem kolejne usterki, ale trening **nigdy się nie ustabilizował**.

<details><summary>Dziennik debugowania</summary>

- **Artefakty szachownicy.** Warstwy zwiększające rozdzielczość (upsampling) tworzyły okresowe schodki, przez które kontrolna sieć CNN rozpoznawała syntetyki z dokładnością 99 %. Poprawka: konwolucje transponowane z rozmiarem jądra podzielnym przez krok (stride).
- **Spłaszczone załamki R.** Funkcja aktywacji na wyjściu ściskała wartości szczytowe. Po jej usunięciu ujawniły się eksplodujące gradienty: strata generatora skakała z około 1–2 do ponad 14 w ciągu około 100 iteracji.
- **Niestabilny trening.** Poprawki: osobne optymalizatory dla embeddera, generatora i dyskryminatora (wolniejszy dla dyskryminatora), przycinanie gradientów (gradient clipping) i pomijanie aktualizacji dyskryminatora, gdy już „wygrywał”.

</details>

**Wynik.** Od 2025-12-31 do 2026-04-28 wykonałem **31 przebiegów treningowych w 13 konfiguracjach**. Model generował zaszumione sygnały przypominające EKG, ale wyniki nie powtarzały się przy ponownym treningu, a po około 32 000 iteracji trening zawsze zapadał się w prostokątne oscylacje.

**Decyzja.** Zamknąłem ten kierunek. Skrócenie okna z 2048 do 256 próbek odebrało modelowi rekurencyjnemu właśnie tę zaletę, która uzasadniała jego wybór (pamięć długiego zasięgu), a opublikowane ewaluacje TimeGAN-a na sygnałach fizjologicznych opisują ten sam problem. *W gicie:* `timegan/` pokazuje na tle niezmienionej oryginalnej implementacji **dwie przykładowe iteracje** mojej adaptacji, które się zachowały: najwcześniejszą (2048 próbek, jeden kanał) i końcową. To nie jest pełna historia zmian. Między nimi powstało wiele wersji (wspomniane 13 konfiguracji), które nigdy nie trafiły do systemu kontroli wersji. Opisuje je praca, a nazwy przebiegów zachowały się w logach klastra.

### 2. Konwolucyjny WGAN-GP: poprawna morfologia, ale wykrywalna sygnatura

**Nowa hipoteza.** Pobudzenie o długości 256 próbek to nie tyle sekwencja, ile **wzorzec przestrzenny**: ostry zespół QRS na płaskiej izolinii. Do takich wzorców naturalnie nadają się sploty (konwolucje). Generator zwiększa rozdzielczość długimi jądrami (15 próbek), a krytyk analizuje sygnał w trzech skalach jednocześnie (jądra 5, 9, 15).

**Wynik dla pobudzeń prawidłowych.** Morfologia się zgadza. NeuroKit2, standardowa biblioteka do analizy EKG, wykrywa poszczególne załamki w pobudzeniach syntetycznych równie często lub częściej niż w rzeczywistych:

| Załamek | R | P | Q | S | T |
|---|---|---|---|---|---|
| Pobudzenia rzeczywiste | 100,0 % | 98,4 % | 93,9 % | 99,9 % | 85,6 % |
| Pobudzenia syntetyczne | 100,0 % | 99,6 % | 96,1 % | 100,0 % | 93,3 % |

Uśrednione widmo i autokorelacja również odpowiadają danym rzeczywistym:

<p align="center"><img src="figures/wgan_gp/spectrum_ch0.png" width="80%" alt="Uśrednione widmo FFT, sygnały rzeczywiste i syntetyczne"></p>

**Ale.** Niezależny klasyfikator CNN, uczony odróżniania pobudzeń rzeczywistych od syntetycznych (test dwupróbkowy), nadal rozdzielał je niemal bezbłędnie. Dlaczego to ważne: dokładność takiego detektora 50 % oznacza, że zbiorów nie da się odróżnić, a bliska 100 % — że syntetyki łatwo wykryć. Ryzyko polega na tym, że klasyfikator uczony na syntetykach nauczy się artefaktów generatora zamiast cech kardiologicznych.

Bazowa wersja V2 miała już straty widmową i brzegową (boundary). V3 dostroiła składniki statystyczne straty, V4 dodała straty dla składowej stałej (DC offset) i dla pasma filtru wycinającego 50 Hz (notch), a V5 dodała mechanizm samouwagi (self-attention) i dopasowanie cech (feature matching). Statystyki zbliżyły się do danych rzeczywistych, ale wykrywalność prawie się nie zmieniła:

| Wersja | Zmiana | Dokładność CNN: rzeczywiste vs syntetyczne (50 % = nieodróżnialne) |
|---|---|---|
| V2 | bazowa (straty widmowa i brzegowa) | 99,80 % |
| V3 | dostrojone składniki statystyczne straty | 99,60 % |
| V4 | + straty DC i pasma notch | 98,95 % |
| V5 | + samouwaga + dopasowanie cech | 99,65 % |

**Decyzja.** To znane zjawisko sygnatury modelu generatywnego (*GAN fingerprint*): generator zostawia w sygnale wieloskalowe ślady strukturalne, których proste statystyki nie wychwytują, a głęboka sieć tak. Większa pojemność modelu ich nie usunęła. Dlatego **zmieniłem kryterium sukcesu** z „nieodróżnialne od danych rzeczywistych” na „**użyteczne w zadaniu docelowym**”, mierzone protokołem TSTR na rzeczywistych pacjentach.

### 3. Warunkowy GAN: model ignorował zadaną klasę

**Problem.** Bazowy model warunkowy (V6) dostawał etykietę klasy tylko raz, na wejściu, a w głębszych warstwach informacja o niej praktycznie zanikała. Dla klas, których morfologia tylko subtelnie różni się od pobudzeń prawidłowych, generował uśrednione pobudzenie prawidłowe niezależnie od etykiety. Klasyfikator uczony na jego wyjściu uzyskał **F1 = 0,00 w klasie R**. W literaturze to zjawisko nazywa się zapadaniem indukowanym warunkowaniem (*collapse by conditioning*).

**Poprawka (V7).** Idea jest prosta: podawać etykietę w każdej warstwie i kazać krytykowi także rozpoznawać klasę. Trzy składniki:

1. **Etykieta w każdej warstwie (modulacja FiLM).** W *każdym* bloku generatora etykieta skaluje i przesuwa mapy cech, więc informacja o klasie nie może się rozmyć.
2. **Krytyk rozpoznaje też klasę (pomocnicza głowica klasyfikująca, AC-GAN).** Generator jest nagradzany, gdy wygenerowane pobudzenie da się rozpoznać jako zadaną klasę.
3. **Najpierw kształt, potem klasy (stopniowe wprowadzanie warunkowania, transitional conditioning).** Waga składników warunkujących rośnie liniowo od 0 do 1 przez pierwsze 15 epok. Model najpierw uczy się ogólnej morfologii EKG ze wszystkich danych, a dopiero potem rozróżniania klas. W ostatniej zachowanej wersji skryptu treningowego ta rozgrzewka obejmuje człony pomocniczej głowicy klasyfikującej.

Generator zwraca też 3-elementowy wektor rytmu (odstępy RR: poprzedni, następny, lokalna mediana) należący do pobudzenia. Krytyk dostaje zarówno pobudzenie, jak i jego wektor rytmu, i sprawdza również, czy pasują do zadanej etykiety (dyskryminator z rzutowaniem etykiety, projection discriminator).

<p align="center"><img src="figures/cgan_v7/samples_e150.png" width="70%" alt="Syntetyczne pobudzenia wszystkich 8 klas wygenerowane przez model końcowy"></p>
<p align="center"><em>Syntetyczne pobudzenia z modelu końcowego, po trzy na klasę (wiersze: N, L, R, A, V, F, /, f; niebieski: kanał 1 (w większości rekordów MLII), pomarańczowy: kanał 2 (drugie odprowadzenie, w większości rekordów V1)).</em></p>

### 4. Ablacja: FiLM a waga głowicy pomocniczej

Zakładałem, że większość pracy wykona pomocnicza głowica klasyfikująca. Ablacja pokazała co innego:

| Konfiguracja | Klasa R: precyzja / czułość / F1 (TSTR) | F1 makro, 8 klas (TSTR) | Stosunek retencji TSTR / TRTR |
|---|---|---|---|
| V6 bazowy | 0,000 / 0,000 / 0,000 | 0,286 | 0,77 |
| V7, głowica pomocnicza wyłączona (tylko FiLM) | 0,356 / 0,767 / 0,486 | 0,390 | 1,13 |
| **V7, waga głowicy pomocniczej 1 (końcowy)** | **0,989 / 0,745 / 0,850** | **0,445** | **1,20** |
| V7, waga głowicy pomocniczej 2 | 0,819 / 0,231 / 0,360 | 0,358 | 0,98 |

V6 nie rozpoznał żadnego z 1650 rzeczywistych testowych pobudzeń klasy R (wszystkie 7 pobudzeń, które zaklasyfikował jako R, należało do innych klas). Ostatnia kolumna to F1 makro przy treningu tylko na syntetykach (TSTR) podzielone przez F1 makro przy treningu tylko na danych rzeczywistych (TRTR); każdy wiersz ma własny punkt odniesienia TRTR.

- **Sam FiLM** podniósł F1 w klasie R z 0 do 0,49. Kluczową poprawką było dostarczenie etykiety na każdy poziom rozdzielczości.
- **Waga głowicy pomocniczej.** Bez głowicy pomocniczej (tylko FiLM) czułość w klasie R jest wysoka (0,767), ale precyzja niska (0,356). Umiarkowana waga (1) podnosi precyzję do 0,989 przy czułości 0,745 (najlepsze F1, 0,850). Waga 2 obniża zarówno precyzję (0,819), jak i czułość (0,231): zbyt silny nacisk na rozpoznawalność klasy zaburza generowanie. Zależność jest niemonotoniczna, z optimum przy wadze 1 (o tym, jak wybrano tę wagę, zob. Ograniczenia).

### 5. Klasa L: ograniczenie danych, nie modelu

Klasa L (blok lewej odnogi pęczka Hisa) pozostała w okolicy F1 = 0, ale tak samo wypadł klasyfikator uczony na danych **rzeczywistych** (TRTR F1 = 0,00). Wyjaśnienie leży w danych: pobudzenia L w zbiorze treningowym pochodzą od dwóch pacjentów (rekordy 109, 207), a w testowym od dwóch innych (111, 214). Morfologia L ma dużą zmienność osobniczą, więc to, czego model nauczy się od dwóch osób, nie przenosi się na dwie inne: klasyfikator uczony na rzeczywistych pobudzeniach L dwóch osób oznacza 66 % pobudzeń L pozostałych dwóch osób jako prawidłowe (macierz pomyłek TRTR). Klasa R również ma całkowicie rozłącznych pacjentów, a mimo to działa, bo jej morfologia jest powtarzalna u różnych osób. Wniosek: ograniczeniem jest tu zmienność osobnicza klasy, a nie generator. Podział losowy (wewnątrzpacjentowy, intra-patient) prawdopodobnie by to ukrył.

## Wyniki modelu końcowego (V7)

Testy zawsze na 48 877 rzeczywistych pobudzeniach, których modele nigdy nie widziały: pobudzeniach z 22 rekordów testowych oraz pobudzeniach klasy f z treningowego rekordu 102 (reguła hybrydowa z pracy, 56 pobudzeń).

**Na co patrzeć najpierw:** F1 makro (rzadkie klasy liczą się tak samo jak częste) i wiersze **Hybryda vs TRTR**.

**Jak czytać TSTR vs TRTR.** F1 makro dla TSTR jest wyższe niż dla TRTR (0,445 vs 0,369), ale to **nie** znaczy, że syntetyki są „lepsze” od danych rzeczywistych. Oba zbiory treningowe różnią się zbalansowaniem: zbiór syntetyczny ma dokładnie 5000 pobudzeń na klasę, a w rzeczywistym liczności wahają się od 5000 (N i stymulowane, po przycięciu; po 17,8 %) do 1998 (f; 7,1 %). Bardziej miarodajnym dowodem użyteczności jest **Hybryda vs TRTR** przy tych samych danych rzeczywistych, co zachodzi na poziomie 8 klas: dokładność rośnie z 0,712 do 0,734, a F1 makro z 0,369 do 0,435. Dla 5 klas AAMI zbiór hybrydowy zbudowano inaczej (zob. Ograniczenia).

| Granulacja | Scenariusz | Dokładność | Dokł. zbalans. | κ Cohena | F1 makro | F1 ważona |
|---|---|---|---|---|---|---|
| 8 klas MIT-BIH | TSTR (tylko syntetyczne) | 0,652 | **0,562** | 0,335 | **0,445** | 0,678 |
| | TRTR (tylko rzeczywiste) | 0,712 | 0,450 | 0,381 | 0,369 | 0,703 |
| | Hybryda (rzeczywiste + syntetyczne) | **0,734** | 0,525 | **0,446** | 0,435 | **0,733** |
| 5 klas AAMI | TSTR | **0,822** | 0,581 | **0,484** | 0,499 | **0,846** |
| | TRTR | 0,785 | **0,650** | 0,448 | **0,526** | 0,830 |
| | Hybryda | 0,799 | 0,622 | 0,464 | 0,514 | 0,836 |

Pogrubienie = najlepsza wartość w kolumnie w obrębie danej granulacji. Dokładność zbalansowaną i kappę Cohena wyjaśnia słowniczek.

<p align="center"><img src="figures/cgan_v7/f1_per_class.png" width="95%" alt="F1 dla każdej klasy w trzech scenariuszach"></p>

W wartościach bezwzględnych F1 makro w okolicy 0,4 to niewiele. Cztery z ośmiu klas (L, A, F, f) pozostają poniżej F1 = 0,2 w każdym scenariuszu, więc średnie zależą od kilku klas.

Odległości statystyczne (MMD², Fréchet, DTW) mierzą, jak bardzo pobudzenia syntetyczne przypominają treningowe. Nie przewidują użyteczności: według MMD² klasa A jest najbliżej danych rzeczywistych ze wszystkich klas, a mimo to klasyfikator uczony na niej słabo radzi sobie u nowych pacjentów. Wartości dla poszczególnych klas są w [`results/metryki_dystrybucyjne_per_klasa.csv`](results/metryki_dystrybucyjne_per_klasa.csv).

Oryginalne logi, z których pochodzą tabele:

| Folder / plik | Konfiguracja |
|---|---|
| `results/tstr_evaluation_v6_vect/` | V6 bazowy |
| `results/tstr_evaluation_v7abl_vect/` | V7, waga głowicy pomocniczej 0 (tylko FiLM) |
| `results/tstr_evaluation_v7_vect/` | V7, waga głowicy pomocniczej 2 |
| `results/tstr_evaluation_v7tun_vect/` | V7, waga głowicy pomocniczej 1 (końcowy) |
| `results/cnn_fooling_wszystkie_wersje.csv` | Test dwupróbkowy CNN, V2–V5 |
| `results/metryki_dystrybucyjne_per_klasa.csv` | Metryki rozkładów |
| `results/cgan_vect_datasets/dataset.log` | Budowa zbioru danych |

## Ograniczenia (wprost)

- **Zysk zależy od granulacji klas.** Dla 8 klas scenariusz hybrydowy wygrywa z treningiem tylko na danych rzeczywistych, dla 5 klas AAMI nie (F1 makro 0,514 vs 0,526). W tym wariancie zbiór hybrydowy nie dostał syntetyków dla klas N i Q i jest ograniczony do 5000 pobudzeń na klasę (25 000 pobudzeń wobec 28 094 rzeczywistych w TRTR), więc nie zawiera tych samych danych rzeczywistych.
- **Zysk Hybrydy nie powtarza się dla wszystkich generatorów.** Podobnie jak końcowy V7 (F1 makro 0,435 vs 0,369), bazowy V6 poprawia wynik swojego TRTR (0,447 vs 0,373), a warianty V7 z wagą głowicy pomocniczej 0 i 2 nie dają zysku względem swoich TRTR (0,339 vs 0,346 oraz 0,326 vs 0,365). Dlatego zysku Hybrydy nie można przypisać jakości warunkowania, a przy pojedynczych przebiegach jego źródło pozostaje niepewne. Brakuje też próby kontrolnej, w której wyrównano by same dane rzeczywiste, więc porównanie dotyczy całych przepisów treningowych. Sama klasa R odpowiada za około 83 % różnicy F1 makro (8 klas) między Hybrydą a TRTR. Najwyraźniejszym efektem warunkowania jest wynik w klasie R (sekcja 4).
- **Wszystkie liczby pochodzą z pojedynczych przebiegów.** TRTR uczony ponownie na identycznych danych rzeczywistych daje F1 makro od 0,346 do 0,373, więc różnice rzędu 0,02 mieszczą się w zmienności między przebiegami. Stosunek retencji TSTR/TRTR w tabeli ablacji jest liczony względem własnego TRTR każdego wiersza.
- **Konfigurację końcową wybrano na pacjentach testowych.** Wagę głowicy pomocniczej 1 wybrałem po zobaczeniu wyników wagi 2 na pacjentach testowych (nie było osobnego zbioru walidacyjnego z wydzielonymi pacjentami), więc F1 = 0,85 w klasie R to optymistyczne oszacowanie, najlepsze z trzech.
- **Wykrywalność zmierzono tylko dla modelu bezwarunkowego.** Test dwupróbkowy CNN (dokładność około 99 %) przeprowadzono na bezwarunkowym WGAN-GP (wersje V2–V5, pobudzenia prawidłowe). Końcowego modelu warunkowego V7 nie testowano w ten sposób. Syntetyki należy traktować jako uzupełnienie danych rzeczywistych, a nie ich zamiennik.
- **Niektóre klasy pozostają słabe.** A/S (przedwczesne pobudzenia nadkomorowe) to znany trudny przypadek w klasyfikacji międzypacjentowej. Klasy F i f mają bardzo mało przykładów (klasa f pochodzi głównie z jednego rekordu).
- **Cechy RR uwzględniają adnotacje, które nie są pobudzeniami.** Odstępy RR są mierzone między kolejnymi adnotacjami z pliku adnotacji MIT-BIH, także tymi, które nie oznaczają pobudzeń (np. znaczniki zmiany rytmu albo szumu). Dotyczy to 4,21 % pobudzeń w 8 klasach (4431 ze 105 367), a 470 z nich dostaje sztucznie krótki poprzedni odstęp RR (< 0,25 s).
- **Wartości MMD² są orientacyjne.** Implementacja MMD² dobiera szerokość jądra (heurystyką mediany) osobno dla każdego z trzech składników, więc wartości MMD² należy traktować jako przybliżone.
- **Co sprawdziłem przed publikacją, a czego nie uruchamiałem ponownie.** Skrypty przygotowania danych uruchomiłem ponownie po uporządkowaniu i dokładnie odtwarzają zbiory z pracy (identyczne liczności klas i statystyki RR). Każdy model (TimeGAN, WGAN-GP V5, cGAN V7, klasyfikator TSTR) przeszedł krótki test uruchomieniowy (smoke test) w opisanym środowisku: model zbudowano i wykonano jeden krok treningu na losowych danych. Pełnego treningu i ewaluacji nie powtarzałem (brak wytrenowanych wag, a pełny przebieg wymaga GPU). Liczby podane wyżej pochodzą z oryginalnych logów w `results/`.

## Wnioski i kierunki dalszych prac (z pracy)

Wnioski z pracy, odpowiadające na postawione w niej pytania badawcze:

1. Konwolucyjny GAN oparty na odległości Wassersteina generuje morfologicznie poprawne sygnały EKG i na krótkich segmentach przewyższa pod tym względem architekturę rekurencyjną.
2. Odpowiednio zaprojektowane warunkowanie, przede wszystkim modulacja FiLM dostarczająca informację o klasie na każdym poziomie rozdzielczości generatora, pozwala przełamać zapadanie indukowane warunkowaniem, czego dowodzi odzyskanie zdolności generowania klasy R.
3. Syntetyki wnoszą mierzalną korzyść w augmentacji, co potwierdza przewaga scenariusza hybrydowego nad TRTR. Ponowna analiza przy przygotowaniu tego repozytorium zawęża ten wniosek: zysk nie powtarza się dla wszystkich generatorów (zob. Ograniczenia).
4. Skuteczność metody ogranicza nie jakość generowania, lecz międzypacjentowa zmienność morfologiczna niektórych klas oraz trwała rozróżnialność statystyczna syntetyków.

Kierunki dalszych prac wskazane w pracy:

- Architektury hybrydowe, łączące ekstrakcję cech lokalnych z modelowaniem zależności globalnych w sposób lepiej dopasowany do specyfiki sygnału EKG, bo rozróżnialności syntetyków nie usunął nawet mechanizm samouwagi.
- Dla klas o dużej zmienności osobniczej (L, A): podejścia uwzględniające indywidualną charakterystykę pacjenta albo znacznie większe i bardziej zróżnicowane zbiory danych dla klas rzadkich.
- Modele dyfuzyjne (poza zakresem pracy). Skoro głównym ograniczeniem okazał się podział danych, a nie rodzina modelu generatywnego, mogłyby poprawić wierność generowania, ale niekoniecznie rozwiązałyby problem uogólniania na nowych pacjentów.

## Co zrobiłbym inaczej

- Wydzieliłbym osobną grupę pacjentów walidacyjnych do wyboru modelu, tak aby pacjenci testowi służyli tylko do końcowej ewaluacji.
- Pacjentów walidacyjnych do wczesnego zatrzymania (early stopping) klasyfikatora wydzieliłbym przed augmentacją. W kodzie z pracy zbiór walidacyjny do wczesnego zatrzymania był losowany ze zbioru treningowego już po augmentacji, więc augmentowane kopie tego samego pobudzenia mogły trafić zarówno do treningu, jak i do walidacji.
- Liczyłbym odstępy RR wyłącznie między adnotacjami pobudzeń.
- Uruchamiałbym każdą konfigurację z kilkoma ziarnami losowymi i podawał średnią ± odchylenie standardowe zamiast pojedynczych przebiegów.
- Przeprowadziłbym test dwupróbkowy także dla modelu warunkowego, nie tylko dla bezwarunkowego WGAN-GP.
- Zweryfikowałbym podział na poziomie pacjentów z dokumentacją MIT-BIH, a nie tylko na poziomie rekordów.

## Struktura repozytorium

```
data_preparation/   pobieranie MIT-BIH, filtracja, wycinanie pobudzeń, budowa zbiorów, sprawdzenie podziału pacjentów
timegan/            Eksperyment A: zaadaptowany TimeGAN (na bazie mcps5601/TimeGAN-tensorflow2, MIT)
wgan_gp/            Eksperyment B: WGAN-GP V5, test dwupróbkowy CNN, diagnostyka widmowa i NeuroKit2
cgan/               Model końcowy: warunkowy GAN V7, ewaluacja TSTR/TRTR/Hybryda, metryki rozkładów
results/            Oryginalne logi i tabele wyników z przebiegów do pracy
figures/            Wybrane oryginalne wykresy
tests/              Sprawdzenie kompilacji wszystkich skryptów
```

## Jak uruchomić

Wymagania: Python 3.10–3.12 i [uv](https://docs.astral.sh/uv/). Wszystkie polecenia uruchamia się z katalogu głównego repozytorium.

Wszystkie skrypty działały ze starszym API Keras 2 (TensorFlow 2.16 + `tf-keras`), dlatego przed uruchomieniem któregokolwiek z nich ustaw `TF_USE_LEGACY_KERAS=1` (Windows/PowerShell: `$env:TF_USE_LEGACY_KERAS=1`). Bez tego TimeGAN i ewaluacja TSTR nie działają pod Keras 3.

Skrypty treningowe WGAN-GP V5 i warunkowego GAN-a korzystają z kompilacji XLA (`jit_compile=True`) i są przeznaczone na GPU. Na CPU kompilacja pierwszego kroku treningu może trwać kilkadziesiąt minut. Skrypty przygotowania danych bez problemu działają na CPU.

```bash
export TF_USE_LEGACY_KERAS=1                             # Windows/PowerShell: $env:TF_USE_LEGACY_KERAS=1
uv sync                                                  # CPU; dla GPU NVIDIA: uv sync --extra gpu
uv run python data_preparation/download_mitdb.py         # ~90 MB z PhysioNet
uv run python data_preparation/dataset_cgan_vect.py      # zbiór 8 klas + cechy RR (~3 min na CPU)
uv run python data_preparation/dataset_new.py            # zbiór pobudzeń prawidłowych dla TimeGAN / WGAN-GP
uv run python data_preparation/verify_patient_split.py   # z których pacjentów pochodzą klasy L i R

uv run python cgan/cgan_vect_v7_tuned.py                 # trening modelu końcowego (zalecane GPU; ~1 h na A100)
uv run python cgan/tstr_evaluation_v7_vect_tuned.py      # ewaluacja TSTR / TRTR / Hybryda
uv run python cgan/metryki.py                            # metryki rozkładów dla każdej klasy
uv run python wgan_gp/wgan-gp-V5-self-attention.py       # Eksperyment B
uv run python timegan/train_timegan.py                   # Eksperyment A (długo: godziny)
uv run pytest                                            # sprawdzenie kompilacji wszystkich skryptów
```

Skrypty diagnostyczne `wgan_gp/spectral_diagnostics.py` i `wgan_gp/peaks_detection.py` wczytują generator V4 (wcześniejsza architektura bez samouwagi; jego skrypt treningowy nie jest dołączony). `wgan_gp/cnn_dyskryminator_wgan_V25.py` ocenia checkpointy V2–V5 i pomija brakujące. Zostawiłem je jako narzędzia, które wygenerowały wykresy i tabele do pracy.

Niektóre skrypty zawierają obejście problemu CUDA (`ptxas`) z uczelnianego klastra A100. Dodaje ono ścieżki bibliotek tylko wtedy, gdy istnieją, więc na innych maszynach nic nie zmienia.

## Technologie i moc obliczeniowa

Python, TensorFlow 2.16 z `tf-keras` (starsze API Keras 2), WFDB, SciPy, NeuroKit2, scikit-learn. Trening odbywał się na węźle uczelnianego klastra (AMD EPYC 7643, 180 GB RAM, NVIDIA A100 80 GB). Trening modeli konwolucyjnych trwał około 1 godziny na wariant (150 epok w przypadku warunkowego GAN-a), a jeden przebieg TimeGAN-a 8,5–12,8 godziny.

## O projekcie

To repozytorium prezentuje wybraną część mojej pracy magisterskiej o generowaniu syntetycznych sygnałów EKG za pomocą sieci GAN w celu augmentacji mniejszościowych klas arytmii. Pełny opis wszystkich eksperymentów, iteracji i metryk zawiera praca, która nie jest opublikowana.

Kontakt: [LinkedIn](https://www.linkedin.com/in/jakub-kojlo/).

Kod jest moim oryginalnym kodem badawczym. To README i angielskie tłumaczenie komentarzy w kodzie przygotowałem z pomocą AI.

## Podziękowania i źródła

- **Dane:** MIT-BIH Arrhythmia Database, Moody i Mark (2001), udostępniona przez PhysioNet ([physionet.org/content/mitdb](https://physionet.org/content/mitdb/)), licencja Open Data Commons Attribution License v1.0. Goldberger i in., *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation 2000.
- **TimeGAN:** Yoon, Jarrett i van der Schaar, *Time-series Generative Adversarial Networks*, NeurIPS 2019. Implementacja w TensorFlow 2: [mcps5601/TimeGAN-tensorflow2](https://github.com/mcps5601/TimeGAN-tensorflow2) (licencja MIT, zob. `timegan/TimeGAN_tensorflow2/LICENSE`). W `timegan/TimeGAN_tensorflow2/` pliki `layer_norm_module.py`, `model_utils.py` i `__init__.py` są oryginalnymi plikami upstream bez zmian (historia w gicie: commit `d5ff503`); `timegan.py` i pięć modułów sieci (embedder, recovery, generator, supervisor, discriminator) to pliki upstream zmodyfikowane przeze mnie, a `timegan/train_timegan.py` jest mój.
- **Metody:** WGAN-GP (Gulrajani i in., 2017); self-attention z SAGAN (Zhang i in., 2019); feature matching (Salimans i in., 2016); warunkowy GAN (Mirza i Osindero, 2014); FiLM (Perez i in., 2018); AC-GAN (Odena i in., 2017); projection discriminator (Miyato i Koyama, 2018); transitional conditioning (Shahbazi i in., 2022); artefakty szachownicy (Odena i in., 2016).

## Licencja

MIT (zob. [LICENSE](LICENSE)). Pliki TimeGAN w `timegan/TimeGAN_tensorflow2/` zachowują swoją oryginalną licencję MIT.
