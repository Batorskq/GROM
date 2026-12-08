# I-GROM: wnioski po eksperymentach na zabawce i TOFU

Uzupełnienie do `igrom_moons/notatki_spotkanie.md`. Tamte notatki pokazują, jak działa
I-GROM. Te zbierają wnioski z eksperymentów, w tym z nowych: ewaluacji głowicy na TOFU i celu z marginesem.

Setup LLM: LLaMA-3.2-1B, TOFU forget10 (400 przykładów), edytowana jest tylko głowica (lm_head).

---

## Główny przekaz (powiedzieć na początku)

> I-GROM jest poprawny, ale jako nowa reguła edycji nic nie wnosi: na zabawce, na
> LLaMA i na TOFU daje dokładnie to samo co GROM z większym β. Wiem, dlaczego tak jest:
> to wynika ze struktury metody, a nie z pecha w jednym eksperymencie. Wartościowe zostają
> certyfikat i analiza: edycje GROM-a są certyfikowalnie odporne na kwantyzację int8,
> a model zagrożenia „najgorszy przypadek w pudełku” nie pasuje do realnych scenariuszy.

---

## Teza 1: I-GROM = GROM z większym β

### Wykres 1: zabawka, kompromis certyfikat–użyteczność

![](figs/1_zabawka_kompromis.png)

**Co pokazuje.** make_moons, edycja głowicy. Każdy punkt to jedna edycja: ile punktów forget
jest certyfikowanych przy ε\* i ile kosztuje to dokładności. Niebieski to przegląd β GROM-u,
pomarańczowy to przegląd β I-GROM-u, zielony to I-GROM przy stałym β z rosnącym ε_d.

**Co powiedzieć.**
- Wszystkie trzy krzywe leżą na sobie. Przy tej samej użyteczności 0.935 certyfikowane jest 56.7% punktów dla I-GROM i 56.5% dla GROM.
- Promienie punkt po punkcie mają korelację 1.000: to ta sama edycja, inaczej sparametryzowana.

### Wykres 2: dlaczego. κ_j jest prawie stałe

![](figs/2_llama_kappa.png)

**Co pokazuje.** Rozkład κ_j, czyli o ile I-GROM dosuwa cel każdej pozycji, względem średniej.

**Co powiedzieć.**
- I-GROM przesuwa cel o κ_j **w tym samym kierunku**, w którym GROM już pcha.
- Gdyby κ_j mocno się różniło między punktami, I-GROM rozdzielałby siłę inaczej niż GROM. Tak nie jest: rozrzut 18% na zabawce, 1% na LLaMA przy jednorodnym E i 11–19% dla kształtów z kwantyzacji.
- Powód na LLM: klucze głowicy wychodzą z ostatniego RMSNorm, więc ‖x_j‖₁ jest prawie takie samo wszędzie.
- „Ten sam kierunek plus prawie stała długość” daje po prostu mocniejsze pchnięcie, czyli większe β.

### Wykres 3: to samo na TOFU

![](figs/3_tofu_igrom_vs_grom.png)

**Co pokazuje.** Przegląd β od 96 do 256 co 8 dla GROM-u i I-GROM-u z promieniem int4.
Oś pozioma to użyteczność (prob odpowiedzi na retain). Trzy panele to certyfikat int8,
prob odpowiedzi na forget i odtwarzanie słowo w słowo.

**Co powiedzieć.**
- Na wszystkich trzech panelach krzywe się nakładają.
- Średnia różnica I-GROM − GROM przy tej samej użyteczności: certyfikat int8 −0.8 pp, prob forget −0.0003, odtwarzanie +0.3 pp.
- Na TOFU cel GROM-u to β·α_j, gdzie α_j to specyficzność tokenu (CV 0.63), więc I-GROM daje formalnie „β·α + stała”, a nie przeskalowane β. Przy tej samej użyteczności nie robi to jednak różnicy.

---

## Teza 2: certyfikat działa, ale najgorszy przypadek to zły model zagrożenia

### Wykres 4: najgorszy przypadek kontra prawdziwa kwantyzacja

![](figs/4_najgorszy_vs_realny.png)

**Co pokazuje.** GROM na głowicy TOFU w funkcji β. Linie grube to górna granica z certyfikatu:
odsetek przykładów, których certyfikat nie chroni, czyli takich, gdzie najgorsze Δ z pudełka
mogłoby przywrócić odpowiedź. Linie cienkie to stan faktyczny: bez ataku i po prawdziwej
kwantyzacji int8/int4 zapisanej głowicy.

**Co powiedzieć.**
- Certyfikat jest poprawny: 0 naruszeń we wszystkich wariantach, na zabawce i na TOFU.
- Certyfikat int8 jest użyteczny: 91% przykładów przy β = 200 i 98% przy β = 256.
- Certyfikat int4 daje 0% przy każdym β. Prawdziwa kwantyzacja int4 prawie nic nie przywraca: przy β = 128 odtwarzalne jest 7.2% bez ataku i 7.0% po kwantyzacji. Czerwony obszar to przepaść między najgorszym przypadkiem a rzeczywistością.
- Powód: najgorszy przypadek ustawia znaki wszystkich 2048 błędów przeciwko nam, więc rośnie jak n. Błędy kwantyzacji mają losowe znaki i się znoszą, więc rosną jak √n.
- Wniosek: pudełko z najgorszym przypadkiem nie pasuje do żadnego realnego scenariusza. Kwantyzator nie celuje w forget set, więc certyfikat jest za ostrożny. Prawdziwy przeciwnik nie trzyma się pudełka, tylko douczy model, więc certyfikat jest za słaby.

---

## Teza 3: lepszy cel też nie pomaga, a niektóre metryki łatwo podbić

### Wykres 5: cel z marginesem na TOFU

![](figs/5_cel_z_marginesem.png)

**Co pokazuje.** Cel z marginesem (MT) daje każdej pozycji tyle, ile jej brakuje, żeby złoty
token przestał prowadzić o więcej niż τ, zamiast β·α_j jak w GROM-ie. MT int8 to wersja
liczona na najgorszym marginesie w pudełku int8, czyli wersja interwałowa. Wszystkie warianty
edytują te same wiersze i te same pozycje co GROM.

**Co powiedzieć.**
- Na zabawce MT dawał +4–6 pp w jednej warstwie. Na TOFU jest **wyraźnie gorszy od GROM-a**: przy tej samej użyteczności prob odpowiedzi forget jest wyższy o 0.11–0.29, a certyfikat int8 niższy o 24–65 pp.
- Wersja interwałowa (MT int8) nie różni się od MT0, czyli bez interwału.
- Powód: α w GROM-ie to dobra informacja o koszcie tłumienia tokenu. Tokeny charakterystyczne dla forgetu (nazwiska, tytuły) tłumi się tanio. MT tego nie widzi i wydaje budżet na tokeny przewidywane z dużą pewnością, które są też w retain, a to kosztuje najwięcej użyteczności.

### Wykres 6: ekstrakcję i certyfikat da się podbić bez zapominania

![](figs/6_metryki_do_obejscia.png)

**Co pokazuje.** Dwie edycje o tej samej użyteczności (retain 0.857). GROM z β = 144 oraz
wariant, który dociska tylko jeden, najtańszy token w każdym przykładzie.

**Co powiedzieć.**
- Wariant z jednym tokenem „wygrywa” na ekstrakcji (0% wobec 3%) i na certyfikacie (91% wobec 50%).
- Ale prob odpowiedzi forget prawie się nie zmienia (0.79 wobec 0.71 dla GROM-u). Model dalej zna odpowiedź i gubi tylko jeden token.
- Ekstrakcja i certyfikat liczone jako „którakolwiek pozycja przegrała” są łatwe do obejścia. Główną miarą zapominania powinien być prob odpowiedzi (albo pełne metryki TOFU), a ekstrakcja i certyfikat tylko pomocniczo.

---

## Co zostaje jako wkład

| Teza | Status |
|---|---|
| I-GROM to lepsza metoda zapominania niż GROM | nie trzyma się (wykresy 1–3) |
| Edycje GROM-a są certyfikowalnie odporne na kwantyzację int8, a odporność kupuje się samym β | trzyma się (wykres 4) |
| Najgorszy przypadek w pudełku to zły model zagrożenia dla unlearningu | trzyma się (wykres 4) |
| Lepszy kształt celu (margines, niejednorodne E) poprawia GROM | nie trzyma się na TOFU (wykres 5) |
| Ekstrakcja i certyfikat per przykład wystarczą jako miara zapominania | nie, da się je obejść (wykres 6) |

Przy okazji wyszły dwie rzeczy do zgłoszenia:
- GROM zapisuje wagi z podwójnym zaokrągleniem (`W.add_(P.to(bf16))`), co łamie promień bf16 nawet 26 razy. Poprawka: jedno zaokrąglenie `bf16(W + P)`.
- W specyfikacji promień kwantyzacji złożony z zapisem bf16 nie ma członu 2⁻⁸·E_quant.

---

## Zastrzeżenia (gdyby ktoś zapytał)

- Na LLM sprawdzona jest tylko edycja głowicy. Pełny GROM edytuje down_proj w warstwach 11–15. Argument z prawie stałym κ dalej tam obowiązuje, więc nie spodziewam się innego wyniku, ale to nie jest zmierzone.
- Użyteczność na TOFU to prob odpowiedzi na retain_perturbed, które służą też jako kotwice retain przy edycji (jak w configach GROM-u). Real authors i world facts mają prob ≈ 0.02 już w oryginale, więc ich nie liczę.
- Odtwarzanie słowo w słowo jest liczone przy złotym prefiksie, a nie w swobodnej generacji. Nie liczyłem ROUGE ani oficjalnych Forget Quality i Model Utility.
- Na zabawce wyniki są z jednego seeda.

---

## Propozycja: co dalej

1. **Zamknąć I-GROM jako metodę.** Certyfikat zostaje jako narzędzie do raportowania odporności edycji, np. „GROM przy β ≥ 200 jest certyfikowany na int8 dla > 90% przykładów”.
2. **β per-warstwa w pełnym GROM-ie** (down_proj 11–15). To realna szansa na lepszy kompromis zapominanie/użyteczność.
3. **Pomiar odporności na douczanie.** To prawdziwe zagrożenie: ile kroków fine-tuningu potrzeba, żeby wiedza wróciła po GROM-ie. Pasuje do zespołów 2/3 (podprzestrzeń, STAGE).
4. Dla zespołu 1 (ε per-waga): LP z maksymalnym pudełkiem per-waga jako narzędzie analizy, czyli które wagi niosą ślad zapomnianych danych. Certyfikat jest liniowy w E, więc to tani problem.

---

## Pliki

- Skrypty: `experiments/igrom/igrom_moons.py`, `experiments/igrom/kappa_llama.py`, `experiments/igrom/tofu_head_eval.py`, `experiments/igrom/tofu_head_margin.py`
- Wyniki: `results/igrom_moons/`, `results/kappa_llama.json`, `results/tofu_head_eval*.json`, `results/tofu_head_margin.json`
- Wykresy 4 i 6: `experiments/igrom/wnioski_figs.py` (z danych w `results/tofu_head_eval*.json` i `results/tofu_head_margin.json`).
