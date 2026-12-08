# I-GROM: notatki na spotkanie projektowe

Wykresy pochodzą z `notebooks/igrom_viz.ipynb` (kopie w `figs/`). Liczby z zabawki
make_moons: ResMLP, zapominamy czubki księżyców (586 punktów forget), edytowana jest
jedna macierz.

---

## Główny przekaz (powiedzieć na początku)

> Zaimplementowałem I-GROM ze specyfikacji i sprawdziłem go prawdziwymi atakami na wagi.
> Certyfikaty są poprawne: żaden atak ich nie złamał. Ale I-GROM przy tej samej
> użyteczności certyfikuje tyle samo co GROM z większym β. To ten sam wynik, który
> dostali Przemysław i Tomasz, i umiem pokazać, skąd się bierze.
> Proponuję, żeby wkładem był certyfikat, a nie I-GROM jako nowa metoda edycji.

---

## Słowniczek (gdyby trzeba było wyjaśnić)

- **β**: siła zapominania w GROM-ie, czyli o ile obniżamy logit prawdziwej odpowiedzi na przykładach forget.
- **Pudełko / przedział wag**: wszystkie macierze `W + P + Δ` z `|Δ_ik| ≤ ε`. Kwantyzacja się w nim mieści.
- **Margines** f = z_inna − z_złota. Gdy f > 0, przykład jest zapomniany.
- **Certyfikowany przy ε**: margines jest dodatni dla każdego Δ z pudełka. Pod atakiem margines leży dokładnie w `[f − ε·w, f + ε·w]`, więc warunek to `f − ε·w > 0`.
- **Certyfikowany promień**: największe ε z gwarancją, czyli `f / w`.
- **ε\***: mediana promienia GROM-u. To jednostka ε na wykresach, dobrana tak, że przy ε\* ok. połowa punktów GROM-u nie jest certyfikowana.
- **κ_j**: o ile I-GROM dosuwa cel przykładu j, czyli tyle, ile atakujący może mu odebrać.

---

## Wykres 1: każdy zapomniany punkt to przedział

![](figs/1_przedzialy_3_modele.png)

**Co pokazuje.** Trzy edycje głowicy: GROM (β = 48), I-GROM (β = 48, ε_d = ε\*) i GROM
z β = 51, dobranym tak, żeby miał tę samą użyteczność co I-GROM. Lewa kolumna to mapa:
pełne kółko to punkt certyfikowany, puste kółko to punkt, który atak może odzyskać,
krzyżyk to punkt niezapomniany nawet bez ataku. Prawa kolumna: każda kreska to zakres,
w którym atakujący może ustawić margines punktu. Pełny kolor oznacza, że cała kreska
jest nad zerem.

**Co powiedzieć.**
- Tak wygląda certyfikat: dla każdego punktu znamy dokładny przedział, w którym atak może ustawić margines.
- I-GROM certyfikuje więcej niż GROM (56.7% zamiast 48.0%), ale traci użyteczność (0.935 zamiast 0.965).
- Uczciwe porównanie to GROM z tą samą użytecznością. Dolne dwa wiersze wyglądają identycznie: 56.7% i 56.5%.

---

## Wykres 2: przedziały rosną z ε (opcjonalny)

![](figs/2_przedzialy_vs_eps.png)

**Co powiedzieć.** Przy ε = 0 to zwykłe zapominanie. Przy ε\* odpada mniej więcej połowa
punktów, a przy 2ε\* większość. Odsetek przy ε\* jest wysoki z definicji, bo tak
wybrałem jednostkę.

---

## Wykres 3: dlaczego ε i β robią to samo (najważniejszy)

![](figs/3_kappa_i_promienie.png)

**Co pokazuje.** Po lewej rozkład κ_j względem średniej. Po prawej certyfikowany promień
każdego punktu: I-GROM na osi poziomej, GROM z β = 51 na pionowej.

**Co powiedzieć.**
- κ_j = |û_j|ᵀ E |x_j|. Przy jednorodnym E zależy tylko od ‖x_j‖₁ i prawie nie różni się między punktami: rozrzut (CV) 0.18.
- Przesunięcie celu o κ_j to więc β + prawie stała, czyli GROM z większym β.
- Dowód wprost: promienie punkt po punkcie leżą na przekątnej, korelacja 1.000.
- Hipoteza Przemysława o „zahaczaniu o stare wagi” tego nie tłumaczy. Przy ε\* typowe |P| jest 10–40 razy większe niż ε, a pudełko obejmuje stare wagi dopiero przy ε ≈ 43ε\* (głowica) i ≈ 1300ε\* (down2).

---

## Wykres 4: kompromis certyfikat–użyteczność

![](figs/4_kompromis.png)

**Co powiedzieć.** Trzy przeglądy parametrów: GROM po β, I-GROM po β i I-GROM po ε_d.
Wszystkie leżą na jednym froncie. Na żadnym poziomie użyteczności I-GROM nie daje
więcej certyfikowanych punktów.

---

## Wykres 5: najgorszy przypadek kontra realne zaburzenia

![](figs/5_ataki.png)

**Co pokazuje.** Odsetek odzyskanych punktów forget w funkcji promienia ataku. Linia
ciągła: najgorszy przypadek dla każdego punktu osobno. Kreskowana: jedno wspólne Δ
znalezione gradientem (PGD). Kropkowana: zaokrąglenie wag do siatki o kroku 2ε.

**Co powiedzieć.**
- Certyfikat jest poprawny: w żadnym z kilkudziesięciu testów żaden atak nie odzyskał certyfikowanego punktu. Dla głowicy atak odzyskuje dokładnie punkty niecertyfikowane, czyli certyfikat jest ścisły.
- Wspólne Δ jest prawie tak silne jak najgorszy przypadek, więc realny przeciwnik może się do niego zbliżyć.
- Zwykłe zaokrąglenie odzyskuje tylko kilka procent. Certyfikat jest bardzo ostrożny wobec kwantyzacji.

Do tego tabela z realnymi promieniami kwantyzacji (odsetek certyfikowanych punktów):

| | head | down3 | down2 |
|---|---|---|---|
| zapomniane bez ataku | 96% | 70% | 89% |
| bf16 | 94% | 59% | 82% |
| int8 per wiersz | 89% | 0% | 0% |
| int4 / NF4 | 0–5% | 0% | 0% |

**Co powiedzieć.** Dla bf16 i dla int8 na głowicy gwarancja obejmuje prawie wszystko.
Przy 4 bitach i na szerokich warstwach nie gwarantuje nic, bo najgorszy przypadek
sumuje błędy po wszystkich n wejściach (rośnie jak n). Prawdziwe błędy zaokrąglenia
częściowo się znoszą (rosną jak √n).

---

## Wykres 6: rozszerzenia

![](figs/6_rozszerzenia.png)

**Co pokazuje.** Różnica w odsetku certyfikowanych punktów względem GROM-u przy tej
samej użyteczności, w punktach procentowych, średnio dla użyteczności 0.93, 0.95 i 0.97.
Dziewięć kombinacji: 3 miejsca edycji × 3 ustalone kształty E (jednorodne, |W|, absmax
grupy).

**Co powiedzieć.**
- Niejednorodne E o **ustalonym** kształcie nie pomaga: I-GROM mieści się w ±1–2 pp.
- Cel z marginesem (MT) pcha każdy punkt tyle, ile mu brakuje do certyfikatu. Daje +4–5 pp tylko w down2 i tylko przy E zależnym od wag.
- MT0, czyli ten sam cel bez składnika przedziału, daje tyle samo. Zysk pochodzi więc z uwzględnienia marginesu, a nie z przedziału.
- To jedno ziarno. Wynik dla down2 trzeba powtórzyć.

---

## Wykres 7: czy to się przenosi na LLM? Rozrzut κ_j na głowicy LLaMA

![](figs/7_llama_kappa.png)

**Co pokazuje.** Edycja głowicy LLaMA-3.2-1B na TOFU forget10, 9 366 pozycji z α > 0.
Rozkład κ_j względem średniej: zabawka po lewej, potem cztery kształty E na LLaMA.

**Co powiedzieć.**
- Na LLM κ_j jest prawie stałe, jeszcze bardziej niż na zabawce: rozrzut 1% przy jednorodnym E.
- Powód: klucze głowicy wychodzą z ostatniego RMSNorm, więc ‖x_j‖₁ jest prawie takie samo dla każdej pozycji (CV 0.012).
- Przy kształtach wziętych z kwantyzacji rozrzut wynosi 11–19%, czyli tyle co na zabawce.

---

## Wykres 8: na TOFU I-GROM dodaje stałą, a nie mnoży β

![](figs/8_llama_cele.png)

**Co pokazuje.** Każdy punkt to pozycja forget. Oś pozioma: cel GROM-u β·α_j. Oś
pionowa: cel I-GROM-u β·α_j + κ_j. Linia niebieska to przeskalowane β, zielona
kreskowana to stały zapas dodany do każdej pozycji.

**Co powiedzieć.**
- Na TOFU cel GROM-u jest ważony specyficznością α_j, która mocno się waha (CV 0.63). Na zabawce α = 1.
- Skoro κ_j jest prawie stałe, I-GROM daje **β·α_j + stała**. Punkty leżą na zielonej linii, nie na niebieskiej.
- Przy int8 różnica jest pomijalna: κ to ok. 7% β, a I-GROM ≈ GROM z β × 1.1.
- Przy int4 różnica jest duża: κ to ok. 83% β. Pozycje z α ≈ 0, czyli tokeny, których potrzebuje też retain, dostają cel ok. 17 logitów zamiast prawie 0.
- Stały zapas to dokładnie to, czego potrzebuje certyfikat przy jednorodnym E, bo każda pozycja jest tak samo narażona. Ale idzie wbrew temu, po co jest α, więc może kosztować użyteczność.

---

## Wykres 9: na ile I-GROM odbiega od GROM-u z innym β

![](figs/9_llama_reszta.png)

**Co pokazuje.** Względna reszta najlepszego dopasowania `P_E ≈ c·P_GROM`. Zero oznacza,
że I-GROM to dokładnie GROM z β·c.

**Co powiedzieć.**
- Na zabawce reszta to ok. 0.01, czyli I-GROM = GROM z większym β.
- Na LLaMA reszta to 0.17–0.21 (przy mocnym ε i int4), a przy int8 tylko 0.04.
- **Teza „ε to to samo co β” przenosi się na LLM tylko przy małych promieniach.** Przy dużych I-GROM staje się inną edycją. Czy lepszą, nie wiemy: nie mierzyliśmy jeszcze użyteczności ani certyfikatów na TOFU.

Zastrzeżenia: β = 20 wzięte z ustawienia ZsRE dla głowicy (na rozrzut i korelacje nie
wpływa). ε dla kształtów jednorodnego i względnego dobrane mocno: średnie κ równe
średniemu celowi. Klucze z modelu bazowego, bez edycji down_proj.

---

## Odniesienie do propozycji ze Slacka

**Punkt 3, uczone ε dla każdej wagi (InterContiNet, arXiv 2206.07996).** To coś innego
niż nasze ustalone kształty. Przydatna obserwacja: warunek certyfikatu

> f_j > Σ_ik |v_i| · E_ik · |x_jk|

jest **liniowy w E**. Największe certyfikowane pudełko to problem wypukły, a przy
maksymalizacji Σ E_ik zwykły program liniowy. Nie trzeba uczyć gradientem. Zastrzeżenie:
duże wyuczone pudełko nie oznacza odporności na kwantyzację. Trzeba sprawdzić, czy
promień kwantyzatora mieści się w wyuczonym E.

**Punkt 4, podprzestrzeń (STAGE, arXiv 2610.01302).** Znam tylko abstrakt. Możliwy
związek z naszym ograniczeniem: jeśli edycja i zaburzenie żyją w podprzestrzeni wymiaru
r ≪ n, najgorszy przypadek rośnie jak r zamiast n. Zmienia to jednak model zagrożenia,
bo kwantyzacja zaburza całe W.

---

## Rzeczy, które warto zgłosić wszystkim zespołom

1. **GROM zapisuje wagi z podwójnym zaokrągleniem** (`W.add_(P.to(bf16))`). Błąd wychodzi do 26× poza promień bf16. Wagi trzeba zapisywać jednym zaokrągleniem albo liczyć certyfikat na wagach po zapisie.
2. **Wzór `E_quant + E_bf16` ze specyfikacji pomija składnik `2⁻⁸·E_quant`.** Poprawny promień to `E_q + 2⁻⁸(|W| + E_q)`.
3. **Gotowy kod do wzięcia:** certyfikaty (dokładny dla głowicy, IBP dla warstw ukrytych), promienie dla bf16, int8, int4 i NF4, cztery ataki i 10 testów. Działa dla dowolnego E, więc punkt 3 może go użyć od razu.

---

## Pytania, których się spodziewam

- **„To tylko zabawka.”** Sprawdziłem na głowicy LLaMA-3.2-1B (wykresy 7–9). κ_j jest tam jeszcze bardziej stałe, ale przez wagę α na TOFU I-GROM staje się „β·α + stała”, a nie przeskalowanym β. Czy to pomaga, rozstrzygnie dopiero ewaluacja na TOFU.
- **„Czy wynik zależy od ziarna?”** Główny wynik (przekątna) wynika z budowy wzoru i nie powinien. Zysk +5 pp w down2 jest z jednego ziarna.
- **„Po co certyfikat, skoro dla int4 daje zero?”** Jest ścisły dla małych zaburzeń i dla przeciwnika, który celowo dobiera Δ. Dla kwantyzacji można zrobić wersję probabilistyczną, rosnącą jak √n zamiast n.

---

## Decyzje do podjęcia

1. Czym jest wkład: nową metodą edycji czy certyfikatem dla edycji w postaci zamkniętej (także GROM-u)?
2. Do którego zespołu idę: per-wagowe ε, podprzestrzeń jako metoda oduczania, czy podprzestrzeń dla odporności?
3. Czy ktoś rozwija certyfikat probabilistyczny pod kwantyzację?

## Proponowane następne kroki

1. Edycja głowicy na TOFU-10%: GROM, I-GROM (int4) i GROM z β dobranym do tej samej użyteczności, z `quick_eval` i certyfikatem argmax. Rozstrzyga, czy „β·α + stała” jest lepsze od przeskalowania β (ok. 30–60 min na MPS).
2. Powtórzyć zabawkę na 2–3 ziarnach.
3. Dla zespołu od per-wagowego ε: prototyp LP największego certyfikowanego pudełka na zabawce.
