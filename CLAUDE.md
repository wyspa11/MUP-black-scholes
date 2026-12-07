# Projekt: Black–Scholes — MPDATA (PyMPDATA) vs Crank–Nicolson

## Cel
Porównanie dwóch metod numerycznych dla równania Blacka–Scholesa (europejski call, referencja: wzór analityczny BS).
Pytanie: która metoda daje dokładniejszą cenę i greki (Delta, Gamma) przy tym samym koszcie obliczeń?

## Matematyka
- Zmienne: x = ln S, τ = T − t, V = e^(−rτ)·u, co daje równanie adwekcji-dyfuzji o stałych współczynnikach:
  ∂u/∂τ + ∂(a u)/∂x = ∂/∂x (D ∂u/∂x), a = σ²/2 − r, D = σ²/2.
- Siatka: równy krok Δx w ln S, krok Δt w τ. Liczby: C = aΔt/Δx, λ² = Δx²/(σ²Δt), d = DΔt/Δx² = 1/(2λ²) (= mu_coeff w PyMPDATA).
- Domyślne parametry: K = 100, σ = 0,2, r = 0,05, T = 1. Strike ma leżeć w węźle siatki.
- MPDATA: PyMPDATA, na wzór przykładu Arabas & Farhat 2020
  (https://github.com/open-atmos/PyMPDATA/tree/main/examples/PyMPDATA_examples/Arabas_and_Farhat_2020):
  wypłata mnożona przez e^(−rT), stała prędkość C na ścianach komórek, `mu_coeff = (0.5/λ²,)`, opcje z `options.py` przykładu; upwind = `n_iters=1`.
  Stabilność MPDATA: λ² ≥ 2 (d ≤ 1/4), bo dyfuzja liczona jako pseudo-prędkość podwaja efektywne d tam, gdzie wypłata jest zerowa.
- Crank–Nicolson: własna implementacja w tej samej zmiennej x, θ = ½, różnice centralne, układ trójdiagonalny rozwiązywany algorytmem Thomasa w Numbie (`cn_march`, rozkład liczony raz); współczynniki ℓ = d + C/2, p = d − C/2.
- Opcjonalnie: start Rannachera (2–4 kroki niejawnego Eulera) jako wariant CN.

## Analizy (docelowo)
1. Zbieżność: błąd L2 względem wzoru BS (obszar S od K/2 do 2K) w funkcji Δx i Δt, wykres log-log, rząd empiryczny.
2. Dokładność vs czas CPU (`time.perf_counter`, mediana z kilku uruchomień, bez pierwszej kompilacji Numby).
3. Delta i Gamma przy strike'u (różnice skończone na siatce) vs wzory analityczne; CN z dużym Δt vs MPDATA nonoscillatory.

## Wymagania prowadzącego (obowiązkowe)
- W repo tylko kod (Python, Quarto). Obliczenia, wykresy i PDF raportu generują się automatycznie w GitHub Actions; PDF (max 2 strony) zapisywany jako artefakt.
- Kod zwięzły i czytelny, BEZ KOMENTARZY.
- Wykresy wyłącznie wektorowe (PDF/SVG), z opisanymi osiami, jednostkami i skalami.
- Testy i asercje sprawdzające wyniki (pytest).

## Struktura
- `bs.py`: cały kod obliczeń, sekcje `# %%` (analityka BS i greki, MPDATA, CN, greki z siatki i błąd L2, zbieżność, zbieżność w czasie, koszt, scenariusze greków)
- `test_bs.py`: testy pytest
- `raport.qmd`: raport Quarto = prezentacja wyników (2 strony)
- `.github/workflows/build.yml`: testy → render raportu → artefakt PDF

## Zasady pracy
- Etapami; na początku każdego etapu plan i czekanie na akceptację.
- Po każdej zmianie kodu uruchom `pytest`.
- Commit i push tylko po mojej akceptacji; krótkie, opisowe komunikaty commitów.
- Język raportu: polski.
