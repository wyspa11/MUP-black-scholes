# Równanie Blacka–Scholesa: MPDATA vs Crank–Nicolson

Która metoda, MPDATA (PyMPDATA) czy Crank–Nicolson, daje dokładniejszą cenę europejskiej opcji call oraz greki Delta i Gamma przy tym samym koszcie obliczeń?

## Struktura

- `bs.py` – cały kod obliczeń, podzielony na sekcje-komórki `# %%`:
  - analityka BS i greki – wzór Blacka–Scholesa, Delta i Gamma;
  - MPDATA – ustawienia opcji call dla `Simulation` z PyMPDATA-examples;
  - Crank–Nicolson – w zmiennej x = ln S, opcjonalnie ze startem Rannachera;
  - greki z siatki i błąd L2 – różnice skończone na siatce, błąd względem wzoru BS;
  - zbieżność, zbieżność w czasie, koszt, scenariusze greków – analizy do raportu.
- `test_bs.py` – testy pytest.
- `raport.qmd` – raport Quarto (PDF).
- `.github/workflows/build.yml` – testy, render raportu, artefakt PDF.

## Uruchomienie lokalne

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
quarto render raport.qmd --to pdf --execute
```

Na Windows venv aktywuje się przez `.venv\Scripts\activate`.

## Raport

PDF powstaje automatycznie w GitHub Actions przy każdym pushu i jest zapisywany jako artefakt `raport-<sha>` przebiegu workflow `build`.

## Źródła

- S. Arabas, A. Farhat, *Derivative pricing as a transport problem: MPDATA solutions to Black–Scholes-type equations*, J. Comput. Appl. Math. 373 (2020) 112275.
- P. Bartman i in., *PyMPDATA v1: Numba-accelerated implementation of MPDATA with examples in Python, Julia and Matlab*, J. Open Source Softw. 7(77) (2022) 3896.
- F. Black, M. Scholes, *The pricing of options and corporate liabilities*, J. Polit. Econ. 81(3) (1973) 637–654.

Klasa `Simulation` i opcje MPDATA pochodzą z przykładu `Arabas_and_Farhat_2020` w pakiecie [PyMPDATA-examples](https://github.com/open-atmos/PyMPDATA/tree/main/examples) (licencja GPL-3.0). Są importowane z zainstalowanego pakietu, a nie kopiowane do repozytorium.
