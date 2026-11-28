# Równanie Blacka–Scholesa: MPDATA vs Crank–Nicolson

Która metoda, MPDATA (PyMPDATA) czy Crank–Nicolson, daje dokładniejszą cenę europejskiej opcji call oraz greki Delta i Gamma przy tym samym koszcie obliczeń?

## Struktura

- `bs/` – kod obliczeń:
  - `analytic.py` – wzór Blacka–Scholesa, Delta i Gamma;
  - `mpdata.py` – ustawienia opcji call dla `Simulation` z PyMPDATA-examples;
  - `cn.py` – Crank–Nicolson w zmiennej x = ln S, opcjonalnie ze startem Rannachera;
  - `greeks.py` – Delta i Gamma z różnic skończonych na siatce;
  - `errors.py` – błąd L2 względem wzoru BS;
  - `convergence.py`, `time_convergence.py`, `cost.py`, `scenarios.py` – analizy zbieżności, kosztu CPU i greków.
- `tests/` – testy pytest.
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
