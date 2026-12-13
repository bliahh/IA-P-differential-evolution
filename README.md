# IA-P-differential-evolution

Evolutie diferentiala (DE) aplicata pe trei probleme. Echipa 1410A: Bliah Stefan, Avornicesei Petrica, Spiridon Ovidiu-Stefan.

## Structura

```
common/            algoritmul DE comun (Bliah)
hiperparams/       problema 1: hiperparametrii unui SVM (Bliah)
curling/           problema 2: curling cu pinguini (Avornicesei)
lovitura_libera/   problema 3: lovitura libera, fereastra pygame (Spiridon)
docs/              documentatia (PDF + LaTeX)
app.py             interfata Gradio, cate un tab pentru fiecare
```

## Rulare

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py                                    # http://127.0.0.1:7860
```

Separat, din radacina repo-ului:

```bash
python -m curling.penguin_curling --check        # DE vs cautare aleatoare
python -m lovitura_libera.free_kick              # fereastra pygame (--check: fara fereastra)
```
