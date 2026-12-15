"""Interfata proiectului: cate un tab pentru fiecare coleg. Rulare: python app.py"""
import json
import subprocess
import sys
from pathlib import Path

import gradio as gr

from curling import penguin_curling

REZULTATE = Path(__file__).parent / "hiperparams" / "results"
fereastra = None  # fereastra pygame pornita din interfata


def open_free_kick():
    """Porneste aplicatia intr-o fereastra separata (merge doar pe calculatorul pe care ruleaza interfata)."""
    global fereastra
    if fereastra and fereastra.poll() is None:
        return "Aplicatia e deja deschisa."
    fereastra = subprocess.Popen([sys.executable, str(Path(__file__).parent / "lovitura_libera" / "free_kick.py")])
    try:
        fereastra.wait(timeout=2)  # daca se inchide imediat, inseamna ca nu a putut porni
    except subprocess.TimeoutExpired:
        return "Am deschis aplicatia intr-o fereastra separata (ESC o inchide)."
    return "Aplicatia nu a pornit. Vezi eroarea in terminalul in care ruleaza interfata."


def bliah_tab():
    """Rezultatele deja salvate de hiperparams/ (nu ruleaza nimic)."""
    gr.Markdown("### Hiperparametrii unui SVM (C, gamma, kernel) cautati cu DE")
    cmp = json.loads((REZULTATE / "comparison_plant_pca.json").read_text())
    gr.Markdown("**Plante (PCA), media pe 5 seed-uri:** DE vs grid search vs parametrii impliciti")
    gr.Dataframe([[k, f"{v['test_mean']:.3f} ± {v['test_std']:.3f}", f"{v['cv_mean']:.3f}", f"{v['duration_mean']:.0f}"]
                  for k, v in cmp.items()],
                 headers=["metoda", "acuratete test", "acuratete CV", "durata (s)"])
    with gr.Row():
        gr.Image(str(REZULTATE / "plant_pca/seed_42/de/convergence.png"), label="Plante, seed 42: convergenta DE")
        gr.Image(str(REZULTATE / "plant_pca/seed_42/de/confusion_matrix.png"), label="Plante, seed 42: matricea de confuzie")
    summary = json.loads((REZULTATE / "summary.json").read_text())
    gr.Markdown("**Alte seturi de date**")
    gr.Dataframe([[k, f"{v['test_accuracy']:.3f}", f"{v['cv_accuracy']:.3f}", v["kernel"], f"{v['C']:.3g}", f"{v['gamma']:.3g}"]
                  for k, v in summary.items()],
                 headers=["set de date", "acuratete test", "acuratete CV", "kernel", "C", "gamma"])
    with gr.Row():
        gr.Image(str(REZULTATE / "penguins_sex/convergence.png"), label="Pinguini (sex): convergenta DE")
        gr.Image(str(REZULTATE / "penguins_sex/confusion_matrix.png"), label="Pinguini (sex): matricea de confuzie")


with gr.Blocks(title="Evolutie diferentiala") as demo:
    gr.Markdown("# Evolutie diferentiala: aplicatii")
    with gr.Tab("Bliah"):
        bliah_tab()
    with gr.Tab("Avornicesei"):
        penguin_curling.build_tab()
    with gr.Tab("Spiridon"):
        gr.Markdown(
            "### Lovitura libera\n"
            "Un pinguin bate o lovitura libera de la aproximativ 21 m, cu un zid de 4 pinguini in fata si portar in poarta. "
            "Evolutia diferentiala cauta lovitura care trimite mingea in vinclu.\n\n"
            "Un individ are 5 gene: viteza, elevatia, directia, efectul si topspinul. Pentru fiecare se simuleaza zborul "
            "mingii (gravitatie, rezistenta aerului, efect Magnus). Fitness-ul se minimizeaza: e distanta pana la cel mai "
            "apropiat vinclu, plus penalizari daca mingea loveste zidul sau bara, e aparata, trece pe langa poarta sau cade "
            "prea devreme. Dupa ce ajunge in vinclu, conteaza cat de departe trece de bare si de portar.\n\n"
            "In fereastra se vad toate loviturile din generatia curenta, cu cea mai buna desenata cu verde. La final se "
            "reia lovitura campionului. Cu **M** poti modifica genele manual, iar restul tastelor sunt afisate in panou.")
        button = gr.Button("Deschide lovitura libera (pygame)", variant="primary")
        button.click(open_free_kick, outputs=gr.Markdown())

if __name__ == "__main__":
    demo.launch()