"""Interfata proiectului: cate un tab pentru fiecare coleg. Rulare: python app.py"""
import subprocess
import sys
from pathlib import Path

import gradio as gr

from curling import penguin_curling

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


with gr.Blocks(title="Evolutie diferentiala") as demo:
    gr.Markdown("# Evolutie diferentiala: aplicatii")
    with gr.Tab("Bliah"):
        gr.Markdown("Aplicatia e in lucru.")
    with gr.Tab("Avornicesei"):
        penguin_curling.build_tab()
    with gr.Tab("Spiridon"):
        gr.Markdown("### Lovitura libera\n")
        button = gr.Button("Deschide lovitura libera (pygame)", variant="primary")
        button.click(open_free_kick, outputs=gr.Markdown())

if __name__ == "__main__":
    demo.launch()