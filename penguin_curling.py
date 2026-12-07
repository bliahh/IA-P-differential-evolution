"""Curling optimizat cu evolutie diferentiala.

Echipa noastra are 2 lansari ramase, adversarul are deja 2 pietre pe gheata (pozitii din seed).
Un individ = 6 gene: (viteza, unghi, rotatie) pentru fiecare lansare.
Fitness (minimizat) = cat de departe de centru raman pietrele noastre
                      + cat de aproape de centru raman pietrele adverse.

Rulare: tabul din app.py. Verificare: python penguin_curling.py --check
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "common"))  # algoritmul face `from Chromosome import ...`
from DifferentialEvolution import DifferentialEvolution  # noqa: E402

# --- gheata (metri); s = de-a lungul pistei, x = lateral ---
TEE = 30.0            # distanta de la lansare la centrul casei
R_CASA = 1.83
R_PIATRA = 0.145
HOG = TEE - 6.4       # piatra oprita inainte de linia asta iese din joc
SPATE = TEE + R_CASA  # piatra trecuta de linia din spate iese din joc
LATERAL = 2.37        # jumatate din latimea pistei

FRECARE = 0.16        # deceleratie (m/s^2)
CURL = 0.035          # cat de tare deviaza piatra din cauza rotatiei (ponytail: model empiric, nu fizica reala)
RESTITUIRE = 0.85     # cat de "elastica" e ciocnirea dintre pietre
DT = 0.04

# gene: viteza (m/s), unghi (grade), rotatie (-1..1; semnul = sensul de rotatie)
LIM_JOS = [2.6, -3.5, -1.0] * 2
LIM_SUS = [3.8, 3.5, 1.0] * 2
NUME_GENE = ["viteza 1", "unghi 1", "rotatie 1", "viteza 2", "unghi 2", "rotatie 2"]


def opponent_stones(seed):
    """Doua pietre adverse: una in casa, una de garda in fata ei."""
    rng = np.random.default_rng(seed)
    r, a = rng.uniform(0.1, 1.1), rng.uniform(0, 2 * math.pi)
    casa = (TEE + r * math.cos(a), r * math.sin(a))
    garda = (TEE - rng.uniform(2.5, 4.0), casa[1] + rng.uniform(-0.4, 0.4))
    return [casa, garda]


def in_play(s, x):
    return HOG <= s <= SPATE + R_PIATRA and abs(x) <= LATERAL


def throw(stones, v, unghi, rotatie, record=False):
    """Lanseaza o piatra noua; stones = lista [s, x, echipa] (se modifica pe loc). Intoarce traseele."""
    a = math.radians(unghi)
    # stare: [s, x, vs, vx, rotatie] pentru fiecare piatra
    st = [[p[0], p[1], 0.0, 0.0, 0.0] for p in stones] + [[0.0, 0.0, v * math.cos(a), v * math.sin(a), rotatie]]
    stones.append([0.0, 0.0, 0])
    trasee = [[(p[0], p[1])] for p in st] if record else None
    minim = 2 * R_PIATRA
    while True:
        miscare = False
        for i, p in enumerate(st):
            vs, vx = p[2], p[3]
            viteza = math.hypot(vs, vx)
            if viteza == 0.0:
                continue
            if viteza <= FRECARE * DT:
                p[2] = p[3] = 0.0
                continue
            miscare = True
            us, ux = vs / viteza, vx / viteza
            lat = CURL * p[4] / (viteza + 0.4)  # curl mai mare cand piatra incetineste
            p[2] += (-FRECARE * us - lat * ux) * DT
            p[3] += (-FRECARE * ux + lat * us) * DT
            p[0] += p[2] * DT
            p[1] += p[3] * DT
            if not (-1 < p[0] < SPATE + 3 and abs(p[1]) < LATERAL + 1):  # a iesit de tot, nu mai conteaza
                p[2] = p[3] = 0.0
            for j, q in enumerate(st):  # ciocniri
                if j == i:
                    continue
                ds, dx = q[0] - p[0], q[1] - p[1]
                d = math.hypot(ds, dx)
                if 0 < d < minim:
                    ns, nx = ds / d, dx / d
                    vn = (p[2] - q[2]) * ns + (p[3] - q[3]) * nx
                    if vn > 0:
                        imp = (1 + RESTITUIRE) / 2 * vn
                        p[2] -= imp * ns; p[3] -= imp * nx
                        q[2] += imp * ns; q[3] += imp * nx
                    imp = (minim - d) / 2  # le despartim
                    p[0] -= imp * ns; p[1] -= imp * nx
                    q[0] += imp * ns; q[1] += imp * nx
        if record:
            for t, p in zip(trasee, st):
                t.append((p[0], p[1]))
        if not miscare:
            break
    for p, q in zip(stones, st):
        p[0], p[1] = q[0], q[1]
    return trasee


def play(gene, seed, record=False):
    """Joaca ambele lansari. Intoarce pietrele finale [s, x, echipa] (echipa 0 = noi) si traseele."""
    stones = [[s, x, 1] for s, x in opponent_stones(seed)]
    trasee = []
    for k in range(2):
        t = throw(stones, *gene[3 * k:3 * k + 3], record=record)
        if record:
            trasee.append(t)
    return stones, trasee


def score(stones):
    total = 0.0
    for s, x, echipa in stones:
        d = math.hypot(s - TEE, x) if in_play(s, x) else 99
        total += min(d, 2.5) if echipa == 0 else 1.5 * max(0.0, 2.0 - d)
    return total


def points(stones):
    """Punctajul real de curling: cate pietre ale noastre sunt mai aproape decat cea mai buna adversa."""
    dist = [(math.hypot(s - TEE, x), e) for s, x, e in stones if in_play(s, x) and math.hypot(s - TEE, x) <= R_CASA + R_PIATRA]
    dist.sort()
    if not dist:
        return 0
    castigator, n = dist[0][1], 0
    for _, e in dist:
        if e != castigator:
            break
        n += 1
    return n if castigator == 0 else -n


def make_fitness(seed):
    return lambda gene: score(play(gene, seed)[0])


def evolve(seed, np_=30, generatii=60, f=0.6, cr=0.9, de_seed=1):
    """Generator: dupa fiecare generatie da (generatie, populatie, istoric DE, istoric cautare aleatoare)."""
    fitness = make_fitness(seed)
    de = DifferentialEvolution(np_, fitness, 6, LIM_SUS, LIM_JOS, generatii, f, cr, de_seed)
    rng = np.random.default_rng(de_seed + 1000)
    jos, sus = np.array(LIM_JOS), np.array(LIM_SUS)

    def random_best(n):
        return min(fitness(jos + rng.random(6) * (sus - jos)) for _ in range(n))

    ist_de = [min(c.val_fitness_function for c in de.population)]
    ist_rand = [random_best(np_)]  # acelasi buget de evaluari ca DE
    yield 0, de.population, ist_de, ist_rand
    for g in range(1, generatii + 1):
        de.selection(minimize=True)
        ist_de.append(min(c.val_fitness_function for c in de.population))
        ist_rand.append(min(ist_rand[-1], random_best(np_)))
        yield g, de.population, ist_de, ist_rand


# --- desen (SVG direct in pagina: se schimba instant, fara imagini regenerate) ---
CULORI = {0: "#f2c400", 1: "#d62728"}
PX = 100  # pixeli pe metru
DASH = 'stroke-dasharray="5 4"'
S0, S1 = HOG - 0.6, SPATE + 0.6  # ce bucata din pista se vede


def _p(s, x):
    return (s - S0) * PX, (LATERAL - x) * PX


def _stone(s, x, culoare, extra=""):
    cx, cy = _p(s, x)
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R_PIATRA * PX:.1f}" fill="{culoare}" {extra}/>'


def draw_house(seed, gene, ghost_genes=()):
    """Casa vazuta de sus (pista culcata: lansarea vine din stanga)."""
    w, h = (S1 - S0) * PX, 2 * LATERAL * PX
    cx, cy = _p(TEE, 0)
    el = [f'<rect width="{w:.0f}" height="{h:.0f}" fill="#eef6fb"/>']
    for r, c in [(1.83, "#1f5fa8"), (1.22, "white"), (0.61, "#c0392b"), (0.15, "white")]:
        el.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r * PX:.1f}" fill="{c}"/>')
    el.append(f'<line x1="0" y1="{cy}" x2="{w}" y2="{cy}" stroke="#888" stroke-width="1"/>')
    for s, lat in ((TEE, 1), (SPATE, 1.5), (HOG, 4)):
        x = _p(s, 0)[0]
        el.append(f'<line x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{h:.0f}" stroke="#555" stroke-width="{lat}"/>')

    for g in ghost_genes:  # unde ajung pietrele noastre la restul populatiei
        el += [_stone(s, x, CULORI[0], 'opacity="0.2"') for s, x, e in play(g, seed)[0] if e == 0 and in_play(s, x)]

    for s, x in opponent_stones(seed):  # pozitiile adverse initiale
        el.append(_stone(s, x, "none", f'stroke="{CULORI[1]}" stroke-dasharray="4 3" stroke-width="1.5"'))
    stones, trasee = play(gene, seed, record=True)
    for k, tr in enumerate(trasee):
        for t in tr:
            t = [p for p in t[::3] + [t[-1]] if S0 - 1 <= p[0] <= S1 + 1]
            if len(t) > 1 and t[0] != t[-1]:
                pts = " ".join("%.1f,%.1f" % _p(*p) for p in t)
                el.append(f'<polyline points="{pts}" fill="none" stroke="{"#000" if k == 0 else "#444"}" '
                          f'stroke-width="1.5" {"" if k == 0 else DASH}/>')
    for s, x, e in stones:
        el.append(_stone(s, x, CULORI[e], f'stroke="black" opacity="{1 if in_play(s, x) else 0.35}"'))

    titlu = (f"galben = noi, rosu = adversar &#160;|&#160; fitness {score(stones):.3f} &#160;|&#160; "
             f"puncte curling {points(stones):+d}")
    return (f'<div style="font-family:sans-serif"><div style="text-align:center;margin:4px">{titlu}</div>'
            f'<svg viewBox="0 0 {w:.0f} {h:.0f}" style="width:100%;border:1px solid #888">{"".join(el)}</svg>'
            '<div style="text-align:center;font-size:12px;color:#888">linia groasa = hog line, '
            'linia subtire din dreapta = linia din spate; linie continua = lansarea 1, punctata = lansarea 2</div></div>')


def draw_convergence(ist_de, ist_rand, total):
    w, h, m = 840, 240, 40
    sus = max(ist_rand[0], ist_de[0])

    def line(ist, culoare, extra=""):
        pts = " ".join(f"{m + i / max(total, 1) * (w - 2 * m):.1f},{h - m - v / sus * (h - 2 * m):.1f}"
                       for i, v in enumerate(ist))
        return f'<polyline points="{pts}" fill="none" stroke="{culoare}" stroke-width="2.5" {extra}/>'

    return (f'<svg viewBox="0 0 {w} {h}" style="width:100%;font-family:sans-serif;font-size:13px">'
            f'<line x1="{m}" y1="{h - m}" x2="{w - m}" y2="{h - m}" stroke="#888"/>'
            f'<line x1="{m}" y1="{m}" x2="{m}" y2="{h - m}" stroke="#888"/>'
            f'<text x="{m}" y="{h - m + 18}" fill="#888">0</text>'
            f'<text x="{w - m}" y="{h - m + 18}" fill="#888" text-anchor="end">generatia {total}</text>'
            f'<text x="{m - 6}" y="{m + 4}" fill="#888" text-anchor="end">{sus:.1f}</text>'
            f'<text x="{m - 6}" y="{h - m}" fill="#888" text-anchor="end">0</text>'
            + line(ist_rand, "#ff7f0e", 'stroke-dasharray="7 4"') + line(ist_de, "#1f77b4") +
            f'<text x="{w - m}" y="{m}" fill="#1f77b4" text-anchor="end">evolutie diferentiala: {ist_de[-1]:.3f}</text>'
            f'<text x="{w - m}" y="{m + 18}" fill="#ff7f0e" text-anchor="end">'
            f'cautare aleatoare, acelasi buget: {ist_rand[-1]:.3f}</text></svg>')


def describe(gene):
    rand = " | ".join(f"{n}: {v:+.2f}" for n, v in zip(NUME_GENE, gene))
    return f"**Cel mai bun individ:** {rand}"


# --- tab Gradio ---
def build_tab():
    import gradio as gr

    gr.Markdown("### Curling: ultimele doua lansari\nAdversarul are 2 pietre pe gheata. Evolutia diferentiala cauta "
                "viteza, unghiul si rotatia pentru cele 2 lansari ale noastre (6 gene), astfel incat pietrele noastre "
                "sa ramana langa centru, iar cele adverse sa fie scoase din casa.")
    with gr.Row():
        seed = gr.Number(7, label="seed (pozitia pietrelor adverse)", precision=0)
        np_ = gr.Slider(10, 60, 30, step=1, label="populatie (NP)")
        gen = gr.Slider(10, 150, 60, step=1, label="generatii")
        f = gr.Slider(0.1, 1.0, 0.6, step=0.05, label="F")
        cr = gr.Slider(0.0, 1.0, 0.9, step=0.05, label="CR")
    porneste = gr.Button("Porneste evolutia", variant="primary")
    casa = gr.HTML()
    info = gr.Markdown()
    pas = gr.Slider(0, 60, 0, step=1, label="generatia afisata (dupa rulare)", interactive=False)
    conv = gr.HTML()
    istoric = gr.State([])  # populatia (gene) din fiecare generatie

    def frame(seed, gene, fit, g):
        best = gene[int(np.argmin(fit))]
        return draw_house(seed, best, gene[np.argsort(fit)[1:11]]), describe(best) + f"  \nGeneratia {g}"

    def run(seed, np_, gen, f, cr):
        seed, np_, gen = int(seed), int(np_), int(gen)
        salvate = []
        for g, pop, ist_de, ist_rand in evolve(seed, np_, gen, f, cr):
            gene = np.array([c.genes for c in pop])
            fit = [c.val_fitness_function for c in pop]
            salvate.append((gene, fit))
            yield (*frame(seed, gene, fit, f"{g}/{gen}"), gr.Slider(maximum=gen, value=g, interactive=g == gen),
                   draw_convergence(ist_de, ist_rand, gen), salvate)

    def show(g, seed, salvate):
        if not salvate or g >= len(salvate):
            return gr.skip(), gr.skip()
        return frame(int(seed), *salvate[int(g)], int(g))

    porneste.click(run, [seed, np_, gen, f, cr], [casa, info, pas, conv, istoric], show_progress="hidden")
    pas.input(show, [pas, seed, istoric], [casa, info], show_progress="hidden", trigger_mode="always_last")


def check():
    """DE trebuie sa bata cautarea aleatoare cu acelasi buget, pe cateva seed-uri."""
    import time
    for seed in (1, 7, 21):
        t = time.time()
        *_, (g, pop, ist_de, ist_rand) = evolve(seed)
        best = min(pop, key=lambda c: c.val_fitness_function)
        pts = points(play(best.genes, seed)[0])
        print(f"seed {seed}: DE {ist_de[-1]:.3f} | aleator {ist_rand[-1]:.3f} | puncte {pts:+d} | {time.time() - t:.1f} s")
        assert ist_de[-1] <= ist_rand[-1], "DE ar trebui sa fie cel putin la fel de bun ca aleatorul"


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
