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
from matplotlib.figure import Figure
from matplotlib.patches import Circle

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


# --- desen ---
CULORI = {0: "#f2c400", 1: "#d62728"}


def draw_house(seed, gene, ghost_genes=()):
    """Casa vazuta de sus (pista culcata: lansarea vine din stanga)."""
    fig = Figure(figsize=(9, 4.6))
    ax = fig.add_subplot()
    ax.set_facecolor("#eef6fb")
    for r, c in [(1.83, "#1f5fa8"), (1.22, "white"), (0.61, "#c0392b"), (0.15, "white")]:
        ax.add_patch(Circle((TEE, 0), r, color=c, zorder=1))
    ax.axvline(TEE, color="#888", lw=0.6, zorder=1)
    ax.axhline(0, color="#888", lw=0.6, zorder=1)
    ax.axvline(SPATE, color="#555", lw=1, zorder=1)
    ax.axvline(HOG, color="#555", lw=2, zorder=1)

    for g in ghost_genes:  # unde ajung pietrele noastre la restul populatiei
        for s, x, e in play(g, seed)[0]:
            if e == 0 and in_play(s, x):
                ax.add_patch(Circle((s, x), R_PIATRA, color=CULORI[0], alpha=0.18, zorder=2))

    start = [(s, x, 1) for s, x in opponent_stones(seed)]
    stones, trasee = play(gene, seed, record=True)
    for s, x, e in start:  # pozitiile adverse initiale
        ax.add_patch(Circle((s, x), R_PIATRA, fill=False, ls="--", ec=CULORI[1], zorder=3))
    for k, tr in enumerate(trasee):
        for t in tr:
            t = np.array(t)
            if np.ptp(t, axis=0).sum() > 1e-6:
                ax.plot(t[:, 0], t[:, 1], color="black" if k == 0 else "#444", lw=1, ls="-" if k == 0 else ":", zorder=4)
    for s, x, e in stones:
        ax.add_patch(Circle((s, x), R_PIATRA, color=CULORI[e], ec="black", lw=1, zorder=5, alpha=1 if in_play(s, x) else 0.35))

    ax.set_xlim(HOG - 0.6, SPATE + 0.6)
    ax.set_ylim(-LATERAL, LATERAL)
    ax.set_aspect("equal")
    ax.set_xlabel("distanta de la lansare (m)   |   linie groasa = hog line, linie subtire = linia din spate")
    ax.set_title(f"galben = noi, rosu = adversar  |  scor fitness {score(stones):.3f}  |  puncte curling {points(stones):+d}")
    fig.tight_layout()
    return fig


def draw_convergence(ist_de, ist_rand):
    fig = Figure(figsize=(9, 3.2))
    ax = fig.add_subplot()
    ax.plot(ist_de, label="evolutie diferentiala", lw=2)
    ax.plot(ist_rand, label="cautare aleatoare (acelasi numar de evaluari)", lw=2, ls="--")
    ax.set_xlabel("generatie")
    ax.set_ylabel("cel mai bun fitness (mai mic = mai bun)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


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
    casa = gr.Plot(label="casa")
    info = gr.Markdown()
    pas = gr.Slider(0, 60, 0, step=1, label="generatia afisata (dupa rulare)", interactive=False)
    conv = gr.Plot(label="convergenta")
    istoric = gr.State([])  # populatia (gene) din fiecare generatie

    def run(seed, np_, gen, f, cr):
        seed, np_, gen = int(seed), int(np_), int(gen)
        salvate = []
        for g, pop, ist_de, ist_rand in evolve(seed, np_, gen, f, cr):
            gene = np.array([c.genes for c in pop])
            fit = [c.val_fitness_function for c in pop]
            salvate.append((gene, fit))
            if g % 5 and g != gen:  # desenam doar din 5 in 5 generatii, ca sa nu incetinim
                continue
            best = gene[int(np.argmin(fit))]
            yield (draw_house(seed, best, gene[np.argsort(fit)[1:11]]), describe(best) + f"  \nGeneratia {g}/{gen}",
                   gr.Slider(maximum=gen, value=g, interactive=g == gen), draw_convergence(ist_de, ist_rand), salvate)

    def show(g, seed, salvate):
        if not salvate or g >= len(salvate):
            return gr.skip(), gr.skip()
        gene, fit = salvate[int(g)]
        best = gene[int(np.argmin(fit))]
        return draw_house(int(seed), best, gene[np.argsort(fit)[1:11]]), describe(best) + f"  \nGeneratia {int(g)}"

    porneste.click(run, [seed, np_, gen, f, cr], [casa, info, pas, conv, istoric])
    pas.release(show, [pas, seed, istoric], [casa, info])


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
