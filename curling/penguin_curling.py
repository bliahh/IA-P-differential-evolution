"""Curling optimizat cu evolutie diferentiala.

Echipa noastra are 2 lansari ramase, adversarul are deja 2 pietre pe gheata (pozitii din seed).
Un individ = 6 gene: (viteza, unghi, rotatie) pentru fiecare lansare.
Fitness (minimizat) = cat de departe de centru raman pietrele noastre
                      + cat de aproape de centru raman pietrele adverse.

Rulare: tabul din app.py. Verificare: python -m curling.penguin_curling --check
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # radacina repo-ului, pentru `common`
from common.DifferentialEvolution import DifferentialEvolution  # noqa: E402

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
        de.next_gen(minimize=True)
        ist_de.append(min(c.val_fitness_function for c in de.population))
        ist_rand.append(min(ist_rand[-1], random_best(np_)))
        yield g, de.population, ist_de, ist_rand


# --- desen (SVG direct in pagina: se schimba instant, fara imagini regenerate) ---
CULORI = {0: "#f2c400", 1: "#d62728"}
DASH = 'stroke-dasharray="5 4"'
VIT = 5  # animatia merge de 5 ori mai repede decat timpul simulat
PAS = 3  # din traseu pastram fiecare al 3-lea pas
# vedere = (de unde incepe pe pista, pixeli pe metru, raza desenata a pietrei)
CASA = (HOG - 0.6, 100, R_PIATRA)
PISTA = (-1.8, 25, 0.22)  # toata pista; piatra desenata mai mare ca sa se vada


def _p(v, s, x):
    return (s - v[0]) * v[1], (LATERAL - x) * v[1]


def _stone(v, s, x, culoare, extra="", inner=""):
    cx, cy = _p(v, s, x)
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{v[2] * v[1]:.1f}" fill="{culoare}" {extra}>{inner}</circle>'


def _ice(v, s1):
    w, h = (s1 - v[0]) * v[1], 2 * LATERAL * v[1]
    cx, cy = _p(v, TEE, 0)
    el = [f'<rect width="{w:.0f}" height="{h:.0f}" fill="#eef6fb"/>']
    for r, c in [(1.83, "#1f5fa8"), (1.22, "white"), (0.61, "#c0392b"), (0.15, "white")]:
        el.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r * v[1]:.1f}" fill="{c}"/>')
    el.append(f'<line x1="0" y1="{cy}" x2="{w}" y2="{cy}" stroke="#888" stroke-width="1"/>')
    for s, lat in ((TEE, 1), (SPATE, 1.5), (HOG, 4 * v[1] / 100 + 1)):
        x = _p(v, s, 0)[0]
        el.append(f'<line x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{h:.0f}" stroke="#555" stroke-width="{lat:.1f}"/>')
    return w, h, el


def _timeline(trasee):
    """Momentul (s) la care incepe fiecare lansare in animatie."""
    t, start = 0.6, []
    for tr in trasee:
        start.append(t)
        t += len(tr[0]) * DT / VIT + 0.8
    return start


_ANIM = [0]  # numar unic pentru numele animatiilor CSS


def _keyframes(puncte, total, extra=lambda t: ""):
    """puncte = [(timp, x, y)] -> animatie CSS (porneste cand apare desenul, nu la incarcarea paginii)."""
    _ANIM[0] += 1
    nume = f"cu{_ANIM[0]}"
    kf = "".join(f"{t / total * 100:.2f}%{{transform:translate({x:.1f}px,{y:.1f}px);{extra(t)}}}" for t, x, y in puncte)
    return nume, f"@keyframes {nume}{{{kf}}}", f'style="animation:{nume} {total:.2f}s linear both"'


def _animated(v, seed, trasee):
    """Pietrele care se misca exact ca in simulare."""
    start = _timeline(trasee)
    total = start[-1] + len(trasee[-1][0]) * DT / VIT + 0.1
    poz = [(s, x, 1) for s, x in opponent_stones(seed)] + [(0.0, 0.0, 0), (0.0, 0.0, 0)]
    drum = [[(0.0, *_p(v, s, x))] for s, x, _ in poz]
    for k, tr in enumerate(trasee):
        for i, t in enumerate(tr):
            if t[0] == t[-1]:
                continue
            idx = list(range(0, len(t), PAS)) + [len(t) - 1]
            drum[i].append((start[k], *_p(v, *t[0])))
            drum[i] += [(start[k] + j * DT / VIT, *_p(v, *t[j])) for j in idx]
    el, css = [], []
    for i, (s, x, e) in enumerate(poz):
        apare = (lambda t: f"opacity:{int(t >= start[1])}") if i == 3 else (lambda t: "")
        pts = drum[i] + [(total, *drum[i][-1][1:])]
        if i == 3:  # a doua piatra apare abia la lansarea ei
            pts = [(0.0, *pts[0][1:]), (start[1] - 0.01, *pts[0][1:])] + pts[1:]
        _, kf, stil = _keyframes(pts, total, apare)
        css.append(kf)
        el.append(f'<circle r="{v[2] * v[1]:.1f}" fill="{CULORI[e]}" stroke="black" {stil}/>')
    return el, css, start, total


def _penguin(v, start=(), total=1):
    """Pinguinul vazut de sus, in spatele pietrei; la fiecare lansare aluneca putin in fata."""
    k = v[1]
    x0, y0 = _p(v, -0.9, 0)
    css, stil = "", ""
    if start:
        pts = [(0.0, 0, 0)]
        for t in start:
            pts += [(t, 0, 0), (t + 0.4, 1.4 * k, 0), (t + 1.0, 1.4 * k, 0), (t + 1.6, 0, 0)]
        _, css, stil = _keyframes(pts + [(total, 0, 0)], total)
    return (f'<g {stil}><g transform="translate({x0:.1f} {y0:.1f}) scale({k / 25:.2f})">'
            '<ellipse cx="-4" cy="-9" rx="5" ry="3" fill="#f39c12"/><ellipse cx="-4" cy="9" rx="5" ry="3" fill="#f39c12"/>'
            '<ellipse cx="0" cy="-12" rx="8" ry="3" fill="#111" transform="rotate(25 0 -12)"/>'
            '<ellipse cx="0" cy="12" rx="8" ry="3" fill="#111" transform="rotate(-25 0 12)"/>'
            '<ellipse cx="0" cy="0" rx="13" ry="10" fill="#111"/><ellipse cx="2" cy="0" rx="9" ry="6.5" fill="white"/>'
            '<circle cx="12" cy="0" r="6.5" fill="#111"/><circle cx="14" cy="-2.5" r="1.4" fill="white"/>'
            '<circle cx="14" cy="2.5" r="1.4" fill="white"/><polygon points="17,-2.5 24,0 17,2.5" fill="#f39c12"/>'
            f'</g></g>'), css


def _svg(w, h, el):
    return f'<svg viewBox="0 0 {w:.0f} {h:.0f}" style="width:100%;border:1px solid #888;display:block">{"".join(el)}</svg>'


def draw_house(seed, gene, ghost_genes=(), animate=False):
    """Sus: toata pista, cu pinguinul la lansare. Jos: casa marita. Pista e culcata: lansarea vine din stanga."""
    stones, trasee = play(gene, seed, record=True)

    w, h, el = _ice(CASA, SPATE + 0.6)
    for g in ghost_genes:  # unde ajung pietrele noastre la restul populatiei
        el += [_stone(CASA, s, x, CULORI[0], 'opacity="0.2"') for s, x, e in play(g, seed)[0] if e == 0 and in_play(s, x)]
    for s, x in opponent_stones(seed):  # pozitiile adverse initiale
        el.append(_stone(CASA, s, x, "none", f'stroke="{CULORI[1]}" stroke-dasharray="4 3" stroke-width="1.5"'))
    for k, tr in enumerate(trasee):
        for t in tr:
            t = [p for p in t[::PAS] + [t[-1]] if CASA[0] - 1 <= p[0] <= SPATE + 1.6]
            if len(t) > 1 and t[0] != t[-1]:
                pts = " ".join("%.1f,%.1f" % _p(CASA, *p) for p in t)
                el.append(f'<polyline points="{pts}" fill="none" stroke="{"#000" if k == 0 else "#444"}" '
                          f'stroke-width="1.5" opacity="{0.35 if animate else 1}" {"" if k == 0 else DASH}/>')

    pw, ph, pel = _ice(PISTA, SPATE + 0.5)
    if animate:
        e1, c1, start, total = _animated(CASA, seed, trasee)
        e2, c2, _, _ = _animated(PISTA, seed, trasee)
        ping, c3 = _penguin(PISTA, start, total)
        el += e1
        pel += e2 + [ping]
        el.append(f"<style>{''.join(c1 + c2)}{c3}</style>")
    else:
        el += [_stone(CASA, s, x, CULORI[e], f'stroke="black" opacity="{1 if in_play(s, x) else 0.35}"') for s, x, e in stones]
        pel += [_stone(PISTA, s, x, CULORI[e], 'stroke="black"') for s, x, e in stones if in_play(s, x)]
        pel.append(_penguin(PISTA)[0])

    titlu = (f"galben = noi, rosu = adversar &#160;|&#160; fitness {score(stones):.3f} &#160;|&#160; "
             f"puncte curling {points(stones):+d}")
    return (f'<div style="font-family:sans-serif"><div style="text-align:center;margin:4px">{titlu}</div>'
            + _svg(pw, ph, pel) + '<div style="height:8px"></div>' + _svg(w, h, el) +
            '<div style="text-align:center;font-size:12px;color:#888">sus: toata pista; jos: casa marita. '
            'Linia groasa = hog line, linia subtire din dreapta = linia din spate; '
            'linie continua = lansarea 1, punctata = lansarea 2</div></div>')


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

    def frame(seed, gene, fit, g, animate=True):
        best = gene[int(np.argmin(fit))]
        return draw_house(seed, best, gene[np.argsort(fit)[1:11]], animate), describe(best) + f"  \nGeneratia {g}"

    def run(seed, np_, gen, f, cr):
        seed, np_, gen = int(seed), int(np_), int(gen)
        salvate = []
        for g, pop, ist_de, ist_rand in evolve(seed, np_, gen, f, cr):
            gene = np.array([c.genes for c in pop])
            fit = [c.val_fitness_function for c in pop]
            salvate.append((gene, fit))
            yield (*frame(seed, gene, fit, f"{g}/{gen}", g == gen), gr.Slider(maximum=gen, value=g, interactive=g == gen),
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
