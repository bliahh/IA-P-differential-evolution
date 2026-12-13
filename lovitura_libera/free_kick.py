"""Lovitura libera: evolutia diferentiala cauta cum sa loveasca pinguinul mingea ca sa dea gol.

Pasul 1: fizica mingii (gravitatie, rezistenta aerului, efect Magnus).
Pasul 2: scena (poarta, zidul de pinguini) si ce s-a intamplat cu o lovitura.

Sistemul de coordonate (metri): originea e in mijlocul liniei portii,
x merge de-a lungul liniei portii, y spre teren (de la poarta spre minge), z in sus.
Mingea pleaca de la y > 0 si zboara spre y = 0 (planul portii).

Pasul 3: fereastra pygame, deocamdata in mod manual (alegi tu genele si vezi ce iese).
Pasul 4: portarul.
Pasul 5: fitness-ul si evolutia diferentiala.

Rulare: python -m lovitura_libera.free_kick              (fereastra)
        python -m lovitura_libera.free_kick --check  (verificare fara fereastra)
Taste:  evolutie: SPATIU pauza, C revezi lovitura campionului, M mod manual, R alt seed, SUS/JOS viteza
        campion: STANGA/DREAPTA alta generatie, SPATIU loveste din nou, C/E inapoi la evolutie
        manual:  SUS/JOS alege gena, STANGA/DREAPTA o modifica, SPATIU loveste, E inapoi la evolutie
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # radacina repo-ului, pentru `common`
from common.DifferentialEvolution import DifferentialEvolution  # noqa: E402

# mingea si aerul (valori aproximative, de verificat in literatura)
G = np.array([0.0, 0.0, -9.81])
MASA = 0.43                    # kg (regulament FIFA: 410-450 g)
RAZA = 0.11                    # m (circumferinta 68-70 cm)
RHO = 1.2                      # kg/m^3, aer la ~20 de grade
ARIE = math.pi * RAZA ** 2     # sectiunea mingii
CD = 0.25                      # coeficientul de rezistenta la aer
CL_MAX = 0.3                   # plafonul coeficientului Magnus
DT = 0.01                      # pasul de integrare (s); RK4 cu 0.01 difera cu sub 0.1 mm de 0.0005
T_MAX = 3.0                    # dupa atat timp oprim simularea oricum


def acceleratie(v, w, rho=RHO, cd=CD):
    """Acceleratia mingii cu viteza v si spinul w (rad/s), vectori 3D (tupluri) in sistemul lumii.

    a = g - k*Cd*|v|*v + k*Cl*|v|/|w| * (w x v),  cu k = rho*A / (2m) si Cl = min(r*|w|/|v|, CL_MAX)
    Lucram cu float-uri simple, nu cu numpy: pentru vectori de 3 elemente numpy e de ~10 ori mai lent.
    """
    vx, vy, vz = v
    wx, wy, wz = w
    viteza = math.sqrt(vx * vx + vy * vy + vz * vz)
    spin = math.sqrt(wx * wx + wy * wy + wz * wz)
    k = 0.5 * rho * ARIE / MASA
    d = k * cd * viteza                                      # rezistenta: opusa vitezei
    m = k * min(RAZA * spin / viteza, CL_MAX) * viteza / spin if spin > 1e-9 and viteza > 1e-9 else 0.0
    return (-d * vx + m * (wy * vz - wz * vy),               # Magnus: m * (w x v), perpendicular pe v si pe w
            -d * vy + m * (wz * vx - wx * vz),
            G[2] - d * vz + m * (wx * vy - wy * vx))


def pas_rk4(p, v, w, dt, rho, cd):
    """Un pas Runge-Kutta 4 pentru starea (p, v), cu p' = v si v' = a(v). Acceleratia nu depinde de p."""
    def plus(x, y, f):  # x + f*y pentru tupluri de 3
        return x[0] + f * y[0], x[1] + f * y[1], x[2] + f * y[2]

    a1 = acceleratie(v, w, rho, cd)
    v2 = plus(v, a1, dt / 2)
    a2 = acceleratie(v2, w, rho, cd)
    v3 = plus(v, a2, dt / 2)
    a3 = acceleratie(v3, w, rho, cd)
    v4 = plus(v, a3, dt)
    a4 = acceleratie(v4, w, rho, cd)
    p_nou = tuple(p[i] + dt / 6 * (v[i] + 2 * v2[i] + 2 * v3[i] + v4[i]) for i in range(3))
    v_nou = tuple(v[i] + dt / 6 * (a1[i] + 2 * a2[i] + 2 * a3[i] + a4[i]) for i in range(3))
    return p_nou, v_nou


def simuleaza(p0, v0, w, rho=RHO, cd=CD, dt=DT):
    """Zborul mingii pana trece de planul portii (y <= 0), atinge pamantul sau expira T_MAX.

    Intoarce timpii (n,), pozitiile (n, 3) si vitezele (n, 3), ca array-uri numpy.
    Ultimul punct e primul de dupa oprire.
    """
    p, v, w = tuple(map(float, p0)), tuple(map(float, v0)), tuple(map(float, w))
    t, timpi, pozitii, viteze = 0.0, [0.0], [p], [v]
    while t < T_MAX:
        p, v = pas_rk4(p, v, w, dt, rho, cd)
        t += dt
        timpi.append(t)
        pozitii.append(p)
        viteze.append(v)
        if p[1] <= 0 or p[2] < RAZA:
            break
    return np.array(timpi), np.array(pozitii), np.array(viteze)


def trecere(timpi, pozitii, viteze, punct, normala):
    """Unde si cand trece traiectoria prin planul dat (punct + normala), din partea in care arata normala.

    Intoarce (t, pozitie) interpolat liniar intre cei doi pasi vecini, sau None daca nu trece.
    Primeste si vitezele (nefolosite) ca sa putem scrie direct trecere(*simuleaza(...), *PLAN_POARTA).
    """
    s = (pozitii - punct) @ normala              # distanta cu semn pana la plan
    dupa = np.flatnonzero(s <= 0)
    if len(dupa) == 0 or dupa[0] == 0:
        return None
    i = dupa[0]
    f = s[i - 1] / (s[i - 1] - s[i])             # fractiunea din pas la care s = 0
    return timpi[i - 1] + f * (timpi[i] - timpi[i - 1]), pozitii[i - 1] + f * (pozitii[i] - pozitii[i - 1])


PLAN_POARTA = (np.zeros(3), np.array([0.0, 1.0, 0.0]))


# ---------------- scena ----------------

POARTA_LATIME, POARTA_INALTIME = 7.32, 2.44   # interiorul portii (regulament)
BARA = 0.06                                   # raza barelor (au 12 cm grosime)
MINGE = np.array([-4.0, 21.0, RAZA])          # unde se executa lovitura libera
DIST_ZID = 9.15                               # distanta minima a zidului fata de minge (regulament)
PINGUINI_ZID = 4
LATIME_PINGUIN = 0.5                          # cat ocupa un pinguin in zid (aproximativ, ca un om)
INALTIME_PINGUIN = 1.8                        # ca un om, cum am stabilit
SARITURA = 0.3                                # cat sare zidul la executie (ales de noi)
RAZA_VINCLU = 0.40                            # cat de departe de colt poate fi centrul mingii


def build_wall():
    """Zidul: perpendicular pe directia minge -> centrul portii, la DIST_ZID de minge.

    Zidul trece cu o latime de pinguin dincolo de linia minge -> bara apropiata
    (ca sa acopere bine bara), iar restul pinguinilor se insira spre centrul portii. Intoarce centrul liniei zidului, directia ei,
    intervalul [s_min, s_max] ocupat de zid pe aceasta directie si pozitiile pinguinilor (x, y).
    """
    spre_poarta = -MINGE[:2] / np.hypot(*MINGE[:2])
    centru = MINGE[:2] + DIST_ZID * spre_poarta
    lateral = np.array([-spre_poarta[1], spre_poarta[0]])
    bara_aproape = np.array([math.copysign(POARTA_LATIME / 2, MINGE[0] or -1.0), 0.0])
    # unde taie linia minge -> bara apropiata linia zidului (masurat pe directia laterala)
    spre_bara = bara_aproape - MINGE[:2]
    s_bara = DIST_ZID * (spre_bara @ lateral) / (spre_bara @ spre_poarta)
    afara = math.copysign(1.0, s_bara)                     # partea dinspre bara apropiata
    s_pinguini = s_bara + afara * (0.5 - np.arange(PINGUINI_ZID)) * LATIME_PINGUIN
    s_min, s_max = s_pinguini.min() - LATIME_PINGUIN / 2, s_pinguini.max() + LATIME_PINGUIN / 2
    return centru, lateral, (s_min, s_max), centru + np.outer(s_pinguini, lateral)


ZID_CENTRU, ZID_LATERAL, ZID_INTERVAL, ZID_PINGUINI = build_wall()
PLAN_ZID = (np.r_[ZID_CENTRU, 0.0], np.r_[MINGE[:2] - ZID_CENTRU, 0.0] / DIST_ZID)  # normala spre minge
COLTURI = np.array([[-POARTA_LATIME / 2, POARTA_INALTIME], [POARTA_LATIME / 2, POARTA_INALTIME]])  # (x, z)


# portarul: sta pe linia portii si poate atinge mingea intr-un cerc (in planul portii) care creste in timp.
# Toate valorile de mai jos sunt presupuneri de ordin de marime, nu masuratori.
PORTAR_INALTIME = 1.9      # inaltimea portarului (m); in calcul conteaza doar zona de mai jos, el e pentru desen
PORTAR_CENTRU_Z = 1.0      # inaltimea centrului zonei pe care o acopera (m)
PORTAR_RAZA_0 = 1.5        # cat acopera din picioare, doar cu bratele (m)
PORTAR_REACTIE = 0.3       # dupa cat timp incepe sa se arunce (s); include ca vede mingea abia dupa zid
PORTAR_VITEZA = 3.0        # cu cat creste raza pe secunda cat se arunca (m/s)
PORTAR_RAZA_MAX = 3.3      # cat de departe ajunge cel mult, plonjand (m)
PORTAR_DEPLASARE = 0.5     # cat se muta de pe bisectoare spre partea neacoperita de zid (m)


def build_keeper():
    """x-ul portarului: pe bisectoarea unghiului minge-stalpi (pozitia clasica), mutat spre partea fara zid.

    Bisectoarea imparte linia portii in raportul distantelor de la minge la cei doi stalpi.
    """
    stalpi = np.array([-POARTA_LATIME / 2, POARTA_LATIME / 2])
    d = np.hypot(stalpi - MINGE[0], MINGE[1])
    x_bisectoare = stalpi[0] + POARTA_LATIME * d[0] / (d[0] + d[1])
    parte_libera = -math.copysign(1.0, MINGE[0] or -1.0)      # zidul e pe partea mingii
    return x_bisectoare + parte_libera * PORTAR_DEPLASARE


PORTAR_X = build_keeper()


def raza_portar(t):
    """Cat de departe (de la centrul zonei lui) poate atinge portarul mingea la momentul t."""
    return min(PORTAR_RAZA_MAX, PORTAR_RAZA_0 + PORTAR_VITEZA * max(0.0, t - PORTAR_REACTIE))


def distanta_portar(punct):
    """Distanta de la centrul zonei portarului la marginea mingii, in planul portii."""
    return math.hypot(punct[0] - PORTAR_X, punct[2] - PORTAR_CENTRU_Z) - RAZA


def spatiu_bare(punct):
    """Cat loc ramane (m) intre minge si cel mai apropiat stalp sau transversala; sub 0 = le atinge."""
    return min(POARTA_LATIME / 2 - abs(punct[0]), POARTA_INALTIME - punct[2]) - RAZA


def marja_vinclu(punct, t):
    """Marja de eroare a unui vinclu (m): cel mai mic dintre spatiul pana la bare, cat mai e pana iese
    din zona de vinclu si cat i-a mai lipsit portarului. Cu cat e mai mare, cu atat lovitura e mai sigura."""
    return min(spatiu_bare(punct), RAZA_VINCLU - distanta_vinclu(punct), distanta_portar(punct) - raza_portar(t))


def distanta_vinclu(punct):
    """Distanta (in planul portii) de la centrul mingii la cel mai apropiat colt de sus."""
    return float(np.hypot(*(COLTURI - punct[[0, 2]]).T).min())


def rezultat(timpi, pozitii, viteze):
    """Ce s-a intamplat cu lovitura: 'zid', 'pamant', 'bara', 'ratat', 'aparat', 'gol' sau 'vinclu'.

    Intoarce (eticheta, punctul unde a trecut prin planul zidului sau al portii sau None, momentul).
    Simplificare: zidul e un dreptunghi (latimea zidului x inaltimea pinguinilor + saritura),
    iar barele si portarul le verificam doar in planul portii.
    """
    zid = trecere(timpi, pozitii, viteze, *PLAN_ZID)
    if zid is not None:
        _, q = zid
        s = (q[:2] - ZID_CENTRU) @ ZID_LATERAL
        if ZID_INTERVAL[0] - RAZA <= s <= ZID_INTERVAL[1] + RAZA and q[2] <= INALTIME_PINGUIN + SARITURA + RAZA:
            return "zid", q, zid[0]
    poarta = trecere(timpi, pozitii, viteze, *PLAN_POARTA)
    if poarta is None:
        return "pamant", None, timpi[-1]   # a cazut (sau a expirat T_MAX) inainte de linia portii
    t, q = poarta
    x, z = abs(q[0]), q[2]
    bara_x, bara_z = POARTA_LATIME / 2 + BARA, POARTA_INALTIME + BARA   # centrele barelor
    atinge_stalp = abs(x - bara_x) < RAZA + BARA and z < bara_z
    atinge_transversala = abs(z - bara_z) < RAZA + BARA and x < bara_x
    atinge_colt = math.hypot(x - bara_x, z - bara_z) < RAZA + BARA
    if atinge_stalp or atinge_transversala or atinge_colt:
        return "bara", q, t
    if x > POARTA_LATIME / 2 or z > POARTA_INALTIME:
        return "ratat", q, t
    if distanta_portar(q) <= raza_portar(t):
        return "aparat", q, t
    return ("vinclu" if distanta_vinclu(q) <= RAZA_VINCLU else "gol"), q, t


# ---------------- lovitura ----------------
# Un individ = o lovitura, descrisa de 5 gene. Spinul in jurul directiei de zbor l-am lasat deoparte:
# e paralel cu viteza, deci w x v = 0 si nu curbeaza mingea.
NUME_GENE = ["viteza", "elevatie", "directie", "efect", "topspin"]
UNITATI = ["m/s", "grade", "grade", "rad/s", "rad/s"]
LIMITE_JOS = [20.0, 0.0, -30.0, -90.0, -60.0]
LIMITE_SUS = [50.0, 35.0, 30.0, 90.0, 60.0]
SPRE_POARTA = -MINGE[:2] / np.hypot(*MINGE[:2])     # directia minge -> centrul portii (x, y)


def lovitura(gene):
    """Genele -> (viteza initiala, spin), ambele vectori 3D.

    viteza (m/s); elevatie (grade, deasupra orizontalei); directie (grade, + = la dreapta executantului,
    fata de linia minge -> centrul portii); efect (rad/s, + = mingea se curbeaza spre dreapta);
    topspin (rad/s, + = mingea cade mai repede, - = backspin, o tine sus).
    """
    viteza, elevatie, directie, efect, topspin = gene
    e, a = math.radians(elevatie), math.radians(directie)
    dx, dy = SPRE_POARTA
    h = np.array([dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)])  # rotit spre dreapta
    v0 = viteza * np.array([math.cos(e) * h[0], math.cos(e) * h[1], math.sin(e)])
    stanga = np.array([-h[1], h[0], 0.0])   # orizontal, perpendicular pe directie, spre stanga executantului
    w = topspin * stanga + np.array([0.0, 0.0, -efect])
    return v0, w


def zbor(gene):
    """Simularea completa pentru un individ."""
    return simuleaza(MINGE, *lovitura(gene))


# ---------------- fitness ----------------
# Il minimizam. Baza e distanta (in planul portii) de la centrul mingii la cel mai apropiat colt de sus,
# masurata acolo unde ar trece mingea daca n-ar exista zidul si portarul. Peste ea punem penalizari,
# fiecare continua (cat a lipsit), ca DE sa aiba directie si cand lovitura inca e proasta.
# Odata ajunsa in vinclu, nu mai vrem "cat mai aproape de colt" (asta o duce in bara), ci marja de eroare
# cat mai mare: fitness = RAZA_VINCLU - marja. E continuu la marginea zonei (marja 0 -> fitness 0.40),
# iar cel mai bun vinclu posibil are marja ~0.10 m (fitness ~0.30).
PEN_ZID = 3.0          # + cat de jos a trecut fata de cat trebuia ca sa sara de zid
PEN_PORTAR = 1.0       # + cat de adanc a intrat mingea in zona portarului
PEN_BARA = 1.0
PEN_RATAT = 1.0
PEN_PAMANT = 10.0      # + cati metri mai avea pana la linia portii

# evolutia diferentiala
GENE = len(NUME_GENE)
NP, GENERATII, F, CR, SEED = 40, 100, 0.5, 0.9, 42


def evaluate(gene):
    """Fitness-ul si ce s-a intamplat: (fitness, eticheta, punctul din planul zidului/portii, momentul)."""
    return score(*zbor(gene))


def score(timpi, poz, vit):
    """Ca evaluate(), dar pentru o traiectorie deja simulata."""
    eticheta, q, t = rezultat(timpi, poz, vit)
    poarta = trecere(timpi, poz, vit, *PLAN_POARTA)
    if poarta is None:                       # n-a ajuns la poarta (a cazut, poate dupa ce a lovit zidul)
        return PEN_PAMANT + max(0.0, poz[-1][1]), eticheta, q, t
    t_poarta, q_poarta = poarta
    if eticheta == "vinclu":
        return RAZA_VINCLU - marja_vinclu(q_poarta, t_poarta), eticheta, q, t
    fitness = distanta_vinclu(q_poarta)
    if eticheta == "zid":
        fitness += PEN_ZID + (INALTIME_PINGUIN + SARITURA + RAZA - q[2])
    elif eticheta == "aparat":
        fitness += PEN_PORTAR + (raza_portar(t_poarta) - distanta_portar(q_poarta))
    elif eticheta == "bara":
        fitness += PEN_BARA
    elif eticheta == "ratat":
        fitness += PEN_RATAT
    return fitness, eticheta, q, t


def fitness(gene):
    return evaluate(gene)[0]


def new_de(seed=SEED):
    return DifferentialEvolution(NP, fitness, GENE, LIMITE_SUS, LIMITE_JOS, GENERATII, F, CR, seed)


def lovitura_in_vid(tinta, durata):
    """Viteza initiala care duce mingea in `tinta` dupa `durata` secunde, fara aer (pentru verificari)."""
    return (tinta - MINGE - 0.5 * G * durata ** 2) / durata


def check():
    start = np.array([0.0, 22.0, RAZA])
    v0 = np.array([0.0, -25.0, 6.0])

    # 1. fara aer traiectoria e parabola exacta: p(t) = p0 + v0*t + g*t^2/2
    timpi, poz, _ = simuleaza(start, v0, [0, 0, 50], rho=0)
    exact = start + np.outer(timpi, v0) + 0.5 * np.outer(timpi ** 2, G)
    assert np.abs(poz - exact).max() < 1e-9

    # 2. Magnus e perpendicular pe viteza, deci nu face lucru mecanic: fara rezistenta, energia se conserva
    _, poz, vit = simuleaza(start, v0, [20, 10, 60], cd=0)
    energie = 0.5 * (vit ** 2).sum(axis=1) - G[2] * poz[:, 2]   # pe unitatea de masa
    assert np.abs(energie - energie[0]).max() / energie[0] < 1e-6

    # 3. sensul efectului: mingea zboara spre -y, spin in jurul lui +z o impinge spre +x
    _, poz_efect, _ = simuleaza(start, v0, [0, 0, 60])
    _, poz_fara, _ = simuleaza(start, v0, [0, 0, 0])
    assert poz_efect[-1][0] > 0.5 and abs(poz_fara[-1][0]) < 1e-12
    # pentru o minge care merge spre -y: spin in jurul lui -x (backspin) o ridica,
    # spin in jurul lui +x (topspin) o trage in jos, aici atat de tare incat cade inainte de poarta
    t_0, p_0 = trecere(*simuleaza(start, v0, [0, 0, 0]), *PLAN_POARTA)
    _, p_back = trecere(*simuleaza(start, v0, [-15, 0, 0]), *PLAN_POARTA)
    assert p_back[2] > p_0[2]
    assert trecere(*simuleaza(start, v0, [15, 0, 0]), *PLAN_POARTA) is None

    # 4. aerul franeaza: cu aer mingea ajunge mai tarziu la poarta decat fara
    t_vid, _ = trecere(*simuleaza(start, v0, [0, 0, 0], rho=0), *PLAN_POARTA)
    assert t_0 > t_vid

    # 5. geometria zidului: la 9.15 m de minge si acopera linia minge -> bara apropiata
    assert abs(np.hypot(*(ZID_CENTRU - MINGE[:2])) - DIST_ZID) < 1e-9
    assert abs(ZID_INTERVAL[1] - ZID_INTERVAL[0] - PINGUINI_ZID * LATIME_PINGUIN) < 1e-9
    assert rezultat(*simuleaza(MINGE, lovitura_in_vid(np.array([-POARTA_LATIME / 2 + 0.3, 0, 1.0]), 0.5),
                               [0, 0, 0], rho=0))[0] == "zid"

    # 6. clasificarea, cu lovituri fara aer (parabole exacte) tintite intr-un punct al portii
    def in_vid(x, z, durata=1.0):
        tinta = np.array([x, 0.0, z])
        return rezultat(*simuleaza(MINGE, lovitura_in_vid(tinta, durata), [0, 0, 0], rho=0))

    jumatate = POARTA_LATIME / 2
    assert in_vid(jumatate - 0.25, POARTA_INALTIME - 0.25, 0.8)[0] == "vinclu"   # vinclul departat
    assert in_vid(-jumatate + 0.25, POARTA_INALTIME - 0.25, 1.3)[0] == "vinclu"  # vinclul apropiat, peste zid
    assert in_vid(jumatate - 0.8, 0.5, 0.5)[0] == "gol"                           # jos, langa bara departata
    assert in_vid(jumatate - 0.4, POARTA_INALTIME - 0.4, 0.7)[0] == "gol"        # la 0.57 m de colt: nu e vinclu
    assert in_vid(jumatate + 0.04, 1.0)[0] == "bara"                              # in stalpul departat
    assert in_vid(1.0, POARTA_INALTIME + 0.1)[0] == "bara"                        # in transversala
    assert in_vid(jumatate + 1.0, 1.0)[0] == "ratat"
    assert in_vid(0.0, 3.5)[0] == "ratat"
    assert rezultat(*simuleaza(MINGE, [0, -8, 2], [0, 0, 0]))[0] == "pamant"     # prea slab

    # 8. portarul: sta intre stalpi, spre partea fara zid; apara ce vine incet sau aproape de el
    assert -jumatate < PORTAR_X < jumatate and PORTAR_X * MINGE[0] < 0
    assert raza_portar(0.0) == PORTAR_RAZA_0 and raza_portar(10.0) == PORTAR_RAZA_MAX
    assert in_vid(PORTAR_X, 1.0, 0.5)[0] == "aparat"                              # drept in el
    assert in_vid(jumatate - 0.25, POARTA_INALTIME - 0.25, 1.5)[0] == "aparat"   # vinclu, dar prea incet
    assert in_vid(jumatate - 0.8, 0.5, 1.2)[0] == "aparat"                        # jos, dar prea incet

    # 7. sensurile genelor: directie si efect pozitive -> spre dreapta executantului; topspin -> mai jos
    dreapta = np.array([SPRE_POARTA[1], -SPRE_POARTA[0]])
    baza = [24.0, 15.0, 8.0, 0.0, 0.0]

    def la_poarta(modificari):
        gene = list(baza)
        for k, val in modificari.items():
            gene[NUME_GENE.index(k)] = val
        return trecere(*zbor(gene), *PLAN_POARTA)[1]

    drept = la_poarta({})
    assert (la_poarta({"directie": 12.0})[:2] - drept[:2]) @ dreapta > 0
    assert (la_poarta({"efect": 40.0})[:2] - drept[:2]) @ dreapta > 0
    assert la_poarta({"topspin": 8.0})[2] < drept[2] < la_poarta({"topspin": -8.0})[2]
    v0, _ = lovitura(baza)
    assert abs(np.linalg.norm(v0) - baza[0]) < 1e-9

    # 9. fitness-ul: vinclu < gol (nu in vinclu) si orice lovitura reusita e sub orice penalizare
    gol = evaluate([40.0, 10.0, -8.0, 0.0, 0.0])                                 # gol, dar nu vinclu
    assert gol[1] == "gol" and RAZA_VINCLU < gol[0] < PEN_BARA

    # marja: cel mai bun vinclu posibil (fara portar) are spatiu egal pana la bare si pana la marginea zonei
    a = (RAZA_VINCLU + RAZA) / (1 + math.sqrt(2))          # distanta optima de la colt pe fiecare axa
    ideal = np.array([-POARTA_LATIME / 2 + a, 0.0, POARTA_INALTIME - a])
    assert abs(spatiu_bare(ideal) - (RAZA_VINCLU - distanta_vinclu(ideal))) < 1e-9
    assert abs(spatiu_bare(ideal) - 0.1013) < 1e-3

    # 10. DE gaseste vinclul si bate cautarea aleatoare cu acelasi numar de evaluari
    for seed in (1, 2, 3):
        gene, cel_mai_bun, _ = new_de(seed).evolve()
        rng = np.random.default_rng(seed)
        aleator = min(fitness(rng.uniform(LIMITE_JOS, LIMITE_SUS)) for _ in range(NP * (GENERATII + 1)))
        eticheta = evaluate(gene)[1]
        print(f"seed {seed}: aleator {aleator:.3f}, DE {cel_mai_bun:.3f} ({eticheta})")
        assert cel_mai_bun < aleator and eticheta == "vinclu"

    # exemplu: o lovitura cu aer si efect, din pozitia loviturii libere
    unghi = math.radians(16)
    v_ex = 27 * np.array([0.22, -math.cos(unghi), math.sin(unghi)])
    inceput = time.perf_counter()
    traiectorie = simuleaza(MINGE, v_ex, [0, 0, -45])
    durata = time.perf_counter() - inceput
    eticheta, q, _ = rezultat(*traiectorie)
    unde = f" la x = {q[0]:.2f} m, inaltime {q[2]:.2f} m" if q is not None else ""
    print(f"exemplu: {eticheta}{unde}")
    print(f"o simulare dureaza {durata * 1000:.1f} ms")
    print("toate verificarile au trecut")


# ---------------- fereastra ----------------
# Totul e gandit pentru 1200 x 720 si apoi inmultit cu SCARA, aleasa dupa ecran (vezi potriveste_fereastra).

INALTIME_FEREASTRA = 0.8       # cat din inaltimea ecranului ocupa fereastra (1.0 = tot ecranul)
LATIME_BAZA, INALTIME_BAZA, SCENA_BAZA = 1200, 720, 860   # SCENA = imaginea cu terenul; restul e panoul
FOCALA_BAZA = 1500             # pixeli (la scara 1): cat de "zoom" are camera
SCARA = 1.0
W, H, SCENA, FOCALA = LATIME_BAZA, INALTIME_BAZA, SCENA_BAZA, FOCALA_BAZA
CAMERA_SPATE, CAMERA_INALTIME = 13.0, 3.2  # camera sta in spatele mingii, privind spre poarta
APROAPE = 0.3                  # ce e mai aproape de camera de atat nu se deseneaza
INCETINIRE = 0.5               # zborul mingii ruleaza la jumatate din viteza reala
CER, IARBA, IARBA_2, LINII = (186, 214, 236), (74, 140, 72), (66, 128, 64), (236, 240, 236)
PANOU, TEXT, GRI = (15, 23, 42), (226, 232, 240), (148, 163, 184)
CULOARE_REZULTAT = {"vinclu": (34, 197, 94), "gol": (56, 189, 248), "bara": (249, 115, 22), "zid": (239, 68, 68),
                    "aparat": (168, 85, 247), "ratat": (148, 163, 184), "pamant": (148, 163, 184)}
TEXT_REZULTAT = {"vinclu": "VINCLU!", "gol": "gol, dar nu in vinclu", "bara": "bara", "zid": "in zid",
                 "aparat": "aparat de portar", "ratat": "pe langa / peste poarta",
                 "pamant": "a cazut inainte de poarta"}
CULOARE_PORTAR = (168, 85, 247)
PAS_GENE = [0.5, 0.5, 0.5, 5.0, 5.0]   # cat se schimba o gena la o apasare de tasta


def set_scale(scara):
    """Seteaza dimensiunile ferestrei pentru scara data."""
    global SCARA, W, H, SCENA, FOCALA
    SCARA = scara
    W, H = round(LATIME_BAZA * scara), round(INALTIME_BAZA * scara)
    SCENA, FOCALA = round(SCENA_BAZA * scara), FOCALA_BAZA * scara


def potriveste_fereastra():
    """Alege scara astfel incat fereastra sa ocupe INALTIME_FEREASTRA din ecran (si sa incapa pe latime)."""
    info = pygame.display.Info()
    if info.current_w <= 0 or info.current_h <= 0:   # nu stim ecranul: ramanem la 1200 x 720
        return
    set_scale(min(INALTIME_FEREASTRA * info.current_h / INALTIME_BAZA, 0.95 * info.current_w / LATIME_BAZA))


def s(v):
    """Pixeli de la 1200 x 720 -> pixeli la scara curenta."""
    return round(v * SCARA)


class Camera:
    """Proiectie perspectiva: punct 3D din lume -> pixel pe ecran."""

    def __init__(self):
        d = np.r_[SPRE_POARTA, 0.0]
        self.pozitie = np.r_[MINGE[:2] - CAMERA_SPATE * SPRE_POARTA, CAMERA_INALTIME]
        inainte = np.array([0.0, 0.0, 1.0]) - self.pozitie         # priveste spre centrul portii, la 1 m
        self.f = inainte / np.linalg.norm(inainte)
        self.r = np.cross(self.f, [0.0, 0.0, 1.0])
        self.r /= np.linalg.norm(self.r)                           # dreapta pe ecran
        self.u = np.cross(self.r, self.f)                          # sus pe ecran
        self.orizont = H * 0.42 - FOCALA * (self.u @ d) / (self.f @ d)  # unde se vede linia orizontului

    def in_camera(self, p):
        """Coordonatele (X dreapta, Y sus, Z adancime) fata de camera, pentru puncte (n, 3)."""
        q = np.atleast_2d(p) - self.pozitie
        return np.c_[q @ self.r, q @ self.u, q @ self.f]

    def pe_ecran(self, c):
        return np.c_[SCENA / 2 + FOCALA * c[:, 0] / c[:, 2], H * 0.42 - FOCALA * c[:, 1] / c[:, 2]]

    def proiecteaza(self, p):
        return self.pe_ecran(self.in_camera(p))

    def poligon(self, p):
        """Poligon 3D taiat de planul Z = APROAPE (ca sa nu proiectam puncte din spatele camerei)."""
        c, rez = self.in_camera(p), []
        for a, b in zip(c, np.roll(c, -1, 0)):
            if a[2] >= APROAPE:
                rez.append(a)
            if (a[2] >= APROAPE) != (b[2] >= APROAPE):
                rez.append(a + (APROAPE - a[2]) / (b[2] - a[2]) * (b - a))
        return self.pe_ecran(np.array(rez)) if len(rez) >= 3 else None

    def segment(self, a, b):
        c = self.in_camera(np.array([a, b], dtype=float))
        if c[0, 2] < APROAPE and c[1, 2] < APROAPE:
            return None
        for i in (0, 1):
            if c[i, 2] < APROAPE:
                j = 1 - i
                c[i] = c[j] + (APROAPE - c[j, 2]) / (c[i, 2] - c[j, 2]) * (c[i] - c[j])
        return self.pe_ecran(c)

    def scara(self, p):
        """Cati pixeli inseamna un metru la adancimea punctului p."""
        return FOCALA / self.in_camera(p)[0, 2]


def make_penguin(fular, din_fata, k=4):
    """Pinguin in picioare, desenat pe o grila de 60 x 180 (1.8 m inaltime), marit de k ori ca sa ramana clar."""
    s = pygame.Surface((60 * k, 180 * k), pygame.SRCALPHA)
    negru, gri, portocaliu = (20, 24, 34), (51, 65, 85), (251, 146, 60)

    def r(x, y, w, h):
        return x * k, y * k, w * k, h * k

    pygame.draw.ellipse(s, gri, r(0, 62, 14, 72))              # aripi
    pygame.draw.ellipse(s, gri, r(46, 62, 14, 72))
    pygame.draw.ellipse(s, negru, r(6, 34, 48, 138))           # corp
    if din_fata:
        pygame.draw.ellipse(s, (245, 245, 240), r(15, 58, 30, 108))  # burta
    pygame.draw.circle(s, negru, (30 * k, 28 * k), 19 * k)     # cap
    if din_fata:
        for x in (23, 37):
            pygame.draw.circle(s, (250, 250, 250), (x * k, 24 * k), 5 * k)
            pygame.draw.circle(s, negru, (x * k, 25 * k), 2 * k)
        pygame.draw.polygon(s, portocaliu, [(25 * k, 32 * k), (35 * k, 32 * k), (30 * k, 42 * k)])  # cioc
    pygame.draw.rect(s, fular, r(13, 44, 34, 8), border_radius=3 * k)   # fular
    pygame.draw.ellipse(s, portocaliu, r(10, 168, 18, 11))             # labe
    pygame.draw.ellipse(s, portocaliu, r(32, 168, 18, 11))
    return s


def draw_penguin(ecran, cam, sprite, picioare):
    """Deseneaza pinguinul cu labele in punctul 3D `picioare`, la scara corecta."""
    m = cam.scara(picioare)
    if m <= 0:
        return
    h = max(4, int(INALTIME_PINGUIN * m))
    w = max(2, int(h / 3))
    jos = cam.proiecteaza(picioare)[0]
    ecran.blit(pygame.transform.smoothscale(sprite, (w, h)), (jos[0] - w / 2, jos[1] - h))


def draw_penguin_tilted(ecran, cam, sprite, centru, sus, inaltime=INALTIME_PINGUIN):
    """Pinguin cu centrul corpului in `centru` (3D), inclinat astfel incat capul sa fie in directia `sus` (3D)."""
    m = cam.scara(centru)
    h = max(4, int(inaltime * m))
    w = max(2, int(h / 3))
    a, b = cam.proiecteaza([centru, centru + 0.5 * np.asarray(sus)])
    unghi = math.degrees(math.atan2(-(b[1] - a[1]), b[0] - a[0])) - 90   # cat rotim fata de "in picioare"
    rotit = pygame.transform.rotate(pygame.transform.smoothscale(sprite, (w, h)), unghi)
    ecran.blit(rotit, rotit.get_rect(center=(round(a[0]), round(a[1]))))


def keeper_pose(lovit, t):
    """Unde e corpul portarului si incotro ii e capul la momentul t (pentru desen).

    Dupa PORTAR_REACTIE se arunca spre punctul pe unde trece mingea, cu PORTAR_VITEZA, doar cat ii trebuie
    ca sa o atinga, si cel mult cat ii permite PORTAR_RAZA_MAX. Aceleasi numere ca in raza_portar().
    """
    corp = np.array([PORTAR_X, 0.0, PORTAR_INALTIME / 2])
    sus = np.array([0.0, 0.0, 1.0])
    if lovit.q is None or lovit.eticheta in ("zid", "pamant"):
        return corp, sus
    spre = np.array([lovit.q[0] - PORTAR_X, 0.0, lovit.q[2] - PORTAR_CENTRU_Z])
    distanta = np.linalg.norm(spre)
    if distanta < 1e-9:
        return corp, sus
    u = spre / distanta
    maxim = PORTAR_RAZA_MAX - PORTAR_RAZA_0
    necesar = min(max(0.0, distanta - RAZA - PORTAR_RAZA_0), maxim)
    mers = min(necesar, PORTAR_VITEZA * max(0.0, min(t, lovit.t_final) - PORTAR_REACTIE))
    corp = corp + mers * u
    corp[2] = max(corp[2], 0.35)                    # nu intra in pamant cand plonjeaza jos
    f = mers / necesar if necesar > 1e-9 else 0.0   # cat de culcat e (0 = in picioare, 1 = intins spre minge)
    sus = (1 - f) * sus + f * u
    return corp, sus / np.linalg.norm(sus)


def draw_pitch(ecran, cam):
    """Cerul, iarba in dungi, liniile terenului, plasa, zonele de vinclu si poarta."""
    ecran.fill(IARBA, (0, 0, SCENA, H))
    ecran.fill(CER, (0, 0, SCENA, max(0, int(cam.orizont))))
    for k, y in enumerate(np.arange(-20.0, 60.0, 4.0)):          # dungi paralele cu linia portii
        p = cam.poligon([(-60, y, 0), (60, y, 0), (60, y + 4, 0), (-60, y + 4, 0)])
        if p is not None:
            pygame.draw.polygon(ecran, IARBA_2 if k % 2 else IARBA, p)
    linii = [((-34, 0), (34, 0))]                                    # linia portii
    for lat, adanc in ((9.16, 5.5), (20.16, 16.5)):                 # careul mic si careul mare
        linii += [((-lat, 0), (-lat, adanc)), ((-lat, adanc), (lat, adanc)), ((lat, adanc), (lat, 0))]
    for a, b in linii:
        seg = cam.segment((*a, 0), (*b, 0))
        if seg is not None:
            pygame.draw.line(ecran, LINII, *seg, max(1, s(2)))
    pygame.draw.circle(ecran, LINII, cam.proiecteaza([0, 11, 0])[0], max(2, s(3)))   # punctul de la 11 m

    # plasa: spatele portii la 2 m in spatele liniei
    j, h, adanc = POARTA_LATIME / 2, POARTA_INALTIME, -2.0
    plasa = pygame.Surface((SCENA, H), pygame.SRCALPHA)
    alb = (255, 255, 255, 90)
    for x in np.arange(-j, j + 0.01, 0.4):
        pygame.draw.line(plasa, alb, *cam.proiecteaza([(x, adanc, 0), (x, adanc, h)]), 1)
        pygame.draw.line(plasa, alb, *cam.proiecteaza([(x, 0, h), (x, adanc, h)]), 1)
    for z in np.arange(0, h + 0.01, 0.4):
        pygame.draw.line(plasa, alb, *cam.proiecteaza([(-j, adanc, z), (j, adanc, z)]), 1)
        for sx in (-j, j):
            pygame.draw.line(plasa, alb, *cam.proiecteaza([(sx, 0, z), (sx, adanc, z)]), 1)
    # zonele de vinclu: sferturi de cerc de RAZA_VINCLU in colturile de sus
    for cx, cz in COLTURI:
        semn = -math.copysign(1, cx)
        unghiuri = np.linspace(0, math.pi / 2, 16)
        arc = [(cx + semn * RAZA_VINCLU * math.cos(u), 0, cz - RAZA_VINCLU * math.sin(u)) for u in unghiuri]
        pygame.draw.polygon(plasa, (34, 197, 94, 110), cam.proiecteaza([(cx, 0, cz)] + arc))
    ecran.blit(plasa, (0, 0))

    gros = max(2, int(2 * BARA * cam.scara([0, 0, 0])))
    bx, bz = j + BARA, h + BARA
    cadru = cam.proiecteaza([(-bx, 0, 0), (-bx, 0, bz), (bx, 0, bz), (bx, 0, 0)])
    pygame.draw.lines(ecran, (250, 250, 250), False, cadru, gros)


def draw_ball(ecran, cam, p):
    m = cam.scara(p)
    umbra = cam.proiecteaza([p[0], p[1], 0])[0]
    pygame.draw.ellipse(ecran, (40, 80, 40), (umbra[0] - RAZA * m, umbra[1] - RAZA * m / 3, 2 * RAZA * m,
                                              2 * RAZA * m / 3))
    centru = cam.proiecteaza(p)[0]
    pygame.draw.circle(ecran, (250, 250, 250), centru, max(2, RAZA * m))
    pygame.draw.circle(ecran, (30, 30, 30), centru, max(2, RAZA * m), 1)


def draw_goal_front(ecran, font, x, y, w, lovituri, principal=0):
    """Poarta vazuta de la executant (mica, in panou), cu punctele pe unde au trecut mingile.

    lovituri[principal] e desenata mare, impreuna cu cat acoperea portarul cand a ajuns ea.
    Atentie la oglindire: executantul priveste spre -y, deci dreapta lui e -x.
    """
    scala = w / 9.0                                   # 9 m pe latime
    h = int(3.0 * scala)

    def px(xm, zm):
        return x + w / 2 - xm * scala, y + h - zm * scala

    def vizibil(lov):
        return lov.q is not None and lov.eticheta != "zid" and -4.5 < lov.q[0] < 4.5 and 0 < lov.q[2] < 3

    j = POARTA_LATIME / 2
    pygame.draw.rect(ecran, (30, 41, 59), (x, y, w, h), border_radius=s(6))
    stanga_sus, dreapta_jos = px(j, POARTA_INALTIME), px(-j, 0)
    ecran.set_clip(pygame.Rect(stanga_sus, (dreapta_jos[0] - stanga_sus[0], dreapta_jos[1] - stanga_sus[1])))
    for cx, cz in COLTURI:                            # zonele de vinclu, taiate la interiorul portii
        pygame.draw.circle(ecran, (34, 120, 70), px(cx, cz), RAZA_VINCLU * scala)
    ecran.set_clip(None)
    pygame.draw.lines(ecran, (250, 250, 250), False, [px(-j, 0), px(-j, POARTA_INALTIME), px(j, POARTA_INALTIME),
                                                       px(j, 0)], max(2, s(3)))
    pygame.draw.line(ecran, (100, 116, 139), px(-4.5, 0), px(4.5, 0), 1)
    # portarul: pozitia lui si cat acoperea cand a ajuns lovitura principala (pentru centrul mingii: + RAZA)
    lov = lovituri[principal]
    ecran.set_clip(pygame.Rect(x, y, w, h))
    if lov.q is not None and lov.eticheta not in ("zid", "pamant"):
        pygame.draw.circle(ecran, CULOARE_PORTAR, px(PORTAR_X, PORTAR_CENTRU_Z),
                           (raza_portar(lov.t_final) + RAZA) * scala, max(1, s(2)))
    pygame.draw.circle(ecran, CULOARE_PORTAR, px(PORTAR_X, PORTAR_CENTRU_Z), max(3, s(5)))
    for i, l in enumerate(lovituri):
        if i != principal and vizibil(l):
            pygame.draw.circle(ecran, CULOARE_REZULTAT[l.eticheta], px(l.q[0], l.q[2]), max(2, s(2.5)))
    ecran.set_clip(None)
    if vizibil(lov):
        pygame.draw.circle(ecran, CULOARE_REZULTAT[lov.eticheta], px(lov.q[0], lov.q[2]), max(3, RAZA * scala))
        pygame.draw.circle(ecran, (250, 250, 250), px(lov.q[0], lov.q[2]), max(3, RAZA * scala), 1)
    ecran.blit(font.render("poarta, vazuta de la executant", True, GRI), (x, y + h + s(4)))


class Shot:
    """O lovitura: genele, traiectoria, rezultatul si fitness-ul ei."""

    def __init__(self, gene):
        self.gene = np.array(gene, dtype=float)
        self.timpi, self.poz, self.vit = zbor(self.gene)
        self.fitness, self.eticheta, self.q, self.t_final = score(self.timpi, self.poz, self.vit)
        zid = trecere(self.timpi, self.poz, self.vit, *PLAN_ZID)
        self.t_zid = zid[0] if zid else None
        self.drum = self.poz[self.timpi <= self.t_final]

    def pozitie(self, t):
        t = min(t, self.t_final)
        return np.array([np.interp(t, self.timpi, self.poz[:, k]) for k in range(3)])


class Evolution:
    """Ruleaza DE cate o generatie si tine minte ce trebuie desenat."""

    def __init__(self, seed):
        self.de = new_de(seed)
        self.seed, self.gen = seed, 0
        self.gene = self.read_genes()
        self.lovituri = [Shot(g) for g in self.gene]
        self.campioni, self.cele_mai_bune, self.medii = [], [], []
        self.record()

    def read_genes(self):
        return np.array([c.genes for c in self.de.population])

    def record(self):
        fit = np.array([c.val_fitness_function for c in self.de.population])
        self.best = int(fit.argmin())
        self.campioni.append(self.lovituri[self.best])
        self.cele_mai_bune.append(float(fit.min()))
        self.medii.append(float(fit.mean()))

    def step(self):
        vechi = self.gene
        self.de.next_gen(minimize=True)
        self.gene = self.read_genes()
        self.gen += 1
        for i in np.flatnonzero((self.gene != vechi).any(axis=1)):   # resimulam doar ce s-a schimbat
            self.lovituri[i] = Shot(self.gene[i])
        self.record()


def draw_shot(ecran, cam, sprites, lovit, t_zbor):
    """Scena cu o singura lovitura: zidul sare, portarul plonjeaza, mingea zboara."""
    t = t_zbor or 0.0
    minge = lovit.pozitie(t)
    sus = 0.0      # zidul sare cand ajunge mingea la el (saritura maxima chiar atunci, ca in fizica)
    if t_zbor is not None and lovit.t_zid is not None:
        sus = SARITURA * max(0.0, 1 - ((t - lovit.t_zid) / 0.35) ** 2)
    draw_penguin_tilted(ecran, cam, sprites["portar"], *keeper_pose(lovit, t if t_zbor is not None else 0.0),
                        inaltime=PORTAR_INALTIME)
    mingea_dupa_zid = cam.in_camera(minge)[0, 2] > cam.in_camera(np.r_[ZID_CENTRU, 0])[0, 2]
    if mingea_dupa_zid:
        draw_ball(ecran, cam, minge)
    draw_wall(ecran, cam, sprites["zid"], sus)
    pygame.draw.lines(ecran, (250, 204, 21), False, cam.proiecteaza(lovit.drum), max(1, s(1.5)))
    if not mingea_dupa_zid:
        draw_ball(ecran, cam, minge)
    draw_penguin(ecran, cam, sprites["executant"], sprites["loc_executant"])


def draw_wall(ecran, cam, sprite, sus=0.0):
    for p in sorted(ZID_PINGUINI, key=lambda p: -cam.in_camera(np.r_[p, 0])[0, 2]):
        draw_penguin(ecran, cam, sprite, np.r_[p, sus])


def draw_population(ecran, cam, sprites, evo, strat):
    """Scena in timpul evolutiei: traiectoriile tuturor indivizilor, campionul cu verde."""
    draw_penguin_tilted(ecran, cam, sprites["portar"], np.array([PORTAR_X, 0.0, PORTAR_INALTIME / 2]),
                        np.array([0.0, 0.0, 1.0]), inaltime=PORTAR_INALTIME)
    strat.fill((0, 0, 0, 0))
    for i, lovit in enumerate(evo.lovituri):
        if i != evo.best:
            pygame.draw.lines(strat, (255, 255, 255, 70), False, cam.proiecteaza(lovit.drum), 1)
            capat = cam.proiecteaza(lovit.drum[-1])[0]
            pygame.draw.circle(strat, (*CULOARE_REZULTAT[lovit.eticheta], 200), capat, max(2, s(3)))
    ecran.blit(strat, (0, 0))
    draw_wall(ecran, cam, sprites["zid"])
    campion = evo.lovituri[evo.best]
    pygame.draw.lines(ecran, (34, 197, 94), False, cam.proiecteaza(campion.drum), max(2, s(3)))
    draw_ball(ecran, cam, campion.drum[-1])
    draw_penguin(ecran, cam, sprites["executant"], sprites["loc_executant"])
    draw_ball(ecran, cam, MINGE)


def draw_chart(ecran, font, evo, x, y, w, h):
    pygame.draw.rect(ecran, (30, 41, 59), (x, y, w, h), border_radius=s(6))
    lo, hi = 0.0, max(max(evo.medii), 1.0)
    for valori, culoare in ((evo.medii, (251, 146, 60)), (evo.cele_mai_bune, (56, 189, 248))):
        if len(valori) > 1:
            pygame.draw.lines(ecran, culoare, False, [
                (x + s(8) + k / GENERATII * (w - s(16)), y + h - s(8) - (v - lo) / (hi - lo) * (h - s(16)))
                for k, v in enumerate(valori)], max(1, s(2)))
    linie_vinclu = y + h - s(8) - RAZA_VINCLU / (hi - lo) * (h - s(16))   # sub ea: vinclu
    pygame.draw.line(ecran, (34, 120, 70), (x + s(8), linie_vinclu), (x + w - s(8), linie_vinclu), 1)
    for k, (nume, culoare) in enumerate((("cel mai bun", (56, 189, 248)), ("media populatiei", (251, 146, 60)))):
        ecran.blit(font.render(nume, True, culoare), (x + w - s(150), y + s(8) + s(18) * k))


def draw_shot_panel(ecran, fonturi, lovit, titlu, x, selectat=None):
    """Panoul pentru o lovitura: genele, rezultatul, detaliile si poarta vazuta din fata."""
    mare, font, mic = fonturi
    ecran.blit(mare.render(titlu, True, TEXT), (x, s(24)))
    for k, (nume, unit, val) in enumerate(zip(NUME_GENE, UNITATI, lovit.gene)):
        culoare = TEXT if k == selectat or selectat is None else GRI
        if k == selectat:
            pygame.draw.rect(ecran, (30, 41, 59), (x - s(8), s(60 + 28 * k), W - x - s(12), s(26)),
                             border_radius=s(4))
        ecran.blit(font.render(nume, True, culoare), (x, s(64 + 28 * k)))
        ecran.blit(font.render(f"{val:6.1f} {unit}", True, culoare), (x + s(140), s(64 + 28 * k)))
    ecran.blit(mare.render(TEXT_REZULTAT[lovit.eticheta], True, CULOARE_REZULTAT[lovit.eticheta]), (x, s(214)))
    detalii = [f"fitness: {lovit.fitness:.3f}   zbor: {lovit.t_final:.2f} s"]
    if lovit.q is not None and lovit.eticheta != "zid":
        detalii.append(f"pana la cel mai apropiat colt: {distanta_vinclu(lovit.q):.2f} m")
        if lovit.eticheta in ("vinclu", "gol", "aparat"):         # doar daca a trecut printre bare
            detalii.append(f"spatiu pana la bare: {spatiu_bare(lovit.q):.2f} m"
                           + (f", marja: {marja_vinclu(lovit.q, lovit.t_final):.2f} m"
                              if lovit.eticheta == "vinclu" else ""))
        detalii.append(f"portar: raza {raza_portar(lovit.t_final):.2f} m, minge la {distanta_portar(lovit.q):.2f} m")
    for k, linie in enumerate(detalii):
        ecran.blit(font.render(linie, True, GRI), (x, s(248 + 24 * k)))
    draw_goal_front(ecran, mic, x, s(356), W - x - s(24), [lovit])


def main():
    pygame.init()
    potriveste_fereastra()
    ecran = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Lovitura libera: evolutie diferentiala")
    pygame.key.set_repeat(250, 40)
    fonturi = mare, font, mic = tuple(pygame.font.Font(None, s(m)) for m in (34, 24, 20))
    ceas = pygame.time.Clock()
    cam = Camera()
    rng = np.random.default_rng()

    # terenul, poarta si plasa nu se schimba, deci le desenam o singura data
    fundal = pygame.Surface((SCENA, H))
    draw_pitch(fundal, cam)
    strat = pygame.Surface((SCENA, H), pygame.SRCALPHA)      # traiectoriile populatiei, transparente
    dreapta = np.array([SPRE_POARTA[1], -SPRE_POARTA[0]])
    sprites = {"zid": make_penguin((239, 68, 68), din_fata=True),
               "executant": make_penguin((34, 197, 94), din_fata=False),
               "portar": make_penguin(CULOARE_PORTAR, din_fata=True),
               "loc_executant": np.r_[MINGE[:2] - 0.9 * SPRE_POARTA - 0.7 * dreapta, 0.0]}

    evo = Evolution(SEED)
    mod = "evolutie"                 # "evolutie", "campion" (revezi lovitura unui campion) sau "manual"
    durata_gen, trecut, pauza = 0.25, 0.0, False
    gen_aleasa, lovit, t_zbor, selectat = 0, None, None, 0

    def arata_campion(g):
        return evo.campioni[g], 0.0           # lovitura si t_zbor: porneste imediat

    while True:
        dt = min(ceas.tick(60) / 1000, 0.05)
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type != pygame.KEYDOWN:
                continue
            if e.key == pygame.K_m and mod != "manual":
                mod, lovit, t_zbor, selectat = "manual", (lovit if mod == "campion" else evo.campioni[-1]), None, 0
            elif e.key == pygame.K_e and mod != "evolutie":
                mod = "evolutie"
            elif mod == "evolutie":
                if e.key == pygame.K_SPACE:
                    pauza = not pauza
                elif e.key == pygame.K_c:
                    mod, gen_aleasa = "campion", evo.gen
                    lovit, t_zbor = arata_campion(gen_aleasa)
                elif e.key == pygame.K_r:
                    evo, trecut = Evolution(evo.seed + 1), 0.0
                elif e.key == pygame.K_UP:
                    durata_gen = max(0.03, durata_gen / 2)
                elif e.key == pygame.K_DOWN:
                    durata_gen = min(2.0, durata_gen * 2)
            elif mod == "campion":
                if e.key == pygame.K_SPACE:
                    t_zbor = 0.0
                elif e.key == pygame.K_c:
                    mod = "evolutie"
                elif e.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    pas = 10 if e.mod & pygame.KMOD_SHIFT else 1
                    gen_aleasa += pas if e.key == pygame.K_RIGHT else -pas
                    gen_aleasa = min(max(gen_aleasa, 0), evo.gen)
                    lovit, t_zbor = arata_campion(gen_aleasa)
            elif mod == "manual":
                if e.key == pygame.K_SPACE:
                    t_zbor = 0.0
                elif e.key == pygame.K_UP:
                    selectat = (selectat - 1) % GENE
                elif e.key == pygame.K_DOWN:
                    selectat = (selectat + 1) % GENE
                elif e.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    pas = PAS_GENE[selectat] * (5 if e.mod & pygame.KMOD_SHIFT else 1)
                    gene = lovit.gene.copy()
                    gene[selectat] += pas if e.key == pygame.K_RIGHT else -pas
                    gene[selectat] = min(max(gene[selectat], LIMITE_JOS[selectat]), LIMITE_SUS[selectat])
                    lovit, t_zbor = Shot(gene), None
                elif e.key == pygame.K_r:
                    lovit, t_zbor = Shot(rng.uniform(LIMITE_JOS, LIMITE_SUS)), None

        if mod == "evolutie" and not pauza:
            trecut += dt
            if trecut >= durata_gen and evo.gen < GENERATII:
                evo.step()
                trecut = 0.0
                if evo.gen == GENERATII:              # evolutia s-a terminat: aratam lovitura campionului
                    mod, gen_aleasa = "campion", evo.gen
                    lovit, t_zbor = arata_campion(gen_aleasa)
        if mod != "evolutie" and t_zbor is not None:
            t_zbor += INCETINIRE * dt

        ecran.fill(PANOU)
        ecran.blit(fundal, (0, 0))
        x = SCENA + s(24)
        if mod == "evolutie":
            draw_population(ecran, cam, sprites, evo, strat)
            ecran.blit(mare.render(f"Generatia {evo.gen} / {GENERATII}", True, TEXT), (x, s(24)))
            campion = evo.lovituri[evo.best]
            for k, linie in enumerate((f"cel mai bun fitness: {evo.cele_mai_bune[-1]:.3f}",
                                       f"media populatiei: {evo.medii[-1]:.2f}",
                                       f"populatie {NP}, gene {GENE}, F {F}, CR {CR}, seed {evo.seed}")):
                ecran.blit((font if k < 2 else mic).render(linie, True, GRI), (x, s(62 + 24 * k)))
            ecran.blit(font.render("campion: " + TEXT_REZULTAT[campion.eticheta], True,
                                   CULOARE_REZULTAT[campion.eticheta]), (x, s(140)))
            numar = {}
            for lov in evo.lovituri:
                numar[lov.eticheta] = numar.get(lov.eticheta, 0) + 1
            px = x
            for et in ("vinclu", "gol", "aparat", "bara", "zid", "ratat", "pamant"):
                if et in numar:
                    text = mic.render(f"{et} {numar[et]}", True, CULOARE_REZULTAT[et])
                    if px + text.get_width() > W - s(12):
                        break
                    ecran.blit(text, (px, s(170)))
                    px += text.get_width() + s(12)
            draw_chart(ecran, mic, evo, x, s(196), W - x - s(24), s(150))
            ecran.blit(mic.render("fitness pe generatii (linia verde: vinclu)", True, GRI), (x, s(352)))
            draw_goal_front(ecran, mic, x, s(380), W - x - s(24), evo.lovituri, evo.best)
            taste = ("SPATIU pauza" + (" (activa)" if pauza else ""), "C revezi lovitura campionului",
                     "M mod manual (porneste de la campion)", "R alt seed", "SUS / JOS viteza evolutiei",
                     "ESC iesire")
        else:
            draw_shot(ecran, cam, sprites, lovit, t_zbor)
            if mod == "campion":
                draw_shot_panel(ecran, fonturi, lovit, f"Campionul generatiei {gen_aleasa}", x)
                taste = ("SPATIU loveste din nou", "STANGA / DREAPTA alta generatie", "  (cu SHIFT cate 10)",
                         "C / E inapoi la evolutie", "M modifica lovitura manual", "ESC iesire")
            else:
                draw_shot_panel(ecran, fonturi, lovit, "Mod manual", x, selectat)
                taste = ("SUS / JOS alege gena, STANGA / DREAPTA", "  o modifica (cu SHIFT de 5 ori mai mult)",
                         "SPATIU loveste", "R lovitura aleatoare", "E inapoi la evolutie", "ESC iesire")
        for k, linie in enumerate(taste):
            ecran.blit(mic.render(linie, True, GRI), (x, s(578 + 22 * k)))
        pygame.display.flip()

if __name__ == "__main__":
    check() if "--check" in sys.argv else main()