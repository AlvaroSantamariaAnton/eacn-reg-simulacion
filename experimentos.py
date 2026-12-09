"""
experimentos.py
===============

Experimentos computacionales del proyecto sobre EACN-REG. Genera las figuras
(PDF) y tablas (LaTeX) que se incluyen en la sección 4 del documento.

    python experimentos.py            # ejecuta todos los experimentos
    python experimentos.py E2 E3      # ejecuta solo algunos

Experimentos
------------
E1  Validación: ejemplo A-B-C y comparación del MILP con la enumeración
    exhaustiva en instancias pequeñas.
E2  Frentes de Pareto (cobertura frente a número de bases) para una red
    «actual» y una red «completa», midiendo la cobertura en habitantes y en
    zonas (análogo a la figura 2 del artículo).
E3  Mapas de la solución para distintos números de bases (análogo a la
    figura 3 del artículo).
E4  Sensibilidad a la autonomía tau y al tiempo máximo de viaje (análogo a
    la tabla 3 del artículo).
E5  Ramificación y corte frente a Kernel Search (análogo a la tabla 2).

Proyecto Final · Optimización en Redes · UAX · Álvaro Santamaría Antón
"""

from __future__ import annotations

import json
import os
import random
import statistics
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import eacn_reg as E  # noqa: E402

SALIDA_FIG = os.path.join("salida", "figuras")
SALIDA_TAB = os.path.join("salida", "tablas")
os.makedirs(SALIDA_FIG, exist_ok=True)
os.makedirs(SALIDA_TAB, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "savefig.bbox": "tight",
})
AZUL, ROJO, GRIS, VERDE = "#1f5fbf", "#d1392b", "#8a93a3", "#2f8f5b"

# Instancia de referencia para E2-E4: 30 aeropuertos candidatos (red
# completa) de los que la mitad forman la red «actual».
BASE = dict(n_aeropuertos=30, malla=10, lado_km=600, semilla=7)
SEMILLA_RED_ACTUAL = 11


def es_num(x: float, dec: int = 0) -> str:
    """Número con coma decimal y separador de miles, para las tablas."""
    s = f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s


def red_actual(inst: E.Instancia) -> list[int]:
    """Subconjunto fijo de la mitad de los aeropuertos (más el destino)."""
    rng = random.Random(SEMILLA_RED_ACTUAL)
    otros = [i for i in range(inst.n) if i != inst.destino]
    return sorted(rng.sample(otros, len(otros) // 2))


def instancias(tau: float = 400, max_viaje_h: float = 4.0, pesos: str = "poblacion"):
    completa = E.generar_instancia(tau=tau, max_viaje_h=max_viaje_h, **BASE)
    actual = E.subinstancia(completa, red_actual(completa))
    if pesos == "zonas":
        E.con_pesos_unitarios(completa)
        E.con_pesos_unitarios(actual)
    return actual, completa


def guardar(nombre: str, contenido) -> None:
    with open(os.path.join("salida", nombre), "w", encoding="utf-8") as f:
        json.dump(contenido, f, ensure_ascii=False, indent=1, default=str)


# ---------------------------------------------------------------------------
def E1_validacion() -> None:
    print("E1 · Validación")
    filas = []
    for tau, b in [(120, 1), (110, 1), (110, 2)]:
        inst = E.instancia_abc(tau)
        r = E.resolver_lexicografico(inst, max_bases=b)
        filas.append((tau, b, ", ".join(inst.nombres[i] for i in r["bases"]) or "---",
                      r["rho"], r["cobertura"]))

    comp = []
    for semilla in range(1, 11):
        inst = E.generar_instancia(n_aeropuertos=10, malla=6, tau=300, semilla=semilla)
        t0 = time.perf_counter()
        fb = E.fuerza_bruta(inst)
        t_fb = time.perf_counter() - t0
        m = E.resolver_lexicografico(inst)
        comp.append(dict(semilla=semilla, arcos=len(inst.arcos), caminos=len(inst.caminos),
                         cob_milp=m["cobertura"], bases_milp=m["n_bases"],
                         cob_fb=fb["cobertura"], bases_fb=fb["n_bases"],
                         t_milp=m["tiempo_s"], t_fb=round(t_fb, 2),
                         coincide=abs(m["cobertura"] - fb["cobertura"]) < 1e-6
                         and m["n_bases"] == fb["n_bases"]))
    guardar("E1.json", dict(abc=filas, comparacion=comp))

    lineas = [r"\begin{tabular}{@{}rrlrrrr@{}}", r"\toprule",
              r"$\tau$ (km) & Máx.\ bases & Bases & $\rho_A$ & $\rho_B$ & $\rho_C$ & Población cubierta \\",
              r"\midrule"]
    for tau, b, bs, rho, cob in filas:
        rr = [rho[i] for i in range(3)]
        rr = [es_num(x) if bs != "---" else r"$M_1$" for x in rr]
        lineas.append(f"{tau} & {b} & {bs} & {rr[0]} & {rr[1]} & {rr[2]} & {es_num(cob)} \\\\")
    lineas += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(SALIDA_TAB, "E1_abc.tex"), "w").write("\n".join(lineas))

    lineas = [r"\begin{tabular}{@{}rrrrrrrc@{}}", r"\toprule",
              r"Semilla & $|E|$ & $|P|$ & Cobertura & Bases & $t_{\text{MILP}}$ (s) & $t_{\text{enum.}}$ (s) & ¿Coinciden? \\",
              r"\midrule"]
    for c in comp:
        lineas.append(f"{c['semilla']} & {c['arcos']} & {c['caminos']} & {es_num(c['cob_milp'])} & "
                      f"{c['bases_milp']} & {es_num(c['t_milp'], 2)} & {es_num(c['t_fb'], 2)} & "
                      f"{'Sí' if c['coincide'] else 'No'} \\\\")
    lineas += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(SALIDA_TAB, "E1_enumeracion.tex"), "w").write("\n".join(lineas))
    print("   coinciden:", sum(c["coincide"] for c in comp), "/", len(comp))


# ---------------------------------------------------------------------------
def E2_pareto() -> None:
    print("E2 · Frentes de Pareto")
    res = {}
    for pesos in ("poblacion", "zonas"):
        for nombre, inst in zip(("actual", "completa"), instancias(pesos=pesos)):
            pts = E.frente_pareto(inst, limite_s=120)
            # Evaluar cada solución con la otra métrica (como en la fig. 2b/c del artículo)
            res[f"{pesos}_{nombre}"] = dict(n=inst.n, puntos=pts,
                                            alcanzable=sum(p for p, l in zip(inst.poblacion, inst.caminos_zona) if l))
            print(f"   {pesos:<9} {nombre:<8} |N|={inst.n:>2}: " +
                  " ".join(f"{p['b']}:{p['cobertura']:.0f}" for p in pts))

    # Evaluación cruzada: soluciones óptimas en habitantes medidas en zonas y viceversa.
    act_p, comp_p = instancias(pesos="poblacion")
    act_z, comp_z = instancias(pesos="zonas")
    for clave, inst_eval in (("poblacion_actual", act_z), ("poblacion_completa", comp_z),
                             ("zonas_actual", act_p), ("zonas_completa", comp_p)):
        for p in res[clave]["puntos"]:
            p["cruzada"] = E.evaluar_bases(inst_eval, set(p["bases"]))["cobertura"]
    guardar("E2.json", res)

    fig, ejes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, pesos, ylab in zip(ejes, ("poblacion", "zonas"),
                               ("Población cubierta (miles)", "Zonas cubiertas")):
        esc = 1e3 if pesos == "poblacion" else 1
        for nombre, color, etiqueta in (("actual", ROJO, "Red actual"), ("completa", AZUL, "Red completa")):
            pts = res[f"{pesos}_{nombre}"]["puntos"]
            ax.plot([p["b"] for p in pts], [p["cobertura"] / esc for p in pts], "-o", ms=3.5,
                    color=color, label=f"{etiqueta} ($|N|={res[f'{pesos}_{nombre}']['n']}$)")
        ax.set_xlabel("Número máximo de bases $b$")
        ax.set_ylabel(ylab)
        ax.set_title("(a) Maximizando habitantes" if pesos == "poblacion" else "(b) Maximizando zonas")
        ax.legend(loc="lower right", frameon=False)
    fig.savefig(os.path.join(SALIDA_FIG, "E2_pareto.pdf"))
    plt.close(fig)

    fig, ejes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, (opt, med, ylab, esc) in zip(ejes, (("poblacion", "zonas", "Zonas cubiertas", 1),
                                               ("zonas", "poblacion", "Población cubierta (miles)", 1e3))):
        pts = res[f"{opt}_completa"]["puntos"]
        directo = res[f"{med}_completa"]["puntos"]
        ax.plot([p["b"] for p in directo], [p["cobertura"] / esc for p in directo], "-o", ms=3.5,
                color=AZUL, label="Optimizando esta métrica")
        ax.plot([p["b"] for p in pts], [p["cruzada"] / esc for p in pts], "--s", ms=3.5,
                color=GRIS, label="Optimizando la otra métrica")
        ax.set_xlabel("Número máximo de bases $b$")
        ax.set_ylabel(ylab)
        ax.set_title("(a) Zonas cubiertas" if med == "zonas" else "(b) Población cubierta")
        ax.legend(loc="lower right", frameon=False)
    fig.savefig(os.path.join(SALIDA_FIG, "E2_cruzada.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
def dibujar_mapa(ax, inst: E.Instancia, bases: list[int], titulo: str) -> None:
    ev = E.evaluar_bases(inst, set(bases))
    L, m = inst.meta["lado_km"], inst.meta["malla"]
    c = L / m
    for f in range(m):
        for col in range(m):
            ax.add_patch(Rectangle((col * c, f * c), c, c, fc="#f1efe9", ec="#e3e1da", lw=0.4))
    pmax = max(inst.poblacion) or 1
    cubiertas = set(ev["zonas"])
    for k, (x, y) in enumerate(inst.zonas):
        pop, alcanzable = inst.poblacion[k], bool(inst.caminos_zona[k])
        if pop == 0 or not alcanzable:
            fc, ec, ls = "white", "#c9c5ba", (0, (2, 2))
        elif k in cubiertas:
            fc, ec, ls = (0.18, 0.56, 0.36, 0.2 + 0.6 * (pop / pmax) ** 0.5), "#e3e1da", "-"
        else:
            fc, ec, ls = (0.6, 0.57, 0.5, 0.12 + 0.35 * (pop / pmax) ** 0.5), "#e3e1da", "-"
        ax.add_patch(Rectangle((x - c / 2 + 2, y - c / 2 + 2), c - 4, c - 4, fc=fc, ec=ec, lw=0.5, ls=ls))
    # arcos de caminos utilizables
    z_ok = {e for e in inst.arcos
            if ev["rho"][e[0]] + inst.dist[e] + ev["rho"][e[1]] <= inst.tau + 1e-6}
    usados = set()
    for p in inst.caminos:
        arcos = list(zip(p[:-1], p[1:]))
        if all(a in z_ok for a in arcos):
            usados |= {tuple(sorted(a)) for a in arcos}
    for i, j in usados:
        (x1, y1), (x2, y2) = inst.coords[i], inst.coords[j]
        ax.plot([x1, x2], [y1, y2], color=AZUL, lw=0.9, alpha=0.8, zorder=2)
    for i, (x, y) in enumerate(inst.coords):
        if i == inst.destino:
            ax.plot(x, y, "s", color="#1d2433", ms=6.5, mec="white", mew=0.8, zorder=4)
        elif i in bases:
            ax.plot(x, y, "o", color=ROJO, ms=6.5, mec="white", mew=0.8, zorder=4)
        else:
            ax.plot(x, y, "o", color=GRIS, ms=3.5, mec="white", mew=0.5, zorder=3)
    ax.set_xlim(0, L); ax.set_ylim(L, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(titulo)


def E3_mapas() -> None:
    print("E3 · Mapas")
    _, comp = instancias(pesos="poblacion")
    datos = json.load(open(os.path.join("salida", "E2.json")))["poblacion_completa"]
    pts = datos["puntos"]
    tope = datos["alcanzable"]
    elegidos = [p for p in pts if p["b"] in (1, 2)] + [pts[-1]]
    fig, ejes = plt.subplots(1, 3, figsize=(7.0, 2.75))
    for ax, p, letra in zip(ejes, elegidos, "abc"):
        dibujar_mapa(ax, comp, p["bases"],
                     f"({letra}) $b={p['b']}$ · {es_num(100 * p['cobertura'] / tope, 1)} %")
    fig.savefig(os.path.join(SALIDA_FIG, "E3_mapas.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
def E4_sensibilidad() -> None:
    print("E4 · Sensibilidad a tau y al tiempo máximo de viaje")
    filas = []
    for ttt in (2.0, 2.5, 3.0):
        for tau in (300, 400, 600, 800):
            fila = dict(ttt=ttt, tau=tau)
            for nombre, inst in zip(("actual", "completa"), instancias(tau=tau, max_viaje_h=ttt)):
                r = E.resolver_lexicografico(inst, limite_s=300)
                t = E.tiempos_minimos(inst, r.get("caminos_utilizables", []))
                fila[nombre] = dict(cob=r.get("cobertura", 0), zonas=len(r.get("zonas_cubiertas", [])),
                                    lista_bases=r.get("bases", []),
                                    bases=r.get("n_bases", 0), estado=r.get("estado"),
                                    caminos=len(r.get("caminos_utilizables", [])),
                                    t_media=statistics.mean(t) if t else float("nan"),
                                    t_sd=statistics.pstdev(t) if len(t) > 1 else 0.0,
                                    tiempo_s=r.get("tiempo_s"))
            filas.append(fila)
            a, c = fila["actual"], fila["completa"]
            print(f"   TTT={ttt} tau={tau}: actual {a['cob']:.0f}/{a['bases']}  completa {c['cob']:.0f}/{c['bases']}")
    guardar("E4.json", filas)

    lineas = [r"\begin{tabular}{@{}rr rrrr rrrr@{}}", r"\toprule",
              r"& & \multicolumn{4}{c}{Red actual} & \multicolumn{4}{c}{Red completa} \\",
              r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
              r"TTT (h) & $\tau$ (km) & Pob. (miles) & Zonas & Bases & $\bar t$ (min) & Pob. (miles) & Zonas & Bases & $\bar t$ (min) \\",
              r"\midrule"]
    previo = None
    for f in filas:
        celdas = []
        for nombre in ("actual", "completa"):
            d = f[nombre]
            marca = "" if d["estado"] == "Optimal" else r"$^{*}$"
            celdas += [es_num(d["cob"] / 1e3, 1), str(d["zonas"]), f"{d['bases']}{marca}",
                       es_num(d["t_media"]) if d["zonas"] else "---"]
        ttt = es_num(f["ttt"], 1) if f["ttt"] != previo else ""
        if previo is not None and f["ttt"] != previo:
            lineas.append(r"\addlinespace")
        previo = f["ttt"]
        lineas.append(f"{ttt} & {f['tau']} & " + " & ".join(celdas) + r" \\")
    lineas += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(SALIDA_TAB, "E4_sensibilidad.tex"), "w").write("\n".join(lineas))


# ---------------------------------------------------------------------------
def E5_bc_vs_ks() -> None:
    print("E5 · Ramificación y corte frente a Kernel Search")
    filas = []
    for n in (20, 30, 40):
        for tau in (400, 600):
            for semilla in (1,):
                inst = E.generar_instancia(n_aeropuertos=n, malla=10, tau=tau, semilla=semilla)
                # B&C sin arranque en caliente, como en el artículo
                bc = E.resolver_lexicografico(inst, limite_s=150, arranque=False)
                ks1 = E.kernel_search(inst, it_max=1, t_max=300, limite_sub_s=20)
                ks3 = E.kernel_search(inst, it_max=3, t_max=300, limite_sub_s=20)
                fila = dict(n=n, tau=tau, semilla=semilla, vars=bc.get("n_variables"),
                            rest=bc.get("n_restricciones"),
                            arcos=len(inst.arcos), caminos=len(inst.caminos),
                            bc=dict(cob=bc["cobertura"], bases=bc["n_bases"], t=bc["tiempo_s"],
                                    opt=bc["estado"] == "Optimal", gap=bc.get("gap"),
                                    gap_cob=bc.get("gap_cobertura")),
                            ks1=dict(cob=ks1["cobertura"], bases=ks1["n_bases"], t=ks1["tiempo_s"]),
                            ks3=dict(cob=ks3["cobertura"], bases=ks3["n_bases"], t=ks3["tiempo_s"],
                                     nucleo=ks3.get("nucleo_final")))
                filas.append(fila)
                print(f"   N={n} tau={tau} s={semilla}: B&C {bc['cobertura']:.0f}/{bc['n_bases']} "
                      f"({bc['tiempo_s']:.0f}s,{bc['estado']}) | KS1 {ks1['cobertura']:.0f}/{ks1['n_bases']} "
                      f"({ks1['tiempo_s']:.0f}s) | KS3 {ks3['cobertura']:.0f}/{ks3['n_bases']} ({ks3['tiempo_s']:.0f}s)")
                guardar("E5.json", filas)

    def delta(a, b):
        if abs(a - b) < 1e-6:
            return "="
        return f"${'+' if a > b else '-'}{es_num(abs(100 * (a - b) / b), 1).replace(',', '{,}')}$\\,\\%" if b else ""

    lineas = [r"\begin{tabular}{@{}rrr rrr rrr rrr@{}}", r"\toprule",
              r"& & & \multicolumn{3}{c}{B\&C lexicográfico} & \multicolumn{3}{c}{KS (1 iteración)} & \multicolumn{3}{c}{KS (3 iteraciones)} \\",
              r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-12}",
              r"$|N|$ & $\tau$ & Var. & Cob. (miles) & Bases & $t$ (s) & Cob. & Bases & $t$ (s) & Cob. & Bases & $t$ (s) \\",
              r"\midrule"]
    previo = None
    for f in filas:
        b, k1, k3 = f["bc"], f["ks1"], f["ks3"]
        marca = "" if b["opt"] else r"$^{*}$"
        lineas.append(
            f"{f['n']} & {f['tau']} & {es_num(f['vars'])} & {es_num(b['cob'] / 1e3, 1)} & {b['bases']}{marca} & {es_num(b['t'])} & "
            f"{delta(k1['cob'], b['cob'])} & {k1['bases']} & {es_num(k1['t'])} & "
            f"{delta(k3['cob'], b['cob'])} & {k3['bases']} & {es_num(k3['t'])} \\\\")
    lineas += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(SALIDA_TAB, "E5_bc_ks.tex"), "w").write("\n".join(lineas))


EXPERIMENTOS = dict(E1=E1_validacion, E2=E2_pareto, E3=E3_mapas, E4=E4_sensibilidad, E5=E5_bc_vs_ks)

if __name__ == "__main__":
    elegidos = sys.argv[1:] or list(EXPERIMENTOS)
    for clave in elegidos:
        t0 = time.perf_counter()
        EXPERIMENTOS[clave]()
        print(f"   ({time.perf_counter() - t0:.0f} s)")
