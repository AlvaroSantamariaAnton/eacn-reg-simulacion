"""
eacn_reg.py
===========

Implementación del modelo EACN-REG (Electric Aircraft Charging Network for
Regional Routes) de Kinene, Birolini, Cattaneo y Andersson Granberg (2023),
European Journal of Operational Research, 309(3), 1300-1315.

Proyecto Final · Optimización en Redes · UAX
Álvaro Santamaría Antón · NP: 166623

Contenido del módulo
--------------------
1. Generación de instancias sintéticas, siguiendo el diseño experimental del
   artículo (sección 4): aeropuertos aleatorios en una región cuadrada, malla
   de zonas de población y un destino principal.
2. Preprocesado: arcos compatibles con la autonomía, enumeración de caminos
   de hasta tres arcos, filtro de rodeo y construcción de los conjuntos P_k^d
   según el tiempo de acceso por carretera y el tiempo total de viaje.
3. Formulación reforzada del modelo, ecuaciones (1)-(24) del artículo,
   construida con PuLP y resuelta con HiGHS.
4. Estrategias para los dos objetivos: lexicográfica, suma ponderada y
   epsilon-restricción (frente de Pareto).
5. Heurística voraz con intercambios, usada como solución inicial del MILP
   (arranque en caliente).
6. Heurística Kernel Search (EACN-KS, algoritmo 1 del artículo).
7. Verificador por enumeración exhaustiva, independiente del MILP, para
   comprobar la formulación en instancias pequeñas.
8. Ejemplo A-B-C del informe 2, usado como caso de validación.

Uso desde la terminal
---------------------
    python eacn_reg.py            # ejecuta las validaciones y un ejemplo

Dependencias: pulp, highspy (pip install pulp highspy)
"""

from __future__ import annotations

import itertools
import math
import random
import time
from dataclasses import dataclass, field

import highspy
import pulp

# ---------------------------------------------------------------------------
# Constantes del diseño experimental del artículo (sección 4)
# ---------------------------------------------------------------------------
VELOCIDAD_CRUCERO = 400.0   # km/h, para pasar distancias de vuelo a tiempos
VELOCIDAD_TIERRA = 60.0     # km/h, para el tiempo de acceso por carretera
EPS = 1e-3                  # margen epsilon de las ecuaciones (17)-(19)
TOL = 1e-6                  # tolerancia numérica en comparaciones


# ---------------------------------------------------------------------------
# 1. Estructura de datos de una instancia
# ---------------------------------------------------------------------------
@dataclass
class Instancia:
    """Datos de entrada del modelo (conjuntos y parámetros de la tabla 1).

    Solo se considera un destino de interés (|D| = 1), como en los
    experimentos y el caso de estudio del artículo.
    """
    nombres: list[str]                          # N: aeropuertos
    coords: list[tuple[float, float]]           # posición (km) de cada aeropuerto
    tau: float                                  # autonomía con una carga (km)
    destino: int                                # índice del aeropuerto destino
    zonas: list[tuple[float, float]] = field(default_factory=list)   # centroides de K
    poblacion: list[float] = field(default_factory=list)             # pi_k
    caminos: list[tuple[int, ...]] = field(default_factory=list)     # P (secuencias de nodos)
    caminos_zona: list[list[int]] = field(default_factory=list)      # P_k^d por zona
    dist: dict[tuple[int, int], float] = field(default_factory=dict) # d_ij para (i,j) en E
    coste: list[float] | None = None            # c_i (por defecto, 1)
    meta: dict = field(default_factory=dict)    # información descriptiva

    # --- conjuntos derivados -------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.nombres)

    @property
    def arcos(self) -> list[tuple[int, int]]:
        """E: arcos dirigidos con d_ij <= tau."""
        return list(self.dist.keys())

    def vecinos(self, i: int) -> list[int]:
        """N_i: aeropuertos alcanzables desde i con un vuelo directo."""
        return [j for (a, j) in self.dist if a == i]

    def arcos_camino(self, p: int) -> list[tuple[int, int]]:
        """E_p: arcos del camino p."""
        nodos = self.caminos[p]
        return list(zip(nodos[:-1], nodos[1:]))

    def c(self, i: int) -> float:
        return 1.0 if self.coste is None else self.coste[i]


def distancia(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ---------------------------------------------------------------------------
# 2. Generación de instancias y preprocesado de caminos
# ---------------------------------------------------------------------------
def generar_instancia(
    n_aeropuertos: int = 25,
    lado_km: float = 600.0,
    malla: int = 10,
    tau: float = 400.0,
    max_acceso_min: float = 90.0,
    max_viaje_h: float | None = 4.0,
    excluir_tierra_h: float | None = 2.0,
    separacion_min_km: float = 30.0,
    semilla: int = 1,
) -> Instancia:
    """Genera una instancia sintética al estilo de la sección 4 del artículo.

    - Los aeropuertos se sitúan al azar en un cuadrado de lado ``lado_km``,
      separados al menos ``separacion_min_km``.
    - El territorio se divide en ``malla`` x ``malla`` zonas con población
      aleatoria (distribución lognormal, para que haya zonas densas y vacías).
    - El destino es una gran ciudad en una zona aleatoria; se coloca un
      aeropuerto principal en su centroide.
    - Las zonas a menos de ``excluir_tierra_h`` horas del destino por
      carretera se consideran ya bien conectadas y no se incluyen en K,
      como hace el artículo con el área de Estocolmo.
    """
    rng = random.Random(semilla)
    celda = lado_km / malla
    zonas = [((c + 0.5) * celda, (f + 0.5) * celda) for f in range(malla) for c in range(malla)]

    # Destino: centroide de una zona aleatoria, alejada del borde.
    fila = rng.randrange(1, malla - 1) if malla > 2 else 0
    col = rng.randrange(1, malla - 1) if malla > 2 else 0
    pos_destino = zonas[fila * malla + col]

    coords = [pos_destino]
    intentos = 0
    while len(coords) < n_aeropuertos and intentos < 20000:
        intentos += 1
        p = (rng.uniform(0, lado_km), rng.uniform(0, lado_km))
        if all(distancia(p, q) >= separacion_min_km for q in coords):
            coords.append(p)
    nombres = ["DEST"] + [f"A{i:02d}" for i in range(1, len(coords))]

    poblacion = [round(rng.lognormvariate(9.0, 1.2)) for _ in zonas]
    # Algunas zonas vacías, como las celdas sin población del caso sueco.
    for k in range(len(zonas)):
        if rng.random() < 0.12:
            poblacion[k] = 0

    if excluir_tierra_h is not None:
        lim = excluir_tierra_h * VELOCIDAD_TIERRA
        sel = [k for k, z in enumerate(zonas) if distancia(z, pos_destino) > lim]
        zonas = [zonas[k] for k in sel]
        poblacion = [poblacion[k] for k in sel]

    inst = Instancia(nombres=nombres, coords=coords, tau=tau, destino=0,
                     zonas=zonas, poblacion=poblacion)
    inst.meta = dict(n_aeropuertos=len(coords), lado_km=lado_km, malla=malla, tau=tau,
                     max_acceso_min=max_acceso_min, max_viaje_h=max_viaje_h,
                     excluir_tierra_h=excluir_tierra_h, semilla=semilla)
    preprocesar(inst, max_acceso_min=max_acceso_min, max_viaje_h=max_viaje_h)
    return inst


def con_pesos_unitarios(inst: Instancia) -> Instancia:
    """Cobertura territorial: pi_k = 1 para las zonas habitadas y 0 para las
    vacías (en el artículo, pi_k = 1 equivale a contar zonas cubiertas)."""
    inst.poblacion = [1 if p > 0 else 0 for p in inst.poblacion]
    inst.meta["pesos"] = "zonas"
    return inst


def factor_rodeo_max(tau: float) -> float:
    """Umbral del factor de rodeo usado en el artículo: 1,4 si tau = 400 km
    y 1,2 si tau >= 600 km. Para otros valores se interpola linealmente."""
    if tau <= 400:
        return 1.4
    if tau >= 600:
        return 1.2
    return 1.4 - 0.2 * (tau - 400) / 200


def preprocesar(inst: Instancia, max_acceso_min: float = 90.0,
                max_viaje_h: float | None = 4.0, max_arcos: int = 3) -> None:
    """Construye E, P y P_k^d a partir de las coordenadas.

    1. E: pares de aeropuertos a una distancia no superior a tau.
    2. P: caminos simples hacia el destino con como máximo ``max_arcos`` arcos
       (dos aeropuertos intermedios), filtrados por el factor de rodeo.
    3. P_k^d: caminos cuyo aeropuerto de origen está a menos de
       ``max_acceso_min`` minutos por carretera de la zona k y cuyo tiempo
       total (acceso + vuelo) no supera ``max_viaje_h`` horas.
    """
    n, tau, dest = inst.n, inst.tau, inst.destino
    inst.dist = {}
    for i in range(n):
        for j in range(n):
            if i != j:
                d = distancia(inst.coords[i], inst.coords[j])
                if d <= tau + TOL:
                    inst.dist[(i, j)] = d

    rf = factor_rodeo_max(tau)
    vec = {i: inst.vecinos(i) for i in range(n)}
    caminos: list[tuple[int, ...]] = []

    def dfs(camino: list[int], longitud: float) -> None:
        u = camino[-1]
        if u == dest:
            directa = distancia(inst.coords[camino[0]], inst.coords[dest])
            if longitud <= rf * directa + TOL:
                caminos.append(tuple(camino))
            return
        if len(camino) - 1 == max_arcos:
            return
        for v in vec[u]:
            if v not in camino:
                dfs(camino + [v], longitud + inst.dist[(u, v)])

    for o in range(n):
        if o != dest:
            dfs([o], 0.0)
    inst.caminos = caminos

    longitud = [sum(inst.dist[a] for a in zip(p[:-1], p[1:])) for p in caminos]
    inst.caminos_zona = []
    for z in inst.zonas:
        admisibles = []
        for idx, p in enumerate(caminos):
            t_acceso = distancia(z, inst.coords[p[0]]) / VELOCIDAD_TIERRA * 60
            if t_acceso > max_acceso_min + TOL:
                continue
            if max_viaje_h is not None:
                t_total = t_acceso / 60 + longitud[idx] / VELOCIDAD_CRUCERO
                if t_total > max_viaje_h + TOL:
                    continue
            admisibles.append(idx)
        inst.caminos_zona.append(admisibles)


def instancia_abc(tau: float = 120.0) -> Instancia:
    """Ejemplo resuelto del informe 2: red A-B-C con A-B = 40 km y
    B-C = 60 km. Las zonas de A (700 hab.) y B (300 hab.) quieren llegar
    a C; cada una solo admite un camino (A-B-C y B-C)."""
    coords = [(0.0, 0.0), (40.0, 0.0), (100.0, 0.0)]
    inst = Instancia(nombres=["A", "B", "C"], coords=coords, tau=tau, destino=2,
                     zonas=[(0.0, 0.0), (40.0, 0.0)], poblacion=[700, 300])
    inst.dist = {(0, 1): 40.0, (1, 0): 40.0, (1, 2): 60.0, (2, 1): 60.0}
    inst.caminos = [(0, 1, 2), (1, 2)]
    inst.caminos_zona = [[0], [1]]
    inst.meta = dict(nombre="Ejemplo A-B-C (informe 2)", tau=tau)
    return inst


def subinstancia(inst: Instancia, aeropuertos: list[int]) -> Instancia:
    """Restringe la red a un subconjunto de aeropuertos (manteniendo el
    destino) y repite el preprocesado. Sirve para comparar una red
    «actual» con una red «completa», como en el caso sueco del artículo."""
    sel = sorted(set(aeropuertos) | {inst.destino})
    nueva = Instancia(nombres=[inst.nombres[i] for i in sel],
                      coords=[inst.coords[i] for i in sel], tau=inst.tau,
                      destino=sel.index(inst.destino), zonas=list(inst.zonas),
                      poblacion=list(inst.poblacion), meta=dict(inst.meta))
    nueva.meta["n_aeropuertos"] = len(sel)
    preprocesar(nueva, max_acceso_min=inst.meta.get("max_acceso_min", 90.0),
                max_viaje_h=inst.meta.get("max_viaje_h", 4.0))
    return nueva


def tiempos_minimos(inst: Instancia, caminos_utilizables: list[int]) -> list[float]:
    """Para cada zona cubierta, tiempo total mínimo (minutos) de acceso por
    carretera más vuelo, usando el camino utilizable más rápido."""
    ok = set(caminos_utilizables)
    tiempos = []
    for k, lista in enumerate(inst.caminos_zona):
        if inst.poblacion[k] <= 0:
            continue
        mejores = []
        for p in lista:
            if p in ok:
                nodos = inst.caminos[p]
                acceso = distancia(inst.zonas[k], inst.coords[nodos[0]]) / VELOCIDAD_TIERRA
                vuelo = sum(inst.dist[a] for a in zip(nodos[:-1], nodos[1:])) / VELOCIDAD_CRUCERO
                mejores.append(60 * (acceso + vuelo))
        if mejores:
            tiempos.append(min(mejores))
    return tiempos


# ---------------------------------------------------------------------------
# 3. Formulación reforzada: ecuaciones (1)-(24)
# ---------------------------------------------------------------------------
def _big_m(inst: Instancia):
    """Constantes ajustadas (17)-(19). Para un aeropuerto sin vecinos se toma
    a_i = tau, de modo que M1_i = epsilon (queda aislado)."""
    a = {}
    for i in range(inst.n):
        v = inst.vecinos(i)
        a[i] = min(inst.dist[(i, j)] for j in v) if v else inst.tau
    M1 = {i: inst.tau - a[i] + EPS for i in range(inst.n)}                       # (17)
    M2 = {(i, j): d + inst.tau - a[j] + EPS for (i, j), d in inst.dist.items()}    # (18)
    M3 = {(i, j): d + inst.tau - a[i] - a[j] + 2 * EPS
          for (i, j), d in inst.dist.items()}                                    # (19)
    return a, M1, M2, M3


@dataclass
class Modelo:
    prob: pulp.LpProblem
    y: dict
    rho: dict
    chi: dict
    w: dict
    z: dict
    psi: dict
    phi: dict
    cobertura: pulp.LpAffineExpression
    inversion: pulp.LpAffineExpression


def construir_modelo(inst: Instancia, reforzado: bool = True,
                     relajar_psi_phi: bool = True,
                     candidatas: set[int] | None = None,
                     solo_arcos_utiles: bool = True) -> Modelo:
    """Construye EACN-REG sin función objetivo (la fija cada estrategia).

    reforzado       añade las desigualdades válidas (20)-(22).
    relajar_psi_phi declara psi y phi continuas en [0,1] y añade (23)-(24),
                    como en la sección 3.1.3 del artículo.
    candidatas      si se indica, solo esos aeropuertos pueden ser base
                    (se usa en los subproblemas de Kernel Search).
    solo_arcos_utiles
                    crea z_ij solo para los arcos que aparecen en algún
                    camino de P. Es un preprocesado exacto: un arco que no
                    pertenece a ningún camino no influye en (5), (6) ni en el
                    objetivo. Las variables w_ij y las restricciones
                    (13)-(14) se mantienen para todos los arcos de E, porque
                    el camino mínimo hasta una base puede usar cualquiera.
    """
    N = range(inst.n)
    E_todos = inst.arcos
    if solo_arcos_utiles:
        usados = {e for p in range(len(inst.caminos)) for e in inst.arcos_camino(p)}
        E = [e for e in E_todos if e in usados]
    else:
        E = E_todos
    P = range(len(inst.caminos))
    K = range(len(inst.zonas))
    a, M1, M2, M3 = _big_m(inst)
    tau = inst.tau

    prob = pulp.LpProblem("EACN_REG", pulp.LpMaximize)
    y = {i: pulp.LpVariable(f"y_{i}", cat="Binary") for i in N}
    rho = {i: pulp.LpVariable(f"rho_{i}", lowBound=0) for i in N}
    chi = {i: pulp.LpVariable(f"chi_{i}", cat="Binary") for i in N}
    w = {(i, j): pulp.LpVariable(f"w_{i}_{j}", cat="Binary") for (i, j) in E_todos}
    z = {(i, j): pulp.LpVariable(f"z_{i}_{j}", cat="Binary") for (i, j) in E}
    cat_rel = "Continuous" if relajar_psi_phi else "Binary"
    psi = {p: pulp.LpVariable(f"psi_{p}", lowBound=0, upBound=1, cat=cat_rel) for p in P}
    phi = {k: pulp.LpVariable(f"phi_{k}", lowBound=0, upBound=1, cat=cat_rel) for k in K}

    # Caminos mínimos a la base más próxima: (12)-(16)
    for i in N:
        prob += rho[i] <= M1[i] * (1 - y[i]), f"c12_{i}"
        prob += rho[i] >= M1[i] * chi[i], f"c15_{i}"
        prob += pulp.lpSum(w[i, j] for j in inst.vecinos(i)) + y[i] + chi[i] == 1, f"c16_{i}"
    for (i, j), d in inst.dist.items():
        prob += rho[i] <= d + rho[j], f"c13_{i}_{j}"
        prob += rho[i] >= d + rho[j] - M2[i, j] * (1 - w[i, j]), f"c14_{i}_{j}"

    # Viabilidad de los arcos: (4)
    for (i, j) in E:
        d = inst.dist[(i, j)]
        prob += d + rho[i] + rho[j] - M3[i, j] * (1 - z[i, j]) <= tau, f"c4_{i}_{j}"

    # Del arco al camino: (5); del camino a la cobertura: (6)
    for p in P:
        for (i, j) in inst.arcos_camino(p):
            prob += psi[p] <= z[i, j], f"c5_{p}_{i}_{j}"
    for k in K:
        prob += phi[k] <= pulp.lpSum(psi[p] for p in inst.caminos_zona[k]), f"c6_{k}"

    if reforzado:
        for i in N:                                                           # (20)
            prob += rho[i] >= min(a[i], M1[i]) * (1 - y[i]), f"c20_{i}"
        for (i, j) in E:                                                      # (21)-(22)
            prob += z[i, j] <= 1 - chi[i], f"c21_{i}_{j}"
            prob += z[i, j] <= 1 - chi[j], f"c22_{i}_{j}"

    if relajar_psi_phi:
        for p in P:                                                           # (23)
            Ep = inst.arcos_camino(p)
            prob += psi[p] - pulp.lpSum(z[e] for e in Ep) >= 1 - len(Ep), f"c23_{p}"
        for (i, j) in E:                                                      # (24)
            d = inst.dist[(i, j)]
            prob += d + rho[i] + rho[j] + (tau - d) * z[i, j] >= tau, f"c24_{i}_{j}"

    if candidatas is not None:
        for i in N:
            if i not in candidatas:
                y[i].upBound = 0

    cobertura = pulp.lpSum(inst.poblacion[k] * phi[k] for k in K)            # (1)
    inversion = pulp.lpSum(inst.c(i) * y[i] for i in N)                      # (2)
    return Modelo(prob, y, rho, chi, w, z, psi, phi, cobertura, inversion)


class _HiGHS(pulp.HiGHS):
    """HiGHS con arranque en caliente y lectura del estado real del solver.

    PuLP 2.9 no transmite una solución inicial a HiGHS ni distingue entre
    «óptimo» y «límite de tiempo con solución factible». Esta subclase pasa
    la solución inicial con ``setSolution`` y guarda el estado y el gap."""

    def __init__(self, inicial: dict | None = None, **kw):
        super().__init__(**kw)
        self.inicial = inicial or {}
        self.estado_real, self.gap = None, None

    def callSolver(self, lp):
        if self.inicial:
            sol = highspy.HighsSolution()
            valores = [0.0] * lp.solverModel.getNumCol()
            for var in lp.variables():
                valores[var.index] = float(self.inicial.get(var.name, 0.0))
            sol.col_value = valores
            sol.value_valid = True
            lp.solverModel.setSolution(sol)
        lp.solverModel.run()
        h = lp.solverModel
        self.estado_real = h.modelStatusToString(h.getModelStatus())
        self.gap = h.getInfo().mip_gap


def _resolver(m: Modelo, limite_s: float | None, gap: float = 1e-9,
              inicial: dict | None = None) -> tuple[str, float | None]:
    """Resuelve y devuelve («Optimal», «Time limit reached», ...) y el gap.

    Las tolerancias de parada se fijan casi a cero: con la tolerancia
    relativa por defecto de HiGHS (1e-4) y una cobertura del orden de 1e6
    habitantes, el solver podría declarar óptima una solución que abre
    bases de más, porque cada base solo pesa mu2 = 0,01 en la suma
    ponderada."""
    solver = _HiGHS(inicial=inicial, msg=False, timeLimit=limite_s, gapRel=gap, gapAbs=1e-3)
    m.prob.solve(solver)
    estado = "Optimal" if solver.estado_real == "Optimal" else (solver.estado_real or pulp.LpStatus[m.prob.status])
    return estado, solver.gap


def _extraer(inst: Instancia, m: Modelo, estado: str, t: float,
             gap: float | None = None) -> dict:
    """Pasa la solución del MILP a un diccionario serializable."""
    val = lambda v: v.value() if v.value() is not None else 0.0
    bases = [i for i in range(inst.n) if val(m.y[i]) > 0.5]
    arcos_ok = [e for e in m.z if val(m.z[e]) > 0.5]
    caminos_ok = [p for p in range(len(inst.caminos)) if val(m.psi[p]) > 0.5]
    # Zona cubierta: población positiva y al menos un camino utilizable.
    # (Con peso nulo, phi_k no está determinada por el objetivo.)
    usables = set(caminos_ok)
    zonas_ok = [k for k in range(len(inst.zonas))
                if inst.poblacion[k] > 0 and any(p in usables for p in inst.caminos_zona[k])]
    return dict(
        estado=estado,
        gap=None if gap is None or gap != gap or gap > 1e9 else round(gap, 4),
        bases=bases,
        rho={i: round(val(m.rho[i]), 3) for i in range(inst.n)},
        arcos_operables=arcos_ok,
        caminos_utilizables=caminos_ok,
        zonas_cubiertas=zonas_ok,
        cobertura=sum(inst.poblacion[k] for k in zonas_ok),
        n_bases=len(bases),
        tiempo_s=round(t, 3),
        n_variables=len(m.prob.variables()),
        n_restricciones=len(m.prob.constraints),
    )


# ---------------------------------------------------------------------------
# 4. Solución inicial heurística (arranque en caliente)
# ---------------------------------------------------------------------------
def heuristica_bases(inst: Instancia, max_bases: int | None = None,
                     candidatas: set[int] | None = None) -> list[int]:
    """Voraz + intercambio: añade la base que más cobertura aporta hasta que
    ninguna mejora (o se alcanza ``max_bases``) y después prueba a cambiar
    cada base por otra candidata mientras la cobertura aumente. Usa
    ``evaluar_bases``, por lo que no necesita resolver ningún MILP."""
    cand = set(range(inst.n)) if candidatas is None else set(candidatas)
    tope = len(cand) if max_bases is None else max_bases
    S: set[int] = set()
    cob = 0.0
    while len(S) < tope:
        mejor = max(((evaluar_bases(inst, S | {i})["cobertura"], i) for i in cand - S),
                    default=None)
        if mejor is None or mejor[0] <= cob + TOL:
            break
        cob, S = mejor[0], S | {mejor[1]}
    mejora = True
    while mejora:
        mejora = False
        for i in list(S):
            for j in cand - S:
                c = evaluar_bases(inst, (S - {i}) | {j})["cobertura"]
                if c > cob + TOL:
                    S, cob, mejora = (S - {i}) | {j}, c, True
                    break
            if mejora:
                break
    # Quitar bases que no aportan (segundo objetivo).
    for i in sorted(S):
        if evaluar_bases(inst, S - {i})["cobertura"] >= cob - TOL:
            S = S - {i}
    return sorted(S)


def valores_iniciales(inst: Instancia, m: Modelo, bases: list[int]) -> dict:
    """Construye valores coherentes para todas las variables del MILP a partir
    de un conjunto de bases: rho truncado en M1 (con chi = 1), w en el vecino
    que alcanza el mínimo y z, psi, phi según (4), (5) y (6)."""
    _, M1, _, _ = _big_m(inst)
    ev = evaluar_bases(inst, set(bases))
    rho = {}
    v = {}
    for i in range(inst.n):
        trunc = ev["rho"][i] > M1[i] - TOL
        rho[i] = M1[i] if trunc else ev["rho"][i]
        v[m.y[i].name] = 1.0 if i in bases else 0.0
        v[m.chi[i].name] = 1.0 if (trunc and i not in bases) else 0.0
        v[m.rho[i].name] = 0.0 if i in bases else rho[i]
    for i in range(inst.n):
        if i in bases or v[m.chi[i].name] > 0.5:
            continue
        j = min(inst.vecinos(i), key=lambda j: inst.dist[(i, j)] + ev["rho"][j])
        v[m.w[i, j].name] = 1.0
    for (i, j), var in m.z.items():
        v[var.name] = 1.0 if rho[i] + inst.dist[(i, j)] + rho[j] <= inst.tau + TOL else 0.0
    for p, var in m.psi.items():
        v[var.name] = 1.0 if all(v[m.z[e].name] > 0.5 for e in inst.arcos_camino(p)) else 0.0
    for k, var in m.phi.items():
        v[var.name] = 1.0 if any(v[m.psi[p].name] > 0.5 for p in inst.caminos_zona[k]) else 0.0
    return v


def _valores_actuales(m: Modelo) -> dict:
    return {var.name: (var.value() or 0.0) for var in m.prob.variables()}


# ---------------------------------------------------------------------------
# 5. Estrategias para los dos objetivos
# ---------------------------------------------------------------------------
def resolver_lexicografico(inst: Instancia, max_bases: int | None = None,
                           limite_s: float | None = 60, arranque: bool = True) -> dict:
    """Primero maximiza la cobertura (1); después minimiza la inversión (2)
    fijando la cobertura óptima como restricción. Es el enfoque que el
    artículo usa con ramificación y corte (sección 4). Con ``arranque`` se
    parte de la solución de ``heuristica_bases``."""
    t0 = time.perf_counter()
    m = construir_modelo(inst)
    if max_bases is not None:
        m.prob += m.inversion <= max_bases, "presupuesto"
    m.prob.setObjective(m.cobertura)
    m.prob.sense = pulp.LpMaximize
    ini = valores_iniciales(inst, m, heuristica_bases(inst, max_bases)) if arranque else None
    estado, gap = _resolver(m, limite_s, inicial=ini)
    if m.cobertura.value() is None:
        return dict(estado=estado, tiempo_s=round(time.perf_counter() - t0, 3))
    cob = m.cobertura.value()
    etapa1 = dict(estado=estado, gap=gap)

    m.prob += m.cobertura >= cob - 1e-6, "cobertura_optima"
    m.prob.setObjective(m.inversion)
    m.prob.sense = pulp.LpMinimize
    estado2, gap2 = _resolver(m, limite_s, inicial=_valores_actuales(m))
    res = _extraer(inst, m, estado2, time.perf_counter() - t0, gap2)
    if etapa1["estado"] != "Optimal":
        res["estado"] = etapa1["estado"]
    res["gap_cobertura"] = None if gap is None or gap > 1e9 else round(gap, 4)
    res["metodo"] = "Lexicográfico (B&C)"
    return res


def resolver_ponderado(inst: Instancia, mu1: float = 1.0, mu2: float = 0.01,
                       max_bases: int | None = None, candidatas: set[int] | None = None,
                       cota_inferior: float | None = None,
                       limite_s: float | None = 60, arranque: bool = True,
                       inicial_bases: list[int] | None = None) -> dict:
    """Maximiza mu1*(1) - mu2*(2). Con mu2 = 0,01 y menos de cien bases,
    equivale a priorizar la cobertura (es la versión que usa EACN-KS)."""
    t0 = time.perf_counter()
    m = construir_modelo(inst, candidatas=candidatas)
    if max_bases is not None:
        m.prob += m.inversion <= max_bases, "presupuesto"
    obj = mu1 * m.cobertura - mu2 * m.inversion
    if cota_inferior is not None:
        m.prob += obj >= cota_inferior, "no_empeorar"
    m.prob.setObjective(obj)
    m.prob.sense = pulp.LpMaximize
    ini = None
    if arranque:
        bs = inicial_bases if inicial_bases is not None else heuristica_bases(inst, max_bases, candidatas)
        ini = valores_iniciales(inst, m, bs)
    estado, gap = _resolver(m, limite_s, inicial=ini)
    if m.cobertura.value() is None:
        return dict(estado=estado, tiempo_s=round(time.perf_counter() - t0, 3))
    res = _extraer(inst, m, estado, time.perf_counter() - t0, gap)
    res["objetivo"] = round(pulp.value(obj), 4)
    res["metodo"] = "Suma ponderada"
    return res


def optimo_por_enumeracion(inst: Instancia, b: int) -> dict:
    """Máxima cobertura con a lo sumo b bases probando todos los subconjuntos
    de tamaño b con ``evaluar_bases``. Es exacto e independiente del MILP;
    solo es viable cuando el número de combinaciones es moderado."""
    mejor = (-1.0, ())
    for S in itertools.combinations(range(inst.n), b):
        c = evaluar_bases(inst, set(S))["cobertura"]
        if c > mejor[0] + TOL:
            mejor = (c, S)
    bases = set(mejor[1])
    for i in sorted(bases):                      # quitar bases que no aportan
        if evaluar_bases(inst, bases - {i})["cobertura"] >= mejor[0] - TOL:
            bases -= {i}
    return dict(cobertura=mejor[0], bases=sorted(bases), n_bases=len(bases))


def frente_pareto(inst: Instancia, max_b: int | None = None,
                  limite_s: float | None = 30,
                  presupuesto_s: float | None = None,
                  enumerar_hasta: int = 50_000) -> list[dict]:
    """Método de epsilon-restricción (sección 5.1 del artículo): maximiza la
    cobertura con a lo sumo b bases, para b = 0, 1, 2, ... hasta alcanzar la
    cobertura máxima.

    Para cada b se usa la enumeración exacta si hay como mucho
    ``enumerar_hasta`` combinaciones y, si no, el MILP con arranque en
    caliente. Un punto se marca como óptimo si lo prueba la enumeración o
    el solver, o si alcanza la cobertura máxima de la instancia (que es una
    cota superior para cualquier b). ``presupuesto_s`` limita el tiempo
    total (se usa en la versión web)."""
    t0 = time.perf_counter()
    max_b = inst.n if max_b is None else max_b
    tope_r = resolver_lexicografico(inst, limite_s=limite_s)
    tope = tope_r.get("cobertura", 0)
    puntos, previas = [], []
    for b in range(0, max_b + 1):
        if presupuesto_s is not None and time.perf_counter() - t0 > presupuesto_s:
            break
        t1 = time.perf_counter()
        if math.comb(inst.n, b) <= enumerar_hasta:
            r = optimo_por_enumeracion(inst, b)
            metodo, optimo = "enumeración", True
        else:
            ini = heuristica_bases(inst, b)
            if evaluar_bases(inst, set(previas))["cobertura"] > evaluar_bases(inst, set(ini))["cobertura"]:
                ini = previas
            r = resolver_ponderado(inst, max_bases=b, limite_s=limite_s, inicial_bases=ini)
            metodo, optimo = "MILP", r.get("estado") == "Optimal"
        if r.get("cobertura", 0) >= tope - TOL and tope_r.get("estado") == "Optimal":
            optimo = True
        previas = r.get("bases", [])
        puntos.append(dict(b=b, cobertura=r.get("cobertura", 0),
                           n_bases=r.get("n_bases", 0), bases=r.get("bases", []),
                           zonas=len(evaluar_bases(inst, set(previas))["zonas"]),
                           optimo=optimo, metodo=metodo, gap=r.get("gap"),
                           tiempo_s=round(time.perf_counter() - t1, 2)))
        if r.get("cobertura", 0) >= tope - TOL:
            break
    return puntos


# ---------------------------------------------------------------------------
# 6. Heurística Kernel Search (EACN-KS, algoritmo 1)
# ---------------------------------------------------------------------------
def centralidad(inst: Instancia) -> list[int]:
    """INIT(N, P, K, s): para cada aeropuerto, número de zonas que podrían
    ser atendidas por algún camino que pasa por él."""
    zonas_por_aerop = [set() for _ in range(inst.n)]
    for k, lista in enumerate(inst.caminos_zona):
        for p in lista:
            for i in inst.caminos[p]:
                zonas_por_aerop[i].add(k)
    return [len(s) for s in zonas_por_aerop]


def kernel_search(inst: Instancia, s: int = 5, b: int = 10, it_max: int = 3,
                  t_max: float = 120, limite_sub_s: float = 20, semilla: int = 0) -> dict:
    """Kernel Search con recombinación de buckets en cada iteración."""
    rng = random.Random(semilla)
    t0 = time.perf_counter()
    cent = centralidad(inst)
    orden = sorted(range(inst.n), key=lambda i: -cent[i])
    S = set(orden[:s])                                   # núcleo inicial
    mejor, z_estrella, it = None, 0.0, 0
    historial = []
    while it < it_max and time.perf_counter() - t0 <= t_max:
        U = [i for i in range(inst.n) if i not in S]
        rng.shuffle(U)
        buckets = [U[x:x + b] for x in range(0, len(U), b)] or [[]]
        for B in buckets:
            if time.perf_counter() - t0 > t_max:
                break
            r = resolver_ponderado(inst, candidatas=S | set(B),
                                   cota_inferior=z_estrella if mejor else None,
                                   limite_s=limite_sub_s,
                                   inicial_bases=mejor["bases"] if mejor else None)
            if "bases" in r:
                S |= set(r["bases"])
                if mejor is None or r["objetivo"] > z_estrella + TOL:
                    mejor, z_estrella = r, r["objetivo"]
            historial.append(dict(iteracion=it, bucket=len(B), nucleo=len(S),
                                  z=round(z_estrella, 4)))
        it += 1
    if mejor is None:
        return dict(estado="Infeasible", tiempo_s=round(time.perf_counter() - t0, 3))
    mejor = dict(mejor)
    mejor.update(metodo="Kernel Search", tiempo_s=round(time.perf_counter() - t0, 3),
                 nucleo_final=len(S), historial=historial)
    return mejor


# ---------------------------------------------------------------------------
# 7. Verificador independiente por enumeración
# ---------------------------------------------------------------------------
def evaluar_bases(inst: Instancia, bases: set[int]) -> dict:
    """Evalúa una configuración de bases sin usar el MILP: calcula rho con
    Dijkstra desde todas las bases, aplica (4), (5) y (6) directamente y
    devuelve la cobertura."""
    import heapq
    rho = [math.inf] * inst.n
    cola = []
    for i in bases:
        rho[i] = 0.0
        heapq.heappush(cola, (0.0, i))
    while cola:
        d, u = heapq.heappop(cola)
        if d > rho[u]:
            continue
        for v in inst.vecinos(u):
            nd = d + inst.dist[(v, u)]
            if nd < rho[v] - TOL:
                rho[v] = nd
                heapq.heappush(cola, (nd, v))
    z = {e: rho[e[0]] + inst.dist[e] + rho[e[1]] <= inst.tau + TOL for e in inst.arcos}
    psi = [all(z[e] for e in inst.arcos_camino(p)) for p in range(len(inst.caminos))]
    zonas = [k for k, lista in enumerate(inst.caminos_zona)
             if inst.poblacion[k] > 0 and any(psi[p] for p in lista)]
    return dict(cobertura=sum(inst.poblacion[k] for k in zonas), zonas=zonas, rho=rho)


def fuerza_bruta(inst: Instancia, max_bases: int | None = None) -> dict:
    """Óptimo lexicográfico por enumeración de todos los subconjuntos de bases
    (solo viable con pocos aeropuertos)."""
    max_bases = inst.n if max_bases is None else max_bases
    mejor = (-1.0, math.inf, ())
    for r in range(0, max_bases + 1):
        for S in itertools.combinations(range(inst.n), r):
            cob = evaluar_bases(inst, set(S))["cobertura"]
            if cob > mejor[0] + TOL or (abs(cob - mejor[0]) <= TOL and r < mejor[1]):
                mejor = (cob, r, S)
    return dict(cobertura=mejor[0], n_bases=mejor[1], bases=list(mejor[2]))


# ---------------------------------------------------------------------------
# 8. Serialización para la interfaz web
# ---------------------------------------------------------------------------
def instancia_a_dict(inst: Instancia) -> dict:
    return dict(
        nombres=inst.nombres, coords=inst.coords, tau=inst.tau, destino=inst.destino,
        zonas=inst.zonas, poblacion=inst.poblacion,
        arcos=[[i, j] for (i, j) in inst.arcos],
        caminos=[list(p) for p in inst.caminos],
        caminos_zona=inst.caminos_zona, meta=inst.meta,
        n_arcos=len(inst.arcos), n_caminos=len(inst.caminos),
        n_zonas=len(inst.zonas), poblacion_total=sum(inst.poblacion),
        poblacion_alcanzable=sum(p for p, l in zip(inst.poblacion, inst.caminos_zona) if l),
    )


# ---------------------------------------------------------------------------
# Validación desde la terminal
# ---------------------------------------------------------------------------
def _validar() -> None:
    print("=" * 70)
    print("1) Ejemplo A-B-C del informe 2")
    print("=" * 70)
    for tau, b in [(120, 1), (110, 1), (110, 2)]:
        inst = instancia_abc(tau)
        r = resolver_lexicografico(inst, max_bases=b)
        bases = [inst.nombres[i] for i in r["bases"]]
        print(f"tau = {tau} km, máx. {b} base(s): cobertura = {r['cobertura']:.0f} hab., "
              f"bases = {bases}, rho = {r['rho']}")

    print()
    print("=" * 70)
    print("2) MILP frente a enumeración exhaustiva en instancias pequeñas")
    print("=" * 70)
    for semilla in range(1, 6):
        inst = generar_instancia(n_aeropuertos=10, malla=6, tau=300, semilla=semilla)
        milp = resolver_lexicografico(inst)
        fb = fuerza_bruta(inst)
        ok = abs(milp["cobertura"] - fb["cobertura"]) <= TOL and milp["n_bases"] == fb["n_bases"]
        print(f"semilla {semilla}: MILP ({milp['cobertura']:.0f}, {milp['n_bases']} bases) | "
              f"enumeración ({fb['cobertura']:.0f}, {fb['n_bases']} bases) -> "
              f"{'coinciden' if ok else 'NO COINCIDEN'}")

    print()
    print("=" * 70)
    print("3) Instancia mediana: B&C lexicográfico frente a Kernel Search")
    print("=" * 70)
    inst = generar_instancia(n_aeropuertos=30, malla=10, tau=400, semilla=7)
    print(f"|N| = {inst.n}, |E| = {len(inst.arcos)}, |P| = {len(inst.caminos)}, "
          f"|K| = {len(inst.zonas)}")
    bc = resolver_lexicografico(inst)
    ks = kernel_search(inst)
    for r in (bc, ks):
        print(f"{r['metodo']:<22} cobertura = {r['cobertura']:>9.0f}  bases = {r['n_bases']:>2}  "
              f"tiempo = {r['tiempo_s']:.2f} s")


if __name__ == "__main__":
    _validar()
