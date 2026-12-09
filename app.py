"""
app.py
======

Aplicación web (WSGI, sin dependencias externas) que conecta la interfaz
``index.html`` con el modelo EACN-REG de ``eacn_reg.py``.

- ``GET /``           devuelve la interfaz web.
- ``POST /api/solve`` recibe un JSON con los parámetros y devuelve la
                      instancia generada y su solución.

Vercel la detecta automáticamente (variable ``app``). En local se arranca con
``python servidor_local.py``.

Acciones de /api/solve:
    "resolver"  resuelve una instancia sintética (lexicográfico o Kernel Search)
    "pareto"    calcula el frente de Pareto cobertura-número de bases
    "abc"       resuelve el ejemplo A-B-C del documento
"""

from __future__ import annotations

import json
import os
import time

import eacn_reg as E

RAIZ = os.path.dirname(os.path.abspath(__file__))
LIMITES = dict(n_aeropuertos=(5, 35), malla=(4, 14), tau=(100, 900))
PRESUPUESTO_S = 50  # margen bajo el límite de 60 s de Vercel


def _acotar(nombre: str, valor):
    lo, hi = LIMITES[nombre]
    return max(lo, min(hi, valor))


def _instancia(p: dict) -> E.Instancia:
    inst = E.generar_instancia(
        n_aeropuertos=int(_acotar("n_aeropuertos", int(p.get("n_aeropuertos", 20)))),
        malla=int(_acotar("malla", int(p.get("malla", 8)))),
        tau=float(_acotar("tau", float(p.get("tau", 400)))),
        lado_km=float(p.get("lado_km", 600)),
        max_acceso_min=float(p.get("max_acceso_min", 90)),
        max_viaje_h=float(p["max_viaje_h"]) if p.get("max_viaje_h") not in (None, "", 0) else None,
        semilla=int(p.get("semilla", 1)),
    )
    if p.get("pesos") == "zonas":
        E.con_pesos_unitarios(inst)
    return inst


def procesar(p: dict) -> dict:
    """Ejecuta la acción pedida por la interfaz y devuelve un diccionario."""
    accion = p.get("accion", "resolver")
    t0 = time.perf_counter()

    if accion == "abc":
        inst = E.instancia_abc(float(p.get("tau", 120)))
        res = E.resolver_lexicografico(inst, max_bases=int(p.get("max_bases", 1)))
        return dict(instancia=E.instancia_a_dict(inst), solucion=res)

    inst = _instancia(p)
    max_b = p.get("max_bases")
    max_b = int(max_b) if max_b not in (None, "") else None

    if accion == "pareto":
        puntos = E.frente_pareto(inst, max_b=max_b, limite_s=8, presupuesto_s=PRESUPUESTO_S - 8)
        return dict(instancia=E.instancia_a_dict(inst), pareto=puntos,
                    tiempo_s=round(time.perf_counter() - t0, 2))

    if p.get("metodo") == "ks":
        res = E.kernel_search(inst, s=int(p.get("ks_s", 5)), b=int(p.get("ks_b", 10)),
                              it_max=int(p.get("ks_it", 3)), t_max=PRESUPUESTO_S - 5,
                              limite_sub_s=10)
    else:
        res = E.resolver_lexicografico(inst, max_bases=max_b, limite_s=PRESUPUESTO_S / 2)
    return dict(instancia=E.instancia_a_dict(inst), solucion=res)


def json_ready(obj):
    """Convierte claves de diccionarios y tuplas a tipos válidos en JSON."""
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    return obj


def app(environ, start_response):
    """Aplicación WSGI."""
    metodo = environ.get("REQUEST_METHOD", "GET")
    ruta = environ.get("PATH_INFO", "/").rstrip("/") or "/"

    if ruta == "/api/solve" and metodo == "POST":
        try:
            n = int(environ.get("CONTENT_LENGTH") or 0)
            p = json.loads(environ["wsgi.input"].read(n) or b"{}")
            cuerpo, estado = procesar(p), "200 OK"
        except Exception as exc:  # el error se muestra en la interfaz
            cuerpo, estado = {"error": f"{type(exc).__name__}: {exc}"}, "500 Internal Server Error"
        datos = json.dumps(json_ready(cuerpo)).encode()
        start_response(estado, [("Content-Type", "application/json; charset=utf-8"),
                                ("Content-Length", str(len(datos)))])
        return [datos]

    if ruta in ("/", "/index.html") and metodo == "GET":
        with open(os.path.join(RAIZ, "index.html"), "rb") as f:
            datos = f.read()
        start_response("200 OK", [("Content-Type", "text/html; charset=utf-8"),
                                  ("Content-Length", str(len(datos)))])
        return [datos]

    datos = b"No encontrado"
    start_response("404 Not Found", [("Content-Type", "text/plain; charset=utf-8"),
                                     ("Content-Length", str(len(datos)))])
    return [datos]
