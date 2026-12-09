"""
api/solve.py
============

Función serverless (Vercel, runtime de Python) que expone el modelo EACN-REG
a la interfaz web. Recibe un JSON por POST y devuelve la instancia generada
y la solución.

Acciones:
    "resolver"  resuelve una instancia sintética (lexicográfico o Kernel Search)
    "pareto"    calcula el frente de Pareto cobertura-número de bases
    "abc"       resuelve el ejemplo A-B-C del informe 2
"""

from __future__ import annotations

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import eacn_reg as E  # noqa: E402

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


def _json_ready(obj):
    """Convierte las claves de diccionarios y tuplas a tipos JSON."""
    if isinstance(obj, dict):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    return obj


class handler(BaseHTTPRequestHandler):
    def _enviar(self, codigo: int, cuerpo: dict) -> None:
        datos = json.dumps(_json_ready(cuerpo)).encode()
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(datos)))
        self.end_headers()
        self.wfile.write(datos)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            p = json.loads(self.rfile.read(n) or b"{}")
            self._enviar(200, procesar(p))
        except Exception as exc:  # devuelve el error a la interfaz
            self._enviar(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_GET(self):
        self._enviar(200, {"estado": "ok", "uso": "POST con un JSON de parámetros"})
