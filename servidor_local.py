"""
servidor_local.py
=================

Sirve la interfaz web y la API en http://localhost:8000 sin necesidad de
Vercel, reutilizando exactamente el mismo código que la función serverless.

    python servidor_local.py
"""

import json
import os
import sys
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(RAIZ, "api"))
from solve import _json_ready, procesar  # noqa: E402


class Manejador(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=RAIZ, **kwargs)

    def do_POST(self):
        if self.path.rstrip("/") != "/api/solve":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length", 0))
        try:
            cuerpo, codigo = procesar(json.loads(self.rfile.read(n) or b"{}")), 200
        except Exception as exc:
            cuerpo, codigo = {"error": f"{type(exc).__name__}: {exc}"}, 500
        datos = json.dumps(_json_ready(cuerpo)).encode()
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(datos)))
        self.end_headers()
        self.wfile.write(datos)


if __name__ == "__main__":
    puerto = 8000
    print(f"EACN-REG en http://localhost:{puerto}  (Ctrl+C para salir)")
    webbrowser.open(f"http://localhost:{puerto}")
    HTTPServer(("localhost", puerto), Manejador).serve_forever()
