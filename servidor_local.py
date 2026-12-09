"""
servidor_local.py
=================

Arranca la interfaz web en http://localhost:8000 sin necesidad de Vercel,
usando exactamente la misma aplicación (``app.py``).

    python servidor_local.py
"""

import webbrowser
from socketserver import ThreadingMixIn
from wsgiref.simple_server import WSGIServer, make_server

from app import app


class ServidorConHilos(ThreadingMixIn, WSGIServer):
    daemon_threads = True


if __name__ == "__main__":
    puerto = 8000
    servidor = make_server("localhost", puerto, app, server_class=ServidorConHilos)
    print(f"EACN-REG en http://localhost:{puerto}  (Ctrl+C para salir)")
    webbrowser.open(f"http://localhost:{puerto}")
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
