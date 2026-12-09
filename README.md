# EACN-REG · Simulación del modelo de bases de recarga para aviación eléctrica regional

Implementación en Python del modelo **EACN-REG** (*Electric Aircraft Charging Network for Regional Routes*) de:

> Kinene, A., Birolini, S., Cattaneo, M., & Andersson Granberg, T. (2023). Electric aircraft charging network design for regional routes: A novel mathematical formulation and kernel search heuristic. *European Journal of Operational Research, 309*(3), 1300–1315. https://doi.org/10.1016/j.ejor.2023.02.006

Proyecto Final de **Optimización en Redes** · Grado en Ingeniería Matemática · Universidad Alfonso X el Sabio
Álvaro Santamaría Antón · NP: 166623

**Web de la simulación:** https://eacn-reg-simulacion.vercel.app

---

## ¿Qué hace el modelo?

Dada una región con aeropuertos candidatos, zonas de población y un destino principal (una gran ciudad), el modelo decide **en qué aeropuertos instalar bases de recarga** para que el mayor número posible de habitantes pueda llegar al destino en avión eléctrico, usando **el menor número de bases**.

La clave es la autonomía: un tramo de vuelo solo se puede operar si una aeronave puede salir de una base, llegar al origen del tramo, volarlo y alcanzar otra base sin agotar la batería. Por eso la posición de las bases determina qué conexiones existen en toda la red.

## Contenido del repositorio

| Archivo | Para qué sirve |
|---|---|
| `eacn_reg.py` | **Núcleo del proyecto.** Contiene todo el modelo: generación de instancias, cálculo de caminos, formulación matemática (ecuaciones 1–24 del artículo), métodos de resolución (exacto, heurística Kernel Search y frente de Pareto) y un verificador independiente. Ejecutado directamente, lanza unas pruebas de validación. |
| `experimentos.py` | Reproduce los experimentos de la sección 4 del documento y genera sus figuras (PDF) y tablas (LaTeX) en la carpeta `salida/`. |
| `index.html` | Interfaz web: formulario de parámetros, mapa de la red resuelta, indicadores y frente de Pareto. |
| `app.py` | Aplicación web (WSGI) que conecta la interfaz con el modelo: sirve `index.html` y responde a los cálculos en `/api/solve`. Es lo que ejecuta Vercel. |
| `servidor_local.py` | Arranca la misma aplicación (`app.py`) en tu ordenador, sin necesidad de Vercel. |
| `pyproject.toml` | Dependencias de Python y punto de entrada para Vercel (`app:app`). |
| `vercel.json` | Configuración del despliegue en Vercel (tiempo máximo de ejecución de 60 s). |

---

## Opción 1 · Ver la simulación en la web

Abre **https://eacn-reg-simulacion.vercel.app**. No hace falta instalar nada.

### Pestaña «Instancia sintética»

Al abrir la página se resuelve la instancia por defecto.

1. Ajusta los parámetros en el panel izquierdo:
   - **Semilla**: cambia la instancia aleatoria (misma semilla = misma red). **Otra red** elige una al azar y la resuelve.
   - **Aeropuertos candidatos**, **malla de zonas**: tamaño de la instancia.
   - **Autonomía τ**: distancia máxima con una carga.
   - **Duración máxima** y **acceso máximo por carretera**: criterios para considerar razonable un itinerario.
   - **Cobertura medida en**: habitantes o número de zonas.
   - **Método**: exacto (ramificación y corte) o heurística Kernel Search.
   - **Máximo de bases**: límite opcional al número de bases (solo con el método exacto y el frente de Pareto). Vacío = sin límite.
2. Pulsa **Resolver**. El mapa muestra:
   - bases de recarga en **rojo** y destino en **negro**;
   - zonas cubiertas en **verde** (más intenso cuanto más pobladas);
   - en **azul**, los tramos de vuelo que usan los itinerarios disponibles.

   Al pasar el ratón por una zona se ve su itinerario más rápido hasta el destino y cuánto dura.
3. Pulsa **Calcular frente de Pareto** para ver cuánta población se cubre con 1, 2, 3… bases. Haz clic en un punto de la gráfica para ver esa solución en el mapa.
4. **Modo manual**: haz clic en cualquier aeropuerto del mapa para abrir o cerrar una base. La cobertura se recalcula al instante y se compara con la solución calculada.

> La web tiene un límite de 60 segundos por cálculo. Con los valores por defecto (20 aeropuertos) tarda unos segundos; con más de 30 aeropuertos puede no terminar a tiempo.

### Pestaña «Ejemplo A–B–C»

El ejemplo numérico del documento: tres aeropuertos en línea. Mueve la autonomía y el número de bases, o pulsa un aeropuerto para abrir o cerrar una base. Las barras muestran si cada tramo cumple ρ_i + d_ij + ρ_j ≤ τ.

---

## Opción 2 · Ejecutar en local

### Requisitos

- Python 3.10 o superior.
- Las librerías del proyecto:

```bash
pip install pulp==2.9.0 highspy matplotlib
```

> Importante: usa **PuLP 2.9.0**. Las versiones 4.x cambian la forma de usar la librería y el código no funciona con ellas.

### a) Pruebas de validación (terminal)

```bash
python eacn_reg.py
```

Resuelve el ejemplo A–B–C, compara el modelo con una enumeración exhaustiva en instancias pequeñas (deben coincidir siempre) y compara el método exacto con Kernel Search en una instancia mediana. Tarda 1–2 minutos.

### b) Interfaz web en local

```bash
python servidor_local.py
```

Se abre el navegador en http://localhost:8000 con la misma interfaz que en Vercel, pero sin límite de tiempo. Para pararlo: `Ctrl + C`.

### c) Experimentos del documento

```bash
python experimentos.py           # todos (unos 30–40 minutos)
python experimentos.py E1 E2     # solo algunos
```

| Experimento | Contenido |
|---|---|
| `E1` | Validación: ejemplo A–B–C y modelo frente a enumeración exhaustiva. |
| `E2` | Frentes de Pareto para la red actual y la completa. |
| `E3` | Mapas de la solución con 1, 2 y 4 bases (requiere haber ejecutado `E2`). |
| `E4` | Sensibilidad a la autonomía y al tiempo máximo de viaje. |
| `E5` | Método exacto frente a Kernel Search. |

Los resultados se guardan en `salida/figuras/`, `salida/tablas/` y en archivos `.json` dentro de `salida/`.

### d) Usar el modelo desde tu propio código

```python
import eacn_reg as E

inst = E.generar_instancia(n_aeropuertos=20, malla=8, tau=400, semilla=1)
sol = E.resolver_lexicografico(inst)
print(sol["cobertura"], sol["bases"], sol["estado"])

pareto = E.frente_pareto(inst)          # cobertura con 0, 1, 2... bases
ks = E.kernel_search(inst)              # heurística del artículo
```

---

## Despliegue propio en Vercel

1. Sube este repositorio a GitHub.
2. En https://vercel.com, *Add New → Project*, importa el repositorio y pulsa *Deploy*. No hay que configurar nada más: Vercel lee `pyproject.toml`, instala las dependencias y ejecuta la aplicación `app` de `app.py`.

## Tecnologías

Python · PuLP · HiGHS (solver de código abierto) · Matplotlib · HTML/JavaScript sin dependencias · Vercel.
