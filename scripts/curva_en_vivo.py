"""Recalcula la curva de aprendizaje (Fig. 5 del artículo final) y la dibuja, para verificarla en vivo.

Usa la función `curva_drones` de src/drffr2/curva_aprendizaje.py con la misma semilla (42) y, en cada pliegue, el C que
eligió la validación anidada sin ver al dron excluido (reports/espectrograma_numpy/elecciones.csv), igual que
`python -m drffr2.curva_aprendizaje`; por eso el azar elige los mismos subconjuntos de drones que en la corrida del
artículo. Compara cada punto con reports/curva_aprendizaje/resumen.json y no escribe nada en reports/: la figura va a la
carpeta temporal del sistema o a la que indique --salida.

Necesita DRFFR2_CACHE con la caché redes_numpy (los 576 rasgos de MobileNetV3-Small por segmento; ver la sección
"Reproducir la curva de aprendizaje" del README).

Uso:  python scripts/curva_en_vivo.py                  # los 9 tamaños de la Fig. 5 (k = 3 a 19), unos 3 minutos
      python scripts/curva_en_vivo.py rapida           # solo k = 3 y k = 19, unos 10 segundos, sobre la curva publicada
      python scripts/curva_en_vivo.py --sin-ventana    # guarda la figura sin abrir la ventana
      python scripts/curva_en_vivo.py --salida CARPETA
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drffr2.config import cargar_config  # noqa: E402
from drffr2.curva_aprendizaje import RAIZ, TAMANOS, curva_drones, resumir  # noqa: E402
from drffr2.redes_preentrenadas import Datos  # noqa: E402

# fondo negro, texto blanco y gris; los dos colores de serie se validaron sobre negro
BG, TX, MUT, DIM = "#000000", "#FFFFFF", "#9A9A9A", "#3A3A3A"
AZUL, VIOLETA = "#29ABCA", "#A454D7"
ROTULADOS = (3, 5, 14, 19)          # los cuatro puntos que cita el artículo (sección V.D)


def coma(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def calcular(rapida):
    cfg = cargar_config(RAIZ / "configs/espectrograma_numpy.yaml")
    d = Datos(cfg)
    X = np.array(d.X("mobilenet_v3_small", "espectrograma_numpy", "global"))
    elegido = pd.read_csv(RAIZ / cfg["reportes"] / "elecciones.csv").set_index("unidad_fuera")["hiper"].to_dict()
    tipo_de = d.seg.groupby("unidad")["modelo"].first().to_dict()        # tipo de dron de cada unidad
    tamanos = (3, 19) if rapida else TAMANOS
    drones = curva_drones(X, d.y, d.unidad, d.archivo, elegido, tipo_de, tamanos=tamanos,
                          repeticiones=30, semilla=cfg["semilla"])
    return resumir(drones, "drones")


def leer_articulo():
    return json.loads((RAIZ / "reports/curva_aprendizaje/resumen.json").read_text(encoding="utf-8"))["drones"]


def comparar(vivo, articulo):
    por_k = {f["drones"]: f for f in articulo}
    print("\n  k   recalculado   artículo (Fig. 5)")
    dif = 0.0
    for f in vivo:
        a = por_k[f["drones"]]["val_exactitud_captura"]
        dif = max(dif, abs(f["val_exactitud_captura"] - a))
        print(f" {f['drones']:>2}   {coma(f['val_exactitud_captura']):>7} %     {coma(a)} %")
    return dif


def columna(filas, clave):
    return [f[clave] for f in filas]


def fuente(plt):
    from matplotlib import font_manager

    lm = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "MiKTeX" / "fonts" / "opentype" / "public" / "lm"
    if (lm / "lmroman10-regular.otf").exists():
        font_manager.fontManager.addfont(str(lm / "lmroman10-regular.otf"))
        plt.rcParams["font.family"] = ["Latin Modern Roman", "DejaVu Serif"]
    else:
        plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif"]


def dibujar(vivo, articulo, dif, segundos, rapida, salida, ventana):
    import matplotlib
    if not ventana:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fuente(plt)
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
    ax = fig.add_axes([0.075, 0.2, 0.885, 0.555], facecolor=BG)
    k, val = columna(vivo, "drones"), columna(vivo, "val_exactitud_captura")

    if rapida:      # la curva publicada de fondo y los dos puntos recalculados encima
        ka = columna(articulo, "drones")
        ax.fill_between(ka, columna(articulo, "val_exactitud_captura_p5"), columna(articulo, "val_exactitud_captura_p95"),
                        color=MUT, alpha=0.12, lw=0)
        ax.plot(ka, columna(articulo, "val_exactitud_captura"), color=MUT, lw=1.5, ls=(0, (4, 3)),
                label="Fig. 5 del artículo (con su banda P5–P95)")
        ax.plot(k, columna(vivo, "ent_exactitud_captura"), color=VIOLETA, lw=0, marker="^", ms=12, mec=BG, mew=2,
                label="Entrenamiento, recalculado ahora")
        ax.plot(k, val, color=AZUL, lw=0, marker="o", ms=16, mec=BG, mew=2.5, label="Dron no visto, recalculado ahora")
        titulo = "Curva de aprendizaje: dos puntos recalculados en vivo"
    else:
        ax.fill_between(k, columna(vivo, "val_exactitud_captura_p5"), columna(vivo, "val_exactitud_captura_p95"),
                        color=AZUL, alpha=0.2, lw=0, label="Dron no visto: banda P5–P95 de las 30 repeticiones")
        ax.plot(k, columna(vivo, "ent_exactitud_captura"), color=VIOLETA, lw=2, ls=(0, (4, 3)), marker="^", ms=10,
                mec=BG, mew=2, label="Entrenamiento")
        ax.plot(k, val, color=AZUL, lw=2.5, marker="o", ms=11, mec=BG, mew=2, label="Dron no visto, por captura")
        titulo = "Curva de aprendizaje recalculada en vivo"
    for x, v in zip(k, val):
        if x in ROTULADOS:
            ax.annotate(f"{coma(v)} %", (x, v), xytext=(0, -32), textcoords="offset points", ha="center",
                        color=TX, fontsize=19)
    ax.annotate("Entrenamiento: 100 % con cualquier k", (19, 100), xytext=(0, 14), textcoords="offset points",
                ha="right", color=MUT, fontsize=15)

    ax.set_xlim(2.2, 19.8)
    ax.set_ylim(80, 102.5)
    ax.set_xticks(TAMANOS)
    ax.set_yticks((80, 85, 90, 95, 100), labels=[f"{y} %" for y in (80, 85, 90, 95, 100)])
    ax.yaxis.grid(True, color="#1C1C1C", lw=1)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(DIM)
    ax.tick_params(colors=MUT, labelsize=15, length=0, pad=8)
    ax.set_xlabel("Drones de entrenamiento (k)", color=TX, fontsize=17, labelpad=8)
    ax.set_ylabel("Exactitud por captura", color=TX, fontsize=17, labelpad=10)
    ley = ax.legend(loc="lower right", frameon=False, fontsize=15, labelcolor=TX)
    for h in ley.legend_handles:
        h.set_alpha(None)

    fig.text(0.075, 0.915, titulo, color=TX, fontsize=32)
    fig.text(0.075, 0.862, "MobileNetV3-Small congelada + regresión logística  ·  en cada pliegue se prueba con un dron "
                           "que no participó en el entrenamiento", color=MUT, fontsize=15)
    fig.text(0.075, 0.826, "30 repeticiones por k  ·  semilla 42  ·  el C de cada pliegue lo eligió la validación anidada",
             color=MUT, fontsize=15)
    tamanos = "los 2 tamaños" if rapida else f"los {len(k)} tamaños"
    if dif < 0.05:
        veredicto = f"Coincide con la Fig. 5 del artículo en {tamanos} (diferencia máxima: {coma(dif, 2)} puntos)"
    else:
        veredicto = f"Diferencia máxima con la Fig. 5 del artículo: {coma(dif, 2)} puntos"
    fig.text(0.075, 0.068, veredicto, color=TX, fontsize=17)
    fig.text(0.075, 0.03, "Código: github.com/DTL-DA/drffr2-green  ·  etiqueta articulo-final  ·  "
                          f"src/drffr2/curva_aprendizaje.py  ·  tiempo de cálculo: {segundos:.0f} s",
             color=MUT, fontsize=14)
    salida.mkdir(parents=True, exist_ok=True)
    ruta = salida / ("curva_en_vivo_rapida.png" if rapida else "curva_en_vivo.png")
    fig.savefig(ruta, facecolor=BG)
    print(f"\nFigura: {ruta}")
    if ventana:
        plt.show()


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Recalcula y dibuja la curva de aprendizaje (Fig. 5)")
    ap.add_argument("modo", nargs="?", choices=["completa", "rapida"], default="completa")
    ap.add_argument("--sin-ventana", action="store_true", help="guarda la figura sin abrir la ventana")
    ap.add_argument("--salida", type=Path, default=Path(tempfile.gettempdir()), help="carpeta de la figura")
    a = ap.parse_args(argv)
    rapida = a.modo == "rapida"
    print("Recalculando con src/drffr2/curva_aprendizaje.py...\n")
    inicio = time.time()
    vivo = calcular(rapida)
    segundos = time.time() - inicio
    articulo = leer_articulo()
    dif = comparar(vivo, articulo)
    print(f"Tiempo de cálculo: {segundos:.0f} s")
    dibujar(vivo, articulo, dif, segundos, rapida, a.salida, not a.sin_ventana)


if __name__ == "__main__":
    main()
