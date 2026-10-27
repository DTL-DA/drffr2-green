"""Figuras 1, 2 y 5 del paper IEEE, a ancho de columna (3,4 in), desde los reportes ya generados.

Los modelos se nombran por clasificador y representación (RL = regresión logística, GB = gradient boosting).

Uso:  python -m drffr2.figuras_paper          # escribe reports/figuras_paper/fig2_exactitud.png y fig5_frontera.png
      python -m drffr2.figuras_paper --fig1   # además fig1_modelo.png (necesita DRFFR2_CACHE con las imágenes)
"""
import argparse
import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
AZUL, NARANJA, AQUA, GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
TINTA, TINTA2, REJILLA = "#0b0b0b", "#52514e", "#e1e0d9"
ANCHO = 3.4

# Fig. 2: (etiqueta, reporte, clave del modelo, color)
FILAS_FIG2 = [("MobileNetV3-Small + RL (propuesto)", "reports/espectrograma_numpy/resumen.json", "procedimiento", AZUL),
              ("MobileNetV3-Large + RL", "reports/redes_preentrenadas/resumen.json", "mobilenet_v3_large_mejor", AZUL),
              ("VGG16 + kNN (referencia)", "reports/goat_anidado/resumen.json", "swinney", AQUA),
              ("Random Forest, 14 rasgos", "reports/comparacion_clasificadores/resumen.json", "random_forest", NARANJA),
              ("Gradient boosting, 14 rasgos (N0)", "reports/goat_anidado/resumen.json", "n0", NARANJA),
              ("Clase mayoritaria", "reports/goat_anidado/resumen.json", "dummy", GRIS)]

# Fig. 5: (nombre en reports/costo/tabla_costo.csv, unidad de decisión) -> (etiqueta, desplazamiento en puntos)
ETIQUETAS_FIG5 = {("MobileNetV3-Small (NumPy)", "segmento 80 ms"): ("Small, NumPy (80 ms)", (4, -9)),
                  ("MobileNetV3-Small (NumPy)", "captura"): ("Small, NumPy (1,4 s)", (-4, 5)),
                  ("VGG16 + kNN (Swinney)", "captura"): ("VGG16 (1,4 s)", (0, -10)),
                  ("N0 (14 rasgos)", "captura"): ("GB, 14 rasgos (N0)", (4, -8)),
                  ("MobileNetV3-Small", "captura"): ("Small, Matplotlib (1,4 s)", (0, 6)),
                  ("MobileNetV3-Small", "segmento 80 ms"): ("Small, Matplotlib (80 ms)", (0, 5)),
                  ("MobileNetV3-Large", "captura"): ("Large (1,4 s)", (-4, -10)),
                  ("MobileNetV3-Large", "segmento 80 ms"): ("Large (80 ms)", (4, -8))}
FUERA_FIG5 = {"3 rasgos (GOAT v2)"}   # el paper ya no usa GOAT: sus rasgos escalares son los de la Tabla II


def leer(ruta) -> dict:
    return json.loads((RAIZ / ruta).read_text(encoding="utf-8"))


def estilo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.edgecolor": TINTA2,
                         "axes.labelcolor": TINTA, "xtick.color": TINTA2, "ytick.color": TINTA2,
                         "axes.linewidth": 0.6, "savefig.dpi": 300})
    return plt


def limpiar(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=REJILLA, linewidth=0.5)
    ax.set_axisbelow(True)


def fig2_exactitud(ruta):
    """Exactitud por captura con IC 95 % por drones en la validación anidada (20 drones, 113 capturas)."""
    plt = estilo()
    fig, ax = plt.subplots(figsize=(ANCHO, 2.05))
    for i, (nombre, reporte, clave, color) in enumerate(FILAS_FIG2):
        m = leer(reporte)["modelos"][clave]
        lo, hi = m["accuracy_IC95"]
        ax.plot([100 * lo, 100 * hi], [i, i], color=color, linewidth=1.6, solid_capstyle="round")
        ax.scatter(100 * m["accuracy"], i, color=color, s=22, zorder=3, edgecolor="white", linewidth=1)
        ax.annotate(f"{100 * m['accuracy']:.1f}".replace(".", ","), (100 * m["accuracy"], i), xytext=(0, 4.5),
                    textcoords="offset points", ha="center", fontsize=7, color=TINTA2)
    ax.axvline(100 / 3, color="#c3c2b7", linestyle="--", linewidth=0.7)
    ax.text(100 / 3 + 1.2, -0.45, "azar (33,3 %)", fontsize=7, color=GRIS, va="center")
    ax.set_yticks(range(len(FILAS_FIG2)), [f[0] for f in FILAS_FIG2])
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_xlabel("Exactitud por captura con drones no vistos (%)")
    limpiar(ax)
    ax.grid(axis="y", visible=False)
    fig.savefig(ruta, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig5_frontera(ruta):
    """Frontera exactitud-costo con 1 hilo en el portátil: círculos deciden con 80 ms, cuadrados con la captura."""
    plt = estilo()
    t = pd.read_csv(RAIZ / "reports/costo/tabla_costo.csv")
    t = t[(t["hilos"] == 1) & ((t["unidad_decision"] == "captura") | t["exactitud"].notna())]
    t = t[~t["nombre"].isin(FUERA_FIG5)]
    color = lambda n: AQUA if "VGG16" in n else (NARANJA if "rasgos" in n else AZUL)
    fig, ax = plt.subplots(figsize=(ANCHO, 2.5))
    for _, r in t.iterrows():
        n, u, ms, ex = r["nombre"], r["unidad_decision"], r["ms_decision"], 100 * r["exactitud"]
        ax.scatter(ms, ex, marker="o" if u != "captura" else "s", s=18, color=color(n), edgecolor="white",
                   linewidth=0.8, zorder=3)
        if (n, u) in ETIQUETAS_FIG5:
            texto, d = ETIQUETAS_FIG5[(n, u)]
            ax.annotate(texto, (ms, ex), xytext=d, textcoords="offset points", fontsize=6.3, color=TINTA2,
                        ha="right" if d[0] < 0 else ("center" if d[0] == 0 else "left"))
    ax.set_xscale("log")
    ax.set_xlim(90, 80000)
    ax.set_ylim(74, 101.5)
    ax.set_xlabel("Tiempo por decisión (ms, 1 hilo, escala logarítmica)")
    ax.set_ylabel("Exactitud con drones no vistos (%)")
    ax.scatter([], [], marker="o", color=GRIS, s=14, label="decide con 80 ms")
    ax.scatter([], [], marker="s", color=GRIS, s=14, label="decide con la captura")
    ax.legend(frameon=False, fontsize=6.5, loc="center right")
    limpiar(ax)
    fig.savefig(ruta, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig1_modelo(ruta, esquema, imagenes):
    """Esquema del modelo (diagrama manual, `esquema`) y debajo el espectrograma de 80 ms del primer segmento de una
    captura de cada modelo, tal como entra a la red (imágenes de drffr2.espectrograma_rapido en `imagenes`)."""
    import io

    import numpy as np
    from PIL import Image

    plt = estilo()
    fig, ejes = plt.subplots(1, 3, figsize=(ANCHO, 1.45))
    for ax, modelo in zip(ejes, ("mavicAir2", "mavicAir2s", "mini4PRO")):
        archivo = sorted(Path(imagenes).glob(f"{modelo}_1_hover_*.npz"))[0]
        ax.imshow(np.load(archivo)["espectrograma_numpy"][0], extent=(0, 80, 0, 50), aspect="auto")
        ax.set_title(modelo, fontsize=7, color=TINTA, pad=3)
        ax.set_xlabel("Tiempo (ms)", fontsize=6.5)
        ax.tick_params(labelsize=6, length=2)
    ejes[0].set_ylabel("Frecuencia (MHz)", fontsize=6.5)
    for ax in ejes[1:]:
        ax.set_yticklabels([])
    buf = io.BytesIO()
    fig.savefig(buf, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    arriba = Image.open(esquema).convert("RGB")
    abajo = Image.open(buf).convert("RGB")
    abajo = abajo.resize((arriba.width, round(abajo.height * arriba.width / abajo.width)), Image.LANCZOS)
    hoja = Image.new("RGB", (arriba.width, arriba.height + 12 + abajo.height), "white")
    hoja.paste(arriba, (0, 0))
    hoja.paste(abajo, (0, arriba.height + 12))
    hoja.save(ruta)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Figuras 1, 2 y 5 del paper desde los reportes")
    ap.add_argument("--salida", default="reports/figuras_paper")
    ap.add_argument("--fig1", action="store_true", help="también la Fig. 1 (necesita DRFFR2_CACHE)")
    a = ap.parse_args(argv)
    salida = RAIZ / a.salida
    salida.mkdir(parents=True, exist_ok=True)
    fig2_exactitud(salida / "fig2_exactitud.png")
    fig5_frontera(salida / "fig5_frontera.png")
    if a.fig1:
        from drffr2.config import dir_cache

        fig1_modelo(salida / "fig1_modelo.png", salida / "fig1_esquema.png", dir_cache() / "referencia_numpy" / "imagenes")
    print(f"Figuras en {salida}")


if __name__ == "__main__":
    main()
