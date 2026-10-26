"""Comparaciones múltiples sobre las predicciones de la Tabla II (sección V.B del paper), sin volver a entrenar.

Sigue a Demšar (2006): una prueba de Friedman sobre la exactitud por dron decide si los nueve modelos difieren (sin la
clase mayoritaria) y, después, MobileNetV3-Small + regresión logística se compara con cada rival con la prueba de
signos por dron, con los valores p ajustados por Holm. El tamaño del efecto es la diferencia de exactitud por captura
con su IC del 95 % por bootstrap de drones. La familia de H1 son sus dos pruebas por dron: frente a Random Forest
(el mejor clasificador de rasgos escalares) y frente a la misma red con pesos aleatorios (control de la representación).

Es un análisis posterior a los registros: usa las mismas predicciones fuera de pliegue y no cambia ninguna.

Uso:  python -m drffr2.comparaciones_multiples
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2.comparacion_clasificadores import NOMBRES
from drffr2.control_representacion import signos_por_dron
from drffr2.referencia_swinney import mcnemar_exacta

RAIZ = Path(__file__).resolve().parents[2]
PROPUESTO = "mobilenet_logistica"
MEJOR_ESCALAR = "random_forest"


def holm(p) -> np.ndarray:
    """Valores p ajustados por el método de Holm (escalonado hacia abajo, con la monotonía impuesta)."""
    p = np.asarray(p, float)
    orden = np.argsort(p)
    m = len(p)
    ajustados = np.empty(m)
    acumulado = 0.0
    for k, i in enumerate(orden):
        acumulado = max(acumulado, (m - k) * p[i])
        ajustados[i] = min(1.0, acumulado)
    return ajustados


def aciertos(tabla, clases) -> pd.DataFrame:
    """Una columna booleana por modelo: si la decisión por captura (máxima probabilidad) es la clase real."""
    modelos = [c[:-3] for c in tabla.columns if c.endswith("_p0") and not c.startswith("dummy")]
    return pd.DataFrame({m: np.asarray(clases)[tabla[[f"{m}_p{k}" for k in range(len(clases))]].to_numpy().argmax(1)]
                         == tabla["real"].to_numpy() for m in modelos})


def diferencia_bootstrap(a, b, grupos, B=1000, semilla=42) -> tuple:
    """Diferencia de exactitud por captura (a - b) en puntos y su IC del 95 % remuestreando drones completos."""
    rng = np.random.default_rng(semilla)
    d = pd.DataFrame({"a": a, "b": b, "g": grupos}).groupby("g").agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    reps = []
    for _ in range(B):
        s = d.iloc[rng.integers(0, len(d), len(d))]
        reps.append(100 * (s.a.sum() - s.b.sum()) / s.n.sum())
    return 100 * (d.a.sum() - d.b.sum()) / d.n.sum(), np.percentile(reps, [2.5, 97.5])


def comparar(tabla, clases, control_signos_p, B=1000, semilla=42) -> dict:
    from scipy.stats import friedmanchisquare

    A = aciertos(tabla, clases)
    g = tabla["unidad"].to_numpy()
    por_dron = A.groupby(g).mean()
    chi2, p_friedman = friedmanchisquare(*[por_dron[m] for m in por_dron.columns])
    rivales = [m for m in A.columns if m != PROPUESTO]
    filas = []
    for r in rivales:
        dif, ic = diferencia_bootstrap(A[PROPUESTO], A[r], g, B, semilla)
        filas.append({"rival": r, "nombre": NOMBRES[r], "diferencia_puntos": dif, "IC95": [float(ic[0]), float(ic[1])],
                      "mcnemar_capturas": mcnemar_exacta(A[PROPUESTO], A[r]),
                      "signos_por_dron": signos_por_dron(A[PROPUESTO], A[r], g)})
    for f, p in zip(filas, holm([f["signos_por_dron"]["p_valor"] for f in filas])):
        f["signos_por_dron"]["p_holm"] = float(p)
    p_rf = next(f["signos_por_dron"]["p_valor"] for f in filas if f["rival"] == MEJOR_ESCALAR)
    return {"modelos": list(A.columns), "drones": int(por_dron.shape[0]), "capturas": int(len(A)),
            "friedman": {"chi2": float(chi2), "gl": len(A.columns) - 1, "p_valor": float(p_friedman)},
            "propuesto_frente_a": filas,
            "familia_H1": {"pruebas": ["signos frente a Random Forest", "signos frente a pesos aleatorios (control)"],
                           "p_valor": [p_rf, control_signos_p], "p_holm": holm([p_rf, control_signos_p]).tolist()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Friedman y comparaciones contra el modelo propuesto con Holm")
    ap.add_argument("--reportes", default="reports/comparacion_clasificadores")
    ap.add_argument("--control", default="reports/control_representacion/resumen.json")
    a = ap.parse_args(argv)
    salida = RAIZ / a.reportes
    tabla = pd.read_csv(salida / "por_captura.csv")
    clases = json.loads((salida / "resumen.json").read_text(encoding="utf-8"))["clases"]
    control = json.loads((RAIZ / a.control).read_text(encoding="utf-8"))
    res = comparar(tabla, clases, control["frente_a_preentrenada"]["aleatoria"]["signos_por_dron"]["p_valor"])
    (salida / "comparaciones_multiples.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
    f = res["friedman"]
    print(f"Friedman: chi2 = {f['chi2']:.2f}, gl = {f['gl']}, p = {f['p_valor']:.2g}")
    for r in res["propuesto_frente_a"]:
        s = r["signos_por_dron"]
        print(f"  frente a {r['nombre']:40s} {r['diferencia_puntos']:+5.1f} pts [{r['IC95'][0]:5.1f}; "
              f"{r['IC95'][1]:5.1f}]  drones {s['drones_mejor_a']}-{s['drones_mejor_b']}  p = {s['p_valor']:.4f}  "
              f"Holm = {s['p_holm']:.4f}")
    print("Familia H1, Holm:", [round(p, 4) for p in res["familia_H1"]["p_holm"]])


if __name__ == "__main__":
    main()
