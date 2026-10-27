"""Diagnóstico de sobreajuste del modelo propuesto (sección V.D del paper), su matriz de confusión por captura (V.A) y
la redundancia de sus 576 rasgos, que justifica la regularización L2 (IV.C).

En cada uno de los 20 pliegues de la validación anidada se reentrena la regresión logística con el C que eligió el
procedimiento (reports/espectrograma_numpy/elecciones.csv), sobre los rasgos en caché de MobileNetV3-Small con el
espectrograma de NumPy, y se compara la exactitud de entrenamiento con la de fuera de pliegue, por segmento y por captura.
No cambia ninguna decisión: reproduce las predicciones de la validación anidada.

Uso:  python -m drffr2.sobreajuste      # necesita DRFFR2_CACHE con la caché redes_numpy
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2.referencia_swinney import proba_por_captura

RAIZ = Path(__file__).resolve().parents[2]


def por_captura(P, archivo, y) -> tuple:
    """Clase real y clase decidida por captura (promedio de log-probabilidades de sus segmentos)."""
    capturas, Pc = proba_por_captura(P, archivo)
    return np.array([y[archivo == a][0] for a in capturas]), Pc.argmax(1)


def diagnosticar(X, y, unidad, archivo, elegido, semilla=42) -> dict:
    """Exactitud de entrenamiento y fuera de pliegue en cada pliegue (un dron fuera) y matriz de confusión por captura."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pliegues, reales, decididas, aciertos_seg = [], [], [], []
    for h in sorted(elegido):
        tr, va = unidad != h, unidad == h
        m = make_pipeline(StandardScaler(), LogisticRegression(C=float(elegido[h]), max_iter=2000,
                                                               random_state=semilla)).fit(X[tr], y[tr])
        Ptr, Pva = m.predict_proba(X[tr]), m.predict_proba(X[va])
        yc_tr, pc_tr = por_captura(Ptr, archivo[tr], y[tr])
        yc, pc = por_captura(Pva, archivo[va], y[va])
        reales += list(yc)
        decididas += list(pc)
        aciertos_seg += list(Pva.argmax(1) == y[va])
        pliegues.append({"dron_fuera": h, "C": float(elegido[h]),
                         "entrenamiento_segmento": float((Ptr.argmax(1) == y[tr]).mean()),
                         "entrenamiento_captura": float((yc_tr == pc_tr).mean())})
    fuera_seg, fuera_cap = float(np.mean(aciertos_seg)), float(np.mean(np.array(reales) == np.array(decididas)))
    ent_seg = float(np.mean([p["entrenamiento_segmento"] for p in pliegues]))
    ent_cap = float(np.mean([p["entrenamiento_captura"] for p in pliegues]))
    return {"entrenamiento": {"segmento": ent_seg, "captura": ent_cap},
            "fuera_de_pliegue": {"segmento": fuera_seg, "captura": fuera_cap},
            "brecha_puntos": {"segmento": 100 * (ent_seg - fuera_seg), "captura": 100 * (ent_cap - fuera_cap)},
            "matriz_confusion_captura": confusion_matrix(reales, decididas).tolist(), "pliegues": pliegues}


def redundancia(X) -> dict:
    """Correlación entre los rasgos (estandarizados): media de |r| entre pares, % de pares con |r| > 0,8, componentes
    principales para el 90, 95 y 99 % de la varianza y número de condición de la covarianza."""
    X = np.asarray(X, dtype=float)
    X = X[:, X.std(0) > 1e-8]
    Z = (X - X.mean(0)) / X.std(0)
    r = np.abs(np.corrcoef(Z, rowvar=False)[np.triu_indices(Z.shape[1], 1)])
    valores = np.linalg.eigvalsh(np.cov(Z, rowvar=False))[::-1]
    acumulada = np.cumsum(valores) / valores.sum()
    return {"rasgos": int(Z.shape[1]), "correlacion_media_abs": float(r.mean()),
            "pares_r_mayor_0_8_pct": float(100 * (r > 0.8).mean()),
            "componentes": {str(q): int(np.searchsorted(acumulada, q / 100) + 1) for q in (90, 95, 99)},
            "numero_condicion": float(valores[0] / max(valores[-1], 1e-12))}


def main(argv=None):
    from drffr2.config import cargar_config
    from drffr2.redes_preentrenadas import Datos

    ap = argparse.ArgumentParser(description="Sobreajuste y matriz de confusión del modelo propuesto")
    ap.add_argument("--config", default="configs/espectrograma_numpy.yaml")
    a = ap.parse_args(argv)
    cfg = cargar_config(RAIZ / a.config)
    d = Datos(cfg)
    X = np.asarray(d.X("mobilenet_v3_small", "espectrograma_numpy", "global"))
    salida = RAIZ / cfg["reportes"]
    elegido = pd.read_csv(salida / "elecciones.csv").set_index("unidad_fuera")["hiper"].to_dict()
    res = {"clases": d.clases, **diagnosticar(X, d.y, d.unidad, d.archivo, elegido, cfg["semilla"]),
           "redundancia_rasgos": redundancia(X)}
    (salida / "sobreajuste.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    e, f = res["entrenamiento"], res["fuera_de_pliegue"]
    print(f"Entrenamiento: {100 * e['segmento']:.1f} % por segmento, {100 * e['captura']:.1f} % por captura")
    print(f"Fuera de pliegue: {100 * f['segmento']:.1f} % por segmento, {100 * f['captura']:.1f} % por captura")
    print("Matriz de confusión por captura (filas reales):", res["matriz_confusion_captura"])
    rd = res["redundancia_rasgos"]
    print(f"Rasgos: |r| medio {rd['correlacion_media_abs']:.2f}; componentes para el 95 %: {rd['componentes']['95']}; "
          f"número de condición {rd['numero_condicion']:.1e}")


if __name__ == "__main__":
    main()
