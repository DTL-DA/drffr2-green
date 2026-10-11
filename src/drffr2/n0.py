"""N0: rasgos escalares y gradient boosting, para estado de vuelo (paridad con los autores) o modelo de dron.

La configuración se elige con la validación y la prueba se mira una sola vez, con la configuración elegida.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from drffr2.config import cargar_config, dir_cache
from drffr2.rasgos_cache import NOMBRES_COLUMNAS

# Configuración final de GOAT en el protocolo B, y dos más holgadas para tareas que pidan más capacidad
CANDIDATOS = {
    "goat_protocolo_B": dict(learning_rate=0.1, max_iter=200, max_leaf_nodes=7, min_samples_leaf=100,
                             l2_regularization=0.0, max_features=0.5),
    "medio": dict(learning_rate=0.1, max_iter=200, max_leaf_nodes=31, min_samples_leaf=20,
                  l2_regularization=0.0, max_features=1.0),
    "amplio": dict(learning_rate=0.1, max_iter=300, max_leaf_nodes=63, min_samples_leaf=20,
                   l2_regularization=0.0, max_features=1.0),
}


def cargar_tarea(dir_protocolo, tarea):
    """Devuelve X, y (códigos), partición, nombres de clases y de columnas. `modelo` excluye la potencia absoluta."""
    dir_protocolo = Path(dir_protocolo)
    manifiesto = pd.read_csv(dir_protocolo / "manifiesto_cortes.csv")
    X, columnas = np.load(dir_protocolo / "rasgos.npy"), list(NOMBRES_COLUMNAS)
    if tarea == "modelo":
        X, columnas = X[:, :-1], columnas[:-1]
    etiqueta = manifiesto["estado" if tarea == "estado" else "modelo"]
    clases = sorted(etiqueta.unique(), key=(lambda s: int(s[1:])) if tarea == "estado" else str)
    y = etiqueta.map({c: i for i, c in enumerate(clases)}).to_numpy()
    return X, y, manifiesto["particion"].to_numpy(), clases, columnas


def entrenar(X, y, hiperparametros, semilla=42):
    return HistGradientBoostingClassifier(**hiperparametros, early_stopping=False, random_state=semilla).fit(X, y)


def metricas(modelo, X, y, clases):
    pred = modelo.predict(X)
    recall = recall_score(y, pred, average=None, labels=range(len(clases)), zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "f1_macro": float(f1_score(y, pred, average="macro")),
            "recall_medio": float(recall.mean()), "recall_minimo": float(recall.min()),
            "recall_por_clase": {c: float(r) for c, r in zip(clases, recall)}}, pred


def correr(dir_protocolo, tarea, dir_reportes, semilla=42):
    X, y, particion, clases, columnas = cargar_tarea(dir_protocolo, tarea)
    ent, val, pru = (particion == p for p in ("entrenamiento", "validacion", "prueba"))
    print(f"Tarea: {tarea} | {len(clases)} clases | {X.shape[1]} rasgos | entrenamiento {ent.sum()}, "
          f"validación {val.sum()}, prueba {pru.sum()}", flush=True)
    resultados, modelos = {}, {}
    for nombre, h in CANDIDATOS.items():
        t0 = time.perf_counter()
        modelos[nombre] = entrenar(X[ent], y[ent], h, semilla)
        m_val, _ = metricas(modelos[nombre], X[val], y[val], clases)
        m_ent, _ = metricas(modelos[nombre], X[ent], y[ent], clases)
        resultados[nombre] = {"hiperparametros": h, "segundos_entrenamiento": time.perf_counter() - t0,
                              "validacion": {k: v for k, v in m_val.items() if k != "recall_por_clase"},
                              "accuracy_entrenamiento": m_ent["accuracy"]}
        print(f"  {nombre:18s} validación: acc {m_val['accuracy']:.4f}, F1 {m_val['f1_macro']:.4f} | "
              f"entrenamiento: acc {m_ent['accuracy']:.4f} | {resultados[nombre]['segundos_entrenamiento']:.0f} s",
              flush=True)
    mejor = max(resultados, key=lambda n: resultados[n]["validacion"]["f1_macro"])
    m_pru, pred = metricas(modelos[mejor], X[pru], y[pru], clases)
    print(f"Elegida por validación: {mejor}\nPRUEBA ({pru.sum()} ventanas): accuracy {m_pru['accuracy']:.4f}, "
          f"F1 macro {m_pru['f1_macro']:.4f}, recall medio {m_pru['recall_medio']:.4f}, "
          f"recall mínimo {m_pru['recall_minimo']:.4f}", flush=True)
    dir_reportes = Path(dir_reportes)
    dir_reportes.mkdir(parents=True, exist_ok=True)
    (dir_reportes / f"n0_{tarea}.json").write_text(json.dumps(
        {"tarea": tarea, "clases": clases, "columnas": columnas, "candidatos": resultados, "elegida": mejor,
         "prueba": m_pru}, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(confusion_matrix(y[pru], pred, normalize="true"), index=clases, columns=clases).round(4).to_csv(
        dir_reportes / f"n0_{tarea}_matriz_confusion.csv")
    carpeta_modelos = Path(dir_protocolo) / "modelos"
    carpeta_modelos.mkdir(exist_ok=True)
    joblib.dump(modelos[mejor], carpeta_modelos / f"n0_{tarea}.joblib")
    return mejor, m_pru


def main(argv=None):
    ap = argparse.ArgumentParser(description="Entrena y evalúa N0 sobre la caché de rasgos del protocolo A")
    ap.add_argument("--tarea", choices=["estado", "modelo"], default="estado")
    ap.add_argument("--config", default="configs/protocolo_A.yaml")
    ap.add_argument("--reportes", default=None, help="por defecto reports/<subcarpeta de la caché>")
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    correr(dir_cache() / cfg["cache"]["subcarpeta"], a.tarea, a.reportes or f"reports/{cfg['cache']['subcarpeta']}",
           semilla=cfg["semilla"])


if __name__ == "__main__":
    main()
