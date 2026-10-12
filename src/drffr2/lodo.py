"""Validación con un dron fuera (leave-one-drone-out) para medir cuánto del rendimiento es reconocer grabaciones.

Para cada dron d se comparan, sobre los MISMOS cortes de prueba de d:
- partición de los autores: el modelo se entrenó con cortes de las 8 grabaciones de cada estado, incluida la de d;
- un dron fuera: el modelo se entrena solo con los cortes de entrenamiento de los otros 7 drones.
Si el rendimiento cae mucho, la partición de los autores premia reconocer la grabación y no el estado de vuelo.
Equivale al modo `client_holdout` del código de los autores.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from drffr2 import n0
from drffr2.config import cargar_config, dir_cache


def lodo(dir_protocolo, tarea="estado", hiperparametros=None, semilla=42):
    h = hiperparametros or n0.CANDIDATOS["amplio"]
    X, y, particion, clases, _ = n0.cargar_tarea(dir_protocolo, tarea)
    dron = pd.read_csv(Path(dir_protocolo) / "manifiesto_cortes.csv")["modelo"].to_numpy()
    ent, pru = particion == "entrenamiento", particion == "prueba"
    t0 = time.perf_counter()
    todos = n0.entrenar(X[ent], y[ent], h, semilla)
    print(f"Modelo con los 8 drones (partición de los autores): {time.perf_counter() - t0:.0f} s", flush=True)
    filas = []
    for d in sorted(set(dron)):
        prueba_d = pru & (dron == d)
        t0 = time.perf_counter()
        sin_d = n0.entrenar(X[ent & (dron != d)], y[ent & (dron != d)], h, semilla)
        p_autores, p_fuera = todos.predict(X[prueba_d]), sin_d.predict(X[prueba_d])
        filas.append({"dron": d, "cortes_prueba": int(prueba_d.sum()),
                      "accuracy_particion_autores": float(accuracy_score(y[prueba_d], p_autores)),
                      "accuracy_dron_fuera": float(accuracy_score(y[prueba_d], p_fuera)),
                      "f1_particion_autores": float(f1_score(y[prueba_d], p_autores, average="macro")),
                      "f1_dron_fuera": float(f1_score(y[prueba_d], p_fuera, average="macro")),
                      "segundos": time.perf_counter() - t0})
        f = filas[-1]
        print(f"  {d:12s} autores {f['accuracy_particion_autores']:.3f} | dron fuera {f['accuracy_dron_fuera']:.3f} "
              f"| {f['segundos']:.0f} s", flush=True)
    tabla = pd.DataFrame(filas)
    resumen = {"tarea": tarea, "clases": len(clases), "azar": 1 / len(clases), "hiperparametros": h,
               "accuracy_media_particion_autores": float(tabla["accuracy_particion_autores"].mean()),
               "accuracy_media_dron_fuera": float(tabla["accuracy_dron_fuera"].mean()), "por_dron": filas}
    print(f"Media: partición de los autores {resumen['accuracy_media_particion_autores']:.3f} | dron fuera "
          f"{resumen['accuracy_media_dron_fuera']:.3f} | azar {resumen['azar']:.3f}", flush=True)
    return resumen


def main(argv=None):
    ap = argparse.ArgumentParser(description="N0 con un dron fuera frente a la partición de los autores")
    ap.add_argument("--tarea", choices=["estado", "modelo"], default="estado")
    ap.add_argument("--config", default="configs/protocolo_A.yaml")
    ap.add_argument("--reportes", default=None)
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    sub = cfg["cache"]["subcarpeta"]
    resumen = lodo(dir_cache() / sub, a.tarea, semilla=cfg["semilla"])
    destino = Path(a.reportes or f"reports/{sub}")
    destino.mkdir(parents=True, exist_ok=True)
    (destino / f"n0_{a.tarea}_dron_fuera.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")


if __name__ == "__main__":
    main()
