"""Rasgos de todas las ventanas de la caché del protocolo A, alineados con `manifiesto_cortes.csv`.

Cada fila de `rasgos.npy` corresponde a la misma fila del manifiesto. Columnas: los 13 rasgos de
`drffr2.rasgos.NOMBRES_RASGOS` y, al final, `potencia_dB` (solo para la tarea de estado de vuelo).
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2.config import cargar_config, dir_cache
from drffr2.rasgos import NOMBRES_RASGOS, potencia_dB, rasgos_en_lotes

NOMBRES_COLUMNAS = NOMBRES_RASGOS + ["potencia_dB"]


def _procesar_shard(tarea):
    entrada, salida = tarea
    salida = Path(salida)
    if salida.exists():
        return Path(entrada).stem, 0.0, True
    t0 = time.perf_counter()
    ventanas = np.load(entrada)
    filas = np.column_stack([rasgos_en_lotes(ventanas, lote=250), potencia_dB(ventanas)]).astype(np.float32)
    temporal = salida.with_name(salida.stem + ".tmp.npy")
    np.save(temporal, filas)
    os.replace(temporal, salida)
    return Path(entrada).stem, time.perf_counter() - t0, False


def extraer_rasgos(dir_protocolo, procesos=4) -> np.ndarray:
    """Calcula los rasgos de cada .npy de la caché (con reanudación) y guarda `rasgos.npy` alineado con el manifiesto."""
    dir_protocolo = Path(dir_protocolo)
    manifiesto = pd.read_csv(dir_protocolo / "manifiesto_cortes.csv")
    carpeta = dir_protocolo / "rasgos"
    carpeta.mkdir(exist_ok=True)
    archivos = list(manifiesto["archivo"].drop_duplicates())
    tareas = [(str(dir_protocolo / f"{Path(a).stem}.npy"), str(carpeta / f"{Path(a).stem}.npy")) for a in archivos]
    t0, hechos = time.perf_counter(), 0
    with ProcessPoolExecutor(max_workers=procesos) as ejecutor:
        for futuro in as_completed([ejecutor.submit(_procesar_shard, t) for t in tareas]):
            nombre, segundos, omitido = futuro.result()
            hechos += 1
            if hechos % 10 == 0 or hechos == len(tareas):
                print(f"[{hechos}/{len(tareas)}] {nombre} | transcurrido {(time.perf_counter() - t0) / 60:.1f} min",
                      flush=True)
    # El manifiesto agrupa de forma contigua las filas de cada archivo, en el mismo orden que su .npy
    cuantas = manifiesto.groupby("archivo", sort=False).size()
    partes = []
    for a in archivos:
        r = np.load(carpeta / f"{Path(a).stem}.npy")
        assert len(r) == cuantas[a], f"{a}: {len(r)} filas de rasgos y {cuantas[a]} en el manifiesto"
        partes.append(r)
    todos = np.concatenate(partes)
    assert len(todos) == len(manifiesto)
    np.save(dir_protocolo / "rasgos.npy", todos)
    (dir_protocolo / "rasgos_columnas.json").write_text(json.dumps(NOMBRES_COLUMNAS), encoding="utf-8")
    return todos


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rasgos de las ventanas de la caché del protocolo A")
    ap.add_argument("--config", default="configs/protocolo_A.yaml")
    ap.add_argument("--procesos", type=int, default=4)
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    destino = dir_cache() / cfg["cache"]["subcarpeta"]
    todos = extraer_rasgos(destino, procesos=a.procesos)
    print(f"Listo: {todos.shape} en {destino / 'rasgos.npy'}", flush=True)


if __name__ == "__main__":
    main()
