"""Ingesta de DRFF-R2: listado de archivos, cortes del protocolo A y caché de ventanas I/Q.

El protocolo A reproduce la selección y la partición de cortes de `process.py` del código público de los
autores (500 cortes de 1 ms por archivo con semilla 42 y partición 60/20/20 con random_state 42), para poder
comparar sin correr su modelo. Del corte de 1 ms solo se guardan las primeras muestras (decisión de diseño).
"""
import argparse
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from drffr2.config import cargar_config, dir_cache, dir_datos

PATRON_DATASET1 = re.compile(
    r"^(?P<modelo>[A-Za-z0-9]+)_(?P<num>\d+)_(?P<fase>[A-Za-z]+)_(?P<estado>c\d+)_u(?P<u>\d+)_d(?P<dia>\d+)\.mat$")
PARTICIONES = ("entrenamiento", "validacion", "prueba")


def listar_dataset1(raiz) -> pd.DataFrame:
    """Lista los .mat de una carpeta con modelo, unidad física, fase de vuelo y estado (c1 a c26)."""
    filas = []
    for p in sorted(Path(raiz).glob("*.mat")):
        m = PATRON_DATASET1.match(p.name)
        if m is None:
            continue
        g = m.groupdict()
        filas.append({"archivo": p.name, "ruta": str(p), "modelo": g["modelo"],
                      "unidad": f"{g['modelo']}_{g['num']}", "fase": g["fase"], "estado": g["estado"]})
    return pd.DataFrame(filas)


def contar_muestras(ruta) -> int:
    with h5py.File(ruta, "r") as f:
        return int(f["RF0_I"].shape[0])


def indices_cortes_autores(n_muestras, muestras_por_corte=100_000, max_cortes=500, semilla_muestreo=42,
                           semilla_particion=42, prop_entrenamiento=0.6, prop_validacion=0.2):
    """Índices de corte (en unidades de corte dentro del archivo) de cada partición, como en process.py.

    Devuelve None si el archivo tiene menos de 5 cortes completos (los autores lo omiten).
    """
    total = n_muestras // muestras_por_corte
    if total < 5:
        return None
    if total > max_cortes:
        # Misma secuencia que np.random.seed(semilla); np.random.choice(...) de process.py, sin tocar el estado global
        muestreados = np.random.RandomState(semilla_muestreo).choice(total, max_cortes, replace=False)
    else:
        muestreados = np.arange(total)
    posiciones = np.arange(len(muestreados))
    pos_ent, resto = train_test_split(posiciones, test_size=1 - prop_entrenamiento, random_state=semilla_particion)
    pos_val, pos_pru = train_test_split(resto, test_size=1 - prop_validacion / (1 - prop_entrenamiento),
                                        random_state=semilla_particion)
    return {"entrenamiento": muestreados[pos_ent], "validacion": muestreados[pos_val], "prueba": muestreados[pos_pru]}


def construir_manifiesto(archivos: pd.DataFrame, n_muestras: dict, **parametros) -> pd.DataFrame:
    """Una fila por corte: archivo, estado, partición, índice de corte y muestra de inicio."""
    muestras_por_corte = parametros.get("muestras_por_corte", 100_000)
    trozos = []
    for f in archivos.itertuples(index=False):
        partes = indices_cortes_autores(n_muestras[f.archivo], **parametros)
        if partes is None:
            continue
        for particion in PARTICIONES:
            idx = partes[particion].astype(np.int64)
            trozos.append(pd.DataFrame({
                "archivo": f.archivo, "modelo": f.modelo, "unidad": f.unidad, "estado": f.estado,
                "particion": particion, "indice_corte": idx, "inicio_muestra": idx * muestras_por_corte}))
    return pd.concat(trozos, ignore_index=True)


def leer_ventanas(ruta, inicios, longitud=16384, dtype=np.float16) -> np.ndarray:
    """Lee las ventanas I/Q que empiezan en `inicios`; devuelve (n, 2, longitud) con el mismo orden de `inicios`."""
    inicios = np.asarray(inicios, dtype=np.int64)
    salida = np.empty((len(inicios), 2, longitud), dtype=dtype)
    with h5py.File(ruta, "r") as f:
        I, Q = f["RF0_I"], f["RF0_Q"]
        for j in np.argsort(inicios):      # lectura en orden de posición, por localidad de los bloques gzip
            s = int(inicios[j])
            salida[j, 0] = I[s:s + longitud, 0]
            salida[j, 1] = Q[s:s + longitud, 0]
    return salida


def seleccionar_rafaga(I, Q, longitud=16384, tam_bin=1024):
    """Detector de energía: inicio (en muestras, alineado a bloques) de la ventana de mayor energía dentro de un corte.

    Devuelve (desplazamiento, potencia de la ventana en dB, piso del corte en dB). El piso es el percentil 5 de la
    potencia en bloques de `tam_bin` muestras (las ventanas largas mezclan ráfaga y silencio y no sirven para estimarlo).
    """
    por_ventana = longitud // tam_bin
    n_bloques = len(I) // tam_bin
    I64, Q64 = I[:n_bloques * tam_bin].astype(np.float64), Q[:n_bloques * tam_bin].astype(np.float64)
    potencia = (I64 * I64 + Q64 * Q64).reshape(n_bloques, tam_bin).mean(axis=1)
    suma = np.convolve(potencia, np.ones(por_ventana), mode="valid")
    k = int(np.argmax(suma))
    return (k * tam_bin, 10 * np.log10(suma[k] / por_ventana + 1e-20),
            10 * np.log10(np.percentile(potencia, 5) + 1e-20))


def leer_ventanas_rafaga(ruta, inicios, muestras_corte=100_000, longitud=16384, tam_bin=1024, dtype=np.float16):
    """Lee cada corte completo y guarda su ventana de mayor energía. Devuelve (ventanas (n, 2, longitud), metadatos
    (n, 3): desplazamiento dentro del corte, potencia de la ventana en dB y piso del corte en dB)."""
    inicios = np.asarray(inicios, dtype=np.int64)
    salida = np.empty((len(inicios), 2, longitud), dtype=dtype)
    meta = np.empty((len(inicios), 3), dtype=np.float32)
    with h5py.File(ruta, "r") as f:
        I, Q = f["RF0_I"], f["RF0_Q"]
        for j in np.argsort(inicios):
            s = int(inicios[j])
            i, q = I[s:s + muestras_corte, 0], Q[s:s + muestras_corte, 0]
            d, pot, piso = seleccionar_rafaga(i, q, longitud, tam_bin)
            salida[j, 0], salida[j, 1] = i[d:d + longitud], q[d:d + longitud]
            meta[j] = (d, pot, piso)
    return salida, meta


def _procesar_archivo(tarea):
    ruta, archivo, inicios, longitud, destino, *resto = tarea
    seleccion = resto[0] if resto else None
    destino = Path(destino)
    destino_meta = destino.with_name(destino.stem + "_meta.npy")
    if destino.exists() and (seleccion is None or destino_meta.exists()):
        try:
            if np.load(destino, mmap_mode="r").shape == (len(inicios), 2, longitud):
                return archivo, 0.0, True
        except Exception:
            pass
    t0 = time.perf_counter()
    if seleccion is None:
        ventanas = leer_ventanas(ruta, inicios, longitud)
    else:
        ventanas, meta = leer_ventanas_rafaga(ruta, inicios, longitud=longitud, **seleccion)
        np.save(destino_meta, meta)
    temporal = destino.with_name(destino.stem + ".tmp.npy")
    np.save(temporal, ventanas)
    os.replace(temporal, destino)
    return archivo, time.perf_counter() - t0, False


def extraer_cache(manifiesto: pd.DataFrame, rutas: dict, dir_salida, longitud=16384, procesos=4, max_archivos=None,
                  seleccion=None):
    """Guarda un .npy por archivo (n, 2, longitud) en float16, en el orden del manifiesto; retoma lo ya hecho.

    Con `seleccion` (dict con `muestras_corte` y `tam_bin`) guarda la ventana de mayor energía de cada corte y agrega
    al manifiesto su desplazamiento, su potencia y el piso del corte. Sin ella, guarda las primeras muestras del corte.
    """
    dir_salida = Path(dir_salida)
    dir_salida.mkdir(parents=True, exist_ok=True)
    manifiesto.to_csv(dir_salida / "manifiesto_cortes.csv", index=False)
    tareas = [(rutas[a], a, g["inicio_muestra"].to_numpy(), longitud, str(dir_salida / f"{Path(a).stem}.npy"),
               seleccion) for a, g in manifiesto.groupby("archivo", sort=False)]
    if max_archivos:
        tareas = tareas[:max_archivos]
    t0, hechos = time.perf_counter(), 0
    if procesos <= 1:
        resultados = map(_procesar_archivo, tareas)
        ejecutor = None
    else:
        ejecutor = ProcessPoolExecutor(max_workers=procesos)
        resultados = (f.result() for f in as_completed([ejecutor.submit(_procesar_archivo, t) for t in tareas]))
    try:
        for archivo, segundos, omitido in resultados:
            hechos += 1
            transcurrido = time.perf_counter() - t0
            faltan = transcurrido / hechos * (len(tareas) - hechos)
            estado = "ya existía" if omitido else f"{segundos:.1f} s"
            print(f"[{hechos}/{len(tareas)}] {archivo} | {estado} | transcurrido {transcurrido / 60:.1f} min | "
                  f"faltan ~{faltan / 60:.1f} min", flush=True)
    finally:
        if ejecutor is not None:
            ejecutor.shutdown()
    if seleccion is not None:
        meta = []
        for a, g in manifiesto.groupby("archivo", sort=False):
            ruta_meta = dir_salida / f"{Path(a).stem}_meta.npy"
            meta.append(np.load(ruta_meta) if ruta_meta.exists() else np.full((len(g), 3), np.nan, np.float32))
        meta = np.concatenate(meta)
        manifiesto = manifiesto.assign(desplazamiento_muestras=meta[:, 0], potencia_ventana_dB=meta[:, 1],
                                       piso_corte_dB=meta[:, 2])
        manifiesto.to_csv(dir_salida / "manifiesto_cortes.csv", index=False)
    return manifiesto


def resumen_senal(manifiesto: pd.DataFrame) -> str:
    """Diagnóstico previo al entrenamiento: fracción de ventanas débiles y SNR de la ventana sobre el piso del corte."""
    m = manifiesto.dropna(subset=["potencia_ventana_dB"])
    p95 = m.groupby("archivo")["potencia_ventana_dB"].transform(lambda s: np.percentile(s, 95))
    debil = (m["potencia_ventana_dB"] < p95 - 10).mean()
    snr = m["potencia_ventana_dB"] - m["piso_corte_dB"]
    return (f"Ventanas débiles (más de 10 dB bajo el p95 de su archivo): {100 * debil:.1f} % | SNR de la ventana "
            f"sobre el piso del corte: mediana {snr.median():.1f} dB, p10 {snr.quantile(0.1):.1f} dB, "
            f"mínimo {snr.min():.1f} dB")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Protocolo A: manifiesto de cortes de los autores y caché de ventanas I/Q")
    ap.add_argument("--config", default="configs/protocolo_A.yaml")
    ap.add_argument("--max-archivos", type=int, default=None, help="limita los archivos (prueba rápida)")
    ap.add_argument("--procesos", type=int, default=None)
    ap.add_argument("--solo-manifiesto", action="store_true")
    a = ap.parse_args(argv)

    cfg = cargar_config(a.config)
    raiz = dir_datos() / cfg["datos"]["subconjunto"]
    cortes = cfg["cortes"]
    muestras_por_corte = int(round(cortes["fs_hz"] * cortes["duracion_s"]))
    archivos = listar_dataset1(raiz)
    print(f"{len(archivos)} archivos en {raiz}", flush=True)
    t0 = time.perf_counter()
    n_muestras = {f.archivo: contar_muestras(f.ruta) for f in archivos.itertuples()}
    manifiesto = construir_manifiesto(
        archivos, n_muestras, muestras_por_corte=muestras_por_corte, max_cortes=cortes["max_cortes_por_archivo"],
        semilla_muestreo=cfg["semilla"], semilla_particion=cortes["random_state_particion"],
        prop_entrenamiento=cortes["particion"]["entrenamiento"], prop_validacion=cortes["particion"]["validacion"])
    print(f"Manifiesto: {len(manifiesto)} cortes en {time.perf_counter() - t0:.1f} s")
    print(manifiesto.groupby("particion").size().to_string(), flush=True)
    destino = dir_cache() / cfg["cache"]["subcarpeta"]
    if a.solo_manifiesto:
        destino.mkdir(parents=True, exist_ok=True)
        manifiesto.to_csv(destino / "manifiesto_cortes.csv", index=False)
        return
    rutas = dict(zip(archivos["archivo"], archivos["ruta"]))
    sel = cfg.get("seleccion_ventana", {})
    seleccion = ({"muestras_corte": muestras_por_corte, "tam_bin": sel.get("tam_bin", 1024)}
                 if sel.get("metodo") == "max_energia" else None)
    manifiesto = extraer_cache(manifiesto, rutas, destino, longitud=cfg["entrada_modelo"]["muestras_por_corte"],
                               procesos=a.procesos or cfg["cache"].get("procesos", 4), max_archivos=a.max_archivos,
                               seleccion=seleccion)
    if seleccion is not None:
        print(resumen_senal(manifiesto), flush=True)
    print(f"Listo. Caché en {destino}", flush=True)


if __name__ == "__main__":
    main()
