"""Espectrograma por bloques del corte de 1 ms completo: representación de tiempo y frecuencia liviana para N2.

Cada bloque de `tam_bloque` muestras se divide en segmentos de `nfft` muestras (ventana de Hann, sin traslape) y se
promedian sus periodogramas (dos lados, frecuencia centrada). Con 100 000 muestras, 1024 y 128 se obtienen 97 instantes
x 128 frecuencias a partir de 776 FFT de 128 puntos, frente a 448 FFT de 448 puntos de la STFT de los autores.
Se conserva el nivel absoluto en dB porque la potencia informa la altura y la distancia.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import get_window

from drffr2.config import cargar_config, dir_cache, dir_datos


def espectrograma_bloques(I, Q, tam_bloque=1024, nfft=128) -> np.ndarray:
    """Devuelve (nfft, n_bloques) en dB; la media sobre frecuencias es la potencia media del bloque."""
    n_bloques = len(I) // tam_bloque
    z = (I[:n_bloques * tam_bloque].astype(np.float32) + 1j * Q[:n_bloques * tam_bloque].astype(np.float32))
    segmentos = z.astype(np.complex64).reshape(n_bloques, tam_bloque // nfft, nfft)
    w = get_window("hann", nfft).astype(np.float32)
    P = (np.abs(np.fft.fft(segmentos * w, axis=-1)) ** 2).mean(axis=1) / (w * w).sum()
    return (10 * np.log10(np.fft.fftshift(P, axes=-1) + 1e-20)).T.astype(np.float32)


def _procesar_archivo(tarea):
    ruta, archivo, inicios, destino, muestras_corte, tam_bloque, nfft = tarea
    destino = Path(destino)
    n_bloques = muestras_corte // tam_bloque
    if destino.exists():
        try:
            if np.load(destino, mmap_mode="r").shape == (len(inicios), nfft, n_bloques):
                return archivo, 0.0, True
        except Exception:
            pass
    t0 = time.perf_counter()
    salida = np.empty((len(inicios), nfft, n_bloques), dtype=np.float16)
    with h5py.File(ruta, "r") as f:
        I, Q = f["RF0_I"], f["RF0_Q"]
        for j in np.argsort(inicios):
            s = int(inicios[j])
            salida[j] = espectrograma_bloques(I[s:s + muestras_corte, 0], Q[s:s + muestras_corte, 0], tam_bloque, nfft)
    temporal = destino.with_name(destino.stem + ".tmp.npy")
    np.save(temporal, salida)
    os.replace(temporal, destino)
    return archivo, time.perf_counter() - t0, False


def extraer_espectrogramas(manifiesto: pd.DataFrame, rutas: dict, dir_salida, muestras_corte=100_000,
                           tam_bloque=1024, nfft=128, procesos=3):
    """Un .npy (n, nfft, n_bloques) en float16 por captura, en el orden del manifiesto; retoma lo ya hecho."""
    dir_salida = Path(dir_salida)
    dir_salida.mkdir(parents=True, exist_ok=True)
    manifiesto.to_csv(dir_salida / "manifiesto_cortes.csv", index=False)
    tareas = [(rutas[a], a, g["inicio_muestra"].to_numpy(), str(dir_salida / f"{Path(a).stem}.npy"), muestras_corte,
               tam_bloque, nfft) for a, g in manifiesto.groupby("archivo", sort=False)]
    t0, hechos = time.perf_counter(), 0
    with ProcessPoolExecutor(max_workers=procesos) as ejecutor:
        for futuro in as_completed([ejecutor.submit(_procesar_archivo, t) for t in tareas]):
            archivo, segundos, omitido = futuro.result()
            hechos += 1
            transcurrido = time.perf_counter() - t0
            print(f"[{hechos}/{len(tareas)}] {archivo} | {'ya existía' if omitido else f'{segundos:.1f} s'} | "
                  f"transcurrido {transcurrido / 60:.1f} min | faltan ~{transcurrido / hechos * (len(tareas) - hechos) / 60:.1f} min",
                  flush=True)
    return len(tareas)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Espectrogramas por bloques del corte de 1 ms (entrada de N2)")
    ap.add_argument("--config", default="configs/protocolo_A.yaml")
    ap.add_argument("--procesos", type=int, default=3)
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    e = cfg["espectrograma"]
    manifiesto = pd.read_csv(dir_cache() / cfg["cache"]["subcarpeta"] / "manifiesto_cortes.csv")
    raiz = dir_datos() / cfg["datos"]["subconjunto"]
    rutas = {a_: str(raiz / a_) for a_ in manifiesto["archivo"].unique()}
    muestras_corte = int(round(cfg["cortes"]["fs_hz"] * cfg["cortes"]["duracion_s"]))
    n = extraer_espectrogramas(manifiesto, rutas, dir_cache() / e["subcarpeta"], muestras_corte, e["tam_bloque"],
                               e["nfft"], a.procesos)
    print(f"Listo: {n} capturas en {dir_cache() / e['subcarpeta']}", flush=True)


if __name__ == "__main__":
    main()
