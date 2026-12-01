"""Espectrograma de 80 ms calculado directamente (sin dibujar con Matplotlib), como imagen RGB de 224 x 224.

Reproduce los pasos de `Axes.specgram` de Matplotlib que usa la referencia de Swinney y Woods (2022): FFT de 1 024
puntos con ventana de Hann y traslape de 120 sobre la señal real I + Q, potencia unilateral en dB, frecuencias altas
arriba, escala de color entre el mínimo y el máximo de la imagen y mapa viridis de 256 colores. La reducción a
224 x 224 se hace promediando celdas (no con el remuestreo antialias del dibujo), así que la imagen no es idéntica a la
de Matplotlib: por eso su exactitud se vuelve a validar antes de usarla.

Solo necesita numpy y scipy; la tabla de colores (viridis) viaja como lista en los metadatos del modelo.

Uso:  python -m drffr2.espectrograma_rapido   # imágenes de los 17 segmentos de las 113 capturas en la caché
      (necesita DRFFR2_DATA, DRFFR2_CACHE y el segmentos.csv de `python -m drffr2.referencia_swinney rasgos`, que fija
      el orden de los segmentos; las imágenes que ya existen se omiten)
"""
import numpy as np
from scipy import fft as sfft


def _imagenes_captura(tarea):
    import os
    import time
    from pathlib import Path

    import h5py

    ruta, destino, m, nfft, traslape, pixeles, colores, clave = tarea
    destino = Path(destino)
    if destino.exists():
        return destino.name, 0.0, True
    t0 = time.perf_counter()
    with h5py.File(ruta, "r") as f:
        I, Q = f["RF0_I"], f["RF0_Q"]
        inicios = np.arange(I.shape[0] // m, dtype=np.int64) * m
        imagenes = np.stack([imagen_espectrograma(I[s:s + m, 0] + Q[s:s + m, 0], nfft, traslape, pixeles, colores)
                             for s in inicios])
    temporal = destino.with_name(destino.stem + ".tmp.npz")
    np.savez(temporal, inicios=inicios, **{clave: imagenes})
    os.replace(temporal, destino)
    return destino.name, time.perf_counter() - t0, False


def extraer(cfg):
    """Imágenes de NumPy de los 17 segmentos de 80 ms de las 113 capturas, en el orden de la versión de Matplotlib."""
    import shutil
    import time
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    import pandas as pd

    from drffr2.config import cargar_config, dir_cache, dir_datos

    raiz = Path(__file__).resolve().parents[2]
    sw = cargar_config(raiz / "configs" / "referencia_swinney.yaml")
    m = int(round(sw["segmento"]["fs_hz"] * sw["segmento"]["duracion_s"]))
    base = dir_cache() / cfg["imagenes"]["cache"]
    (base / "imagenes").mkdir(parents=True, exist_ok=True)
    shutil.copy(dir_cache() / cfg["imagenes"]["base_segmentos"] / "segmentos.csv", base / "segmentos.csv")
    colores = tabla_viridis()
    archivos = list(dict.fromkeys(pd.read_csv(base / "segmentos.csv")["archivo"]))
    raiz_datos = dir_datos() / cfg["datos"]["subconjunto"]
    tareas = [(str(raiz_datos / a), str(base / "imagenes" / f"{Path(a).stem}.npz"), m, sw["espectro"]["nfft"],
               sw["espectro"]["traslape"], sw["imagen"]["pixeles"], colores, cfg["representaciones"][0])
              for a in archivos]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=cfg["imagenes"]["procesos"]) as ex:
        for k, (nombre, s, omitido) in enumerate(ex.map(_imagenes_captura, tareas), start=1):
            print(f"[{k}/{len(tareas)}] {nombre} | {'ya existía' if omitido else f'{s:.1f} s'} | "
                  f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def tabla_viridis() -> np.ndarray:
    """Los 256 colores de viridis (requiere matplotlib; se usa al extraer y al exportar el modelo)."""
    from matplotlib import colormaps

    return (colormaps["viridis"](np.arange(256))[:, :3] * 255).round().astype(np.uint8)


def _bordes(n, partes) -> np.ndarray:
    return np.linspace(0, n, partes + 1).round().astype(int)[:-1]


def potencia_db(x, nfft=1024, traslape=120) -> np.ndarray:
    """Potencia unilateral en dB (frecuencias x tiempo), con las frecuencias altas en la primera fila."""
    x = np.asarray(x, dtype=np.float32)
    marcos = np.lib.stride_tricks.sliding_window_view(x, nfft)[::nfft - traslape]
    P = np.abs(sfft.rfft(marcos * np.hanning(nfft).astype(np.float32), axis=1, workers=1)) ** 2
    P[:, 1:-1] *= 2                                         # unilateral, como mlab.specgram con señal real
    return 10 * np.log10(P.T[::-1] + 1e-30)


def imagen_espectrograma(x, nfft=1024, traslape=120, pixeles=224, colores=None) -> np.ndarray:
    """Imagen RGB uint8 (pixeles, pixeles, 3) del espectrograma de una señal real."""
    Z = potencia_db(x, nfft, traslape)
    vmin, vmax = float(Z.min()), float(Z.max())             # como Matplotlib: escala con la matriz completa
    bf, bt = _bordes(Z.shape[0], pixeles), _bordes(Z.shape[1], pixeles)
    suma = np.add.reduceat(np.add.reduceat(Z, bf, axis=0), bt, axis=1)
    Z = suma / np.outer(np.diff(np.append(bf, Z.shape[0])), np.diff(np.append(bt, Z.shape[1])))   # promedio por celda
    norma = (Z - vmin) / max(vmax - vmin, 1e-12)
    colores = tabla_viridis() if colores is None else np.asarray(colores, dtype=np.uint8)
    return colores[np.clip((norma * 256).astype(int), 0, 255)]


def main(argv=None):
    import argparse
    from pathlib import Path

    from drffr2.config import cargar_config

    ap = argparse.ArgumentParser(description="Imágenes del espectrograma de 80 ms calculadas con NumPy")
    ap.add_argument("--config", default="configs/espectrograma_numpy.yaml")
    a = ap.parse_args(argv)
    extraer(cargar_config(Path(__file__).resolve().parents[2] / a.config))


if __name__ == "__main__":
    main()
