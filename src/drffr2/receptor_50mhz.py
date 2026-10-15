"""Receptor portátil simulado de 50 MHz (registro previo en configs/receptor_50mhz.yaml): cada segmento de 80 ms de la
señal compleja se filtra y se diezma por 2 (100 a 50 MS/s) y sigue el mismo camino del modelo desplegado. Este módulo
solo calcula las imágenes; los rasgos y la validación anidada son los de `drffr2.redes_preentrenadas` con esta config.

Uso:  python -m drffr2.receptor_50mhz imagenes
      python -m drffr2.redes_preentrenadas extraer --config configs/receptor_50mhz.yaml
      python -m drffr2.redes_preentrenadas anidada --config configs/receptor_50mhz.yaml
"""
import argparse
from pathlib import Path

import numpy as np

from drffr2.config import cargar_config
from drffr2.espectrograma_rapido import imagen_espectrograma

RAIZ = Path(__file__).resolve().parents[2]


def diezmar(z, factor=2) -> np.ndarray:
    """Señal compleja filtrada con un FIR antialias (Kaiser) y diezmada por `factor`, como un receptor de menor ancho
    de banda centrado en la misma frecuencia."""
    from scipy.signal import resample_poly

    return resample_poly(np.asarray(z, dtype=np.complex128), 1, factor)


def _imagenes_captura(tarea):
    import os
    import time

    import h5py

    ruta, destino, m, factor, nfft, traslape, pixeles, colores, clave = tarea
    destino = Path(destino)
    if destino.exists():
        return destino.name, 0.0, True
    t0 = time.perf_counter()
    with h5py.File(ruta, "r") as f:
        I, Q = f["RF0_I"], f["RF0_Q"]
        inicios = np.arange(I.shape[0] // m, dtype=np.int64) * m
        imagenes = []
        for s in inicios:
            zd = diezmar(I[s:s + m, 0] + 1j * Q[s:s + m, 0], factor)
            imagenes.append(imagen_espectrograma((zd.real + zd.imag).astype(np.float32), nfft, traslape, pixeles,
                                                 colores))
    temporal = destino.with_name(destino.stem + ".tmp.npz")
    np.savez(temporal, inicios=inicios, **{clave: np.stack(imagenes)})
    os.replace(temporal, destino)
    return destino.name, time.perf_counter() - t0, False


def imagenes(cfg):
    """Imágenes a 50 MHz de los 17 segmentos de 80 ms de las 113 capturas, en el orden de la validación a 100 MHz."""
    import shutil
    import time
    from concurrent.futures import ProcessPoolExecutor

    import pandas as pd

    from drffr2.config import dir_cache, dir_datos
    from drffr2.espectrograma_rapido import tabla_viridis

    sw = cargar_config(RAIZ / "configs" / "referencia_swinney.yaml")
    m = int(round(sw["segmento"]["fs_hz"] * sw["segmento"]["duracion_s"]))
    base = dir_cache() / cfg["imagenes"]["cache"]
    (base / "imagenes").mkdir(parents=True, exist_ok=True)
    shutil.copy(dir_cache() / cfg["imagenes"]["base_segmentos"] / "segmentos.csv", base / "segmentos.csv")
    archivos = list(dict.fromkeys(pd.read_csv(base / "segmentos.csv")["archivo"]))
    raiz_datos = dir_datos() / cfg["datos"]["subconjunto"]
    tareas = [(str(raiz_datos / a), str(base / "imagenes" / f"{Path(a).stem}.npz"), m, cfg["diezmado"],
               sw["espectro"]["nfft"], sw["espectro"]["traslape"], sw["imagen"]["pixeles"], tabla_viridis(),
               cfg["representaciones"][0]) for a in archivos]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=cfg["imagenes"]["procesos"]) as ex:
        for k, (nombre, s, omitido) in enumerate(ex.map(_imagenes_captura, tareas), start=1):
            print(f"[{k}/{len(tareas)}] {nombre} | {'ya existía' if omitido else f'{s:.1f} s'} | "
                  f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Receptor portátil simulado de 50 MHz (registro previo)")
    ap.add_argument("paso", choices=["imagenes"])
    ap.add_argument("--config", default="configs/receptor_50mhz.yaml")
    a = ap.parse_args(argv)
    imagenes(cargar_config(RAIZ / a.config))


if __name__ == "__main__":
    main()
