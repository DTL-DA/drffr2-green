"""Datos de detección dron / no dron: manifiesto con la partición aprobada y espectrogramas por bloques.

Positivos: tramos continuos de cortes de 1 ms de cada grabación con dron, partidos por unidad física (la prueba solo
tiene unidades y un modelo nunca vistos). Negativo: la grabación sin dron completa, partida en bloques de tiempo
continuos con un margen entre bloques. Los tramos continuos permiten medir el tiempo hasta detectar.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2.config import cargar_config, dir_cache, dir_datos
from drffr2.espectrogramas import extraer_espectrogramas
from drffr2.ingesta import contar_muestras

PATRON_POSITIVO = re.compile(r"^(?P<modelo>[A-Za-z0-9]+)_(?P<num>\d+)_(?P<condicion>c\d+)\.mat$")


def tramos_continuos(n_cortes, n_tramos, por_tramo, semilla):
    """Inicio (en cortes) de cada tramo: uno al azar dentro de cada una de `n_tramos` zonas iguales, sin solaparse."""
    zona = n_cortes // n_tramos
    if zona < por_tramo:
        raise ValueError(f"{n_cortes} cortes no alcanzan para {n_tramos} tramos de {por_tramo}")
    rng = np.random.default_rng(semilla)
    return [k * zona + int(rng.integers(0, zona - por_tramo + 1)) for k in range(n_tramos)]


def particion_negativos(n_cortes, fracciones, margen):
    """Bloque de tiempo de cada corte del negativo; los `margen` cortes previos a cada frontera quedan fuera (None)."""
    lim1 = int(round(n_cortes * fracciones["entrenamiento"]))
    lim2 = int(round(n_cortes * (fracciones["entrenamiento"] + fracciones["validacion"])))
    particion = np.array(["entrenamiento"] * lim1 + ["validacion"] * (lim2 - lim1) + ["prueba"] * (n_cortes - lim2),
                         dtype=object)
    particion[max(0, lim1 - margen):lim1] = None
    particion[max(lim1, lim2 - margen):lim2] = None
    return particion


def construir_manifiesto(cfg, raiz) -> pd.DataFrame:
    raiz = Path(raiz)
    c, pp = cfg["cortes"], cfg["particion_positivos"]
    mpc, val, pru = c["muestras_por_corte"], set(pp["validacion"]), set(pp["prueba"])
    filas = []
    for k, ruta in enumerate(sorted((raiz / cfg["datos"]["positivos"]).glob("*.mat"))):
        m = PATRON_POSITIVO.match(ruta.name)
        if m is None:
            continue
        unidad = f"{m['modelo']}_{m['num']}"
        particion = "prueba" if unidad in pru else "validacion" if unidad in val else "entrenamiento"
        inicios = tramos_continuos(contar_muestras(ruta) // mpc, c["positivos_tramos_por_archivo"],
                                   c["positivos_cortes_por_tramo"], cfg["semilla"] + k)
        for t, ini in enumerate(inicios):
            for idx in range(ini, ini + c["positivos_cortes_por_tramo"]):
                filas.append({"archivo": ruta.name, "ruta": str(ruta), "clase": "dron", "modelo": m["modelo"],
                              "unidad": unidad, "condicion": m["condicion"], "particion": particion,
                              "tramo": f"{ruta.stem}_t{t}", "indice_corte": idx, "inicio_muestra": idx * mpc})
    ruta = raiz / cfg["datos"]["negativo"]
    particion = particion_negativos(contar_muestras(ruta) // mpc, c["negativos_fracciones"], c["negativos_margen_cortes"])
    for idx, p in enumerate(particion):
        if p is not None:
            filas.append({"archivo": ruta.name, "ruta": str(ruta), "clase": "no_dron", "modelo": "ninguno",
                          "unidad": ruta.stem, "condicion": "-", "particion": p, "tramo": f"{ruta.stem}_{p}",
                          "indice_corte": idx, "inicio_muestra": idx * mpc})
    return pd.DataFrame(filas)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Manifiesto y espectrogramas para la detección dron / no dron")
    ap.add_argument("--config", default="configs/deteccion_24ghz.yaml")
    ap.add_argument("--procesos", type=int, default=3)
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    manifiesto = construir_manifiesto(cfg, dir_datos())
    print(manifiesto.pivot_table(index="particion", columns="clase", values="indice_corte", aggfunc="count").to_string())
    for p in ("entrenamiento", "validacion", "prueba"):
        unidades = sorted(manifiesto.loc[(manifiesto.particion == p) & (manifiesto.clase == "dron"), "unidad"].unique())
        print(f"{p}: {len(unidades)} unidades con dron: {', '.join(unidades)}", flush=True)
    rutas = dict(zip(manifiesto["archivo"], manifiesto["ruta"]))
    e = cfg["espectrograma"]
    destino = dir_cache() / e["subcarpeta"]
    extraer_espectrogramas(manifiesto.drop(columns="ruta"), rutas, destino, cfg["cortes"]["muestras_por_corte"],
                           e["tam_bloque"], e["nfft"], a.procesos)
    print(f"Listo: espectrogramas en {destino}", flush=True)


if __name__ == "__main__":
    main()
