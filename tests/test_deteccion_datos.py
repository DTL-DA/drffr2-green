"""Partición de detección: tramos continuos, bloques de tiempo del negativo y unidades sin solaparse."""
from pathlib import Path

import h5py
import numpy as np

from drffr2 import deteccion_datos as dd
from drffr2.config import cargar_config

RAIZ_REPO = Path(__file__).resolve().parents[1]


def test_tramos_continuos_sin_solaparse():
    ini = dd.tramos_continuos(1400, 2, 100, 7)
    assert ini == dd.tramos_continuos(1400, 2, 100, 7)          # determinista
    assert ini[0] + 100 <= 700 <= ini[1] and ini[1] + 100 <= 1400


def test_bloques_de_tiempo_del_negativo():
    p = dd.particion_negativos(1400, {"entrenamiento": 0.6, "validacion": 0.2, "prueba": 0.2}, 10)
    assert list(p[:830]) == ["entrenamiento"] * 830 and all(x is None for x in p[830:840])
    assert list(p[840:1110]) == ["validacion"] * 270 and all(x is None for x in p[1110:1120])
    assert list(p[1120:]) == ["prueba"] * 280


def _h5(ruta, n):
    with h5py.File(ruta, "w") as f:
        f.create_dataset("RF0_I", data=np.zeros((n, 1), "f4"))
        f.create_dataset("RF0_Q", data=np.zeros((n, 1), "f4"))


def test_manifiesto_con_la_particion_aprobada(tmp_path):
    cfg = cargar_config(RAIZ_REPO / "configs" / "deteccion_24ghz.yaml")
    cfg["cortes"].update({"muestras_por_corte": 1000, "positivos_cortes_por_tramo": 5})
    pos = tmp_path / cfg["datos"]["positivos"]
    pos.mkdir(parents=True)
    for nombre in ("mavicAir2_1_c1.mat", "mavicAir2_3_c2.mat", "mavicAir2_4_c1.mat", "mini5PRO_1_c4.mat"):
        _h5(pos / nombre, 30_000)                    # 30 cortes de 1 000 muestras
    neg = tmp_path / cfg["datos"]["negativo"]
    neg.parent.mkdir(parents=True)
    _h5(neg, 100_000)                                # 100 cortes
    m = dd.construir_manifiesto(cfg, tmp_path)
    dron = m[m.clase == "dron"]
    assert set(dron.loc[dron.particion == "prueba", "unidad"]) == {"mavicAir2_4", "mini5PRO_1"}
    assert set(dron.loc[dron.particion == "validacion", "unidad"]) == {"mavicAir2_3"}
    assert dron.groupby("unidad")["particion"].nunique().eq(1).all()      # ninguna unidad en dos particiones
    assert dron.groupby("tramo")["indice_corte"].apply(lambda s: (np.diff(s) == 1).all()).all()   # tramos continuos
    assert len(dron) == 4 * 2 * 5
    no = m[m.clase == "no_dron"]
    assert (no.groupby("particion")["indice_corte"].agg(["min", "max"]).loc[["entrenamiento", "validacion", "prueba"]]
            .apply(lambda r: r["max"] - r["min"], axis=1) > 0).all()
    assert no.loc[no.particion == "entrenamiento", "indice_corte"].max() < no.loc[no.particion == "validacion", "indice_corte"].min() - 1
