"""Detección v2: normalización CFAR, grupos de tiempo y manifiesto de cada pliegue."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")    # el módulo importa N2

from drffr2 import deteccion_v2 as dv  # noqa: E402
from drffr2.config import cargar_config  # noqa: E402

CFG = cargar_config(Path(__file__).resolve().parents[1] / "configs" / "deteccion_v2.yaml")


def test_cfar_quita_la_forma_del_fondo_y_deja_la_rafaga():
    rng = np.random.default_rng(0)
    forma = np.linspace(-80, -60, 128)[:, None]                    # fondo inclinado, como un filtro del receptor
    S = forma[None] + rng.normal(0, 1, size=(20, 128, 97))
    S[5, 40:50, 10:20] += 30                                       # una ráfaga
    X = dv.cfar_por_grupos(S, np.zeros(20), 20, (-10, 40)).astype(np.float32)
    assert abs(np.median(X[np.arange(20) != 5])) < 2               # el fondo inclinado desaparece
    assert X[5, 40:50, 10:20].mean() > 25


def test_bloques_unen_el_resto_al_ultimo():
    g = dv.bloques_de(1110, 100)
    assert len(set(g)) == 11 and g.count("b10") == 110
    assert dv.bloques_de(280, 100, desde=1000)[-1] == "b1001"


def _catalogo():
    filas = []
    for unidad in ("mavic3_1", "mavicAir2_3", "mini5PRO_1"):        # entrenamiento, validación y prueba
        filas += [{"archivo": f"d6_{unidad}.mat", "clase": "dron", "banda": "2.4", "fuente": "dataset6", "unidad": unidad,
                   "tramo": unidad, "indice_corte": k, "segmento": np.nan} for k in range(4)]
    for clave in ("interior", "exterior"):
        filas += [{"archivo": f"neg_{clave}_prueba.mat", "clase": "no_dron", "banda": "x", "fuente": f"ambiente_{clave}",
                   "unidad": clave, "tramo": "t", "indice_corte": k, "segmento": "prueba"} for k in range(6)]
        filas += [{"archivo": f"neg_{clave}_entrena.mat", "clase": "no_dron", "banda": "x", "fuente": f"ambiente_{clave}",
                   "unidad": clave, "tramo": "t", "indice_corte": k, "segmento": s}
                  for k, s in enumerate(["entrenamiento"] * 3 + ["margen"] + ["validacion"] * 2)]
    for papel in ("entrenamiento", "validacion"):
        filas += [{"archivo": f"sint_{papel}.mat", "clase": "no_dron", "banda": "sintetica", "fuente": "sintetico_ruido",
                   "unidad": "sintetico", "tramo": "s", "indice_corte": k, "segmento": papel} for k in range(3)]
    return pd.DataFrame(filas)


def test_pliegue_usa_una_grabacion_para_entrenar_y_la_otra_para_probar():
    m = dv.manifiesto_pliegue(_catalogo(), CFG, "entrena_interior")
    neg = m[m["clase"] == "no_dron"]
    assert set(neg.loc[neg["particion"] == "prueba", "archivo"]) == {"neg_exterior_prueba.mat"}
    assert set(neg.loc[neg["particion"] == "entrenamiento", "archivo"]) == {"neg_interior_entrena.mat", "sint_entrenamiento.mat"}
    assert "neg_interior_prueba.mat" not in set(m["archivo"]) and "neg_exterior_entrena.mat" not in set(m["archivo"])
    assert (m["particion"] == "excluido").sum() == 1                       # el margen
    dron = m[m["clase"] == "dron"].groupby("unidad")["particion"].first().to_dict()
    assert dron == {"mavic3_1": "entrenamiento", "mavicAir2_3": "validacion", "mini5PRO_1": "prueba"}
    assert m["archivo"].ne(m["archivo"].shift()).sum() == m["archivo"].nunique()   # filas agrupadas por archivo
