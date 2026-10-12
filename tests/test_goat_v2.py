"""GOAT v2: arreglo L9, combinaciones válidas, columnas de rasgos y costo aditivo."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2 import goat_v2 as g2
from drffr2.config import cargar_config

RAIZ = Path(__file__).resolve().parents[1]
CFG = cargar_config(RAIZ / "configs" / "goat_v2.yaml")


def test_l9_ortogonal_y_sin_corridas_vacias():
    for i, j in combinations(range(4), 2):
        assert pd.Series(list(zip(g2.L9[:, i], g2.L9[:, j]))).value_counts().eq(1).all()
    assert all(g2.tiene_rasgos(c) for c in g2.configuraciones_l9(CFG))


def test_hay_78_combinaciones_con_rasgos():
    assert len(g2.todas(CFG)) == 81 - 3


def test_columnas_y_costo():
    cache = {16384: {"tiempo": np.arange(20, dtype=float).reshape(2, 10),
                     "esp64": np.zeros((2, 4)), "esp128": np.ones((2, 4))}}
    c = {"A_longitud": 16384, "B_cumulantes": "C42", "C_amplitud": "los_3", "D_espectro": "los_4_128"}
    X = g2.matriz(cache, c)
    assert X.shape == (2, 8) and X[0, :4].tolist() == [1, 2, 3, 7]
    tabla = pd.read_csv(RAIZ / CFG["costo_por_grupo"])
    sin_espectro = g2.costo_rasgos(tabla, {**c, "D_espectro": "ninguno"})
    assert g2.costo_rasgos(tabla, c) > sin_espectro > 0
    assert g2.nativo({"A_longitud": np.int64(4096), "B": "x"}) == {"A_longitud": 4096, "B": "x"}
