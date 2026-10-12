"""GOAT con exactitud y costo: arreglo L18, configuraciones, rasgos por grupo, análisis relacional gris y ANOVA."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drffr2 import goat_green as gg
from drffr2 import rasgos
from drffr2.config import cargar_config

CFG = cargar_config(Path(__file__).resolve().parents[1] / "configs" / "goat_green.yaml")


def test_l18_es_ortogonal():
    A = gg.L18
    assert A.shape == (18, 8) and set(A[:, 0]) == {1, 2} and all(set(A[:, j]) == {1, 2, 3} for j in range(1, 8))
    for i, j in combinations(range(8), 2):
        pares = pd.Series(list(zip(A[:, i], A[:, j]))).value_counts()
        assert len(pares) == len(set(A[:, i])) * len(set(A[:, j])) and pares.nunique() == 1


def test_ninguna_corrida_queda_sin_rasgos_y_n0_tiene_14():
    for config in gg.configuraciones(CFG):
        t, e = gg.columnas(config)
        assert len(t) + len(e) >= 1
    t, e = gg.columnas(gg.CONFIG_N0)
    assert [gg.TIEMPO[i] for i in t] + [rasgos.NOMBRES_ESPECTRALES[i] for i in e] == \
        ["snr_dB"] + rasgos.NOMBRES_TIEMPO + rasgos.NOMBRES_ESPECTRALES


def test_rasgos_por_grupo_coinciden_con_los_de_n0():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(4, 2, 4096)).astype(np.float32)
    v[:, :, 1000:1500] *= 8                                      # una ráfaga
    z = rasgos.normalizar(v)
    t, e = rasgos.rasgos_tiempo(z), rasgos.rasgos_espectrales(z, bandas=64)
    assert np.allclose(gg.amplitud(z, "los_3"), t[:, :3]) and np.allclose(gg.amplitud(z, "papr_curtosis"), t[:, :2])
    assert np.allclose(gg.cumulantes(z, "los_6"), t[:, 3:]) and np.allclose(gg.cumulantes(z, "C42")[:, 0], t[:, 6])
    assert np.allclose(gg.espectrales(z, "los_4", 64), e) and np.allclose(gg.espectrales(z, "planitud_entropia", 64), e[:, 2:])


def test_grado_relacional_y_anova():
    ge, gc, g = gg.grado_relacional(np.array([-6.0, -5.0]), np.array([0.0, -10.0]), [(-6, -5), (-10, 0)], CFG)
    assert np.allclose(ge, [1 / 3, 1]) and np.allclose(gc, [1, 1 / 3]) and np.allclose(g, [2 / 3, 2 / 3])
    tabla = pd.DataFrame({"a": [1, 1, 2, 2], "b": [1, 2, 1, 2], "y": [1.0, 2.0, 3.0, 4.2]})
    r = gg.anova(tabla, ["a", "b"], "y")
    assert r["contribucion_%"].sum() == pytest.approx(100) and r.iloc[0]["contribucion_%"] > r.iloc[1]["contribucion_%"]
    assert gg.prediccion_aditiva(tabla, {"a": 2, "b": 2}, "y") == pytest.approx(4.15)
