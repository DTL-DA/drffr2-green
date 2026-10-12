"""Referencia de Swinney y Woods: segmentos, imágenes, decisión por captura, pliegues sin fuga y McNemar."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drffr2 import referencia_swinney as rs
from drffr2.config import cargar_config

RAIZ = Path(__file__).resolve().parents[1]
CFG = cargar_config(RAIZ / "configs" / "referencia_swinney.yaml")


def test_segmentos_de_80_ms_contiguos_y_completos():
    m = int(round(CFG["segmento"]["fs_hz"] * CFG["segmento"]["duracion_s"]))
    inicios = rs.inicios_segmentos(140_000_000, m)
    assert m == 8_000_000 and len(inicios) == 17
    assert inicios[0] == 0 and np.all(np.diff(inicios) == m) and inicios[-1] + m <= 140_000_000


def test_imagenes_de_224_rgb_y_deterministas():
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(0)
    t = np.arange(200_000) / 100e6
    x = (rng.normal(size=t.size) * 0.01 + np.cos(2 * np.pi * 12e6 * t)).astype(np.float32)
    a, b = rs.imagenes_segmento(x, 100e6), rs.imagenes_segmento(x, 100e6)
    for rep in rs.REPRESENTACIONES:
        assert a[rep].shape == (224, 224, 3) and a[rep].dtype == np.uint8
        assert np.array_equal(a[rep], b[rep]) and a[rep].std() > 0
    assert not np.array_equal(a["psd"], a["espectrograma"])


def test_decision_por_captura_promedia_log_probabilidades():
    proba = np.array([[0.9, 0.05, 0.05], [0.6, 0.3, 0.1], [0.1, 0.8, 0.1], [0.2, 0.7, 0.1]])
    capturas, P = rs.proba_por_captura(proba, ["a", "a", "b", "b"])
    assert capturas == ["a", "b"] and np.allclose(P.sum(axis=1), 1)
    esperado = np.exp(np.log(proba[:2]).mean(axis=0))
    assert np.allclose(P[0], esperado / esperado.sum()) and P.argmax(1).tolist() == [0, 1]


def test_pliegues_cubren_entrenamiento_sin_tocar_prueba():
    particion = pd.read_csv(RAIZ / CFG["datos"]["particion"])
    unidades = {p: set(g["unidad"]) for p, g in particion.groupby("particion")}
    en_pliegues = [u for us in CFG["validacion"]["pliegues"].values() for u in us]
    assert len(en_pliegues) == len(set(en_pliegues)) == 14
    assert set(en_pliegues) == unidades["entrenamiento"] and not set(en_pliegues) & unidades["prueba"]


def test_mcnemar_exacta():
    a = np.array([1, 1, 1, 1, 0, 1, 0, 1], bool)
    b = np.array([1, 0, 0, 0, 0, 1, 1, 1], bool)
    r = rs.mcnemar_exacta(a, b)
    assert (r["solo_acierta_a"], r["solo_acierta_b"]) == (3, 1) and r["p_valor"] == pytest.approx(0.625)
    assert rs.mcnemar_exacta(a, a)["p_valor"] == 1.0


def test_vgg16_da_25088_rasgos():
    pytest.importorskip("torchvision")
    red = rs.extractor_vgg16(pesos=None)        # misma arquitectura, sin descargar pesos
    imgs = np.random.default_rng(0).integers(0, 256, size=(2, 224, 224, 3), dtype=np.uint8)
    f = rs.rasgos_vgg16(imgs, red, lote=1)
    assert f.shape == (2, 25088) and f.dtype == np.float32 and np.all(f >= 0)


def test_permutacion_por_unidad_conserva_una_etiqueta_por_unidad():
    unidades = np.array(["a"] * 3 + ["b"] * 2 + ["c"] * 4 + ["d"] * 2)
    y = np.array([0] * 3 + [0] * 2 + [1] * 4 + [2] * 2)
    yp = rs.permutar_por_unidad(unidades, y, semilla=3)
    for u in np.unique(unidades):
        assert len(set(yp[unidades == u])) == 1
    assert sorted(yp[[0, 3, 5, 9]].tolist()) == [0, 0, 1, 2]       # mismas etiquetas, repartidas entre unidades
    assert np.array_equal(yp, rs.permutar_por_unidad(unidades, y, semilla=3))
