"""Redes preentrenadas: votos del kNN, regla de elección, decisiones por grupos de segmentos y forma de los rasgos."""
import numpy as np
import pandas as pd
import pytest

from drffr2 import redes_preentrenadas as rp


def test_proba_knn_cuenta_votos_de_los_k_primeros():
    vecinas = np.array([[0, 0, 1, 2, 2], [2, 2, 2, 0, 0]])
    assert np.allclose(rp.proba_knn(vecinas, 3, 3), [[2 / 3, 1 / 3, 0], [0, 0, 1]])
    assert np.allclose(rp.proba_knn(vecinas, 5, 3), [[0.4, 0.2, 0.4], [0.4, 0, 0.6]])


def test_elige_la_mas_barata_dentro_de_la_tolerancia():
    res = {"barata": {"f1": 0.90}, "media": {"f1": 0.93}, "cara": {"f1": 0.95}, "barata_mala": {"f1": 0.70}}
    costo = {"barata": (0.06, False, False), "media": (0.22, False, False), "cara": (15.5, False, False),
             "barata_mala": (0.01, False, False)}
    assert rp.elegir(res, costo, 0.02) == "media"
    assert rp.elegir(res, costo, 0.05) == "barata"
    assert rp.elegir({"a": {"f1": 0.9}, "b": {"f1": 0.91}}, {"a": (1, 0, 0), "b": (1, 0, 0)}, 0.02) == "b"   # empate de costo


def test_decisiones_con_k_segmentos_consecutivos():
    s = pd.DataFrame({"archivo": ["a"] * 5, "unidad": "u", "segmento": range(5), "real": 1,
                      "p0": [0.9, 0.1, 0.1, 0.1, 0.9], "p1": [0.1, 0.9, 0.9, 0.9, 0.1]})
    d2 = rp.por_decision(s, 2, 2)
    assert len(d2) == 2 and d2["pred"].tolist() == [0, 1]       # empate en el grupo 0 (gana la clase 0); el quinto sobra
    assert len(rp.por_decision(s, 5, 2)) == 1 and rp.por_decision(s, 5, 2)["pred"].iloc[0] == 1


def test_rasgos_de_mobilenet_small():
    pytest.importorskip("torchvision")
    red = rp.extractor("mobilenet_v3_small", pesos=None)
    plano, glob = rp.rasgos_red(np.random.default_rng(0).integers(0, 256, (2, 224, 224, 3), dtype=np.uint8), red)
    assert plano.shape == (2, 576 * 49) and glob.shape == (2, 576)
    assert np.allclose(glob, plano.reshape(2, 576, 49).mean(axis=2), atol=1e-5)


def test_espectrograma_numpy_forma_y_escala():
    pytest.importorskip("matplotlib")
    from drffr2 import espectrograma_rapido as er

    rng = np.random.default_rng(0)
    t = np.arange(200_000) / 100e6
    x = (rng.normal(size=t.size) * 0.01 + np.cos(2 * np.pi * 12e6 * t)).astype(np.float32)
    img = er.imagen_espectrograma(x)
    assert img.shape == (224, 224, 3) and img.dtype == np.uint8
    Z = er.potencia_db(x)
    assert Z.shape == (513, 1 + (200_000 - 1024) // 904)
    fila_tono = int(np.argmax(Z.mean(axis=1)))                    # filas: frecuencias altas arriba
    assert abs((512 - fila_tono) * 100e6 / 1024 - 12e6) < 100e6 / 1024
