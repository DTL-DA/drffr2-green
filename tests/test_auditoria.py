"""Auditoría: calibración, Brier, log-loss, probabilidad por captura, bootstrap estratificado y AUROC abierto."""
import numpy as np
import pandas as pd
import pytest

from drffr2 import auditoria as a


def test_ece_cero_si_calibrado_y_brier_logloss_conocidos():
    conf = np.r_[np.full(10, 0.8), np.full(10, 0.6)]
    acierto = np.r_[[1] * 8 + [0] * 2, [1] * 6 + [0] * 4]
    assert a.ece(conf, acierto) == pytest.approx(0.0)
    assert a.ece(np.full(4, 0.9), [1, 1, 0, 0]) == pytest.approx(0.4)
    P = np.array([[1.0, 0, 0], [0.5, 0.5, 0]])
    assert a.brier(P, [0, 1]) == pytest.approx((0 + 0.5) / 2)
    assert a.logloss(P, [0, 1]) == pytest.approx(-np.log(0.5) / 2)


def test_proba_captura_promedia_log_y_normaliza():
    seg = pd.DataFrame({"archivo": ["c"] * 2, "unidad": ["u"] * 2, "real": [0, 0],
                        "p0": [0.9, 0.4], "p1": [0.05, 0.5], "p2": [0.05, 0.1]})
    cap = a.proba_captura(seg)
    P = cap[["p0", "p1", "p2"]].to_numpy()[0]
    esperado = np.exp(np.log([[0.9, 0.05, 0.05], [0.4, 0.5, 0.1]]).mean(0))
    assert P == pytest.approx(esperado / esperado.sum()) and cap["pred"][0] == 0


def test_bootstrap_estratificado_conserva_las_clases():
    grupos = np.array(["a1", "a1", "a2", "b1", "b2", "b2"])
    estratos = np.array([0, 0, 0, 1, 1, 1])
    rng = np.random.default_rng(0)
    for _ in range(20):
        idx = a.remuestra_estratificada(grupos, estratos, rng)
        assert set(estratos[idx]) == {0, 1}


def test_auroc_abierto_separacion_perfecta_y_azar():
    r = a.auroc_abierto([0.99, 0.98, 0.97], ["k1", "k2", "k3"], [0.5, 0.6], ["n1", "n2"], B=50)
    assert r["auroc"] == 1.0 and r["IC95"] == [1.0, 1.0]
    r = a.auroc_abierto([0.9, 0.5], ["k1", "k2"], [0.9, 0.5], ["n1", "n2"], B=50)
    assert r["auroc"] == pytest.approx(0.5)
