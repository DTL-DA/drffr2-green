"""Los rasgos portados deben coincidir con las funciones originales del cuaderno GOAT (sin la SNR)."""
from pathlib import Path

import numpy as np

from drffr2 import rasgos

GOLDEN = np.load(Path(__file__).resolve().parent / "golden_rasgos.npz")


def test_coincide_con_el_cuaderno_goat():
    # `esperado` se generó ejecutando las funciones originales del cuaderno sobre `entrada` y quitando snr_dB
    res = rasgos.rasgos_escalares(GOLDEN["entrada"])
    assert res.shape == GOLDEN["esperado"].shape == (3, 13)
    assert np.allclose(res, GOLDEN["esperado"], rtol=1e-5, atol=1e-6)


def test_nombres_y_valores_finitos():
    assert len(rasgos.NOMBRES_RASGOS) == 13 and "snr_dB" not in rasgos.NOMBRES_RASGOS
    assert np.isfinite(rasgos.rasgos_escalares(GOLDEN["entrada"])).all()


def test_invariante_a_la_escala():
    x = GOLDEN["entrada"].astype(np.float32)
    assert np.allclose(rasgos.rasgos_escalares(x), rasgos.rasgos_escalares(3.0 * x), rtol=1e-4, atol=1e-5)


def test_lotes_igual_que_todo_junto():
    x = np.concatenate([GOLDEN["entrada"]] * 3)    # 9 ventanas
    assert np.array_equal(rasgos.rasgos_en_lotes(x, lote=4), rasgos.rasgos_escalares(x))
