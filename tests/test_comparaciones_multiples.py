"""Comparaciones múltiples: ajuste de Holm, aciertos por captura y diferencia con IC por drones."""
import numpy as np
import pandas as pd

from drffr2 import comparaciones_multiples as cm


def test_holm_coincide_con_el_calculo_a_mano():
    # p ordenados: 0,01·3 = 0,03; 0,02·2 = 0,04; 0,04·1 = 0,04 (la monotonía no deja bajar)
    assert np.allclose(cm.holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])


def test_holm_no_pasa_de_uno_y_con_una_sola_prueba_no_ajusta():
    assert cm.holm([0.6, 0.7]).max() == 1.0
    assert cm.holm([0.03])[0] == 0.03


def test_aciertos_usa_la_clase_de_mayor_probabilidad():
    t = pd.DataFrame({"real": ["a", "b"], "m_p0": [0.9, 0.9], "m_p1": [0.1, 0.1], "dummy_p0": [1, 1],
                      "dummy_p1": [0, 0]})
    A = cm.aciertos(t, ["a", "b"])
    assert list(A.columns) == ["m"] and A["m"].tolist() == [True, False]


def test_diferencia_sin_variacion_entre_drones_tiene_ic_degenerado():
    a, b = np.array([True, True, True, True]), np.array([True, False, True, False])
    dif, ic = cm.diferencia_bootstrap(a, b, np.array(["d1", "d1", "d2", "d2"]), B=50)
    assert dif == 50 and np.allclose(ic, [50, 50])
