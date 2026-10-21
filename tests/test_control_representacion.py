"""Control de H1: reducción de la imagen y prueba de signos por dron."""
import numpy as np

from drffr2 import control_representacion as cr


def test_reducir_promedia_celdas_de_7_por_7():
    imagenes = np.zeros((2, 224, 224, 3), dtype=np.uint8)
    imagenes[0, :7, :7, 0] = 70
    X = cr.reducir(imagenes)
    assert X.shape == (2, 32 * 32 * 3)
    assert X[0, 0] == 70 and X[0, 1] == 0 and not X[1].any()


def test_signos_por_dron_cuenta_drones_y_no_capturas():
    a = np.array([1, 1, 1, 1, 1, 0], bool)
    b = np.array([0, 0, 0, 1, 1, 1], bool)
    r = cr.signos_por_dron(a, b, ["d1", "d1", "d1", "d2", "d2", "d3"])
    assert (r["drones_mejor_a"], r["drones_mejor_b"], r["empates"]) == (1, 1, 1)
    assert r["p_valor"] == 1.0
