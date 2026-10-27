"""Sobreajuste: decisión por captura y diagnóstico con datos sintéticos separables."""
import numpy as np

from drffr2 import sobreajuste as so


def test_por_captura_promedia_los_segmentos_de_cada_captura():
    P = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7]])
    archivo = np.array(["a", "a", "b", "b"])
    reales, decididas = so.por_captura(P, archivo, np.array([0, 0, 1, 1]))
    assert reales.tolist() == [0, 1] and decididas.tolist() == [0, 1]


def test_redundancia_detecta_columnas_repetidas():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(500, 3))
    X = np.hstack([base, base + 1e-3 * rng.normal(size=(500, 3))])   # 6 rasgos que en realidad son 3
    rd = so.redundancia(X)
    assert rd["componentes"]["95"] == 3 and rd["pares_r_mayor_0_8_pct"] > 0


def test_diagnostico_con_clases_separables_no_tiene_brecha():
    rng = np.random.default_rng(0)
    unidad = np.repeat([f"u{k}" for k in range(6)], 20)
    y = np.repeat([0, 1, 2, 0, 1, 2], 20)
    X = rng.normal(size=(120, 3)) + 10 * np.eye(3)[y]
    archivo = np.array([f"{u}_{i // 5}" for i, u in enumerate(unidad)])
    res = so.diagnosticar(X, y, unidad, archivo, {f"u{k}": 1.0 for k in range(6)})
    assert res["entrenamiento"]["captura"] == 1.0 and res["fuera_de_pliegue"]["captura"] == 1.0
    assert np.trace(res["matriz_confusion_captura"]) == 24
