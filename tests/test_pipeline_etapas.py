"""Pipeline por etapas: combinaciones, construcción de cada pipeline, balanceo solo en el ajuste y EDA del balance."""
import numpy as np
import pandas as pd
import pytest

from drffr2 import pipeline_etapas as pe

CFG = {"semilla": 42, "logistica_tol": 1e-3,
       "etapa1_modelos": {"knn": {"n_neighbors": [3, 5]}, "naive_bayes": {}, "logistica": {"C": [0.1, 1], "l1_ratio": [0, 1]},
                          "arbol": {"max_depth": [3]}, "random_forest": {"min_samples_leaf": [1]}},
       "etapa2_balanceo": {"sin_balanceo": {}, "smote": {"k_neighbors": 5}, "adasyn": {"n_neighbors": 5},
                           "class_weight": {}},
       "no_aplica": [["knn", "class_weight"]]}


def desbalanceados(n=(60, 40, 20), semilla=0):
    rng = np.random.default_rng(semilla)
    X = np.vstack([rng.normal(loc=2 * c, size=(k, 4)) for c, k in enumerate(n)])
    return X, np.repeat(np.arange(len(n)), n)


def test_combinaciones_son_el_producto_menos_knn_con_class_weight():
    combos = pe.combinaciones(CFG)
    assert len(combos) == 5 * 4 - 1
    assert ("knn", "class_weight") not in combos and ("naive_bayes", "class_weight") in combos


def test_grilla_es_el_producto_de_los_hiperparametros():
    assert pe.grilla(CFG, "logistica") == [{"C": 0.1, "l1_ratio": 0}, {"C": 0.1, "l1_ratio": 1},
                                           {"C": 1, "l1_ratio": 0}, {"C": 1, "l1_ratio": 1}]
    assert pe.grilla(CFG, "naive_bayes") == [{}]


@pytest.mark.parametrize("modelo,balanceo", pe.combinaciones(CFG))
def test_cada_combinacion_entrega_probabilidades_de_las_tres_clases(modelo, balanceo):
    X, y = desbalanceados()
    P = pe.crear(modelo, balanceo, pe.grilla(CFG, modelo)[0], CFG).fit(X, y).predict_proba(X[:7])
    assert P.shape == (7, 3) and np.allclose(P.sum(axis=1), 1)


def test_knn_con_class_weight_y_tecnica_desconocida_fallan():
    with pytest.raises(ValueError):
        pe.crear("knn", "class_weight", {}, CFG)
    with pytest.raises(ValueError):
        pe.crear("arbol", "submuestreo_magico", {}, CFG)


def test_smote_iguala_las_clases_solo_al_ajustar():
    X, y = desbalanceados()
    p = pe.crear("logistica", "smote", {"C": 1, "l1_ratio": 0}, CFG)
    Xb, yb = p.named_steps["balanceo"].fit_resample(p.named_steps["escala"].fit_transform(X), y)
    assert np.bincount(yb).tolist() == [60, 60, 60]
    p.fit(X, y)
    assert len(p.predict(X)) == len(X)         # en la predicción el remuestreo no agrega ni quita filas


def test_adasyn_deja_igual_la_clase_casi_balanceada_en_vez_de_fallar():
    from imblearn.over_sampling import ADASYN

    X, y = desbalanceados(n=(300, 299, 100))       # a la clase 1 le falta una ventana: el redondeo da cero
    with pytest.raises(ValueError):
        ADASYN(random_state=42).fit_resample(X, y)
    s = pe.ADASYNPorClase(random_state=42)
    Xb, yb = s.fit_resample(X, y)
    assert s.omitidas_ == [1] and np.bincount(yb)[:2].tolist() == [300, 299]
    assert abs(np.bincount(yb)[2] - 300) <= 15      # ADASYN redondea por ventana: llega cerca de la mayoritaria
    assert np.array_equal(Xb[:len(X)], X)            # las ventanas originales no cambian


def test_naive_bayes_balanceado_usa_previas_uniformes():
    X, y = desbalanceados()
    nb = pe.crear("naive_bayes", "class_weight", {}, CFG).fit(X, y).named_steps["clasificador"]
    assert np.allclose(nb.class_prior_, 1 / 3)


@pytest.mark.parametrize("balanceo", ["smote", "adasyn"])
def test_misma_semilla_mismas_probabilidades(balanceo):
    X, y = desbalanceados()
    a = pe.crear("random_forest", balanceo, {"min_samples_leaf": 1}, CFG).fit(X, y).predict_proba(X)
    b = pe.crear("random_forest", balanceo, {"min_samples_leaf": 1}, CFG).fit(X, y).predict_proba(X)
    assert np.array_equal(a, b)


def test_icc_es_uno_con_grupos_constantes_y_cerca_de_cero_con_ruido():
    grupos = np.repeat(np.arange(30), 20)
    assert pe.icc(np.repeat(np.arange(30.0), 20), grupos) == pytest.approx(1.0)
    assert abs(pe.icc(np.random.default_rng(0).normal(size=600), grupos)) < 0.05


def test_vecinos_de_capturas_compactas_son_de_la_misma_captura():
    rng = np.random.default_rng(1)
    centros = rng.normal(scale=50, size=(6, 3))
    X = np.vstack([c + rng.normal(scale=0.1, size=(20, 3)) for c in centros])
    archivo = np.repeat([f"a{i}" for i in range(6)], 20)
    unidad = np.repeat(["u0", "u1", "u2"], 40)
    y = np.repeat([0, 1], 60)
    t = pe.procedencia_vecinos(X, y, archivo, unidad, ["A", "B"], k=5)
    assert t["misma_captura"].min() == pytest.approx(100)
    assert np.allclose(t.sum(axis=1), 100)


def test_niveles_y_concentracion_por_dron():
    y = np.array([0, 0, 0, 0, 1, 1])
    unidad = np.array(["a", "a", "a", "b", "c", "c"])
    archivo = np.array(["a1", "a1", "a2", "b1", "c1", "c1"])
    t = pe.niveles(y, unidad, archivo, ["X", "Y"])
    assert t.loc["X"].tolist() == [4, 3, 2] and t.loc["Y"].tolist() == [2, 1, 1]
    c = pe.concentracion_por_dron(y, unidad, ["X", "Y"])
    assert c.loc["X", "dron_mayor"] == "a" and c.loc["X", "peso_mayor"] == pytest.approx(0.75)
    assert c.loc["X", "drones_efectivos"] == pytest.approx(1 / (0.75 ** 2 + 0.25 ** 2))


def test_comparar_balanceo_contra_sin_balanceo_del_mismo_modelo():
    archivos = [f"c{i}" for i in range(6)]
    real = ["A", "A", "A", "B", "B", "B"]
    filas = []
    for b, aciertos in [("sin_balanceo", [1, 1, 1, 0, 0, 1]), ("smote", [1, 1, 1, 1, 1, 1])]:
        for a, r, ok in zip(archivos, real, aciertos):
            p = [0.9, 0.1] if (r == "A") == bool(ok) else [0.1, 0.9]
            filas.append({"archivo": a, "modelo": "arbol", "balanceo": b, "p0": p[0], "p1": p[1], "real": r,
                          "unidad": a})
    t = pe.comparar_balanceo(pd.DataFrame(filas), ["A", "B"], {"semilla": 42}, B=50)
    assert len(t) == 1 and t.loc[0, "balanceo"] == "smote"
    assert t.loc[0, "capturas_solo_balanceo"] == 2 and t.loc[0, "capturas_solo_sin_balanceo"] == 0
    assert t.loc[0, "delta_exactitud_puntos"] == pytest.approx(100 * 2 / 6)


def test_huella_de_clases_no_depende_del_orden_de_las_filas():
    d = pd.DataFrame({"modelo": ["arbol"] * 3, "balanceo": ["smote"] * 3, "archivo": ["c", "a", "b"],
                      "p0": [0.2, 0.7, 0.4], "p1": [0.8, 0.3, 0.6]})
    assert pe.huella(d, ["A", "B"]) == pe.huella(d.iloc[::-1], ["A", "B"])
