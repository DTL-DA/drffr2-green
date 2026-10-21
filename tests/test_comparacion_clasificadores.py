"""Comparación de clasificadores: construcción de cada clasificador, grillas y tabla de métricas."""
import numpy as np
import pytest

from drffr2 import comparacion_clasificadores as cc

CFG = {"semilla": 42, "clasificadores": {"logistica": {"C": [0.1, 1]}, "lda": {}}}


@pytest.mark.parametrize("nombre,valor", [("logistica", 1.0), ("lda", None), ("knn", 5), ("svm_rbf", 1.0),
                                          ("random_forest", 1)])
def test_cada_clasificador_entrega_probabilidades_de_las_tres_clases(nombre, valor):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 4)), np.repeat([0, 1, 2], 20)
    P = cc.crear(nombre, valor, CFG).fit(X, y).predict_proba(X[:5])
    assert P.shape == (5, 3) and np.allclose(P.sum(axis=1), 1)


def test_clasificador_desconocido_falla():
    with pytest.raises(ValueError):
        cc.crear("arbol_magico", None, CFG)


def test_grilla_sin_hiperparametros_es_un_solo_valor():
    assert cc.grilla(CFG, "logistica") == [0.1, 1]
    assert cc.grilla(CFG, "lda") == [None]


def test_tabla_no_reporta_el_auc_de_la_clase_mayoritaria():
    metricas = {"accuracy": 0.5, "precision_macro": 0.5, "recall_macro": 0.5, "f1_macro": 0.5, "auc_macro_ovr": 0.1}
    resumen = {"modelos": {"dummy": {"nombre": cc.NOMBRES["dummy"], "representacion": "—", **metricas},
                           "knn": {"nombre": cc.NOMBRES["knn"], "representacion": "14 rasgos escalares", **metricas}}}
    t = cc.tabla_metricas(resumen).set_index("modelo")
    assert np.isnan(t.loc[cc.NOMBRES["dummy"], "auc_macro_ovr"])
    assert t.loc[cc.NOMBRES["knn"], "auc_macro_ovr"] == 0.1
