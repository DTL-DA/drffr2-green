"""Evaluación de detección: umbral por falsas alarmas, acumulación de K cortes y métricas."""
import numpy as np
import pandas as pd

from drffr2 import deteccion_eval as de


def test_umbral_respeta_la_tasa_de_falsas_alarmas():
    neg = np.arange(200, dtype=float)               # puntajes de 200 negativos
    u = de.umbral_por_falsas_alarmas(neg, 0.01)     # se permiten 2 falsas alarmas
    assert (neg > u).sum() == 2


def _manifiesto():
    filas = []
    for particion in ("validacion", "prueba"):
        for unidad, clase in (("dronA", "dron"), ("dronB", "dron"), ("ambiente", "no_dron")):
            for t in range(2):
                filas += [{"particion": particion, "unidad": unidad, "clase": clase, "tramo": f"{particion}_{unidad}_{t}",
                           "indice_corte": j} for j in range(20)]
    return pd.DataFrame(filas)


def test_agregar_bloques_completos_dentro_de_cada_tramo():
    m = _manifiesto()
    v = m[m.particion == "validacion"]
    a = de.agregar(np.arange(len(v), dtype=float), v, 5)
    assert len(a) == 6 * (20 // 5)                    # 6 tramos de 20 cortes -> 4 bloques de 5 cada uno
    a7 = de.agregar(np.zeros(len(v)), v, 7)
    assert len(a7) == 6 * 2                           # solo bloques completos


def test_ventanas_deslizantes_dan_mas_decisiones():
    m = _manifiesto()
    v = m[m.particion == "validacion"]
    assert len(de.agregar(np.zeros(len(v)), v, 5, paso=1)) == 6 * (20 - 5 + 1)
    a = de.agregar(np.arange(len(v), dtype=float), v, 20, paso=1)
    assert len(a) == 6 and a.groupby("tramo").size().eq(1).all()


def test_detector_que_separa_bien():
    m = _manifiesto()
    rng = np.random.default_rng(0)
    puntajes = np.where(m["clase"] == "dron", 3.0, 0.0) + rng.normal(size=len(m)) * 0.3
    filas, por_unidad = de.evaluar(puntajes, m, 0.05, [1, 5])
    assert filas[0]["auc_prueba"] > 0.99 and filas[0]["pd_prueba"] > 0.95 and filas[0]["pfa_prueba"] <= 0.1
    assert set(por_unidad[1]) == {"dronA", "dronB"}
