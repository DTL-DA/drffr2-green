"""Modelos no vistos: veredicto de la hipótesis de la generación del enlace con los umbrales registrados."""
import pandas as pd

from drffr2.modelos_no_vistos import evaluar_hipotesis

PRED = {"mini3pro": "mavicAir2s", "mavic3": "mavicAir2s", "mavic3C": "mavicAir2s", "mini5PRO": "mini4PRO"}
UMB = {"modelos_minimos": 3, "proporcion_apoyada": 0.6667, "proporcion_refutada": 0.3333}


def capturas(asignacion):
    return pd.DataFrame([{"modelo": m, "predicho": c} for m, cs in asignacion.items() for c in cs])


def test_apoyada_refutada_y_no_concluyente():
    todo = {m: [c] * 4 for m, c in PRED.items()}
    assert evaluar_hipotesis(capturas(todo), PRED, UMB)["veredicto"] == "apoyada"
    nada = {m: ["mavicAir2"] * 4 for m in PRED}
    assert evaluar_hipotesis(capturas(nada), PRED, UMB)["veredicto"] == "refutada"
    mitad = {m: [c, c, "mavicAir2", "mavicAir2"] for m, c in PRED.items()}
    r = evaluar_hipotesis(capturas(mitad), PRED, UMB)
    assert r["veredicto"] == "no concluyente" and r["modelos_que_apoyan"] == 0 and r["proporcion_conjunta"] == 0.5


def test_modelo_sin_prediccion_no_cuenta():
    a = {**{m: [c] * 4 for m, c in PRED.items()}, "mavic3S": ["mavicAir2"] * 7}
    r = evaluar_hipotesis(capturas(a), PRED, UMB)
    assert r["proporcion_conjunta"] == 1.0 and "mavic3S" not in r["por_modelo"]
