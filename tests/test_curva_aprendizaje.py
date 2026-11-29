"""Curva de aprendizaje: selección de drones y segmentos, conteos, resumen y ganancia, con datos sintéticos."""
import numpy as np
import pandas as pd

from drffr2 import curva_aprendizaje as ca

MODELO_DE = {f"u{k}": k % 3 for k in range(9)}


def sinteticos(separacion=6.0, semilla=0):
    rng = np.random.default_rng(semilla)
    unidad = np.repeat(list(MODELO_DE), 12)
    y = np.array([MODELO_DE[u] for u in unidad])
    X = (rng.normal(size=(len(y), 4)) + separacion * np.eye(3, 4)[y]).astype(np.float32)
    archivo = np.array([f"{u}_{i % 3}" for i, u in enumerate(unidad)])
    return X, y, unidad, archivo, {u: 1.0 for u in MODELO_DE}


def test_elegir_drones_excluye_al_dron_y_cubre_todos_los_modelos():
    rng = np.random.default_rng(0)
    unidades = sorted(MODELO_DE)
    for _ in range(50):
        elegidos = ca.elegir_drones(unidades, MODELO_DE, "u0", 3, rng)
        assert len(set(elegidos)) == 3 and "u0" not in elegidos
        assert {MODELO_DE[u] for u in elegidos} == {0, 1, 2}
    assert set(ca.elegir_drones(unidades, MODELO_DE, "u0", 8, rng)) == set(unidades) - {"u0"}


def test_elegir_segmentos_toma_m_por_captura_solo_de_la_mascara():
    _, _, unidad, archivo, _ = sinteticos()
    salida = ca.elegir_segmentos(archivo, unidad != "u0", 2, np.random.default_rng(0))
    assert not salida[unidad == "u0"].any()
    assert (pd.Series(archivo[salida]).value_counts() == 2).all() and len(set(archivo[salida])) == 24


def test_medir_cuenta_aciertos_y_entropia():
    class Fijo:
        def predict_proba(self, X):
            return np.array([[0.5, 0.5], [0.9, 0.1], [0.2, 0.8], [0.4, 0.6]], dtype=np.float32)

    y, archivo = np.array([1, 0, 1, 0]), np.array(["a", "a", "b", "b"])
    m = ca.medir(Fijo(), np.zeros((4, 1)), y, archivo, np.ones(4, dtype=bool), "val")
    assert m["val_n_segmento"] == 4 and m["val_n_captura"] == 2 and m["val_aciertos_segmento"] == 2
    assert np.isclose(m["val_entropia"], -np.log([0.5, 0.9, 0.8, 0.4]).sum(), atol=1e-5)


def test_curva_drones_es_reproducible_y_con_el_maximo_hay_una_sola_repeticion():
    X, y, unidad, archivo, elegido = sinteticos(separacion=1.0)
    a = ca.curva_drones(X, y, unidad, archivo, elegido, MODELO_DE, tamanos=(3, 8), repeticiones=3)
    b = ca.curva_drones(X, y, unidad, archivo, elegido, MODELO_DE, tamanos=(3, 8), repeticiones=3)
    pd.testing.assert_frame_equal(a, b)
    assert len(a[a["drones"] == 3]) == 3 * 9 and len(a[a["drones"] == 8]) == 9


def test_resumir_acumula_sobre_los_pliegues_de_cada_repeticion():
    base = {"ent_n_segmento": 10, "ent_aciertos_segmento": 10, "ent_n_captura": 2, "ent_aciertos_captura": 2, "ent_entropia": 1.0}
    filas = pd.DataFrame([
        {"k": 3, "repeticion": 0, "dron_fuera": "a", "val_n_segmento": 10, "val_aciertos_segmento": 10, "val_n_captura": 2,
         "val_aciertos_captura": 2, "val_entropia": 1.0, **base},
        {"k": 3, "repeticion": 0, "dron_fuera": "b", "val_n_segmento": 30, "val_aciertos_segmento": 0, "val_n_captura": 6,
         "val_aciertos_captura": 0, "val_entropia": 3.0, **base}])
    r = ca.resumir(filas, "k")[0]
    assert r["val_exactitud_segmento"] == 25 and r["val_exactitud_captura"] == 25 and r["val_entropia"] == 0.1
    assert r["ent_exactitud_captura"] == 100 and r["ent_entropia"] == 0.1 and r["segmentos_entrenamiento"] == 10


def test_ganancia_promedia_repeticiones_y_remuestrea_drones():
    filas = pd.DataFrame([{"drones": k, "repeticion": r, "dron_fuera": u, "val_n_captura": 10,
                           "val_aciertos_captura": aciertos}
                          for u in ("a", "b", "c", "d") for k, r, aciertos in ((3, 0, 4), (3, 1, 6), (19, 0, 10))])
    g = ca.ganancia(filas, 3, 19, B=200)
    assert g["puntos"] == 50 and g["IC95"] == [50, 50]


def test_pendiente_error_es_la_de_la_ley_de_potencias():
    # el error se reduce a la mitad al duplicar los drones: pendiente -1 en ejes log-log, en cada remuestreo
    filas = pd.DataFrame([{"drones": k, "repeticion": 0, "dron_fuera": u, "val_n_segmento": 100,
                           "val_aciertos_segmento": 100 - errores, "val_entropia": errores / 10.0}
                          for u in ("a", "b", "c") for k, errores in ((5, 40), (10, 20))])
    for metrica in ("segmento", "entropia"):
        p = ca.pendiente_error(filas, 5, 10, metrica, B=200)
        assert np.isclose(p["pendiente"], -1) and np.allclose(p["IC95"], -1)


def test_pendiente_error_de_una_curva_plana_es_cero():
    filas = pd.DataFrame([{"drones": k, "repeticion": 0, "dron_fuera": u, "val_n_segmento": 100, "val_aciertos_segmento": 90,
                           "val_entropia": 1.0} for u in ("a", "b") for k in (5, 10)])
    assert ca.pendiente_error(filas, 5, 10, B=100)["pendiente"] == 0


def test_camino_lbfgs_llega_al_ajuste_completo():
    X, y, unidad, archivo, elegido = sinteticos(separacion=1.0)
    camino = ca.camino_lbfgs(X, y, unidad, archivo, elegido, iteraciones=(1, 200))
    r = {f["iteracion"]: f for f in ca.resumir(camino, "iteracion")}
    assert r[200]["ent_entropia"] < r[1]["ent_entropia"]
    completo = pd.DataFrame([{"repeticion": 0, "dron_fuera": h, "t": 200,
                              **ca.evaluar(X.astype(np.float64), y, archivo, unidad != h, unidad == h, 1.0, max_iter=200, tol=1e-8)}
                             for h in sorted(elegido)])
    assert np.isclose(r[200]["val_entropia"], ca.resumir(completo, "t")[0]["val_entropia"])


def test_verificar_convergencia_en_datos_separables_no_cambia_decisiones():
    X, y, unidad, archivo, elegido = sinteticos()
    c = ca.verificar_convergencia(X, y, unidad, archivo, elegido)
    assert c["decisiones_que_cambian"] == {"segmentos": 0, "capturas": 0}
    assert c["iteraciones"]["maximo"] <= c["iteraciones_tolerancia_1e-8"]["maximo"]
    assert [f["tolerancia"] for f in c["por_tolerancia"]] == ["1e-4", "1e-8"]
    assert c["por_tolerancia"][0]["val_exactitud_captura"] == c["por_tolerancia"][1]["val_exactitud_captura"]
