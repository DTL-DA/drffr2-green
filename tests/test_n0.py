"""N0: carga de tareas y entrenamiento sobre una caché de rasgos sintética."""
import json

import numpy as np
import pandas as pd

from drffr2 import n0
from drffr2.rasgos_cache import NOMBRES_COLUMNAS


def _cache_sintetica(tmp_path):
    rng = np.random.default_rng(0)
    modelos, estados, particiones = [], [], []
    for modelo in ("mavic3", "mini4PRO"):
        for estado in ("c1", "c2", "c10"):
            for particion, n in (("entrenamiento", 30), ("validacion", 10), ("prueba", 10)):
                modelos += [modelo] * n; estados += [estado] * n; particiones += [particion] * n
    man = pd.DataFrame({"archivo": [f"{m}_{e}.mat" for m, e in zip(modelos, estados)], "modelo": modelos,
                        "estado": estados, "particion": particiones})
    X = rng.normal(size=(len(man), len(NOMBRES_COLUMNAS))).astype(np.float32)
    X[:, 0] += man["modelo"].eq("mini4PRO").to_numpy() * 8.0       # señal que separa los modelos
    X[:, -1] += man["estado"].map({"c1": 0.0, "c2": 3.0, "c10": 6.0}).to_numpy()    # potencia: separa los estados
    man.to_csv(tmp_path / "manifiesto_cortes.csv", index=False)
    np.save(tmp_path / "rasgos.npy", X)
    return man, X


def test_cargar_tarea_estado_y_modelo(tmp_path):
    man, X = _cache_sintetica(tmp_path)
    Xe, ye, pe, clases_e, cols_e = n0.cargar_tarea(tmp_path, "estado")
    assert Xe.shape[1] == 14 and clases_e == ["c1", "c2", "c10"] and cols_e[-1] == "potencia_dB"    # orden natural
    Xm, ym, pm, clases_m, cols_m = n0.cargar_tarea(tmp_path, "modelo")
    assert Xm.shape[1] == 13 and "potencia_dB" not in cols_m and clases_m == ["mavic3", "mini4PRO"]
    assert set(pm) == {"entrenamiento", "validacion", "prueba"}


def test_correr_escribe_reportes_y_resuelve_la_tarea(tmp_path, monkeypatch):
    _cache_sintetica(tmp_path)
    monkeypatch.setattr(n0, "CANDIDATOS", {"chico": dict(learning_rate=0.2, max_iter=30, max_leaf_nodes=7,
                                                         min_samples_leaf=5, l2_regularization=0.0, max_features=1.0)})
    mejor, m_pru = n0.correr(tmp_path, "modelo", tmp_path / "rep")
    assert mejor == "chico" and m_pru["accuracy"] > 0.9
    resumen = json.loads((tmp_path / "rep" / "n0_modelo.json").read_text(encoding="utf-8"))
    assert resumen["elegida"] == "chico" and (tmp_path / "rep" / "n0_modelo_matriz_confusion.csv").exists()
    assert (tmp_path / "modelos" / "n0_modelo.joblib").exists()
