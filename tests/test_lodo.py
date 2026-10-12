"""Un dron fuera: un rasgo que solo identifica la grabación debe fallar al sacar el dron."""
import numpy as np
import pandas as pd

from drffr2 import lodo, n0
from drffr2.rasgos_cache import NOMBRES_COLUMNAS


def test_detecta_un_atajo_de_grabacion(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    filas, X = [], []
    for dron in ("d1", "d2", "d3", "d4", "d5", "d6"):
        for estado in ("c1", "c2", "c3", "c4"):
            huella = rng.normal(size=len(NOMBRES_COLUMNAS)) * 5    # firma propia de cada grabación (dron, estado)
            for particion, n in (("entrenamiento", 20), ("validacion", 5), ("prueba", 10)):
                filas += [{"archivo": f"{dron}_{estado}.mat", "modelo": dron, "estado": estado, "particion": particion}] * n
                X.append(huella + rng.normal(size=(n, len(NOMBRES_COLUMNAS))) * 0.1)
    pd.DataFrame(filas).to_csv(tmp_path / "manifiesto_cortes.csv", index=False)
    np.save(tmp_path / "rasgos.npy", np.concatenate(X).astype(np.float32))
    h = dict(learning_rate=0.2, max_iter=30, max_leaf_nodes=7, min_samples_leaf=5, l2_regularization=0.0,
             max_features=1.0)
    r = lodo.lodo(tmp_path, "estado", h)
    assert r["accuracy_media_particion_autores"] > 0.95      # con la grabación vista, acierta
    assert r["accuracy_media_dron_fuera"] < 0.6              # sin la grabación, el atajo no sirve (azar: 0,25)
    assert len(r["por_dron"]) == 6 and n0.CANDIDATOS["amplio"]["max_leaf_nodes"] == 63
