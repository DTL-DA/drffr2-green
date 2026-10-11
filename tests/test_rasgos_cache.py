"""Los rasgos de la caché deben quedar alineados fila a fila con el manifiesto."""
import json

import numpy as np
import pandas as pd

from drffr2 import rasgos, rasgos_cache


def test_potencia_en_db():
    v = np.zeros((2, 2, 64), dtype=np.float16)
    v[0, 0] = 0.125        # exacto en float16; potencia 0,015625 -> -18,0618 dB
    v[1, 0], v[1, 1] = 0.125, 0.125    # potencia 0,03125 -> -15,0515 dB
    assert np.allclose(rasgos.potencia_dB(v), [-18.0618, -15.0515], atol=1e-3)


def test_rasgos_alineados_con_el_manifiesto(tmp_path):
    rng = np.random.default_rng(0)
    filas, ventanas = [], []
    for k in range(2):
        v = (0.1 * rng.normal(size=(5, 2, 512))).astype(np.float16)
        np.save(tmp_path / f"arch{k}.npy", v)
        ventanas.append(v)
        filas += [{"archivo": f"arch{k}.mat", "particion": "entrenamiento", "indice_corte": i} for i in range(5)]
    pd.DataFrame(filas).to_csv(tmp_path / "manifiesto_cortes.csv", index=False)

    todos = rasgos_cache.extraer_rasgos(tmp_path, procesos=1)
    esperado = np.column_stack([rasgos.rasgos_escalares(np.concatenate(ventanas)),
                                rasgos.potencia_dB(np.concatenate(ventanas))])
    assert todos.shape == (10, 14) and np.array_equal(todos, esperado)
    assert json.loads((tmp_path / "rasgos_columnas.json").read_text(encoding="utf-8"))[-1] == "potencia_dB"
    assert np.array_equal(np.load(tmp_path / "rasgos.npy"), todos)
