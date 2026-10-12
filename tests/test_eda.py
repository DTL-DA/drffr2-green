"""EDA: lectura de encabezados de los .mat y rangos posibles de los rasgos."""
import h5py
import numpy as np

from drffr2 import eda, rasgos


def test_encabezado_de_un_mat(tmp_path):
    with h5py.File(tmp_path / "c.mat", "w") as f:
        for k, v in {"Fs": [[1e8]], "CenterFrequence": [[5.745e9]], "C": [[2]]}.items():
            f.create_dataset(k, data=np.array(v))
        for k, v in {"State": "hover", "U": "u1", "D": "d2", "Height": "10", "TD": "2024-01-01"}.items():
            f.create_dataset(k, data=np.array([[ord(c)] for c in v], np.uint16))
        f.create_dataset("RF0_I", data=np.zeros((10, 1), "f4"))
        f.create_dataset("RF0_Q", data=np.zeros((10, 1), "f4"))
    e = eda.encabezado(tmp_path / "c.mat")
    assert (e["estado"], e["canal"], e["receptor"], e["muestras_I"]) == ("hover", "c2", "u1", 10)


def test_rasgos_de_ruido_caen_en_sus_rangos():
    v = np.random.default_rng(0).normal(size=(20, 2, 4096)).astype(np.float32)
    X = rasgos.rasgos_escalares(v)
    for j, n in enumerate(rasgos.NOMBRES_RASGOS):
        if n in eda.RANGOS:
            lo, hi = eda.RANGOS[n]
            assert np.all((X[:, j] >= lo) & (X[:, j] <= hi)), n
