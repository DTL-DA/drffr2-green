"""N1: arquitectura, consolidación de ventanas y entrenamiento sobre una caché sintética."""
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")    # el CI liviano no instala torch

from drffr2 import n1  # noqa: E402
from drffr2.rasgos_cache import NOMBRES_COLUMNAS

L = 1024


def _cache_sintetica(tmp_path):
    rng = np.random.default_rng(0)
    t = np.arange(L) / 100e6
    filas, bloques, rasgos = [], [], []
    for modelo, f in (("mavic3", 5e6), ("mini4PRO", 17e6)):
        for estado in ("c1", "c2"):
            v = np.empty((60, 2, L), dtype=np.float16)
            for k in range(60):
                z = 0.1 * np.exp(2j * np.pi * (f + rng.normal() * 2e5) * t) + 0.02 * (rng.normal(size=L) + 1j * rng.normal(size=L))
                v[k, 0], v[k, 1] = z.real, z.imag
            archivo = f"{modelo}_{estado}.mat"
            np.save(tmp_path / f"{modelo}_{estado}.npy", v)
            for particion, n in (("entrenamiento", 36), ("validacion", 12), ("prueba", 12)):
                filas += [{"archivo": archivo, "modelo": modelo, "estado": estado, "particion": particion}] * n
    man = pd.DataFrame(filas)
    man.to_csv(tmp_path / "manifiesto_cortes.csv", index=False)
    np.save(tmp_path / "rasgos.npy", rng.normal(size=(len(man), len(NOMBRES_COLUMNAS))).astype(np.float32))
    return man


def test_arquitectura_con_16384_muestras():
    m = n1.CNN1D(26, 16384)
    assert sum(p.numel() for p in m.parameters()) == 436970 + 224    # 436 970 sin BatchNorm + 2 x (16 + 32 + 64)
    assert m(torch.zeros(2, 2, 16384)).shape == (2, 26)
    assert n1.CNN1D(26, 16384, con_potencia=True)(torch.zeros(2, 2, 16384), torch.zeros(2)).shape == (2, 26)


def test_consolidar_conserva_el_orden_del_manifiesto(tmp_path):
    man = _cache_sintetica(tmp_path)
    destinos = n1.consolidar_ventanas(tmp_path, man, tmp_path / "rapida")
    ent = np.load(destinos["entrenamiento"], mmap_mode="r")
    assert ent.shape == (4 * 36, 2, L) and np.load(destinos["prueba"], mmap_mode="r").shape == (4 * 12, 2, L)
    primero = np.load(tmp_path / "mavic3_c1.npy")
    assert np.array_equal(ent[0], primero[0]) and np.array_equal(ent[35], primero[35])
    assert np.array_equal(np.load(destinos["validacion"], mmap_mode="r")[0], primero[36])


def test_entrena_y_resuelve_la_tarea_de_modelo(tmp_path):
    _cache_sintetica(tmp_path)
    m_val, m_pru = n1.correr(tmp_path, "modelo", tmp_path / "rep", tmp_path / "rapida", epocas=3, lote=24, lr=3e-3,
                             hilos=2, reanudar=False)
    assert m_pru["accuracy"] > 0.9
    resumen = json.loads((tmp_path / "rep" / "n1_modelo.json").read_text(encoding="utf-8"))
    assert resumen["parametros"] > 0 and len(resumen["historia"]) == 3
    assert (tmp_path / "modelos" / "n1_modelo.pt").exists()


def test_parada_temprana():
    h = [{"val_f1": f} for f in (0.3, 0.5, 0.4, 0.45, 0.49)]    # la mejor es la época 2 y pasaron 3
    assert n1._debe_parar(h, 3) and not n1._debe_parar(h, 4) and not n1._debe_parar(h, None)
    assert not n1._debe_parar([], 3)
