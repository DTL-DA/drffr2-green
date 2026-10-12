"""N2: tamaño y costo de la red, y entrenamiento sobre espectrogramas sintéticos."""
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")    # el CI liviano no instala torch

from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from drffr2 import n2  # noqa: E402


def test_tamano_y_costo_con_entrada_de_128_x_97():
    m = n2.CNN2DDiminuta(26).eval()
    assert sum(p.numel() for p in m.parameters()) < 30_000
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        salida = m(torch.zeros(1, 1, 128, 97))
    assert salida.shape == (1, 26)
    assert fc.get_total_flops() < 10e6      # menos de 10 MFLOPs por decisión (EfficientNet-B0: 769 MFLOPs)


def _espectros_sinteticos(tmp_path):
    rng = np.random.default_rng(0)
    filas = []
    for modelo, banda in (("mavic3", 30), ("mini4PRO", 90)):
        for estado in ("c1", "c2"):
            S = rng.normal(-60, 2, size=(40, 128, 97)).astype(np.float16)
            S[:, banda - 4:banda + 4, :] += 30            # cada dron ocupa una banda distinta
            np.save(tmp_path / f"{modelo}_{estado}.npy", S)
            for particion, n in (("entrenamiento", 24), ("validacion", 8), ("prueba", 8)):
                filas += [{"archivo": f"{modelo}_{estado}.mat", "modelo": modelo, "estado": estado,
                           "particion": particion}] * n
    pd.DataFrame(filas).to_csv(tmp_path / "manifiesto_cortes.csv", index=False)


def test_permutacion_solo_para_deteccion(tmp_path):
    _espectros_sinteticos(tmp_path)
    with pytest.raises(ValueError):
        n2.correr(tmp_path, "modelo", tmp_path / "rep", tmp_path / "rapida", epocas=1, lote=16, hilos=2,
                  permutar_grupos=1)


def test_entrena_y_resuelve_el_modelo_de_dron(tmp_path):
    _espectros_sinteticos(tmp_path)
    m_val, m_pru = n2.correr(tmp_path, "modelo", tmp_path / "rep", tmp_path / "rapida", epocas=4, lote=16, lr=3e-3,
                             hilos=2, paciencia=3)
    assert m_pru["accuracy"] > 0.9
    r = json.loads((tmp_path / "rep" / "n2_modelo_ancho8.json").read_text(encoding="utf-8"))
    assert r["normalizacion_por_corte"] is True and r["parametros"] < 30_000
