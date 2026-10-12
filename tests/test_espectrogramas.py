"""Espectrograma por bloques: forma, frecuencia del pico, nivel de potencia y extracción con caché."""
import h5py
import numpy as np
import pandas as pd

from drffr2 import espectrogramas as esp

FS = 100e6


def test_forma_y_pico_de_un_tono():
    t = np.arange(100_000) / FS
    f0 = 12.5e6    # cae justo en el bin 16 de 128 a partir del centro (12,5 MHz / 0,78125 MHz)
    z = np.exp(2j * np.pi * f0 * t)
    S = esp.espectrograma_bloques(z.real, z.imag)
    assert S.shape == (128, 97) and S.dtype == np.float32
    assert np.all(S.argmax(axis=0) == 64 + 16)


def test_nivel_de_ruido_blanco():
    rng = np.random.default_rng(0)
    i, q = rng.normal(size=100_000), rng.normal(size=100_000)     # potencia compleja 2 -> 3,01 dB
    P = 10 ** (esp.espectrograma_bloques(i, q) / 10)
    assert abs(10 * np.log10(P.mean()) - 3.01) < 0.1


def test_extraccion_alineada_con_el_manifiesto(tmp_path):
    rng = np.random.default_rng(1)
    n = 300_000
    i, q = rng.normal(size=n).astype("f4"), rng.normal(size=n).astype("f4")
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f.create_dataset("RF0_I", data=i[:, None], chunks=(16383, 1), compression="gzip")
        f.create_dataset("RF0_Q", data=q[:, None], chunks=(16383, 1), compression="gzip")
    man = pd.DataFrame({"archivo": ["a.h5"] * 3, "particion": ["entrenamiento", "prueba", "validacion"],
                        "inicio_muestra": [200_000, 0, 100_000]})
    esp.extraer_espectrogramas(man, {"a.h5": str(tmp_path / "a.h5")}, tmp_path / "e", procesos=1)
    S = np.load(tmp_path / "e" / "a.npy")
    assert S.shape == (3, 128, 97) and S.dtype == np.float16
    for k, s in enumerate(man["inicio_muestra"]):
        esperado = esp.espectrograma_bloques(i[s:s + 100_000], q[s:s + 100_000]).astype(np.float16)
        assert np.array_equal(S[k], esperado)
    assert esp._procesar_archivo((str(tmp_path / "a.h5"), "a.h5", man["inicio_muestra"].to_numpy(),
                                  str(tmp_path / "e" / "a.npy"), 100_000, 1024, 128))[2] is True
