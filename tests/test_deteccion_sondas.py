"""Generadores sintéticos de las sondas: forma, ancho de banda del Wi-Fi y canal."""
import numpy as np
import pytest

pytest.importorskip("torch")    # el módulo importa N2

from drffr2 import deteccion_sondas as ds  # noqa: E402


def test_ruido_complejo():
    r = ds.ruido_complejo(3, np.random.default_rng(0), muestras=10_000)
    assert r.shape == (3, 2, 10_000)
    assert abs(np.mean(r[:, 0] ** 2 + r[:, 1] ** 2) - 1.0) < 0.05


def test_wifi_sintetico_ocupa_unos_16_mhz_en_su_canal():
    rng = np.random.default_rng(1)
    cortes, desp = ds.wifi_sintetico(6, rng, snr_db=(30, 30))
    assert cortes.shape == (6, 2, 100_000) and set(desp) <= {-25e6, 0.0, 25e6}
    f = np.fft.fftshift(np.fft.fftfreq(4096, 1 / 100e6))
    for c, d in zip(cortes, desp):
        z = (c[0] + 1j * c[1])[:4096 * 20].reshape(20, 4096)
        P = np.fft.fftshift((np.abs(np.fft.fft(z, axis=1)) ** 2).mean(axis=0))
        ocupadas = f[P > P.max() / 10]                     # dentro de 10 dB del máximo
        assert abs(np.median(ocupadas) - d) < 3e6           # centrado en su canal
        assert 12e6 < ocupadas.max() - ocupadas.min() < 22e6    # ~16,25 MHz (52 subportadoras de 312,5 kHz)
