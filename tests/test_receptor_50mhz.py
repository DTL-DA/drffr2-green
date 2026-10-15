"""Receptor de 50 MHz: el diezmado conserva lo que cabe en la banda y atenúa lo que queda fuera."""
import numpy as np

from drffr2.receptor_50mhz import diezmar


def _potencia_en(x, fs, f):
    espectro = np.abs(np.fft.fft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.fftfreq(len(x), 1 / fs)
    return espectro[np.argmin(np.abs(freqs - f))]


def test_diezmar_conserva_la_banda_y_filtra_lo_de_afuera():
    fs, n = 100e6, 2 ** 16
    t = np.arange(n) / fs
    dentro = np.exp(2j * np.pi * 10e6 * t)          # cabe en los 50 MHz (de -25 a +25 MHz)
    fuera = np.exp(2j * np.pi * 40e6 * t)           # queda fuera: sin filtro se plegaría a -10 MHz
    y = diezmar(dentro + fuera, 2)
    assert len(y) == n // 2
    p_dentro, p_plegado = _potencia_en(y, fs / 2, 10e6), _potencia_en(y, fs / 2, -10e6)
    assert 10 * np.log10(p_dentro / p_plegado) > 40
