"""Costo: FLOPs de la FFT, contador de FLOPs de las redes y cronómetro."""
import math

import pytest

from drffr2 import costo


def test_fft_flops_de_un_segmento_de_80_ms():
    n_fft = 1 + (8_000_000 - 1024) // 904
    assert costo.fft_flops(8_000_000) == pytest.approx(n_fft * 5 * 1024 * 10)
    assert costo.fft_flops(2048, 1024, 0) == pytest.approx(2 * 5 * 1024 * math.log2(1024))


def test_flops_de_una_capa_lineal():
    torch = pytest.importorskip("torch")
    capa = torch.nn.Conv2d(3, 4, kernel_size=1, bias=False)
    assert costo.flops_red(capa, entrada=(1, 3, 8, 8)) == pytest.approx(2 * 3 * 4 * 8 * 8)


def test_cronometrar_entrega_mediana_y_cpu():
    r = costo.cronometrar(lambda: sum(range(10000)), repeticiones=3, calentamiento=1)
    assert r["ms"] >= 0 and r["cpu_ms"] >= 0 and r["ms_iqr"][0] <= r["ms_iqr"][1]
