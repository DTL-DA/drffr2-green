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


def test_memoria_pico_no_es_menor_que_la_actual():
    pytest.importorskip("psutil")
    m = costo.memoria_mb()
    assert m["pico_mb"] >= m["actual_mb"] > 0


def test_estado_placa_entrega_los_tres_campos():
    e = costo.estado_placa()
    assert set(e) == {"temperatura_c", "frecuencia_mhz", "recorte"}
    assert e["temperatura_c"] is None or isinstance(e["temperatura_c"], float)


def test_combinar_corridas_toma_mediana_y_memoria_maxima():
    def medicion(ms, pico, hilos=1):
        return {"modelo": "goat3", "hilos": hilos, "carga_ms": 10.0, "lectura_ms": ms, "memoria": {"pico_mb": pico},
                "etapas": {"preparacion": {"ms": ms, "cpu_ms": ms}, "rasgos": {"ms": 2 * ms, "cpu_ms": 2 * ms}}}

    unidas = {r["hilos"]: r for r in costo.combinar_corridas(
        [medicion(100, 400), medicion(130, 450), medicion(110, 420), medicion(50, 300, hilos=4)])}
    assert unidas[1]["corridas"] == 3 and unidas[4]["corridas"] == 1
    assert unidas[1]["etapas"]["preparacion"]["ms"] == 110 and unidas[1]["etapas"]["rasgos"]["cpu_ms"] == 220
    assert unidas[1]["memoria"]["pico_mb"] == 450 and unidas[4]["etapas"]["preparacion"]["ms"] == 50


def test_medicion_valida_descarta_recorte_y_temperatura():
    def med(antes, despues, t=55.0):
        return {"placa_antes": {"recorte": antes, "temperatura_c": t},
                "placa_despues": {"recorte": despues, "temperatura_c": t}}

    assert costo.medicion_valida({"placa_antes": {"recorte": None}, "placa_despues": {"recorte": None}})   # x86
    assert costo.medicion_valida(med("0", "0"))
    assert costo.medicion_valida(med("50000", "50000"))          # bajo voltaje en el arranque, no durante la medición
    assert not costo.medicion_valida(med("0", "50000"))          # bajo voltaje durante la medición
    assert not costo.medicion_valida(med("0", "4"))              # recorte en ese momento
    assert not costo.medicion_valida(med("0", "0", t=81.0))
