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


def test_segmentos_requisito_distintos_reproducibles_y_solo_de_prueba():
    import pandas as pd

    manifiesto = pd.DataFrame({"archivo": [f"c{i}.mat" for i in range(6)],
                               "particion": ["prueba", "entrenamiento"] * 3})
    pares = costo.segmentos_requisito(manifiesto, 20, segmentos_por_captura=17, semilla=42)
    assert len(set(pares)) == 20 and pares == sorted(pares)
    assert {a for a, _ in pares} <= {"c0.mat", "c2.mat", "c4.mat"} and all(0 <= k < 17 for _, k in pares)
    assert pares == costo.segmentos_requisito(manifiesto, 20, segmentos_por_captura=17, semilla=42)


def test_evaluar_requisito_elige_el_mayor_n_que_cumple():
    ev = costo.evaluar_requisito(1.0, [1, 2, 4, 8, 17], 0.08, 6.75)
    assert [f["cumple"] for f in ev["filas"]] == [True, True, True, False, False]   # 4 x 1,08 = 4,32 s
    assert ev["unidad_decision_segmentos"] == 4
    assert ev["filas"][-1]["latencia_s"] == pytest.approx(17 * 1.08)
    assert costo.evaluar_requisito(7.0, [1, 2], 0.08, 6.75)["unidad_decision_segmentos"] is None


def test_requisito_junta_corridas_validas_y_descarta_las_de_recorte(tmp_path):
    import json

    (tmp_path / "latencia").mkdir()

    def guardar(nombre, hilos, segundos, recorte="0x0"):
        placa = {"recorte": recorte, "temperatura_c": 55.0}
        (tmp_path / "latencia" / nombre).write_text(json.dumps(
            {"hilos": hilos, "segundos": segundos, "placa_antes": {"recorte": "0x0", "temperatura_c": 55.0},
             "placa_despues": placa}), encoding="utf-8")

    guardar("corrida1_hilos1.json", 1, [1.0] * 50)
    guardar("corrida2_hilos1.json", 1, [1.2] * 50)
    guardar("corrida1_hilostodos.json", 4, [0.9] * 50, recorte="0x50000")      # bajo voltaje durante la medición
    cfg = {"reportes": str(tmp_path), "requisito": {
        "modelo": "mobilenet_small_numpy_logistica", "latencia_max_s": 6.75, "percentil": 95,
        "duracion_segmento_s": 0.08, "curva_segmentos": [1, 2, 4, 8, 17], "sensibilidad": [[13.5, 2], [20, 1.5]],
        "exactitud": {"fuente": "reports/espectrograma_numpy/resumen.json", "clave": "procedimiento"}}}
    r = costo.requisito(cfg)
    assert r["descartadas"] == ["corrida1_hilostodos.json"] and r["hilos_despliegue"] == 1
    assert r["segmentos_por_hilos"] == {1: 100} and r["p95_segmento_s_por_hilos"][1] == pytest.approx(1.2)
    assert r["unidad_decision_segmentos"] == 4 and r["cumple"]                  # 4 x 1,28 = 5,12 s
    assert r["filas"][2]["exactitud"] == pytest.approx(0.9823, abs=1e-4)
    assert [s["unidad_decision_segmentos"] for s in r["sensibilidad"]] == [4, 8]
    assert (tmp_path / "requisito.json").exists()
