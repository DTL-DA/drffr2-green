"""Trazabilidad del artículo: cada cifra del documento final, leída de su reporte versionado y comparada con el texto.

Para cada afirmación del artículo (versión entregada el 12/11/2026) se lee el valor del archivo de `reports/` que la
produce, se redondea con los mismos decimales del artículo (hacia arriba en el 5, como el texto) y se compara con el
valor publicado. La salida, `reports/auditoria/trazabilidad_articulo.csv`, trae el elemento del artículo, la
afirmación, los dos valores, el archivo y el último commit que lo modificó. Completa a `trazabilidad.csv`, que solo
cubría las 20 cifras de la auditoría del 14/10.

Las cifras sin reporte versionado se listan igual, con el archivo vacío y `sin_respaldo`, para que la brecha quede a la
vista y no se pierda.

Uso:  python -m drffr2.trazabilidad_articulo           # escribe el CSV e informa las discrepancias
"""
import csv
import json
import subprocess
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "reports" / "auditoria" / "trazabilidad_articulo.csv"
CLASES = ["mavicAir2", "mavicAir2s", "mini4PRO"]


def leer(ruta):
    return json.load(open(RAIZ / ruta, encoding="utf-8"))


def redondear(x, d):
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def ultimo_commit(ruta):
    try:
        r = subprocess.run(["git", "-C", str(RAIZ), "log", "-1", "--format=%h", "--", ruta], capture_output=True,
                           text=True, timeout=30)
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


# ---------------------------------------------------------------- extractores
def _cc(modelo, campo="accuracy"):
    return lambda: leer("reports/comparacion_clasificadores/resumen.json")["modelos"][modelo][campo]


def _cm():
    return leer("reports/comparacion_clasificadores/comparaciones_multiples.json")


def _rival(nombre):
    return next(r for r in _cm()["propuesto_frente_a"] if r["rival"] == nombre)


def _por_dron():
    t = pd.read_csv(RAIZ / "reports/comparacion_clasificadores/por_captura.csv")
    y = t["real"].map(CLASES.index).to_numpy()
    ok = t[[f"mobilenet_logistica_p{i}" for i in range(3)]].to_numpy().argmax(1) == y
    return pd.Series(ok).groupby(t["unidad"].to_numpy()).mean().mean()


def _costo(ruta, modelo, unidad, campo, hilos=1):
    t = pd.read_csv(RAIZ / ruta)
    f = t[(t.modelo == modelo) & (t.unidad_decision == unidad) & (t.hilos == hilos)]
    return float(f.iloc[0][campo])


def _curva(clave, k):
    return next(f["val_exactitud_captura"] for f in leer("reports/curva_aprendizaje/resumen.json")[clave]
                if f["drones"] == k)


def _requisito(n, campo):
    return next(f[campo] for f in leer("reports/costo_arm/requisito.json")["filas"] if f["segmentos"] == n)


def _gen(conjunto, campo="accuracy"):
    return leer("reports/generalizacion/resumen.json")["conjuntos"][conjunto][campo]


def _traz(afirmacion):
    t = pd.read_csv(RAIZ / "reports/auditoria/trazabilidad.csv")
    return float(t.loc[t.afirmacion == afirmacion, "valor"].iloc[0])


def _arm_aciertos():
    v = pd.read_csv(RAIZ / "reports/arm/verificacion.csv")
    return int((v.real == v.predicho).sum())


CC, CM, CR = ("reports/comparacion_clasificadores/resumen.json",
              "reports/comparacion_clasificadores/comparaciones_multiples.json",
              "reports/control_representacion/resumen.json")
EN, SO, CU = ("reports/espectrograma_numpy/resumen.json", "reports/espectrograma_numpy/sobreajuste.json",
              "reports/curva_aprendizaje/resumen.json")
CO, CA, RQ = ("reports/costo/tabla_costo.csv", "reports/costo_arm/tabla_costo.csv", "reports/costo_arm/requisito.json")
GE, AU, N0 = ("reports/generalizacion/resumen.json", "reports/auditoria/resumen.json",
              "reports/protocolo_A_v2/n0_estado_dron_fuera.json")
NUM_P = "mobilenet_small_numpy"

# (elemento, afirmación, valor del artículo, decimales, archivo, extractor)
AFIRMACIONES = [
    ("V.A, Fig. 3", "Exactitud por captura del modelo propuesto (%)", 98.2, 1, EN,
     lambda: 100 * leer(EN)["modelos"]["procedimiento"]["accuracy"]),
    ("V.A, VII", "Exactitud por segmento de 80 ms (%)", 96.6, 1, SO,
     lambda: 100 * leer(SO)["fuera_de_pliegue"]["segmento"]),
    ("V.A", "Exactitud promedio por dron (%)", 96.7, 1, "reports/comparacion_clasificadores/por_captura.csv",
     lambda: 100 * _por_dron()),
    ("V.A, VI.A", "Límite inferior del IC 95 % por captura (%)", 93.5, 1, CC,
     lambda: 100 * _cc("mobilenet_logistica", "accuracy_IC95")()[0]),
    ("Tabla III", "F1 macro del modelo propuesto", 0.984, 3, CC, _cc("mobilenet_logistica", "f1_macro")),
    ("Tabla III", "Exactitud de VGG16 + kNN (referencia)", 0.947, 3, CC, _cc("vgg16_knn")),
    ("Tabla III", "Exactitud de Random Forest (14 rasgos)", 0.796, 3, CC, _cc("random_forest")),
    ("Tabla III", "Exactitud de la regresión logística (14 rasgos)", 0.646, 3, CC, _cc("logistica")),
    ("Tabla III, V.A", "Exactitud de la clase mayoritaria", 0.133, 3, CC, _cc("dummy")),
    ("V.B", "Friedman, chi cuadrado (9 modelos, 8 g.l.)", 42.8, 1, CM, lambda: _cm()["friedman"]["chi2"]),
    ("V.B", "Frente a la VGG16: capturas que acierta solo el propuesto", 4, 0, CM,
     lambda: _rival("vgg16_knn")["mcnemar_capturas"]["solo_acierta_a"]),
    ("V.B", "Frente a la VGG16: capturas que acierta solo la referencia", 0, 0, CM,
     lambda: _rival("vgg16_knn")["mcnemar_capturas"]["solo_acierta_b"]),
    ("V.B", "Frente a la VGG16: McNemar, p", 0.125, 3, CM, lambda: _rival("vgg16_knn")["mcnemar_capturas"]["p_valor"]),
    ("V.B", "Frente a la VGG16: signos por dron con Holm, p", 0.50, 2, CM,
     lambda: _rival("vgg16_knn")["signos_por_dron"]["p_holm"]),
    ("V.B", "Frente a la VGG16: diferencia (puntos)", 3.5, 1, CM, lambda: _rival("vgg16_knn")["diferencia_puntos"]),
    ("V.B", "Frente a la VGG16: IC 95 % de la diferencia, superior", 8.9, 1, CM, lambda: _rival("vgg16_knn")["IC95"][1]),
    ("V.B", "Holm frente a los 7 de rasgos escalares, p mínimo", 0.015, 3, CM,
     lambda: min(r["signos_por_dron"]["p_holm"] for r in _cm()["propuesto_frente_a"] if r["rival"] != "vgg16_knn")),
    ("V.B", "Holm frente a los 7 de rasgos escalares, p máximo", 0.025, 3, CM,
     lambda: max(r["signos_por_dron"]["p_holm"] for r in _cm()["propuesto_frente_a"] if r["rival"] != "vgg16_knn")),
    ("V.B", "Frente a Random Forest: capturas a favor", 22, 0, CM,
     lambda: _rival("random_forest")["mcnemar_capturas"]["solo_acierta_a"]),
    ("V.B", "Frente a Random Forest: diferencia (puntos)", 18.6, 1, CM,
     lambda: _rival("random_forest")["diferencia_puntos"]),
    ("V.A, control de H1", "MobileNetV3-Small con pesos aleatorios (%)", 86.7, 1, CR,
     lambda: 100 * leer(CR)["modelos"]["aleatoria"]["accuracy"]),
    ("V.A, control de H1", "Píxeles reducidos a 32 x 32 (%)", 78.8, 1, CR,
     lambda: 100 * leer(CR)["modelos"]["pixeles_32"]["accuracy"]),
    ("V.A, control de H1", "PCA de los píxeles (%)", 61.9, 1, CR,
     lambda: 100 * leer(CR)["modelos"]["pca_pixeles"]["accuracy"]),
    ("V.A, control de H1", "Capturas que acierta solo la red preentrenada", 13, 0, CR,
     lambda: leer(CR)["frente_a_preentrenada"]["aleatoria"]["mcnemar_capturas"]["solo_acierta_a"]),
    ("V.A, control de H1", "Signos por dron frente a la aleatoria, p", 0.016, 3, CR,
     lambda: leer(CR)["frente_a_preentrenada"]["aleatoria"]["signos_por_dron"]["p_valor"]),
    ("V.C", "N0 en la tarea de DRFF-R2, partición de los autores (%)", 59.3, 1, N0,
     lambda: 100 * leer(N0)["accuracy_media_particion_autores"]),
    ("V.C", "N0 en la tarea de DRFF-R2, con el dron fuera (%)", 7.7, 1, N0,
     lambda: 100 * leer(N0)["accuracy_media_dron_fuera"]),
    ("V.C", "Azar en la tarea de DRFF-R2, 26 clases (%)", 3.8, 1, N0, lambda: 100 * leer(N0)["azar"]),
    ("V.C", "Logística sobre PSD, unidades nuevas (%)", 51.3, 1, "", None),
    ("V.C", "Logística sobre PSD, capturas nuevas de drones ya vistos (%)", 62.0, 1, "", None),
    ("V.C", "Logística sobre PSD, ventanas mezcladas de la misma captura (%)", 64.7, 1, "", None),
    ("V.D, Fig. 5", "Curva de aprendizaje: un dron por tipo (%)", 88.8, 1, CU, lambda: _curva("drones", 3)),
    ("V.D, Fig. 5", "Curva de aprendizaje: 5 drones (%)", 90.9, 1, CU, lambda: _curva("drones", 5)),
    ("V.D, Fig. 5", "Curva de aprendizaje: 14 drones (%)", 97.4, 1, CU, lambda: _curva("drones", 14)),
    ("V.D, Fig. 5", "Curva de aprendizaje: 19 drones (%)", 98.2, 1, CU, lambda: _curva("drones", 19)),
    ("V.D, Fig. 5", "Curva con C = 10: 5 drones (%)", 94.1, 1, CU, lambda: _curva("drones_C10", 5)),
    ("Tabla IV", "Tiempo por segmento del propuesto (ms)", 184.5, 1, CO,
     lambda: _costo(CO, NUM_P, "segmento 80 ms", "ms_decision")),
    ("Tabla IV", "Tiempo por segmento de la VGG16 (ms)", 2142.5, 1, CO,
     lambda: _costo(CO, "vgg16_swinney", "segmento 80 ms", "ms_decision")),
    ("Tabla IV", "GFLOPs por segmento del propuesto", 0.56, 2, CO,
     lambda: _costo(CO, NUM_P, "segmento 80 ms", "gflops_decision")),
    ("Tabla IV", "GFLOPs por segmento de la VGG16", 31.21, 2, CO,
     lambda: _costo(CO, "vgg16_swinney", "segmento 80 ms", "gflops_decision")),
    ("V.E, VII", "Veces menos tiempo de punta a punta", 11.6, 1, CO,
     lambda: _costo(CO, "vgg16_swinney", "segmento 80 ms", "ms_decision")
     / _costo(CO, NUM_P, "segmento 80 ms", "ms_decision")),
    ("V.E, VII", "Veces menos operaciones", 55, 0, CO,
     lambda: _costo(CO, "vgg16_swinney", "segmento 80 ms", "gflops_decision")
     / _costo(CO, NUM_P, "segmento 80 ms", "gflops_decision")),
    ("Tabla IV", "Memoria pico del propuesto (MB)", 574, 0, CO,
     lambda: _costo(CO, NUM_P, "segmento 80 ms", "memoria_pico_mb")),
    ("Tabla IV", "Memoria pico de la VGG16 (MB)", 2003, 0, CO,
     lambda: _costo(CO, "vgg16_swinney", "segmento 80 ms", "memoria_pico_mb")),
    ("Tabla IV", "Disco del propuesto (MB)", 3.6, 1, CO,
     lambda: _costo(CO, NUM_P, "segmento 80 ms", "tamano_kb") / 1024),
    ("Tabla IV", "Disco de la VGG16 (MB)", 171.7, 1, CO,
     lambda: _costo(CO, "vgg16_swinney", "segmento 80 ms", "tamano_kb") / 1024),
    ("Tabla IV", "Tiempo por segmento con Matplotlib (ms)", 818.7, 1, CO,
     lambda: _costo(CO, "mobilenet_small", "segmento 80 ms", "ms_decision")),
    ("V.E", "NumPy frente a Matplotlib: capturas discordantes", 0, 0, EN,
     lambda: leer(EN)["mcnemar"]["procedimiento_vs_referencia_misma_red"]["solo_acierta_a"]
     + leer(EN)["mcnemar"]["procedimiento_vs_referencia_misma_red"]["solo_acierta_b"]),
    ("V.E", "F1 por captura con NumPy (criterio: al menos 0,964)", 0.984, 3, EN,
     lambda: leer(EN)["aceptacion"]["f1_procedimiento"]),
    ("V.F", "Capturas de prueba con la misma clase en la placa", 42, 0, "reports/arm/verificacion.csv", _arm_aciertos),
    ("V.F", "p95 por segmento con 4 hilos (s)", 0.514, 3, AU, lambda: leer(AU)["latencia"]["hilos_4"]["p95_s"]),
    ("V.F", "p95 por segmento con 1 hilo (s)", 0.532, 3, AU, lambda: leer(AU)["latencia"]["hilos_1"]["p95_s"]),
    ("V.F, Fig. 8", "Unidad de decisión elegida (segmentos)", 8, 0, RQ,
     lambda: leer(RQ)["unidad_decision_segmentos"]),
    ("V.F, Fig. 8", "Latencia de la decisión con 8 segmentos (s)", 4.75, 2, RQ, lambda: _requisito(8, "latencia_s")),
    ("V.F, Fig. 8", "Latencia con la captura completa, 17 segmentos (s)", 10.1, 1, RQ,
     lambda: _requisito(17, "latencia_s")),
    ("Fig. 8", "Exactitud con 1 segmento (%)", 96.6, 1, RQ, lambda: 100 * _requisito(1, "exactitud")),
    ("Fig. 8", "Exactitud con 2 segmentos (%)", 97.8, 1, RQ, lambda: 100 * _requisito(2, "exactitud")),
    ("Tabla V", "Tiempo por captura del propuesto en la placa (s)", 7.5, 1, CA,
     lambda: _costo(CA, NUM_P, "captura", "ms_decision") / 1000),
    ("Tabla V", "Tiempo por captura de la VGG16 en la placa (s)", 108.6, 1, CA,
     lambda: _costo(CA, "vgg16_swinney", "captura", "ms_decision") / 1000),
    ("Tabla V", "Veces menos tiempo de CPU en la placa", 14.5, 1, CA,
     lambda: _costo(CA, NUM_P, "captura", "veces_menos_cpu_que_vgg16")),
    ("Tabla V", "Memoria pico del propuesto en la placa (MB)", 641, 0, CA,
     lambda: _costo(CA, NUM_P, "captura", "memoria_pico_mb")),
    ("Tabla V", "Memoria pico de la VGG16 en la placa (MB)", 2057, 0, CA,
     lambda: _costo(CA, "vgg16_swinney", "captura", "memoria_pico_mb")),
    ("V.G, Fig. 9", "dataset1, otros estados de vuelo (%)", 91.0, 1, GE,
     lambda: 100 * _gen("dataset1-single_drone_states")),
    ("V.G, Fig. 9", "dataset1, capturas", 78, 0, GE, lambda: _gen("dataset1-single_drone_states", "capturas")),
    ("V.G, Fig. 9", "dataset4, doble frecuencia (%)", 79.2, 1, GE,
     lambda: 100 * _gen("dataset4-single_drone_dual_frequency")),
    ("V.G, Fig. 9", "dataset6, 2,437 GHz con Wi-Fi (%)", 68.8, 1, GE, lambda: 100 * _gen("dataset6-wifi_mixed")),
    ("V.G, Fig. 9", "Receptor simulado de 50 MHz (%)", 97.3, 1, "reports/receptor_50mhz/resumen.json",
     lambda: 100 * leer("reports/receptor_50mhz/resumen.json")["modelos"]["procedimiento"]["accuracy"]),
    ("V.C (auditoría)", "AUC macro por segmento", 0.994, 3, "reports/auditoria/trazabilidad.csv",
     lambda: _traz("AUC macro por segmento")),
    ("V.C (auditoría)", "Error de calibración esperado por segmento", 0.014, 3, AU,
     lambda: leer(AU)["calibracion"]["por segmento"]["ece"]),
    ("V.C (auditoría)", "Error de calibración esperado por captura", 0.023, 3, AU,
     lambda: leer(AU)["calibracion"]["por captura"]["ece"]),
    ("V.C (auditoría)", "Exactitud con etiquetas barajadas (%)", 29.3, 1, EN,
     lambda: 100 * leer(EN)["permutacion"]["accuracy_media"]),
]


def construir():
    filas = []
    for elemento, afirmacion, articulo, dec, archivo, extractor in AFIRMACIONES:
        if extractor is None:
            filas.append(dict(elemento=elemento, afirmacion=afirmacion, articulo=articulo, repositorio="",
                              archivo="", commit="", estado="sin_respaldo"))
            continue
        valor = redondear(extractor(), dec)
        filas.append(dict(elemento=elemento, afirmacion=afirmacion, articulo=articulo, repositorio=valor,
                          archivo=archivo, commit=ultimo_commit(archivo),
                          estado="coincide" if valor == redondear(articulo, dec) else "difiere"))
    return filas


def main():
    filas = construir()
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    with open(SALIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    resumen = pd.Series([f["estado"] for f in filas]).value_counts().to_dict()
    print(f"{SALIDA.relative_to(RAIZ)}: {len(filas)} afirmaciones, {resumen}")
    for f in filas:
        if f["estado"] != "coincide":
            print(f"  {f['estado']}: {f['elemento']} | {f['afirmacion']} | artículo {f['articulo']} | "
                  f"repositorio {f['repositorio']}")


if __name__ == "__main__":
    main()
