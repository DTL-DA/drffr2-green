"""Costo medido de los modelos de identificación del protocolo B, con una sola herramienta y en el mismo equipo.

Para cada modelo y número de hilos se lanza un proceso propio (la memoria pico no se mezcla entre modelos) que carga
los artefactos y mide, sobre la misma captura de prueba, la latencia y el tiempo de CPU de cada etapa de una decisión
(preparación de la señal, rasgos o red, y clasificador), con calentamiento y repeticiones. Se registran además la
lectura del disco (aparte, porque depende del disco), los FLOPs (contador de PyTorch para las redes y 5 N log2 N para
cada FFT), los parámetros, el tamaño en disco y la memoria pico del proceso.

Uso:  python -m drffr2.costo preparar      # clasificadores de medición de MobileNetV3-Large y VGG16 (desde la caché)
      python -m drffr2.costo medir         # todos los modelos, con 1 hilo y con todos
      python -m drffr2.costo tabla         # tabla de costo y frontera exactitud-costo
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2.config import cargar_config, dir_cache, dir_datos

RAIZ = Path(__file__).resolve().parents[2]
VARIABLES_HILOS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


# ---------------------------------------------------------------- piezas sin datos

def fft_flops(n_muestras, nfft=1024, traslape=120, flops_por_punto=5) -> float:
    """FLOPs de un espectrograma: número de FFT de `nfft` puntos por 5 N log2 N."""
    n_fft = 1 + (n_muestras - nfft) // (nfft - traslape)
    return float(n_fft * flops_por_punto * nfft * math.log2(nfft))


def flops_red(red, entrada=(1, 3, 224, 224)) -> float:
    """FLOPs de una pasada (2 por multiplicación-acumulación) con el contador de PyTorch."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as contador, torch.inference_mode():
        red(torch.zeros(entrada))
    return float(contador.get_total_flops())


def cronometrar(funcion, repeticiones=7, calentamiento=1) -> dict:
    """Mediana y rango intercuartílico de la latencia (reloj) y del tiempo de CPU del proceso, en milisegundos."""
    for _ in range(calentamiento):
        funcion()
    reloj, cpu = [], []
    for _ in range(repeticiones):
        t0, c0 = time.perf_counter(), time.process_time()
        funcion()
        reloj.append(1000 * (time.perf_counter() - t0))
        cpu.append(1000 * (time.process_time() - c0))
    q = lambda v: [float(np.percentile(v, 25)), float(np.percentile(v, 75))]
    return {"ms": float(np.median(reloj)), "ms_iqr": q(reloj), "cpu_ms": float(np.median(cpu)), "cpu_ms_iqr": q(cpu)}


def memoria_mb() -> dict:
    import psutil

    info = psutil.Process().memory_info()
    pico = getattr(info, "peak_wset", None) or getattr(info, "rss")
    return {"actual_mb": info.rss / 2 ** 20, "pico_mb": pico / 2 ** 20}


# ---------------------------------------------------------------- preparación

def preparar(cfg):
    """Entrena con los 14 drones de entrenamiento los clasificadores de medición de Large (logística) y de la VGG16
    (kNN sobre la cuadrícula completa, como Swinney) y los guarda en la caché. No se despliegan: solo se miden."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from drffr2.redes_preentrenadas import Datos

    destino = dir_cache() / cfg["cache"]["subcarpeta"]
    destino.mkdir(parents=True, exist_ok=True)
    for nombre, m in cfg["modelos"].items():
        clf_cfg = m.get("clasificador", {})
        if clf_cfg.get("tipo") not in ("logistica", "knn"):
            continue
        d = Datos(cargar_config(RAIZ / m.get("config_rasgos", "configs/redes_preentrenadas.yaml")))
        ent = (d.seg["particion"] == "entrenamiento").to_numpy()
        X = np.asarray(d.X(m["red"], m.get("representacion", "espectrograma"), m["agregacion"]))[ent]
        if clf_cfg["tipo"] == "logistica":
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=clf_cfg["C"], max_iter=2000,
                                                                     random_state=cfg["semilla"]))
        else:
            clf = KNeighborsClassifier(n_neighbors=clf_cfg["k"], algorithm="brute")
        joblib.dump(clf.fit(X, d.y[ent]), destino / f"{nombre}.joblib")
        print(f"{nombre}: {clf_cfg['tipo']} con {X.shape[0]} segmentos x {X.shape[1]} rasgos", flush=True)


# ---------------------------------------------------------------- medición de un modelo (en su propio proceso)

def medir_uno(cfg, nombre, hilos) -> dict:
    m, med = cfg["modelos"][nombre], cfg["medicion"]
    R, W = med["repeticiones"], med["calentamiento"]
    ruta = dir_datos() / cfg["datos"]["subconjunto"] / cfg["datos"]["captura"]
    res = {"modelo": nombre, "hilos": hilos or os.cpu_count(), "hilos_pedidos": hilos, "memoria_inicial": memoria_mb()}
    from drffr2 import predecir as pr

    if m["tipo"] == "rasgos":
        t0 = time.perf_counter()
        modelo, meta = pr.cargar_modelo(m["archivo"])
        res["carga_ms"] = 1000 * (time.perf_counter() - t0)
        p = meta["preprocesamiento"]
        t0 = time.perf_counter()
        iq = pr.leer_captura(ruta, p["bloques_por_captura"], p["muestras_por_bloque"])
        res["lectura_ms"] = 1000 * (time.perf_counter() - t0)
        ventanas, snr, _, _ = pr.ventanas_con_rafaga(iq, p, cfg["semilla"])
        X = pr.rasgos_modelo(ventanas, snr, meta)
        res["etapas"] = {
            "preparacion": cronometrar(lambda: pr.ventanas_con_rafaga(iq, p, cfg["semilla"]), R, W),
            "rasgos": cronometrar(lambda: pr.rasgos_modelo(ventanas, snr, meta), R, W),
            "clasificador": cronometrar(lambda: np.log(np.clip(modelo.predict_proba(X), 1e-9, 1)).mean(axis=0), R, W)}
        res["unidad_decision"] = "captura"
        res["muestras_analizadas_por_decision"] = int(ventanas.size)
        res["ventanas_por_decision"] = int(len(ventanas))
        res["rasgos"] = meta["rasgos"]
        res["tamano_kb"] = (RAIZ / "models" / meta["modelo"]).stat().st_size / 1024
        res["nodos_arboles"] = int(sum(pred.nodes.shape[0] for it in modelo._predictors for pred in it))
        res["flops_por_decision"] = None
    else:
        import torch

        from drffr2.redes_preentrenadas import extractor, rasgos_red
        from drffr2.referencia_swinney import imagenes_segmento

        if hilos:
            torch.set_num_threads(hilos)
        sw = cargar_config(RAIZ / "configs" / "referencia_swinney.yaml")
        fs, n_seg = sw["segmento"]["fs_hz"], int(round(sw["segmento"]["fs_hz"] * sw["segmento"]["duracion_s"]))
        nfft, trasl, pix = sw["espectro"]["nfft"], sw["espectro"]["traslape"], sw["imagen"]["pixeles"]
        t0 = time.perf_counter()
        if m["clasificador"]["tipo"] == "desplegado":
            modelo, meta = pr.cargar_modelo(m["clasificador"]["archivo"])
            red, clf = modelo["red"], modelo["clasificador"]
            ruta_clf = RAIZ / "models" / meta["modelo"]
        else:
            import joblib

            red = extractor(m["red"])
            ruta_clf = dir_cache() / cfg["cache"]["subcarpeta"] / f"{nombre}.joblib"
            clf = joblib.load(ruta_clf)
        res["carga_ms"] = 1000 * (time.perf_counter() - t0)
        meta_seg = {"preprocesamiento": {"fs_hz": fs, "duracion_segmento_s": sw["segmento"]["duracion_s"]}}
        t0 = time.perf_counter()
        x = next(pr.leer_segmentos(ruta, meta_seg, 1))
        res["lectura_ms"] = 1000 * (time.perf_counter() - t0)
        if m.get("imagen") == "numpy":
            from drffr2.espectrograma_rapido import imagen_espectrograma

            colores = np.asarray(meta["preprocesamiento"]["colores"], dtype=np.uint8)   # sin importar matplotlib
            dibujar = lambda: imagen_espectrograma(x, nfft, trasl, pix, colores)
        else:
            dibujar = lambda: imagenes_segmento(x, fs, nfft, trasl, pix, representaciones=("espectrograma",))["espectrograma"]
        img = dibujar()[None]
        agg = 1 if m["agregacion"] == "global" else 0
        feat = rasgos_red(img, red)[agg]
        res["etapas"] = {"preparacion": cronometrar(dibujar, R, W),
                         "rasgos": cronometrar(lambda: rasgos_red(img, red), R, W),
                         "clasificador": cronometrar(lambda: clf.predict_proba(feat), R, W)}
        res["unidad_decision"] = "segmento de 80 ms"
        res["muestras_analizadas_por_decision"] = n_seg
        params = sum(p.numel() for p in red.parameters())
        flops_cnn = flops_red(red)
        if m["clasificador"]["tipo"] == "knn":
            n_ent, dim = clf.n_samples_fit_, clf.n_features_in_
            flops_clf, memoria_clf = 2.0 * n_ent * dim, n_ent * dim * 4
        else:
            coef = clf[-1].coef_
            flops_clf, memoria_clf = 2.0 * coef.size, coef.size * 4
        res.update({"parametros_red": int(params), "pesos_red_kb": params * 4 / 1024,
                    "clasificador_kb": ruta_clf.stat().st_size / 1024, "datos_clasificador_kb": memoria_clf / 1024,
                    "flops": {"espectrograma": fft_flops(n_seg, nfft, trasl, cfg["medicion"]["fft_flops_por_punto"]),
                              "red": flops_cnn, "clasificador": flops_clf}})
        res["flops_por_decision"] = float(sum(res["flops"].values()))
        res["tamano_kb"] = res["pesos_red_kb"] + res["clasificador_kb"]
    res["memoria"] = memoria_mb()
    return res


def medir(cfg):
    salida = RAIZ / cfg["reportes"] / "mediciones"
    salida.mkdir(parents=True, exist_ok=True)
    for nombre in cfg["modelos"]:
        for hilos in cfg["medicion"]["hilos"]:
            entorno = dict(os.environ)
            for v in VARIABLES_HILOS:
                if hilos:
                    entorno[v] = str(hilos)
                else:
                    entorno.pop(v, None)
            destino = salida / f"{nombre}_hilos{hilos or 'todos'}.json"
            t0 = time.perf_counter()
            subprocess.run([sys.executable, "-m", "drffr2.costo", "uno", "--modelo", nombre, "--hilos", str(hilos),
                            "--salida", str(destino)], env=entorno, check=True)
            r = json.loads(destino.read_text(encoding="utf-8"))
            total = sum(e["ms"] for e in r["etapas"].values())
            print(f"{nombre:<16} hilos {r['hilos']:>2}: {total:9.1f} ms por {r['unidad_decision']} | memoria pico "
                  f"{r['memoria']['pico_mb']:.0f} MB | {time.perf_counter() - t0:.0f} s", flush=True)


NOMBRES = {"n0": "N0 (14 rasgos)", "goat3": "3 rasgos (GOAT v2)", "mobilenet_small": "MobileNetV3-Small",
           "mobilenet_small_numpy": "MobileNetV3-Small (NumPy)",
           "mobilenet_large": "MobileNetV3-Large", "vgg16_swinney": "VGG16 + kNN (Swinney)"}
COLORES = {"n0": "#eda100", "goat3": "#eb6834", "mobilenet_small": "#2a78d6", "mobilenet_small_numpy": "#256abf",
           "mobilenet_large": "#1baf7a",
           "vgg16_swinney": "#e87ba4"}            # paleta categórica validada (orden fijo por modelo)


POSICION_ETIQUETA = {("goat3", True): (8, 6, "left", "bottom"), ("n0", True): (8, -6, "left", "top"),
                     ("mobilenet_large", True): (-8, -6, "right", "top"),
                     ("mobilenet_small_numpy", True): (-8, 6, "right", "bottom")}   # desplazamientos para no encimar


def exactitudes(cfg, nombre) -> dict:
    """Exactitud por captura (con IC) y, para las redes, con un solo segmento de 80 ms, de la validación anidada."""
    e = cfg["modelos"][nombre]["exactitud"]
    r = json.loads((RAIZ / e["fuente"]).read_text(encoding="utf-8"))
    m = r["modelos"][e["clave"]]
    salida = {"captura": m["accuracy"], "captura_IC95": m["accuracy_IC95"]}
    curva = r.get("curva_observacion", {}).get(e["clave"])
    if curva:
        salida["segmento"] = curva["1_segmentos_80_ms"]["accuracy"]
    return salida


def tabla(cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    salida = RAIZ / cfg["reportes"]
    segmentos = round(1.4 / 0.08 - 0.5)                    # 17 segmentos de 80 ms por captura de 1,4 s
    filas = []
    for f in sorted((salida / "mediciones").glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        e = r["etapas"]
        exa = exactitudes(cfg, r["modelo"])
        base = {"modelo": r["modelo"], "nombre": NOMBRES[r["modelo"]], "hilos": r["hilos"],
                "carga_ms": r["carga_ms"], "memoria_pico_mb": r["memoria"]["pico_mb"], "tamano_kb": r["tamano_kb"],
                "parametros_red": r.get("parametros_red"), "nodos_arboles": r.get("nodos_arboles")}
        unidades = [("captura", 1)] if r["unidad_decision"] == "captura" else [("segmento 80 ms", 1), ("captura", segmentos)]
        for unidad, n in unidades:
            filas.append({**base, "unidad_decision": unidad, "segmentos": n if r["unidad_decision"] != "captura" else None,
                          "muestras_analizadas": r["muestras_analizadas_por_decision"] * n,
                          "ms_preparacion": n * e["preparacion"]["ms"], "ms_rasgos_o_red": n * e["rasgos"]["ms"],
                          "ms_clasificador": n * e["clasificador"]["ms"],
                          "ms_decision": n * sum(v["ms"] for v in e.values()),
                          "cpu_ms_decision": n * sum(v["cpu_ms"] for v in e.values()),
                          "lectura_ms": n * r["lectura_ms"],
                          "gflops_decision": None if r["flops_por_decision"] is None else n * r["flops_por_decision"] / 1e9,
                          "gflops_red": None if not r.get("flops") else n * r["flops"]["red"] / 1e9,
                          "exactitud": exa["captura"] if unidad == "captura" else exa.get("segmento"),
                          "exactitud_IC95": exa["captura_IC95"] if unidad == "captura" else None})
    t = pd.DataFrame(filas).sort_values(["hilos", "unidad_decision", "ms_decision"])
    ref = t[t["modelo"] == "vgg16_swinney"].set_index(["hilos", "unidad_decision"])
    t["veces_menos_cpu_que_vgg16"] = [ref.loc[(h, u), "cpu_ms_decision"] / c if (h, u) in ref.index else None
                                      for h, u, c in zip(t["hilos"], t["unidad_decision"], t["cpu_ms_decision"])]
    t["veces_menos_gflops_que_vgg16"] = [ref.loc[(h, u), "gflops_decision"] / g if (h, u) in ref.index and g else None
                                         for h, u, g in zip(t["hilos"], t["unidad_decision"], t["gflops_decision"])]
    t.to_csv(salida / "tabla_costo.csv", index=False)

    # Frontera exactitud-costo (1 hilo): tiempo de CPU por decisión en escala logarítmica
    u = t[(t["hilos"] == 1) & t["exactitud"].notna()]
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for _, f in u.iterrows():
        captura = f["unidad_decision"] == "captura"
        ax.scatter(f["cpu_ms_decision"], 100 * f["exactitud"], s=70, marker="s" if captura else "o",
                   color=COLORES[f["modelo"]], edgecolor="#fcfcfb", linewidth=2, zorder=3)
        texto = f"{f['nombre']}\n{'captura de 1,4 s' if captura else 'segmento de 80 ms'}"
        dx, dy, ha, va = POSICION_ETIQUETA.get((f["modelo"], captura), (8, -4, "left", "top"))
        ax.annotate(texto, (f["cpu_ms_decision"], 100 * f["exactitud"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.5, color="#52514e", ha=ha, va=va)
    ax.set_xscale("log")
    ax.set_xlabel("Tiempo de CPU por decisión (ms, 1 hilo, i5-1235U; escala logarítmica)", color="#52514e")
    ax.set_ylabel("Exactitud con drones nunca vistos (%)", color="#52514e")
    ax.set_title("Frontera exactitud-costo de los modelos de identificación (validación anidada, 20 drones)",
                 fontsize=10, color="#0b0b0b", loc="left")
    ax.grid(True, which="major", color="#e1e0d9", linewidth=0.6)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#c3c2b7")
    ax.tick_params(colors="#898781", labelsize=8)
    ax.scatter([], [], marker="o", color="#898781", label="decide con un segmento de 80 ms")
    ax.scatter([], [], marker="s", color="#898781", label="decide con la captura completa (17 segmentos)")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False, labelcolor="#52514e")
    ax.set_xlim(u["cpu_ms_decision"].min() / 2, u["cpu_ms_decision"].max() * 6)
    ax.set_ylim(100 * u["exactitud"].min() - 4, 100)
    fig.tight_layout()
    fig.savefig(salida / "frontera_exactitud_costo.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    resumen = {"filas": len(t), "captura_de_medicion": cfg["datos"]["captura"],
               "nota": "Lectura del disco aparte (disco USB); latencias del i5-1235U, no de ARM; las proporciones entre "
                       "modelos son lo que se traslada. Memoria pico = proceso completo (incluye las librerías).",
               "una_hebra": u[["nombre", "unidad_decision", "exactitud", "ms_decision", "cpu_ms_decision",
                               "gflops_decision", "memoria_pico_mb", "tamano_kb", "veces_menos_cpu_que_vgg16",
                               "veces_menos_gflops_que_vgg16"]].round(3).to_dict("records")}
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(u[["nombre", "unidad_decision", "exactitud", "ms_decision", "cpu_ms_decision", "gflops_decision",
             "memoria_pico_mb", "tamano_kb", "veces_menos_cpu_que_vgg16", "veces_menos_gflops_que_vgg16"]]
          .round(2).to_string(index=False))
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description="Costo medido de los modelos de identificación (protocolo B)")
    ap.add_argument("paso", choices=["preparar", "medir", "tabla", "uno"])
    ap.add_argument("--config", default="configs/costo.yaml")
    ap.add_argument("--modelo")
    ap.add_argument("--hilos", type=int, default=0)
    ap.add_argument("--salida")
    a = ap.parse_args(argv)
    cfg = cargar_config(RAIZ / a.config)
    if a.paso == "preparar":
        preparar(cfg)
    elif a.paso == "medir":
        medir(cfg)
    elif a.paso == "uno":
        r = medir_uno(cfg, a.modelo, a.hilos)
        Path(a.salida).write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        tabla(cfg)


if __name__ == "__main__":
    main()
