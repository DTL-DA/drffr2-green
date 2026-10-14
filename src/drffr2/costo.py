"""Costo medido de los modelos de identificación del protocolo B, con una sola herramienta y en el mismo equipo.

Para cada modelo y número de hilos se lanza un proceso propio (la memoria pico no se mezcla entre modelos) que carga
los artefactos y mide, sobre la misma captura de prueba, la latencia y el tiempo de CPU de cada etapa de una decisión
(preparación de la señal, rasgos o red, y clasificador), con calentamiento y repeticiones. Se registran además la
lectura del disco (aparte, porque depende del disco), los FLOPs (contador de PyTorch para las redes y 5 N log2 N para
cada FFT), los parámetros, el tamaño en disco y la memoria pico del proceso. En una placa ARM (Raspberry Pi) se
registran también la temperatura, la frecuencia de la CPU y el estado de recorte antes y después de cada medición.

Uso:  python -m drffr2.costo preparar      # clasificadores de medición de MobileNetV3-Large y VGG16 (desde la caché)
      python -m drffr2.costo medir         # todos los modelos, con 1 hilo y con todos
      python -m drffr2.costo tabla         # tabla de costo y frontera exactitud-costo
      python -m drffr2.costo medir --config configs/costo_arm.yaml --corrida 1 [--modelos goat3,n0]   # en la Pi
      python -m drffr2.costo latencia --config configs/costo_arm.yaml --corrida 1   # p95 por segmento, en la Pi
      python -m drffr2.costo requisito --config configs/costo_arm.yaml              # regla del requisito registrado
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
    """Memoria del proceso en MB, la actual y la pico. En Windows el pico es `peak_wset`; en Linux (la Raspberry Pi)
    psutil no lo expone y `rss` sería la memoria del momento, así que se toma `ru_maxrss` de getrusage (en KB). El
    núcleo actualiza ese máximo con retraso y puede quedar un poco por debajo del `rss` del momento (0,1 MB en la Pi),
    así que el pico es el mayor de los dos."""
    import psutil

    info = psutil.Process().memory_info()
    pico = getattr(info, "peak_wset", None)
    if pico is None:
        import resource

        pico = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, info.rss)
    return {"actual_mb": info.rss / 2 ** 20, "pico_mb": pico / 2 ** 20}


def estado_placa() -> dict:
    """Temperatura (°C), frecuencia de la CPU (MHz) y estado de recorte de una placa ARM, leídos de /sys. Con recorte
    distinto de 0 (bajo voltaje o temperatura) la placa baja su frecuencia y la medición no vale. En otros equipos los
    campos quedan en None."""
    def leer(ruta, escala=None):
        try:
            texto = Path(ruta).read_text().strip()
            return int(texto) / escala if escala else texto
        except (OSError, ValueError):
            return None

    return {"temperatura_c": leer("/sys/class/thermal/thermal_zone0/temp", 1000),
            "frecuencia_mhz": leer("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", 1000),
            "recorte": leer("/sys/devices/platform/soc/soc:firmware/get_throttled")}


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
    res = {"modelo": nombre, "hilos": hilos or os.cpu_count(), "hilos_pedidos": hilos, "memoria_inicial": memoria_mb(),
           "placa_antes": estado_placa()}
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
    res["placa_despues"] = estado_placa()
    return res


def medir(cfg, config, modelos=None, corrida=None):
    """Mide cada modelo (o los de `modelos`) con cada número de hilos, cada uno en su propio proceso. Con `corrida` los
    resultados van a mediciones/corrida<N>, para repetir la medición en momentos distintos sin sobrescribirla."""
    salida = RAIZ / cfg["reportes"] / "mediciones"
    if corrida is not None:
        salida = salida / f"corrida{corrida}"
    salida.mkdir(parents=True, exist_ok=True)
    for nombre in modelos or cfg["modelos"]:
        if nombre not in cfg["modelos"]:
            raise KeyError(f"{nombre} no está en la configuración: {list(cfg['modelos'])}")
        for hilos in cfg["medicion"]["hilos"]:
            entorno = dict(os.environ)
            for v in VARIABLES_HILOS:
                if hilos:
                    entorno[v] = str(hilos)
                else:
                    entorno.pop(v, None)
            destino = salida / f"{nombre}_hilos{hilos or 'todos'}.json"
            t0 = time.perf_counter()
            subprocess.run([sys.executable, "-m", "drffr2.costo", "uno", "--config", str(config), "--modelo", nombre,
                            "--hilos", str(hilos), "--salida", str(destino)], env=entorno, check=True)
            r = json.loads(destino.read_text(encoding="utf-8"))
            total = sum(e["ms"] for e in r["etapas"].values())
            placa = r.get("placa_despues") or {}
            extra = (f" | {placa['temperatura_c']:.0f} °C, recorte {placa['recorte']}"
                     if placa.get("temperatura_c") is not None else "")
            print(f"{nombre:<16} hilos {r['hilos']:>2}: {total:9.1f} ms por {r['unidad_decision']} | memoria pico "
                  f"{r['memoria']['pico_mb']:.0f} MB | {time.perf_counter() - t0:.0f} s{extra}", flush=True)


def medicion_valida(r, temperatura_max=80.0) -> bool:
    """Una medición en la placa vale si no hubo recorte: los bits 0 a 3 del estado (bajo voltaje, frecuencia limitada,
    recorte y límite térmico en ese momento) en cero antes y después, sin bits 16 a 19 (los mismos eventos desde el
    arranque) nuevos durante la medición, y temperatura por debajo de `temperatura_max`. Fuera de una placa (campos en
    None) siempre vale."""
    antes, despues = r.get("placa_antes") or {}, r.get("placa_despues") or {}
    temperaturas = [e.get("temperatura_c") for e in (antes, despues) if e.get("temperatura_c") is not None]
    if temperaturas and max(temperaturas) >= temperatura_max:
        return False
    if antes.get("recorte") is None or despues.get("recorte") is None:
        return True
    ra, rd = int(antes["recorte"], 16), int(despues["recorte"], 16)
    return not ((ra | rd) & 0xF or (rd & ~ra) & 0xF0000)


# ---------------------------------------------------------------- requisito de latencia (p95 por segmento)

def segmentos_requisito(manifiesto, n, segmentos_por_captura=17, semilla=42) -> list:
    """`n` pares (captura de prueba, segmento de 80 ms) distintos, al azar con la semilla, entre las 42 capturas de
    prueba y sus 17 segmentos; ordenados por captura para abrir cada archivo una sola vez seguida."""
    archivos = manifiesto.loc[manifiesto["particion"] == "prueba", "archivo"].tolist()
    pares = [(a, k) for a in archivos for k in range(segmentos_por_captura)]
    elegidos = np.random.default_rng(semilla).choice(len(pares), size=n, replace=False)
    return sorted(pares[i] for i in elegidos)


def medir_latencia_uno(cfg, hilos) -> dict:
    """Latencia de una decisión con un segmento de 80 ms del modelo desplegado (espectrograma, red y clasificador,
    con `predecir_segmentos`, el mismo camino de `predecir`), sin la lectura del disco: en campo la señal llega del
    radio. Cada segmento se lee antes de cronometrarlo."""
    import h5py

    from drffr2 import predecir as pr

    req = cfg["requisito"]
    if hilos:
        import torch

        torch.set_num_threads(hilos)
    res = {"modelo": req["modelo"], "hilos": hilos or os.cpu_count(), "hilos_pedidos": hilos,
           "placa_antes": estado_placa()}
    modelo, meta = pr.cargar_modelo(req["modelo"])
    p = meta["preprocesamiento"]
    m = int(round(p["fs_hz"] * p["duracion_segmento_s"]))
    base = dir_datos() / cfg["datos"]["subconjunto"]
    pares = segmentos_requisito(pd.read_csv(RAIZ / cfg["datos"]["particion"]), req["segmentos_p95"],
                                semilla=cfg["semilla"])

    def leer(archivo, k):
        with h5py.File(base / archivo, "r") as f:
            return f["RF0_I"][k * m:(k + 1) * m, 0] + f["RF0_Q"][k * m:(k + 1) * m, 0]

    pr.predecir_segmentos([leer(*pares[0])], modelo, meta)          # calentamiento
    segundos = []
    for archivo, k in pares:
        x = leer(archivo, k)
        t0 = time.perf_counter()
        pr.predecir_segmentos([x], modelo, meta)
        segundos.append(time.perf_counter() - t0)
    res.update({"segmentos": [f"{a}#{k}" for a, k in pares], "segundos": segundos,
                "p50_s": float(np.percentile(segundos, 50)), "p95_s": float(np.percentile(segundos, req["percentil"])),
                "max_s": float(max(segundos)), "memoria": memoria_mb(), "placa_despues": estado_placa()})
    return res


def latencia(cfg, config, corrida=None):
    """Mide la latencia por segmento con cada número de hilos del requisito, cada uno en su propio proceso."""
    salida = RAIZ / cfg["reportes"] / "latencia"
    salida.mkdir(parents=True, exist_ok=True)
    for hilos in cfg["requisito"]["hilos"]:
        entorno = dict(os.environ)
        for v in VARIABLES_HILOS:
            if hilos:
                entorno[v] = str(hilos)
            else:
                entorno.pop(v, None)
        destino = salida / f"corrida{corrida or 1}_hilos{hilos or 'todos'}.json"
        subprocess.run([sys.executable, "-m", "drffr2.costo", "latencia_uno", "--config", str(config),
                        "--hilos", str(hilos), "--salida", str(destino)], env=entorno, check=True)
        r = json.loads(destino.read_text(encoding="utf-8"))
        placa = r.get("placa_despues") or {}
        extra = (f" | {placa['temperatura_c']:.0f} °C, recorte {placa['recorte']}"
                 if placa.get("temperatura_c") is not None else "")
        print(f"latencia hilos {r['hilos']:>2}: p50 {r['p50_s']:.3f} s, p95 {r['p95_s']:.3f} s, máximo "
              f"{r['max_s']:.3f} s por segmento ({len(r['segundos'])} segmentos){extra}", flush=True)


def evaluar_requisito(p95_segmento_s, curva, duracion_segmento_s, latencia_max_s) -> dict:
    """Latencia de una decisión con N segmentos, L(N) = N x (duración del segmento + p95 por segmento): la señal se
    adquiere y se procesa en serie, y sumar los p95 acota por arriba el p95 de la suma. La unidad de decisión del
    despliegue es el mayor N de la curva que cumple L(N) <= latencia máxima; None si ninguno cumple."""
    filas = [{"segmentos": n, "senal_s": n * duracion_segmento_s,
              "latencia_s": n * (duracion_segmento_s + p95_segmento_s),
              "cumple": n * (duracion_segmento_s + p95_segmento_s) <= latencia_max_s} for n in curva]
    cumplen = [f["segmentos"] for f in filas if f["cumple"]]
    return {"filas": filas, "unidad_decision_segmentos": max(cumplen) if cumplen else None}


def requisito(cfg) -> dict:
    """Aplica la regla registrada a las mediciones de latencia válidas: p95 de los segmentos de todas las corridas
    válidas juntas, por número de hilos; el despliegue usa los hilos con menor p95 (se reportan todos)."""
    req = cfg["requisito"]
    carpeta = RAIZ / cfg["reportes"] / "latencia"
    todas = {f.name: json.loads(f.read_text(encoding="utf-8")) for f in sorted(carpeta.glob("*.json"))}
    descartadas = [k for k, r in todas.items() if not medicion_valida(r)]
    por_hilos = {}
    for k, r in todas.items():
        if k not in descartadas:
            por_hilos.setdefault(r["hilos"], []).extend(r["segundos"])
    if not por_hilos:
        raise FileNotFoundError(f"No hay mediciones de latencia válidas en {carpeta}")
    p95 = {h: float(np.percentile(s, req["percentil"])) for h, s in por_hilos.items()}
    hilos = min(p95, key=p95.get)
    curva = json.loads((RAIZ / req["exactitud"]["fuente"]).read_text(encoding="utf-8"))["curva_observacion"]
    curva = curva[req["exactitud"]["clave"]]
    dur = req["duracion_segmento_s"]
    ev = evaluar_requisito(p95[hilos], req["curva_segmentos"], dur, req["latencia_max_s"])
    for f in ev["filas"]:
        f["exactitud"] = curva[f"{f['segmentos']}_segmentos_{round(1000 * dur * f['segmentos'])}_ms"]["accuracy"]
    sensibilidad = [{"t_reaccion_s": t, "factor_seguridad": F, "latencia_max_s": t / F,
                     "unidad_decision_segmentos": evaluar_requisito(p95[hilos], req["curva_segmentos"], dur,
                                                                    t / F)["unidad_decision_segmentos"]}
                    for t, F in req["sensibilidad"]]
    res = {"modelo": req["modelo"], "latencia_max_s": req["latencia_max_s"], "percentil": req["percentil"],
           "segmentos_por_hilos": {h: len(s) for h, s in por_hilos.items()}, "p95_segmento_s_por_hilos": p95,
           "hilos_despliegue": hilos, "descartadas": descartadas, **ev,
           "cumple": ev["unidad_decision_segmentos"] is not None, "sensibilidad": sensibilidad}
    (RAIZ / cfg["reportes"] / "requisito.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")
    if descartadas:
        print(f"Mediciones de latencia descartadas por recorte o temperatura: {descartadas}")
    print("p95 por segmento: " + ", ".join(f"{h} hilos {v:.3f} s" for h, v in p95.items()) + f" | despliegue: {hilos}")
    for f in ev["filas"]:
        print(f"  {f['segmentos']:>2} segmentos: L = {f['latencia_s']:.2f} s, exactitud {100 * f['exactitud']:.1f} %"
              f" | {'cumple' if f['cumple'] else 'no cumple'} {req['latencia_max_s']} s")
    print(f"Unidad de decisión del despliegue: {ev['unidad_decision_segmentos']} segmentos")
    return res


def combinar_corridas(mediciones) -> list:
    """Une las mediciones repetidas de un mismo modelo y número de hilos: mediana de la latencia y del tiempo de CPU de
    cada etapa, de la lectura y de la carga, y máximo de la memoria pico. Con una sola corrida la deja igual."""
    grupos = {}
    for r in mediciones:
        grupos.setdefault((r["modelo"], r["hilos"]), []).append(r)
    unidas = []
    for rs in grupos.values():
        if len(rs) == 1:
            unidas.append({**rs[0], "corridas": 1})
            continue
        base = dict(rs[0])
        base["etapas"] = {etapa: {campo: float(np.median([r["etapas"][etapa][campo] for r in rs]))
                                  for campo in ("ms", "cpu_ms")} for etapa in rs[0]["etapas"]}
        base["lectura_ms"] = float(np.median([r["lectura_ms"] for r in rs]))
        base["carga_ms"] = float(np.median([r["carga_ms"] for r in rs]))
        base["memoria"] = {**rs[0]["memoria"], "pico_mb": max(r["memoria"]["pico_mb"] for r in rs)}
        base["corridas"] = len(rs)
        unidas.append(base)
    return unidas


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
    equipo = cfg.get("equipo", "i5-1235U")
    segmentos = round(1.4 / 0.08 - 0.5)                    # 17 segmentos de 80 ms por captura de 1,4 s
    todas = {f.relative_to(salida / "mediciones").as_posix(): json.loads(f.read_text(encoding="utf-8"))
             for f in sorted((salida / "mediciones").rglob("*.json"))}
    descartadas = [k for k, r in todas.items() if not medicion_valida(r)]
    mediciones = [r for k, r in todas.items() if k not in descartadas]
    if descartadas:
        print(f"Mediciones descartadas por recorte o temperatura (repetir esas corridas): {descartadas}")
    filas = []
    for r in combinar_corridas(mediciones):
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
    ax.set_xlabel(f"Tiempo de CPU por decisión (ms, 1 hilo, {equipo}; escala logarítmica)", color="#52514e")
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

    resumen = {"filas": len(t), "captura_de_medicion": cfg["datos"]["captura"], "equipo": equipo,
               "corridas": {f"{r['modelo']}_hilos{r['hilos']}": r["corridas"] for r in combinar_corridas(mediciones)},
               "descartadas": descartadas,
               "nota": cfg.get("nota", "Lectura del disco aparte (disco USB); latencias del i5-1235U, no de ARM; las "
                                       "proporciones entre modelos son lo que se traslada. Memoria pico = proceso "
                                       "completo (incluye las librerías)."),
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
    ap.add_argument("paso", choices=["preparar", "medir", "tabla", "uno", "latencia", "latencia_uno", "requisito"])
    ap.add_argument("--config", default="configs/costo.yaml")
    ap.add_argument("--modelo")
    ap.add_argument("--hilos", type=int, default=0)
    ap.add_argument("--salida")
    ap.add_argument("--modelos", help="solo con medir: modelos separados por comas (por defecto, todos los del config)")
    ap.add_argument("--corrida", type=int, help="con medir y latencia: número de la corrida, para repetir sin "
                                                "sobrescribir")
    a = ap.parse_args(argv)
    cfg = cargar_config(RAIZ / a.config)
    if a.paso == "preparar":
        preparar(cfg)
    elif a.paso == "medir":
        medir(cfg, a.config, a.modelos.split(",") if a.modelos else None, a.corrida)
    elif a.paso in ("uno", "latencia_uno"):
        r = medir_uno(cfg, a.modelo, a.hilos) if a.paso == "uno" else medir_latencia_uno(cfg, a.hilos)
        Path(a.salida).write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    elif a.paso == "latencia":
        latencia(cfg, a.config, a.corrida)
    elif a.paso == "requisito":
        requisito(cfg)
    else:
        tabla(cfg)


if __name__ == "__main__":
    main()
