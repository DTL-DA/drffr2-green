"""GOAT con dos respuestas, exactitud y costo, sobre los rasgos de N0 (protocolo B).

Extiende el afinamiento GOAT (Ranković y Ranković, 2025: arreglos ortogonales de Taguchi) a un diseño robusto
multiobjetivo: un arreglo L18 con 7 factores (SNR, longitud de ventana, bandas de Welch, tres grupos de rasgos y número
de árboles), dos respuestas medidas en los tres pliegues por unidad (F1 por ventana, "mayor es mejor", y milisegundos
por ventana de rasgos más modelo, "menor es mejor"), análisis relacional gris para combinarlas, ANOVA de contribución
de cada factor, predicción aditiva del óptimo, corrida de confirmación y una sola evaluación en la prueba.

Uso:  python -m drffr2.goat_green extraer            # rasgos de las 113 capturas para las 3 longitudes (lee DRFFR2_DATA)
      python -m drffr2.goat_green verificar          # compara con la caché del cuaderno GOAT
      python -m drffr2.goat_green costo              # costo por grupo de rasgos (con la CPU libre)
      python -m drffr2.goat_green disenar            # 18 corridas, análisis, confirmación y decisión
      python -m drffr2.goat_green prueba             # una sola evaluación en las 6 unidades de prueba
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2 import rasgos
from drffr2.config import cargar_config, dir_cache, dir_datos

RAIZ = Path(__file__).resolve().parents[2]

# Arreglo ortogonal L18 (2^1 x 3^7) estándar de Taguchi; niveles 1 a 3 (la primera columna solo 1 y 2)
L18 = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 2, 2, 2, 2, 2, 2], [1, 1, 3, 3, 3, 3, 3, 3],
    [1, 2, 1, 1, 2, 2, 3, 3], [1, 2, 2, 2, 3, 3, 1, 1], [1, 2, 3, 3, 1, 1, 2, 2],
    [1, 3, 1, 2, 1, 3, 2, 3], [1, 3, 2, 3, 2, 1, 3, 1], [1, 3, 3, 1, 3, 2, 1, 2],
    [2, 1, 1, 3, 3, 2, 2, 1], [2, 1, 2, 1, 1, 3, 3, 2], [2, 1, 3, 2, 2, 1, 1, 3],
    [2, 2, 1, 2, 3, 1, 3, 2], [2, 2, 2, 3, 1, 2, 1, 3], [2, 2, 3, 1, 2, 3, 2, 1],
    [2, 3, 1, 3, 2, 3, 1, 2], [2, 3, 2, 1, 3, 1, 2, 3], [2, 3, 3, 2, 1, 2, 3, 1]])

# Columnas de la caché: `tiempo` = SNR + los 9 de `rasgos.rasgos_tiempo`; `esp{b}` = los 4 espectrales
TIEMPO = ["snr_dB"] + rasgos.NOMBRES_TIEMPO
COLUMNAS_TIEMPO = {"si": [0], "papr_curtosis": [1, 2], "los_3": [1, 2, 3], "C42": [7], "los_6": [4, 5, 6, 7, 8, 9]}
COLUMNAS_ESPECTRALES = {"planitud_entropia": [2, 3], "los_4": [0, 1, 2, 3]}
CONFIG_N0 = {"A_snr": "si", "B_longitud": 16384, "C_bandas_welch": 128, "D_espectrales": "los_4",
             "E_cumulantes": "los_6", "F_amplitud": "los_3", "G_arboles": 200}


# ---------------------------------------------------------------- extracción

def _rasgos_captura(tarea):
    """Rasgos de una captura para cada longitud: SNR + 9 de tiempo, y los 4 espectrales para cada número de bandas."""
    from drffr2.predecir import leer_captura, ventanas_con_rafaga

    ruta, semilla, p, longitudes, bandas, max_por_L = tarea
    iq = leer_captura(ruta, p["bloques_por_captura"], p["muestras_por_bloque"])
    salida = {}
    for L in longitudes:
        x, snr, _, _ = ventanas_con_rafaga(iq, {**p, "muestras_por_ventana": L, "max_ventanas": max_por_L[L]}, semilla)
        z = rasgos.normalizar(np.stack([x.real, x.imag], axis=1))
        salida[L] = {"tiempo": np.column_stack([snr, rasgos.rasgos_tiempo(z)]).astype(np.float32),
                     **{f"esp{b}": rasgos.rasgos_espectrales(z, p["fs_hz"], b).astype(np.float32) for b in bandas}}
    return salida


def ventanas_por_decision(cfg, L, por_defecto=200) -> int:
    """Ventanas por captura: el presupuesto de observación dividido por la longitud (v2) o 200 para todas (v1)."""
    presupuesto = cfg["extraccion"].get("presupuesto_muestras")
    return int(presupuesto // L) if presupuesto else int(por_defecto)


def extraer(cfg, procesos=None):
    """Guarda por longitud un .npz (tiempo, esp64, esp128, esp256) y un .csv con el archivo de cada ventana."""
    from drffr2.predecir import cargar_n0

    manifiesto = pd.read_csv(RAIZ / cfg["datos"]["particion"])
    raiz = dir_datos() / cfg["datos"]["subconjunto"]
    destino = dir_cache() / cfg["cache"]["subcarpeta"]
    destino.mkdir(parents=True, exist_ok=True)
    p = cargar_n0()[1]["preprocesamiento"]
    longitudes, bandas = cfg["extraccion"]["longitudes"], cfg["extraccion"]["bandas"]
    max_por_L = {L: ventanas_por_decision(cfg, L, p["max_ventanas"]) for L in longitudes}
    tareas = [(str(raiz / a), cfg["semilla"] + k, p, longitudes, bandas, max_por_L)
              for k, a in enumerate(manifiesto["archivo"])]
    t0, res = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=procesos or cfg["extraccion"]["procesos"]) as ex:
        for k, r in enumerate(ex.map(_rasgos_captura, tareas)):      # map conserva el orden del manifiesto
            res.append(r)
            print(f"[{k + 1}/{len(tareas)}] {manifiesto['archivo'][k]} | {(time.perf_counter() - t0) / 60:.1f} min",
                  flush=True)
    for L in longitudes:
        np.savez(destino / f"rasgos_L{L}.npz", **{c: np.concatenate([r[L][c] for r in res]) for c in res[0][L]})
        pd.DataFrame({"archivo": np.repeat(manifiesto["archivo"].to_numpy(), [len(r[L]["tiempo"]) for r in res])}
                     ).to_csv(destino / f"rasgos_L{L}.csv", index=False)
    return time.perf_counter() - t0


def verificar(cfg):
    """Diferencia máxima entre la caché del repositorio y la del cuaderno GOAT, por longitud y matriz."""
    nuestra, ref = dir_cache() / cfg["cache"]["subcarpeta"], Path(cfg["cache"]["referencia_cuaderno"])
    resumen = {}
    for L in cfg["extraccion"]["longitudes"]:
        a, b = np.load(nuestra / f"rasgos_L{L}.npz"), np.load(ref / f"caracteristicas_L{L}.npz")
        mismos_archivos = (pd.read_csv(nuestra / f"rasgos_L{L}.csv")["archivo"].to_numpy()
                           == pd.read_csv(ref / f"caracteristicas_L{L}.csv")["archivo"].to_numpy()).all()
        resumen[L] = {"ventanas": int(len(a["tiempo"])), "mismos_archivos_y_orden": bool(mismos_archivos),
                      **{c: float(np.nanmax(np.abs(a[c].astype(np.float64) - b[c]))) for c in a.files}}
    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "verificacion_cache.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    return resumen


# ---------------------------------------------------------------- costo por grupo de rasgos

def amplitud(z, nivel):
    amp = np.abs(z)
    amp2 = amp * amp
    d = amp - amp.mean(axis=1, keepdims=True)
    d2 = d * d
    cols = [10 * np.log10(amp2.max(axis=1) / amp2.mean(axis=1)), (d2 * d2).mean(axis=1) / d2.mean(axis=1) ** 2 - 3]
    if nivel == "los_3":
        cols.append(10 * np.log10(z.real.var(axis=1) / z.imag.var(axis=1)))
    return np.column_stack(cols)


def cumulantes(z, nivel):
    if nivel == "los_6":
        return rasgos.cumulantes(z)
    z = z - z.mean(axis=1, keepdims=True)
    a2 = np.abs(z)
    a2 = a2 * a2
    c21 = a2.mean(axis=1)
    m20 = (z * z).mean(axis=1)
    c42 = (a2 * a2).mean(axis=1) - np.abs(m20) ** 2 - 2 * c21 ** 2
    return (c42.real / c21 ** 2)[:, None]


def espectrales(z, nivel, bandas, fs=100e6):
    if nivel == "los_4":
        return rasgos.rasgos_espectrales(z, fs, bandas)
    from scipy import signal

    _, P = signal.welch(z, fs=fs, window="hann", nperseg=bandas, noverlap=bandas // 2, return_onesided=False,
                        detrend=False, axis=-1)
    pn = P / P.sum(axis=1, keepdims=True)
    return np.column_stack([np.exp(np.log(P + 1e-30).mean(axis=1)) / P.mean(axis=1),
                            -(pn * np.log(pn + 1e-30)).sum(axis=1) / np.log(bandas)])


def _cronometrar(funcion, repeticiones=7):
    tiempos = []
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        funcion()
        tiempos.append(time.perf_counter() - t0)
    return float(np.median(tiempos))


def medir_costo(cfg, captura=None, repeticiones=7) -> pd.DataFrame:
    """Milisegundos por ventana (en lote de hasta 200 ventanas reales) de cada grupo de rasgos y nivel."""
    from drffr2.predecir import cargar_n0, leer_captura, ventanas_con_rafaga

    manifiesto = pd.read_csv(RAIZ / cfg["datos"]["particion"])
    captura = captura or manifiesto["archivo"].iloc[0]
    p = cargar_n0()[1]["preprocesamiento"]
    iq = leer_captura(dir_datos() / cfg["datos"]["subconjunto"] / captura, p["bloques_por_captura"],
                      p["muestras_por_bloque"])
    filas = []
    for L in cfg["extraccion"]["longitudes"]:
        x, _, _, _ = ventanas_con_rafaga(iq, {**p, "muestras_por_ventana": L}, cfg["semilla"])
        v = np.stack([x.real, x.imag], axis=1)
        z = rasgos.normalizar(v)
        n = len(z)
        medir = [("normalizar", "-", None, lambda: rasgos.normalizar(v))]
        medir += [("amplitud", nv, None, lambda nv=nv: amplitud(z, nv)) for nv in ("papr_curtosis", "los_3")]
        medir += [("cumulantes", nv, None, lambda nv=nv: cumulantes(z, nv)) for nv in ("C42", "los_6")]
        medir += [("espectrales", nv, b, lambda nv=nv, b=b: espectrales(z, nv, b))
                  for b in cfg["extraccion"]["bandas"] for nv in ("planitud_entropia", "los_4")]
        for grupo, nivel, b, f in medir:
            filas.append({"longitud": L, "grupo": grupo, "nivel": nivel, "bandas": b, "ventanas": n,
                          "ms_por_ventana": 1000 * _cronometrar(f, repeticiones) / n})
        print(f"L = {L}: {n} ventanas medidas", flush=True)
    tabla = pd.DataFrame(filas)
    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(salida / "costo_por_grupo.csv", index=False)
    return tabla


def costo_rasgos(tabla, config) -> float:
    """Milisegundos por ventana de los rasgos de una configuración (la SNR sale de la selección de ráfagas)."""
    L, b = config["B_longitud"], config["C_bandas_welch"]
    t = tabla[tabla["longitud"] == L]
    total = float(t.loc[t["grupo"] == "normalizar", "ms_por_ventana"].iloc[0])
    for grupo, factor in (("amplitud", "F_amplitud"), ("cumulantes", "E_cumulantes")):
        if config[factor] != "ninguno":
            total += float(t.loc[(t["grupo"] == grupo) & (t["nivel"] == config[factor]), "ms_por_ventana"].iloc[0])
    if config["D_espectrales"] != "ninguno":
        total += float(t.loc[(t["grupo"] == "espectrales") & (t["nivel"] == config["D_espectrales"])
                             & (t["bandas"] == b), "ms_por_ventana"].iloc[0])
    return total


# ---------------------------------------------------------------- diseño

def configuraciones(cfg) -> list:
    """Las 18 configuraciones del L18 como diccionarios factor -> nivel."""
    return [{f: d["niveles"][fila[d["columna"] - 1] - 1] for f, d in cfg["factores"].items()} for fila in L18]


def columnas(config) -> tuple:
    """Índices de `tiempo` y de `esp{b}` que usa una configuración, en el orden de N0."""
    t = list(COLUMNAS_TIEMPO["si"]) if config["A_snr"] == "si" else []
    t += COLUMNAS_TIEMPO.get(config["F_amplitud"], []) + COLUMNAS_TIEMPO.get(config["E_cumulantes"], [])
    return t, COLUMNAS_ESPECTRALES.get(config["D_espectrales"], [])


def matriz(cache, config) -> np.ndarray:
    t, e = columnas(config)
    c = cache[config["B_longitud"]]
    return np.column_stack([c["tiempo"][:, t], c[f"esp{config['C_bandas_welch']}"][:, e]])


def cargar_cache(cfg):
    base = dir_cache() / cfg["cache"]["subcarpeta"]
    manifiesto = pd.read_csv(RAIZ / cfg["datos"]["particion"])
    unidad_pliegue = {u: int(i) for i, us in cfg["pliegues"].items() for u in us}
    cache, meta = {}, {}
    for L in cfg["extraccion"]["longitudes"]:
        with np.load(base / f"rasgos_L{L}.npz") as z:
            cache[L] = {c: z[c] for c in z.files}
        m = pd.read_csv(base / f"rasgos_L{L}.csv").merge(manifiesto[["archivo", "modelo", "unidad", "particion"]],
                                                         on="archivo", how="left")
        m["pliegue"] = m["unidad"].map(unidad_pliegue).fillna(-1).astype(int)
        meta[L] = m
    return cache, meta


def boosting(cfg, arboles):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=int(arboles), random_state=cfg["semilla"], **cfg["boosting"])


def evaluar_validacion(cfg, cache, meta, config, tabla_costo, clases) -> dict:
    """F1 y costo en cada pliegue por unidad (solo entrenamiento). La exactitud se mide por ventana (v1) o por captura
    (v2, promedio de log-probabilidades); el costo, por ventana (v1) o por decisión con el presupuesto de observación."""
    from sklearn.metrics import f1_score

    from drffr2.referencia_swinney import proba_por_captura

    por_captura = cfg["respuestas"]["exactitud"].get("unidad") == "captura"
    n_dec = (ventanas_por_decision(cfg, config["B_longitud"])
             if cfg["respuestas"]["costo"].get("unidad") == "decision" else 1)

    m = meta[config["B_longitud"]]
    X, y = matriz(cache, config), m["modelo"].map({c: i for i, c in enumerate(clases)}).to_numpy()
    pl = np.where(m["particion"] == "entrenamiento", m["pliegue"], -1)
    ms_rasgos = costo_rasgos(tabla_costo, config)
    f1s, costos, entrenamiento = [], [], 0.0
    for i in sorted(cfg["pliegues"]):
        tr, va = (pl >= 0) & (pl != int(i)), pl == int(i)
        t0 = time.perf_counter()
        modelo = boosting(cfg, config["G_arboles"]).fit(X[tr], y[tr])
        entrenamiento += time.perf_counter() - t0
        if por_captura:
            arch = m.loc[va, "archivo"].to_numpy()
            capturas, P = proba_por_captura(modelo.predict_proba(X[va]), arch)
            y_cap = np.array([y[va][arch == a][0] for a in capturas])
            f1s.append(float(f1_score(y_cap, P.argmax(1), average="macro")))
        else:
            f1s.append(float(f1_score(y[va], modelo.predict(X[va]), average="macro")))
        ms_modelo = 1000 * min(_cronometrar(lambda: modelo.predict_proba(X[va]), 1) for _ in range(3)) / va.sum()
        costos.append((ms_rasgos + ms_modelo) * n_dec)
    return {"f1": f1s, "costo_ms": costos, "ms_rasgos": ms_rasgos, "rasgos": X.shape[1], "ventanas_por_decision": n_dec,
            "s_entrenamiento": entrenamiento,
            "sn_exactitud": float(-10 * np.log10(np.mean(1 / np.square(f1s)))),
            "sn_costo": float(-10 * np.log10(np.mean(np.square(costos))))}


def grado_relacional(sn_e, sn_c, minmax, cfg) -> tuple:
    """Coeficientes relacionales grises de las dos S/N (ya en "mayor es mejor") y su grado ponderado."""
    z, w = cfg["gra"]["zeta"], cfg["gra"]["pesos"]
    coef = []
    for x, (lo, hi) in zip((sn_e, sn_c), minmax):
        delta = 1 - (np.asarray(x, float) - lo) / (hi - lo)
        coef.append(z / (delta + z))
    return coef[0], coef[1], w["exactitud"] * coef[0] + w["costo"] * coef[1]


def anova(tabla, factores, respuesta) -> pd.DataFrame:
    """Contribución porcentual de cada factor (y de la columna vacía) a la suma de cuadrados de una respuesta."""
    x = tabla[respuesta].to_numpy(float)
    media, sst = x.mean(), ((x - x.mean()) ** 2).sum()
    filas = []
    for f in factores:
        sc = sum(len(g) * (g[respuesta].mean() - media) ** 2 for _, g in tabla.groupby(f))
        filas.append({"factor": f, "SC": sc, "contribucion_%": 100 * sc / sst})
    filas.append({"factor": "error", "SC": sst - sum(r["SC"] for r in filas)})
    filas[-1]["contribucion_%"] = 100 * filas[-1]["SC"] / sst
    return pd.DataFrame(filas)


def prediccion_aditiva(tabla, config, respuesta) -> float:
    media = tabla[respuesta].mean()
    return float(media + sum(tabla.loc[tabla[f] == nivel, respuesta].mean() - media for f, nivel in config.items()))


def disenar(cfg):
    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    tabla_costo = pd.read_csv(RAIZ / cfg.get("costo_por_grupo", Path(cfg["reportes"]) / "costo_por_grupo.csv"))
    cache, meta = cargar_cache(cfg)
    clases = sorted(meta[16384]["modelo"].dropna().unique())
    factores = list(cfg["factores"])
    filas = []
    for k, config in enumerate(configuraciones(cfg), start=1):
        r = evaluar_validacion(cfg, cache, meta, config, tabla_costo, clases)
        filas.append({"corrida": k, **config, "vacia": L18[k - 1, 7], **{f"f1_p{i}": v for i, v in enumerate(r["f1"])},
                      "f1_medio": float(np.mean(r["f1"])), "costo_ms_medio": float(np.mean(r["costo_ms"])),
                      **{c: r[c] for c in ("ms_rasgos", "rasgos", "s_entrenamiento", "sn_exactitud", "sn_costo")}})
        print(f"corrida {k:>2}: {r['rasgos']:>2} rasgos | F1 {np.mean(r['f1']):.3f} | costo {np.mean(r['costo_ms']):.3f} ms",
              flush=True)
    tabla = pd.DataFrame(filas)
    minmax = [(tabla["sn_exactitud"].min(), tabla["sn_exactitud"].max()), (tabla["sn_costo"].min(), tabla["sn_costo"].max())]
    tabla["gra_exactitud"], tabla["gra_costo"], tabla["grado"] = grado_relacional(
        tabla["sn_exactitud"], tabla["sn_costo"], minmax, cfg)
    tabla.to_csv(salida / "diseno_L18.csv", index=False)

    efectos = pd.concat([tabla.groupby(f)[["grado", "sn_exactitud", "sn_costo", "f1_medio", "costo_ms_medio"]].mean()
                         .assign(factor=f).rename_axis("nivel").reset_index() for f in factores + ["vacia"]])
    efectos.to_csv(salida / "efectos_por_nivel.csv", index=False)
    pd.concat([anova(tabla, factores + ["vacia"], r).assign(respuesta=r)
               for r in ("sn_exactitud", "sn_costo", "grado")]).to_csv(salida / "anova.csv", index=False)

    optimo = {f: tabla.groupby(f)["grado"].mean().idxmax() for f in factores}
    optimo = {f: (int(v) if isinstance(v, (np.integer, int)) else v) for f, v in optimo.items()}
    pred = {r: prediccion_aditiva(tabla, optimo, r) for r in ("sn_exactitud", "sn_costo", "grado")}
    print(f"Óptimo del análisis relacional gris: {optimo}", flush=True)

    candidatos = {"optimo": optimo, "N0": CONFIG_N0}
    confirmacion = {}
    for nombre, config in candidatos.items():
        r = evaluar_validacion(cfg, cache, meta, config, tabla_costo, clases)
        ge, gc, g = grado_relacional(r["sn_exactitud"], r["sn_costo"], minmax, cfg)
        confirmacion[nombre] = {"configuracion": config, **r, "f1_medio": float(np.mean(r["f1"])),
                                "costo_ms_medio": float(np.mean(r["costo_ms"])), "grado": float(g)}
        print(f"{nombre}: F1 {np.mean(r['f1']):.3f} | {np.mean(r['costo_ms']):.3f} ms | grado {float(g):.3f}", flush=True)

    tol = cfg["aceptacion"]["tolerancia_f1"]
    f1_n0, costo_n0 = confirmacion["N0"]["f1_medio"], confirmacion["N0"]["costo_ms_medio"]
    if confirmacion["optimo"]["f1_medio"] >= f1_n0 - tol and confirmacion["optimo"]["costo_ms_medio"] < costo_n0:
        elegido, motivo = optimo, "el óptimo cumple la tolerancia de F1 y cuesta menos que N0"
    else:
        cumplen = [(row["costo_ms_medio"], {f: row[f] for f in factores}) for _, row in tabla.iterrows()
                   if row["f1_medio"] >= f1_n0 - tol and row["costo_ms_medio"] < costo_n0]
        if confirmacion["optimo"]["f1_medio"] >= f1_n0 - tol:
            cumplen.append((confirmacion["optimo"]["costo_ms_medio"], optimo))
        if cumplen:
            elegido, motivo = min(cumplen, key=lambda c: c[0])[1], "la configuración más barata que cumple la tolerancia"
        else:
            elegido, motivo = CONFIG_N0, "ninguna configuración cumple la tolerancia: N0 se mantiene"
    elegido = {f: (int(v) if isinstance(v, (np.integer, float)) and float(v).is_integer() else v)
               for f, v in elegido.items()}
    resumen = {"factores": factores, "optimo_gra": optimo, "prediccion_aditiva_optimo": pred,
               "confirmacion": confirmacion, "minmax_sn": minmax, "decision": {"elegido": elegido, "motivo": motivo,
               "tolerancia_f1": tol, "f1_validacion_N0": f1_n0, "costo_ms_N0": costo_n0},
               "tiempo_entrenamiento_total_s": float(tabla["s_entrenamiento"].sum())}
    (salida / "resumen_diseno.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str),
                                                encoding="utf-8")
    print(f"Decisión: {motivo} -> {elegido}", flush=True)
    return resumen


# ---------------------------------------------------------------- prueba

def prueba(cfg):
    """Una sola evaluación en las 6 unidades de prueba: N0 (recalculado desde la caché) y la configuración elegida."""
    from drffr2.referencia_swinney import mcnemar_exacta, metricas_con_ic, proba_por_captura

    salida = RAIZ / cfg["reportes"]
    resumen = json.loads((salida / "resumen_diseno.json").read_text(encoding="utf-8"))
    tabla_costo = pd.read_csv(RAIZ / cfg.get("costo_por_grupo", Path(cfg["reportes"]) / "costo_por_grupo.csv"))
    cache, meta = cargar_cache(cfg)
    clases = sorted(meta[16384]["modelo"].dropna().unique())
    modelos = {"N0": CONFIG_N0, "elegido": resumen["decision"]["elegido"]}
    res, aciertos, capturas_ref = {}, {}, None
    for nombre, config in modelos.items():
        m = meta[config["B_longitud"]]
        X, y = matriz(cache, config), m["modelo"].map({c: i for i, c in enumerate(clases)}).to_numpy()
        ent, pru = (m["particion"] == "entrenamiento").to_numpy(), (m["particion"] == "prueba").to_numpy()
        modelo = boosting(cfg, config["G_arboles"]).fit(X[ent], y[ent])
        proba = modelo.predict_proba(X[pru])
        arch = m.loc[pru, "archivo"].to_numpy()
        capturas, P = proba_por_captura(proba, arch)
        y_cap = np.array([y[pru][arch == a][0] for a in capturas])
        capturas_ref = capturas_ref or capturas
        aciertos[nombre] = pd.Series(P.argmax(1) == y_cap, index=capturas).loc[capturas_ref].to_numpy()
        res[nombre] = {"configuracion": config, "rasgos": int(X.shape[1]),
                       "ms_rasgos_por_ventana": costo_rasgos(tabla_costo, config),
                       "por_ventana": metricas_con_ic(y[pru], proba, arch, cfg["semilla"]),
                       "por_captura": metricas_con_ic(y_cap, P, np.arange(len(capturas)), cfg["semilla"])}
        print(f"{nombre}: por ventana {res[nombre]['por_ventana']['accuracy']:.3f} | por captura "
              f"{res[nombre]['por_captura']['accuracy']:.3f} {res[nombre]['por_captura']['accuracy_IC95']}", flush=True)
    sw = pd.read_csv(RAIZ / cfg["comparacion"]["swinney_por_captura"]).set_index("archivo").loc[capturas_ref]
    aciertos["swinney"] = (sw["swinney"] == sw["real"]).to_numpy()
    res["mcnemar_elegido_vs_N0"] = mcnemar_exacta(aciertos["elegido"], aciertos["N0"])
    res["mcnemar_elegido_vs_swinney"] = mcnemar_exacta(aciertos["elegido"], aciertos["swinney"])
    (salida / "prueba.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="GOAT con exactitud y costo sobre los rasgos de N0 (protocolo B)")
    ap.add_argument("paso", choices=["extraer", "verificar", "costo", "disenar", "prueba"])
    ap.add_argument("--config", default="configs/goat_green.yaml")
    ap.add_argument("--procesos", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = cargar_config(RAIZ / a.config)
    if a.paso == "extraer":
        print(f"Rasgos listos en {extraer(cfg, a.procesos) / 60:.1f} min")
    elif a.paso == "verificar":
        print(json.dumps(verificar(cfg), indent=2))
    elif a.paso == "costo":
        print(medir_costo(cfg).to_string())
    elif a.paso == "disenar":
        disenar(cfg)
    else:
        prueba(cfg)


if __name__ == "__main__":
    main()
