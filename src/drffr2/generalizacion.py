"""Generalización del modelo desplegado a condiciones de DRFF-R2 nunca usadas para elegirlo ni entrenarlo (registro
previo en configs/generalizacion.yaml): dataset1 (26 estados de vuelo), dataset4 (doble frecuencia) y dataset6
(2,437 GHz con Wi-Fi), solo con las capturas de mavicAir2, mavicAir2s y mini4PRO.

Cada captura se decide con el modelo del pliegue anidado que excluyó a su unidad: MobileNetV3-Small congelada sobre el
espectrograma de NumPy de 80 ms, promedio global y regresión logística estandarizada, con el C que eligió ese pliegue y
entrenada con los segmentos de los otros 19 drones (los mismos rasgos en caché de la validación anidada).

Uso:  python -m drffr2.generalizacion imagenes    # espectrogramas de 80 ms (17 por captura), con caché
      python -m drffr2.generalizacion evaluar     # rasgos, decisiones por captura, resumen y veredictos
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2.config import cargar_config, dir_cache, dir_datos

RAIZ = Path(__file__).resolve().parents[2]
PATRON = re.compile(r"^(mavicAir2s|mavicAir2|mini4PRO)_(\d+)_(.+)\.mat$")


def capturas(cfg) -> pd.DataFrame:
    """Capturas de los tres modelos del trabajo en cada conjunto, con su unidad y su condición (estado de vuelo o canal,
    lo que sigue a la unidad en el nombre del archivo)."""
    filas = []
    for conjunto in cfg["conjuntos"]:
        for ruta in sorted((dir_datos() / conjunto).glob("*.mat")):
            m = PATRON.match(ruta.name)
            if m:
                filas.append({"conjunto": conjunto, "archivo": ruta.name, "modelo": m.group(1),
                              "unidad": f"{m.group(1)}_{m.group(2)}", "condicion": m.group(3).split("_")[0]})
    return pd.DataFrame(filas)


def wilson(aciertos, n, z=1.959964) -> list:
    """Intervalo de Wilson al 95 % para una proporción."""
    if n == 0:
        return [None, None]
    p = aciertos / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    radio = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centro - radio, 3), round(centro + radio, 3)]


def veredicto(exactitud, bandas) -> str:
    if exactitud >= bandas["sin_perdida"]:
        return "generaliza sin pérdida apreciable"
    if exactitud >= bandas["con_perdida"]:
        return "generaliza con pérdida"
    return "no generaliza"


# ---------------------------------------------------------------- imágenes

def imagenes(cfg):
    """Espectrogramas de NumPy de los 17 segmentos de 80 ms de cada captura (los mismos de la validación anidada)."""
    from concurrent.futures import ProcessPoolExecutor

    from drffr2.espectrograma_rapido import _imagenes_captura, tabla_viridis

    sw = cargar_config(RAIZ / "configs" / "referencia_swinney.yaml")
    m = int(round(sw["segmento"]["fs_hz"] * sw["segmento"]["duracion_s"]))
    caps = capturas(cfg)
    base = dir_cache() / cfg["cache"]["subcarpeta"] / "imagenes"
    for conjunto in cfg["conjuntos"]:
        (base / conjunto).mkdir(parents=True, exist_ok=True)
    colores = tabla_viridis()
    tareas = [(str(dir_datos() / c.conjunto / c.archivo), str(base / c.conjunto / f"{Path(c.archivo).stem}.npz"), m,
               sw["espectro"]["nfft"], sw["espectro"]["traslape"], sw["imagen"]["pixeles"], colores,
               "espectrograma_numpy") for c in caps.itertuples()]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=cfg["imagenes"]["procesos"]) as ex:
        for k, (nombre, s, omitido) in enumerate(ex.map(_imagenes_captura, tareas), start=1):
            print(f"[{k}/{len(tareas)}] {nombre} | {'ya existía' if omitido else f'{s:.1f} s'} | "
                  f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- evaluación

def modelos_por_unidad(cfg, unidades) -> tuple:
    """Para cada unidad, la regresión logística del pliegue anidado que la excluyó (su C, los otros 19 drones)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from drffr2.redes_preentrenadas import Datos

    ent = cfg["entrenamiento"]
    d = Datos(cargar_config(RAIZ / ent["config"]))
    X = np.asarray(d.X("mobilenet_v3_small", "espectrograma_numpy", "global"))
    el = pd.read_csv(RAIZ / ent["elecciones"]).set_index("unidad_fuera")
    modelos, C = {}, {}
    for u in unidades:
        if el.loc[u, "elegido"] != ent["configuracion"]:
            raise ValueError(f"El pliegue de {u} eligió {el.loc[u, 'elegido']}, no {ent['configuracion']}")
        C[u] = float(el.loc[u, "hiper"])
        tr = d.unidad != u
        modelos[u] = make_pipeline(StandardScaler(), LogisticRegression(C=C[u], max_iter=2000,
                                                                        random_state=cfg["semilla"])).fit(X[tr], d.y[tr])
    return modelos, C, d.clases


def resumen_conjunto(cap, seg, clases, cfg) -> dict:
    from sklearn.metrics import confusion_matrix, f1_score

    from drffr2.redes_preentrenadas import por_decision

    n, aciertos = len(cap), int((cap["real"] == cap["pred"]).sum())
    exactitud = aciertos / n
    curva = {}
    for k in cfg["curva_segmentos"]:
        dec = por_decision(seg, k, len(clases))
        curva[f"{k}_segmentos_{80 * k}_ms"] = {"decisiones": int(len(dec)),
                                               "accuracy": float((dec["real"] == dec["pred"]).mean())}
    por = lambda col: {str(k): round(float(v), 3) for k, v in
                       cap.assign(a=cap["real"] == cap["pred"]).groupby(col)["a"].mean().items()}
    return {"capturas": n, "accuracy": exactitud, "accuracy_IC95_wilson": wilson(aciertos, n),
            "f1_macro": float(f1_score(cap["real"], cap["pred"], average="macro", labels=range(len(clases)))),
            "veredicto": veredicto(exactitud, cfg["bandas"]), "curva_observacion": curva,
            "accuracy_por_unidad": por("unidad"), "accuracy_por_modelo": por("modelo"),
            "accuracy_por_condicion": por("condicion"),
            "predichas": {clases[int(k)]: int(v) for k, v in cap["pred"].value_counts().sort_index().items()},
            "matriz_confusion": {"clases": clases, "filas_reales": confusion_matrix(
                cap["real"], cap["pred"], labels=range(len(clases))).tolist()}}


def evaluar(cfg) -> dict:
    from drffr2.redes_preentrenadas import extractor, rasgos_red

    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    caps = capturas(cfg)
    esperadas = {c: v["capturas_esperadas"] for c, v in cfg["conjuntos"].items()}
    halladas = caps.groupby("conjunto").size().to_dict()
    if halladas != esperadas:
        raise ValueError(f"Capturas halladas {halladas} distintas de las registradas {esperadas}")
    modelos, C, clases = modelos_por_unidad(cfg, sorted(caps["unidad"].unique()))
    red = extractor("mobilenet_v3_small")
    base = dir_cache() / cfg["cache"]["subcarpeta"] / "imagenes"
    filas_seg, t0 = [], time.perf_counter()
    for k, c in enumerate(caps.itertuples(), start=1):
        with np.load(base / c.conjunto / f"{Path(c.archivo).stem}.npz") as z:
            P = modelos[c.unidad].predict_proba(rasgos_red(z["espectrograma_numpy"], red)[1])
        for j in range(len(P)):
            filas_seg.append({"conjunto": c.conjunto, "archivo": c.archivo, "unidad": c.unidad, "modelo": c.modelo,
                              "condicion": c.condicion, "segmento": j, "real": clases.index(c.modelo),
                              **{f"p{i}": float(P[j, i]) for i in range(len(clases))}})
        if k % 25 == 0:
            print(f"{k}/{len(caps)} capturas | {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    seg = pd.DataFrame(filas_seg)
    seg.to_csv(salida / "por_segmento.csv", index=False)
    cols = [f"p{i}" for i in range(len(clases))]
    logp = seg.assign(**{c: np.log(np.clip(seg[c], 1e-9, 1)) for c in cols})
    cap = logp.groupby(["conjunto", "archivo"]).agg({**{c: "mean" for c in cols}, "real": "first", "unidad": "first",
                                                    "modelo": "first", "condicion": "first"}).reset_index()
    cap["pred"] = cap[cols].to_numpy().argmax(1)
    cap["predicho"] = [clases[i] for i in cap["pred"]]
    cap.to_csv(salida / "por_captura.csv", index=False)
    res = {"clases": clases, "C_por_unidad": C, "conjuntos": {}}
    for conjunto, g in cap.groupby("conjunto", sort=False):
        r = resumen_conjunto(g, seg[seg["conjunto"] == conjunto], clases, cfg)
        r["hipotesis"] = cfg["conjuntos"][conjunto]["hipotesis"]
        res["conjuntos"][conjunto] = r
        print(f"{conjunto}: {r['accuracy']:.3f} por captura {r['accuracy_IC95_wilson']} ({r['capturas']} capturas) | "
              f"1 segmento {r['curva_observacion']['1_segmentos_80_ms']['accuracy']:.3f} | {r['veredicto']} "
              f"(hipótesis: {r['hipotesis']}) | predichas {r['predichas']}", flush=True)
    res["minutos"] = (time.perf_counter() - t0) / 60
    (salida / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generalización a condiciones de DRFF-R2 no usadas (registro previo)")
    ap.add_argument("paso", choices=["imagenes", "evaluar"])
    ap.add_argument("--config", default="configs/generalizacion.yaml")
    a = ap.parse_args(argv)
    cfg = cargar_config(RAIZ / a.config)
    imagenes(cfg) if a.paso == "imagenes" else evaluar(cfg)


if __name__ == "__main__":
    main()
