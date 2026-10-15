"""Modelos de dron no vistos (registro previo en configs/modelos_no_vistos.yaml): el modelo desplegado decide las capturas
de dataset3 de los cinco modelos que nunca vio (mini3pro, mavic3, mavic3C, mavic3S y mini5PRO). Pone a prueba la
hipótesis de que identifica la generación del enlace de video (O3, O3+, O4) y no el modelo de dron.

Uso:  python -m drffr2.modelos_no_vistos
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2.config import cargar_config, dir_datos

RAIZ = Path(__file__).resolve().parents[2]
PATRON = re.compile(r"^([A-Za-z0-9]+)_(\d+)_")


def evaluar_hipotesis(cap, prediccion, umbrales) -> dict:
    """Por modelo, proporción de capturas en la clase predicha y si apoya (más de la mitad); en conjunto, apoyada,
    refutada o no concluyente según los umbrales registrados."""
    por_modelo = {}
    for modelo, clase in prediccion.items():
        g = cap[cap["modelo"] == modelo]
        p = float((g["predicho"] == clase).mean()) if len(g) else None
        por_modelo[modelo] = {"capturas": int(len(g)), "clase_predicha": clase, "proporcion": p,
                              "apoya": p is not None and p > 0.5}
    con = cap[cap["modelo"].isin(prediccion)]
    conjunta = float((con["predicho"] == con["modelo"].map(prediccion)).mean())
    apoyan = sum(v["apoya"] for v in por_modelo.values())
    if apoyan >= umbrales["modelos_minimos"] and conjunta >= umbrales["proporcion_apoyada"]:
        veredicto = "apoyada"
    elif conjunta <= umbrales["proporcion_refutada"]:
        veredicto = "refutada"
    else:
        veredicto = "no concluyente"
    return {"por_modelo": por_modelo, "modelos_que_apoyan": int(apoyan), "proporcion_conjunta": conjunta,
            "veredicto": veredicto}


def main(argv=None):
    from drffr2 import predecir as pr

    ap = argparse.ArgumentParser(description="Modelos de dron no vistos (registro previo)")
    ap.add_argument("--config", default="configs/modelos_no_vistos.yaml")
    cfg = cargar_config(RAIZ / ap.parse_args(argv).config)
    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    modelo, meta = pr.cargar_modelo(cfg["modelo"])
    filas, t0 = [], time.perf_counter()
    rutas = [r for r in sorted((dir_datos() / cfg["datos"]["subconjunto"]).glob("*.mat"))
             if PATRON.match(r.name) and PATRON.match(r.name).group(1) not in cfg["datos"]["conocidos"]]
    for k, ruta in enumerate(rutas, start=1):
        m = PATRON.match(ruta.name)
        r = pr.predecir_archivo(ruta, modelo, meta)
        filas.append({"archivo": ruta.name, "modelo": m.group(1), "unidad": f"{m.group(1)}_{m.group(2)}",
                      "enlace": cfg["enlace"].get(m.group(1)), "predicho": r["modelo"], "confianza": r["confianza"],
                      **{f"p_{c}": v for c, v in r["probabilidades"].items()}})
        print(f"[{k}/{len(rutas)}] {ruta.name:<36} -> {r['modelo']:<11} ({100 * r['confianza']:.0f} %) | "
              f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    cap = pd.DataFrame(filas)
    cap.to_csv(salida / "por_captura.csv", index=False)
    vistos = pd.read_csv(RAIZ / "reports" / "espectrograma_numpy" / "verificacion_predecir.csv")
    res = {"modelo": cfg["modelo"], "capturas": int(len(cap)),
           "asignacion": {m: g["predicho"].value_counts().to_dict() for m, g in cap.groupby("modelo")},
           "unidades": {m: int(g["unidad"].nunique()) for m, g in cap.groupby("modelo")},
           "hipotesis_enlace": evaluar_hipotesis(cap, cfg["prediccion"], cfg["umbrales"]),
           "confianza": {"no_vistos_mediana": float(cap["confianza"].median()),
                         "no_vistos_fraccion_mayor_0_9": float((cap["confianza"] > 0.9).mean()),
                         "vistos_mediana": float(vistos["confianza"].median()),
                         "vistos_fraccion_mayor_0_9": float((vistos["confianza"] > 0.9).mean())},
           "minutos": (time.perf_counter() - t0) / 60}
    (salida / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("asignacion", "hipotesis_enlace", "confianza")}, indent=1,
                     ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
