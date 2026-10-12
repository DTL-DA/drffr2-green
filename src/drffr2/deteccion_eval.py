"""Evaluación de detección dron / no dron: detector de energía (línea base) frente a N2.

Para cada detector y cada K (cortes de 1 ms seguidos por decisión): el umbral se fija en validación para una tasa de
falsas alarmas objetivo y se aplica una sola vez a la prueba. Se reportan la probabilidad de detección, la tasa de
falsas alarmas, el AUC de la curva ROC y la detección por unidad (incluida la del modelo nunca visto).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from drffr2.config import cargar_config, dir_cache


def energia_por_corte(dir_espectro, manifiesto) -> np.ndarray:
    """Potencia media de cada corte en dB, desde su espectrograma: el detector de energía clásico."""
    salida, i = np.empty(len(manifiesto), np.float32), 0
    for archivo, g in manifiesto.groupby("archivo", sort=False):
        S = np.load(Path(dir_espectro) / f"{Path(archivo).stem}.npy").astype(np.float32)
        salida[i:i + len(g)] = 10 * np.log10((10 ** (S / 10)).mean(axis=(1, 2)))
        i += len(g)
    return salida


def umbral_por_falsas_alarmas(puntajes_negativos, objetivo) -> float:
    """Umbral tal que en validación a lo sumo `objetivo` de los negativos lo supera (alarma si puntaje > umbral)."""
    s = np.sort(np.asarray(puntajes_negativos))[::-1]
    k = int(np.floor(objetivo * len(s)))
    return float(s[min(k, len(s) - 1)])


def agregar(puntajes, manifiesto, K, paso=None) -> pd.DataFrame:
    """Promedia el puntaje de ventanas completas de K cortes consecutivos dentro de cada tramo continuo.

    Con `paso` = K (por defecto) las ventanas no se solapan; con `paso` = 1 se deslizan de a un corte, lo que da
    muchas más decisiones para estimar la tasa de falsas alarmas cuando el registro sin dron es corto. Las ventanas
    deslizantes quedan correlacionadas, y así debe declararse.
    """
    paso = paso or K
    m = manifiesto.reset_index(drop=True).assign(puntaje=np.asarray(puntajes, dtype=np.float64))
    partes = []
    for tramo, g in m.sort_values(["tramo", "indice_corte"]).groupby("tramo", sort=False):
        s = g["puntaje"].to_numpy()
        if len(s) < K:
            continue
        acumulado = np.concatenate([[0.0], np.cumsum(s)])
        inicios = np.arange(0, len(s) - K + 1, paso)
        partes.append(pd.DataFrame({"tramo": tramo, "inicio": inicios,
                                    "puntaje": (acumulado[inicios + K] - acumulado[inicios]) / K,
                                    "clase": g["clase"].iloc[0], "unidad": g["unidad"].iloc[0]}))
    return pd.concat(partes, ignore_index=True)


def evaluar(puntajes, manifiesto, objetivo, acumulaciones, paso=None):
    val, pru = (manifiesto["particion"] == "validacion").to_numpy(), (manifiesto["particion"] == "prueba").to_numpy()
    filas, por_unidad = [], {}
    for K in acumulaciones:
        v, p = agregar(puntajes[val], manifiesto[val], K, paso), agregar(puntajes[pru], manifiesto[pru], K, paso)
        umbral = umbral_por_falsas_alarmas(v.loc[v.clase == "no_dron", "puntaje"], objetivo)
        alarma = p["puntaje"] > umbral
        dron = p["clase"] == "dron"
        filas.append({"K_ms": K, "umbral": umbral, "pd_prueba": float(alarma[dron].mean()),
                      "pfa_prueba": float(alarma[~dron].mean()), "pfa_validacion": float(
                          (v.loc[v.clase == "no_dron", "puntaje"] > umbral).mean()),
                      "auc_prueba": float(roc_auc_score(dron, p["puntaje"])),
                      "decisiones_con_dron": int(dron.sum()), "decisiones_sin_dron": int((~dron).sum())})
        por_unidad[K] = alarma[dron].groupby(p.loc[dron, "unidad"]).mean().round(4).to_dict()
    return filas, por_unidad


def main(argv=None):
    ap = argparse.ArgumentParser(description="Detección dron / no dron: detector de energía frente a N2")
    ap.add_argument("--config", default="configs/deteccion_24ghz.yaml")
    ap.add_argument("--modelo", default="n2_deteccion_ancho8")
    ap.add_argument("--reportes", default=None)
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    base = dir_cache() / cfg["espectrograma"]["subcarpeta"]
    manifiesto = pd.read_csv(base / "manifiesto_cortes.csv")
    destino = Path(a.reportes or f"reports/{cfg['espectrograma']['subcarpeta']}")
    clases = json.loads((destino / f"{a.modelo}.json").read_text(encoding="utf-8"))["clases"]
    i_dron = clases.index("dron")
    puntaje_n2 = np.zeros(len(manifiesto))
    for p in ("validacion", "prueba"):
        proba = np.clip(np.load(base / "modelos" / f"{a.modelo}_proba_{p}.npy").astype(np.float64), 1e-7, 1 - 1e-7)
        puntaje_n2[(manifiesto["particion"] == p).to_numpy()] = np.log(proba[:, i_dron] / (1 - proba[:, i_dron]))
    detectores = {"energia": energia_por_corte(base, manifiesto), a.modelo: puntaje_n2}
    ev = cfg["evaluacion"]
    resumen = {"objetivo_falsas_alarmas": ev["tasa_falsas_alarmas_objetivo"], "detectores": {}}
    for nombre, puntajes in detectores.items():
        resumen["detectores"][nombre] = {}
        for modo, paso in (("bloques", None), ("deslizante", 1)):
            filas, por_unidad = evaluar(puntajes, manifiesto, ev["tasa_falsas_alarmas_objetivo"],
                                        ev["acumulacion_cortes"], paso)
            resumen["detectores"][nombre][modo] = {"por_K": filas, "deteccion_por_unidad": por_unidad}
            print(f"\n== {nombre} | ventanas {modo}")
            print(pd.DataFrame(filas)[["K_ms", "pd_prueba", "pfa_prueba", "pfa_validacion", "auc_prueba",
                                       "decisiones_con_dron", "decisiones_sin_dron"]].round(4).to_string(index=False))
        print("detección por unidad de prueba con K = 1:", por_unidad[ev["acumulacion_cortes"][0]], flush=True)
    destino.mkdir(parents=True, exist_ok=True)
    (destino / f"deteccion_energia_vs_{a.modelo}.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False),
                                                                   encoding="utf-8")


if __name__ == "__main__":
    main()
