"""GOAT v2: la configuración de rasgos más barata que no pierde exactitud frente a N0 (protocolo B).

Pregunta Green como restricción: mínimo costo por decisión sujeto a un F1 por captura (fuera de pliegue, en las 79
capturas de entrenamiento) de al menos el de N0 menos una tolerancia. El costo no se experimenta: se calcula con la tabla
medida por grupo de rasgos. GOAT (arreglo L9 de Taguchi) predice con un modelo aditivo el F1 de las 81 combinaciones y
confirma, en orden de costo, las candidatas predichas; la búsqueda exhaustiva de las 78 combinaciones con rasgos da la
verdad de referencia, así que se mide si GOAT acierta y cuánto cómputo ahorra.

Uso:  python -m drffr2.goat_v2 disenar     # L9, confirmación, exhaustiva y decisión (lee la caché de goat_green extraer)
      python -m drffr2.goat_v2 prueba      # una sola evaluación en las 6 unidades de prueba (segundo uso, ver config)
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2 import goat_green as gg
from drffr2.config import cargar_config

RAIZ = Path(__file__).resolve().parents[2]

L9 = np.array([[1, 1, 1, 1], [1, 2, 2, 2], [1, 3, 3, 3], [2, 1, 2, 3], [2, 2, 3, 1],
               [2, 3, 1, 2], [3, 1, 3, 2], [3, 2, 1, 3], [3, 3, 2, 1]])
AMPLITUD = {"ninguno": [], "papr_curtosis": [1, 2], "los_3": [1, 2, 3]}           # columnas de `tiempo`
CUMULANTES = {"ninguno": [], "C42": [7], "los_6": [4, 5, 6, 7, 8, 9]}
ESPECTRO = {"ninguno": (None, []), "planitud_entropia_64": (64, [2, 3]), "los_4_128": (128, [0, 1, 2, 3])}


def tiene_rasgos(c) -> bool:
    return any(c[f] != "ninguno" for f in ("B_cumulantes", "C_amplitud", "D_espectro"))


def configuraciones_l9(cfg) -> list:
    f = cfg["factores"]
    return [{k: f[k][fila[j] - 1] for j, k in enumerate(f)} for fila in L9]


def todas(cfg) -> list:
    f = cfg["factores"]
    return [c for c in (dict(zip(f, v)) for v in itertools.product(*f.values())) if tiene_rasgos(c)]


def nativo(c):
    """Configuración con tipos de Python (los enteros de numpy no se guardan bien en JSON)."""
    return None if c is None else {k: (int(v) if isinstance(v, (int, np.integer)) else str(v)) for k, v in c.items()}


def clave(c) -> str:
    return "|".join(str(v) for v in c.values())


def matriz(cache, c) -> np.ndarray:
    t = cache[c["A_longitud"]]
    bandas, e = ESPECTRO[c["D_espectro"]]
    partes = [t["tiempo"][:, AMPLITUD[c["C_amplitud"]] + CUMULANTES[c["B_cumulantes"]]]]
    if bandas:
        partes.append(t[f"esp{bandas}"][:, e])
    return np.column_stack(partes)


def costo_rasgos(tabla, c) -> float:
    """Milisegundos por ventana de los rasgos de una configuración, sumando la tabla medida por grupo."""
    t = tabla[tabla["longitud"] == c["A_longitud"]]
    total = float(t.loc[t["grupo"] == "normalizar", "ms_por_ventana"].iloc[0])
    for grupo, nivel in (("amplitud", c["C_amplitud"]), ("cumulantes", c["B_cumulantes"])):
        if nivel != "ninguno":
            total += float(t.loc[(t["grupo"] == grupo) & (t["nivel"] == nivel), "ms_por_ventana"].iloc[0])
    bandas, _ = ESPECTRO[c["D_espectro"]]
    if bandas:
        nivel = c["D_espectro"].rsplit("_", 1)[0]
        total += float(t.loc[(t["grupo"] == "espectrales") & (t["nivel"] == nivel) & (t["bandas"] == bandas),
                             "ms_por_ventana"].iloc[0])
    return total


def evaluar(cfg, cache, meta, clases, X, L, ms_rasgos) -> dict:
    """F1 por captura fuera de pliegue (79 capturas) y costo por decisión con el presupuesto de observación."""
    from sklearn.metrics import accuracy_score, f1_score

    from drffr2.referencia_swinney import proba_por_captura

    m = meta[L]
    y = m["modelo"].map({c: i for i, c in enumerate(clases)}).to_numpy()
    pl = np.where(m["particion"] == "entrenamiento", m["pliegue"], -1)
    reales, predichas, f1_pliegue, ms_modelo, seg = [], [], [], [], 0.0
    for i in sorted(cfg["pliegues"]):
        tr, va = (pl >= 0) & (pl != int(i)), pl == int(i)
        t0 = time.perf_counter()
        modelo = gg.boosting(cfg, cfg["fijos"]["arboles"]).fit(X[tr], y[tr])
        seg += time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = modelo.predict_proba(X[va])
        ms_modelo.append(1000 * (time.perf_counter() - t0) / va.sum())
        arch = m.loc[va, "archivo"].to_numpy()
        capturas, P = proba_por_captura(proba, arch)
        y_cap = np.array([y[va][arch == a][0] for a in capturas])
        reales.append(y_cap)
        predichas.append(P.argmax(1))
        f1_pliegue.append(float(f1_score(y_cap, P.argmax(1), average="macro")))
    yr, yp = np.concatenate(reales), np.concatenate(predichas)
    n_dec = gg.ventanas_por_decision(cfg, L)
    ms_mod = float(np.median(ms_modelo))
    return {"f1": float(f1_score(yr, yp, average="macro")), "accuracy": float(accuracy_score(yr, yp)),
            "capturas": int(len(yr)), "f1_pliegues": f1_pliegue,
            "sn_f1": float(-10 * np.log10(np.mean(1 / np.square(np.maximum(f1_pliegue, 1e-3))))),
            "rasgos": int(X.shape[1]), "ventanas_por_decision": n_dec, "ms_rasgos_por_ventana": ms_rasgos,
            "ms_modelo_por_ventana": ms_mod, "costo_ms_decision": n_dec * (ms_rasgos + ms_mod),
            "s_entrenamiento": seg}


def efectos(tabla, factores, respuesta="f1") -> dict:
    media = tabla[respuesta].mean()
    return {f: (tabla.groupby(f)[respuesta].mean() - media).to_dict() for f in factores}, float(media)


def r2_aditivo(tabla, factores, respuesta="f1") -> float:
    """R² de un modelo aditivo (solo efectos principales) ajustado por mínimos cuadrados sobre la tabla completa."""
    X = pd.get_dummies(tabla[factores].astype(str), drop_first=True).astype(float).to_numpy()
    X = np.column_stack([np.ones(len(X)), X])
    y = tabla[respuesta].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def disenar(cfg):
    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    tabla_costo = pd.read_csv(RAIZ / cfg["costo_por_grupo"])
    cache, meta = gg.cargar_cache(cfg)
    clases = sorted(meta[16384]["modelo"].dropna().unique())
    factores = list(cfg["factores"])
    tol = cfg["decision"]["tolerancia_f1"]
    hechos = {}

    def correr(c):
        k = clave(c)
        if k not in hechos:
            hechos[k] = {**c, **evaluar(cfg, cache, meta, clases, matriz(cache, c), c["A_longitud"],
                                        costo_rasgos(tabla_costo, c))}
        return hechos[k]

    n0 = evaluar(cfg, cache, meta, clases, gg.matriz(cache, gg.CONFIG_N0), 16384, gg.costo_rasgos(tabla_costo, gg.CONFIG_N0))
    umbral = n0["f1"] - tol
    print(f"N0: F1 por captura {n0['f1']:.3f} | {n0['costo_ms_decision']:.0f} ms por decisión | umbral {umbral:.3f}",
          flush=True)

    # GOAT: L9, modelo aditivo, confirmación en orden de costo
    t_goat = time.perf_counter()
    l9 = pd.DataFrame([correr(c) for c in configuraciones_l9(cfg)])
    efe, media = efectos(l9, factores)
    ms_mod = float(l9["ms_modelo_por_ventana"].median())
    candidatas = []
    for c in todas(cfg):
        pred = media + sum(efe[f][c[f]] for f in factores)
        costo = gg.ventanas_por_decision(cfg, c["A_longitud"]) * (costo_rasgos(tabla_costo, c) + ms_mod)
        candidatas.append({**c, "f1_predicho": pred, "costo_predicho": costo})
    candidatas = pd.DataFrame(candidatas).sort_values("costo_predicho")
    confirmadas, eleccion_goat = [], None
    for _, fila in candidatas[candidatas["f1_predicho"] >= umbral].head(cfg["decision"]["confirmaciones_max"]).iterrows():
        r = correr({f: fila[f] for f in factores})
        confirmadas.append({**{f: fila[f] for f in factores}, "f1_predicho": fila["f1_predicho"], "f1_observado": r["f1"],
                            "costo_ms_decision": r["costo_ms_decision"]})
        if r["f1"] >= umbral:
            eleccion_goat = nativo({f: fila[f] for f in factores})
            break
    corridas_goat = len(hechos)
    s_goat = sum(h["s_entrenamiento"] for h in hechos.values())
    print(f"GOAT: {corridas_goat} corridas, elección {eleccion_goat}", flush=True)

    # Exhaustiva
    for k, c in enumerate(todas(cfg), start=1):
        correr(c)
        if k % 10 == 0:
            print(f"exhaustiva {k}/{len(todas(cfg))}", flush=True)
    exh = pd.DataFrame(hechos.values())
    exh["cumple"] = exh["f1"] >= umbral
    exh["f1_predicho_L9"] = [media + sum(efe[f][r[f]] for f in factores) for _, r in exh.iterrows()]
    exh.sort_values("costo_ms_decision").to_csv(salida / "exhaustiva.csv", index=False)
    l9.to_csv(salida / "l9.csv", index=False)
    pd.DataFrame(confirmadas).to_csv(salida / "confirmacion_goat.csv", index=False)
    cumplen = exh[exh["cumple"]].sort_values("costo_ms_decision")
    eleccion_exh = nativo({f: cumplen.iloc[0][f] for f in factores}) if len(cumplen) else None
    desplegada = eleccion_exh or "N0"
    efe_exh, _ = efectos(exh, factores)
    a_texto = lambda e: {f: {str(k): float(v) for k, v in d.items()} for f, d in e.items()}
    resumen = {
        "n0": n0, "umbral_f1": umbral,
        "goat": {"corridas": corridas_goat, "s_entrenamiento": s_goat, "efectos_L9": a_texto(efe), "eleccion": eleccion_goat,
                 "r_prediccion_L9_vs_real": float(np.corrcoef(exh["f1_predicho_L9"], exh["f1"])[0, 1]),
                 "error_absoluto_medio_prediccion": float((exh["f1_predicho_L9"] - exh["f1"]).abs().mean())},
        "exhaustiva": {"corridas": int(len(exh)), "s_entrenamiento": float(exh["s_entrenamiento"].sum()),
                       "eleccion": eleccion_exh, "configuraciones_que_cumplen": int(exh["cumple"].sum()),
                       "efectos": a_texto(efe_exh), "r2_modelo_aditivo": r2_aditivo(exh, factores)},
        "desplegada": desplegada,
        "goat_coincide_con_exhaustiva": eleccion_goat == eleccion_exh,
    }
    for nombre, c in (("goat", eleccion_goat), ("exhaustiva", eleccion_exh)):
        if c:
            fila = exh[(exh[factores] == pd.Series(c)).all(axis=1)].iloc[0]
            resumen[nombre]["resultado"] = {k: fila[k] for k in ("f1", "accuracy", "rasgos", "costo_ms_decision")}
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Exhaustiva: elección {eleccion_exh} | GOAT coincide: {resumen['goat_coincide_con_exhaustiva']}", flush=True)
    return resumen


def prueba(cfg):
    """Una sola evaluación en las 6 unidades de prueba de la configuración desplegada (y de la de GOAT si difiere)."""
    from drffr2.referencia_swinney import mcnemar_exacta, metricas_con_ic, proba_por_captura

    salida = RAIZ / cfg["reportes"]
    resumen = json.loads((salida / "resumen.json").read_text(encoding="utf-8"))
    tabla_costo = pd.read_csv(RAIZ / cfg["costo_por_grupo"])
    cache, meta = gg.cargar_cache(cfg)
    clases = sorted(meta[16384]["modelo"].dropna().unique())
    modelos = {"N0": (gg.matriz(cache, gg.CONFIG_N0), 16384, gg.costo_rasgos(tabla_costo, gg.CONFIG_N0))}
    for nombre in ("exhaustiva", "goat"):
        c = resumen[nombre]["eleccion"]
        if c and not (nombre == "goat" and resumen["goat_coincide_con_exhaustiva"]):
            modelos[nombre] = (matriz(cache, c), int(c["A_longitud"]), costo_rasgos(tabla_costo, c))
    res, aciertos, ref = {}, {}, None
    for nombre, (X, L, ms) in modelos.items():
        m = meta[L]
        y = m["modelo"].map({c: i for i, c in enumerate(clases)}).to_numpy()
        ent, pru = (m["particion"] == "entrenamiento").to_numpy(), (m["particion"] == "prueba").to_numpy()
        proba = gg.boosting(cfg, cfg["fijos"]["arboles"]).fit(X[ent], y[ent]).predict_proba(X[pru])
        arch = m.loc[pru, "archivo"].to_numpy()
        capturas, P = proba_por_captura(proba, arch)
        y_cap = np.array([y[pru][arch == a][0] for a in capturas])
        ref = ref or capturas
        aciertos[nombre] = pd.Series(P.argmax(1) == y_cap, index=capturas).loc[ref].to_numpy()
        res[nombre] = {"rasgos": int(X.shape[1]), "costo_ms_decision": gg.ventanas_por_decision(cfg, L) * ms,
                       "por_captura": metricas_con_ic(y_cap, P, np.arange(len(capturas)), cfg["semilla"])}
        print(f"{nombre}: por captura {res[nombre]['por_captura']['accuracy']:.3f} "
              f"{res[nombre]['por_captura']['accuracy_IC95']}", flush=True)
    sw = pd.read_csv(RAIZ / cfg["comparacion"]["swinney_por_captura"]).set_index("archivo").loc[ref]
    aciertos["swinney"] = (sw["swinney"] == sw["real"]).to_numpy()
    for nombre in modelos:
        if nombre != "N0":
            res[f"mcnemar_{nombre}_vs_N0"] = mcnemar_exacta(aciertos[nombre], aciertos["N0"])
            res[f"mcnemar_{nombre}_vs_swinney"] = mcnemar_exacta(aciertos[nombre], aciertos["swinney"])
    res["nota"] = "Segundo uso de la prueba: la v1 ya evaluó en ella a N0 y a su corrida 13."
    (salida / "prueba.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return res


def exportar(cfg, nombre="goat3_boosting"):
    """Entrena la configuración desplegada con las 14 unidades de entrenamiento y la guarda en models/ con sus
    metadatos y su huella SHA-256 (el mismo modelo que evaluó `prueba`)."""
    import hashlib

    import joblib

    from drffr2.predecir import cargar_n0

    resumen = json.loads((RAIZ / cfg["reportes"] / "resumen.json").read_text(encoding="utf-8"))
    res_prueba = json.loads((RAIZ / cfg["reportes"] / "prueba.json").read_text(encoding="utf-8"))
    c = resumen["exhaustiva"]["eleccion"]
    if ESPECTRO[c["D_espectro"]][0]:
        raise ValueError("La exportación supone una configuración sin rasgos espectrales")
    cache, meta = gg.cargar_cache(cfg)
    L = int(c["A_longitud"])
    m = meta[L]
    clases = sorted(m["modelo"].dropna().unique())
    ent = (m["particion"] == "entrenamiento").to_numpy()
    y = m["modelo"].map({k: i for i, k in enumerate(clases)}).to_numpy()
    modelo = gg.boosting(cfg, cfg["fijos"]["arboles"]).fit(matriz(cache, c)[ent], y[ent])
    nombres = [gg.TIEMPO[i] for i in AMPLITUD[c["C_amplitud"]] + CUMULANTES[c["B_cumulantes"]]]
    dir_modelos = RAIZ / "models"
    ruta = dir_modelos / f"{nombre}.joblib"
    joblib.dump(modelo, ruta)
    pre = {**cargar_n0()[1]["preprocesamiento"], "muestras_por_ventana": L,
           "max_ventanas": gg.ventanas_por_decision(cfg, L)}
    pc = res_prueba["exhaustiva"]["por_captura"]
    anidado = json.loads((RAIZ / "reports" / "goat_anidado" / "resumen.json").read_text(encoding="utf-8"))
    fija = anidado["modelos"]["goat_v2_fija"]
    metadatos = {
        "modelo": ruta.name,
        "descripcion": f"Identificación del modelo de dron con {len(nombres)} rasgos elegidos por GOAT v2 "
                       "(gradient boosting); reemplaza a N0 en predecir",
        "clases": clases, "rasgos": nombres, "preprocesamiento": pre,
        "decision": "promedio de log-probabilidades de las ventanas con ráfaga de la captura",
        "entrenamiento": "dataset3-single_drone_hover de DRFF-R2, 14 unidades (partición en data/manifests/particion_por_unidad.csv)",
        "seleccion": "GOAT v2 (L9 y confirmación), la misma configuración que la búsqueda exhaustiva de 78 combinaciones "
                     "(configs/goat_v2.yaml, reports/goat_v2/)",
        "resultados": {"prueba_6_unidades_por_captura": pc["accuracy"],
                       "nota_prueba": "segundo uso de la prueba (la v1 de GOAT ya la había usado)",
                       "validacion_anidada_20_drones_por_captura": fija["accuracy"],
                       "validacion_anidada_IC95": fija["accuracy_IC95"],
                       "costo_ms_por_decision": resumen["exhaustiva"]["resultado"]["costo_ms_decision"],
                       "costo_ms_por_decision_N0": resumen["n0"]["costo_ms_decision"]},
        "referencia_prueba": {"accuracy": pc["accuracy"], "f1_macro": pc["f1_macro"], "fuente": "reports/goat_v2/prueba.json"},
        "reporte_verificacion": "reports/goat_v2/verificacion_predecir.json",
        "limitaciones": [
            "Solo distingue mavicAir2, mavicAir2s y mini4PRO; cualquier otro dron se asigna igual a uno de los tres "
            "(conjunto cerrado).",
            f"mini4PRO es la clase débil ({100 * fija['accuracy_por_modelo']['mini4PRO']:.0f} % por captura en la "
            "validación anidada con los 20 drones).",
            "Supone que hay un dron transmitiendo: no es un detector.",
            "Entrenado con drones en vuelo estacionario (hover) a 5,745 GHz.",
        ],
    }
    (dir_modelos / f"{nombre}.json").write_text(json.dumps(metadatos, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
    sumas = dir_modelos / "SHA256SUMS"
    lineas = [l for l in sumas.read_text(encoding="utf-8").splitlines() if l.strip() and ruta.name not in l]
    lineas.append(f"{hashlib.sha256(ruta.read_bytes()).hexdigest()} *models/{ruta.name}")
    sumas.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"{ruta.name}: {len(nombres)} rasgos {nombres}, {ruta.stat().st_size / 1024:.0f} KB")
    return metadatos


def main(argv=None):
    ap = argparse.ArgumentParser(description="GOAT v2: configuración más barata que conserva la exactitud de N0")
    ap.add_argument("paso", choices=["disenar", "prueba", "exportar"])
    ap.add_argument("--config", default="configs/goat_v2.yaml")
    a = ap.parse_args(argv)
    cfg = cargar_config(RAIZ / a.config)
    {"disenar": disenar, "prueba": prueba, "exportar": exportar}[a.paso](cfg)


if __name__ == "__main__":
    main()
