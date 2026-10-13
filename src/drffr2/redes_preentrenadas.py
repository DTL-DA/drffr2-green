"""Redes preentrenadas livianas para ARM (MobileNetV3) frente a la VGG16 de Swinney y Woods (2022), protocolo B.

Mismo método del artículo: imágenes de 80 ms (espectrograma o PSD), red de ImageNet congelada y kNN o regresión
logística. Se comparan MobileNetV3-Small, MobileNetV3-Large y VGG16, con la salida convolucional promediada (global) o
completa (plano, conserva la posición tiempo-frecuencia), mediante la validación anidada sobre los 20 drones: en cada
pliegue externo se elige con los 19 drones restantes la combinación más barata que no pierde exactitud.

Uso:  python -m drffr2.redes_preentrenadas extraer      # rasgos de MobileNetV3 (la VGG16 ya está en la caché)
      python -m drffr2.redes_preentrenadas anidada      # validación anidada, curva de observación y permutación
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2.config import cargar_config, dir_cache
from drffr2.goat_anidado import pliegues_internos
from drffr2.referencia_swinney import ic_bootstrap, mcnemar_exacta, permutar_por_unidad, proba_por_captura

RAIZ = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- extracción

def extractor(nombre, pesos="IMAGENET1K_V1"):
    """Parte convolucional congelada de la red (salida C x 7 x 7 para una entrada de 224 x 224)."""
    import torchvision

    red = getattr(torchvision.models, nombre)(weights=pesos).features.eval()
    for p in red.parameters():
        p.requires_grad_(False)
    return red


def rasgos_red(imagenes, red, lote=34):
    """Imágenes RGB uint8 (n, 224, 224, 3) -> (plano (n, C*49), global (n, C)) en float32, normalización de ImageNet."""
    import torch

    media = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    desv = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    plano, glob = [], []
    with torch.inference_mode():
        for i in range(0, len(imagenes), lote):
            x = torch.from_numpy(np.ascontiguousarray(imagenes[i:i + lote])).permute(0, 3, 1, 2).float().div_(255)
            s = red((x - media) / desv)
            plano.append(s.flatten(1).numpy())
            glob.append(s.mean(dim=(2, 3)).numpy())
    return np.concatenate(plano).astype(np.float32), np.concatenate(glob).astype(np.float32)


def extraer(cfg):
    """Rasgos de las MobileNetV3 para cada representación, en el orden de `segmentos.csv`; deriva el global de la VGG16."""
    base_img = dir_cache() / cfg["imagenes"]["cache"]
    destino = dir_cache() / cfg["cache"]["subcarpeta"]
    destino.mkdir(parents=True, exist_ok=True)
    seg = pd.read_csv(base_img / "segmentos.csv")
    archivos = list(dict.fromkeys(seg["archivo"]))
    for rep in cfg["representaciones"] if "vgg16" in cfg["redes"] else []:
        v = np.load(base_img / f"rasgos_{rep}.npy", mmap_mode="r")
        np.save(destino / f"vgg16_{rep}_global.npy", np.asarray(v).reshape(len(v), 512, 7, 7).mean(axis=(2, 3)))
    for nombre, d in cfg["redes"].items():
        if nombre == "vgg16":
            continue
        red, t0 = extractor(nombre, d["pesos"]), time.perf_counter()
        acumulado = {(rep, a): [] for rep in cfg["representaciones"] for a in ("plano", "global")}
        for k, a in enumerate(archivos, start=1):
            with np.load(base_img / "imagenes" / f"{Path(a).stem}.npz") as z:
                for rep in cfg["representaciones"]:
                    plano, glob = rasgos_red(z[rep], red)
                    acumulado[(rep, "plano")].append(plano)
                    acumulado[(rep, "global")].append(glob)
            if k % 20 == 0:
                print(f"{nombre}: {k}/{len(archivos)} capturas | {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        for (rep, agg), partes in acumulado.items():
            np.save(destino / f"{nombre}_{rep}_{agg}.npy", np.concatenate(partes))
        print(f"{nombre}: listo en {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- piezas de la validación

def proba_knn(etiquetas_vecinas, k, n_clases) -> np.ndarray:
    """Probabilidad de cada clase = fracción de los k vecinos más cercanos que la tienen (kNN con pesos uniformes)."""
    v = etiquetas_vecinas[:, :k]
    return np.stack([(v == c).mean(axis=1) for c in range(n_clases)], axis=1)


def elegir(resultados: dict, costo: dict, tolerancia) -> tuple:
    """La combinación más barata cuyo F1 está a no más de la tolerancia del mejor; empates por mayor F1."""
    mejor = max(r["f1"] for r in resultados.values())
    elegibles = [c for c, r in resultados.items() if r["f1"] >= mejor - tolerancia]
    return min(elegibles, key=lambda c: (costo[c], -resultados[c]["f1"]))


class Datos:
    def __init__(self, cfg):
        self.cfg = cfg
        base_img = dir_cache() / cfg["imagenes"]["cache"]
        self.base = dir_cache() / cfg["cache"]["subcarpeta"]
        self.seg = pd.read_csv(base_img / "segmentos.csv")
        self.clases = sorted(self.seg["modelo"].unique())
        self.y = self.seg["modelo"].map({c: i for i, c in enumerate(self.clases)}).to_numpy()
        self.unidad = self.seg["unidad"].to_numpy()
        self.archivo = self.seg["archivo"].to_numpy()
        self._rutas = {}
        for red in cfg["redes"]:
            for rep in cfg["representaciones"]:
                self._rutas[(red, rep, "global")] = self.base / f"{red}_{rep}_global.npy"
                self._rutas[(red, rep, "plano")] = (base_img / f"rasgos_{rep}.npy" if red == "vgg16"
                                                    else self.base / f"{red}_{rep}_plano.npy")
        self._cache = {}

    def X(self, red, rep, agg):
        k = (red, rep, agg)
        if k not in self._cache:
            self._cache[k] = np.load(self._rutas[k], mmap_mode="r")
        return self._cache[k]

    def combinaciones(self):
        return [(red, rep, v["agregacion"], v["clasificador"]) for red in self.cfg["redes"]
                for rep in self.cfg["representaciones"] for v in self.cfg["variantes"]]

    def costo(self, c):
        red, _, agg, clf = c
        return (self.cfg["redes"][red]["gflops_documentados"], agg == "plano", clf == "knn")

    def probas(self, c, tr, va, y=None):
        """{hiperparámetro: probabilidades de los segmentos `va`} entrenando con los segmentos `tr`."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.neighbors import NearestNeighbors
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        red, rep, agg, clf = c
        y = self.y if y is None else y
        X = self.X(red, rep, agg)
        Xtr, Xva = np.asarray(X[tr]), np.asarray(X[va])
        ks = self.cfg["hiperparametros"]["knn"]
        if clf == "knn":
            idx = NearestNeighbors(n_neighbors=max(ks), algorithm="brute").fit(Xtr).kneighbors(Xva, return_distance=False)
            vecinas = y[tr][idx]
            return {k: proba_knn(vecinas, k, len(self.clases)) for k in ks}
        salida = {}
        for C in self.cfg["hiperparametros"]["logistica"]:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=self.cfg["semilla"]))
            salida[C] = m.fit(Xtr, y[tr]).predict_proba(Xva)
        return salida

    def f1_interno(self, c, asignacion) -> dict:
        """Mejor hiperparámetro de la combinación y su F1 macro por captura fuera de pliegue (pliegues internos)."""
        from sklearn.metrics import f1_score

        pliegue = pd.Series(self.unidad).map(asignacion).fillna(-1).astype(int).to_numpy()
        reales, pred = {}, {}
        for i in sorted(set(asignacion.values())):
            tr, va = (pliegue >= 0) & (pliegue != i), pliegue == i
            for h, P in self.probas(c, tr, va).items():
                capturas, Pc = proba_por_captura(P, self.archivo[va])
                y_cap = np.array([self.y[va][self.archivo[va] == a][0] for a in capturas])
                reales.setdefault(h, []).append(y_cap)
                pred.setdefault(h, []).append(Pc.argmax(1))
        f1 = {h: float(f1_score(np.concatenate(reales[h]), np.concatenate(pred[h]), average="macro")) for h in reales}
        h = max(f1, key=f1.get)
        return {"hiper": h, "f1": f1[h]}


# ---------------------------------------------------------------- validación anidada

def anidada(cfg):
    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    d = Datos(cfg)
    modelo_de = d.seg.groupby("unidad")["modelo"].first()
    unidades = sorted(modelo_de.index)
    combos = d.combinaciones()
    costo = {c: d.costo(c) for c in combos}
    nombre = lambda c: "|".join(c)
    filas_seg, elecciones, t0 = [], [], time.perf_counter()
    for n, h in enumerate(unidades, start=1):
        resto = [u for u in unidades if u != h]
        asignacion = pliegues_internos(resto, modelo_de.loc[resto].to_numpy(), cfg["interno"]["pliegues"], cfg["semilla"])
        internos = {c: d.f1_interno(c, asignacion) for c in combos}
        elegido = elegir(internos, costo, cfg["decision"]["tolerancia_f1"])
        a_predecir = {"procedimiento": elegido}
        for red in cfg["redes"]:
            a_predecir[f"{red}_mejor"] = max((c for c in combos if c[0] == red), key=lambda c: internos[c]["f1"])
        tr, va = np.isin(d.unidad, resto), d.unidad == h
        hechos = {}
        for etiqueta, c in a_predecir.items():
            clave = (c, internos[c]["hiper"])
            if clave not in hechos:
                hechos[clave] = d.probas(c, tr, va)[internos[c]["hiper"]]
            P = hechos[clave]
            for j in range(len(P)):
                filas_seg.append({"modelo_eval": etiqueta, "archivo": d.archivo[va][j], "unidad": h,
                                  "segmento": int(d.seg.loc[va, "segmento"].to_numpy()[j]), "real": int(d.y[va][j]),
                                  **{f"p{k}": float(P[j, k]) for k in range(len(d.clases))}})
        elecciones.append({"unidad_fuera": h, "elegido": nombre(elegido), "hiper": internos[elegido]["hiper"],
                           "f1_interno_elegido": internos[elegido]["f1"],
                           "f1_interno_mejor": max(r["f1"] for r in internos.values()),
                           **{f"{red}_mejor": nombre(a_predecir[f"{red}_mejor"]) for red in cfg["redes"]},
                           **{f"f1_interno|{nombre(c)}": r["f1"] for c, r in internos.items()}})
        acierto = np.mean([np.argmax([f[f"p{k}"] for k in range(len(d.clases))]) == f["real"]
                           for f in filas_seg if f["unidad"] == h and f["modelo_eval"] == "procedimiento"])
        print(f"[{n}/20] {h}: elige {nombre(elegido)} ({internos[elegido]['hiper']}) | F1 interno "
              f"{internos[elegido]['f1']:.3f} (mejor {elecciones[-1]['f1_interno_mejor']:.3f}) | acierta {acierto:.2f} "
              f"de sus segmentos | {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    segmentos = pd.DataFrame(filas_seg)
    segmentos.to_csv(salida / "por_segmento.csv", index=False)
    el = pd.DataFrame(elecciones)
    el.to_csv(salida / "elecciones.csv", index=False)
    resumen = resumir(segmentos, el, d, cfg)
    resumen["permutacion"] = permutacion(d, cfg, el)
    resumen["minutos"] = (time.perf_counter() - t0) / 60
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return resumen


def por_decision(segmentos, k, n_clases) -> pd.DataFrame:
    """Decisiones con `k` segmentos consecutivos (promedio de log-probabilidades); los segmentos sobrantes se descartan."""
    s = segmentos.copy()
    s["grupo"] = s["segmento"] // k
    completos = s.groupby(["archivo", "grupo"])["segmento"].transform("size") == k
    s = s[completos]
    cols = [f"p{c}" for c in range(n_clases)]
    s[cols] = np.log(np.clip(s[cols].to_numpy(), 1e-9, 1))
    g = s.groupby(["archivo", "grupo"]).agg({**{c: "mean" for c in cols}, "real": "first", "unidad": "first"})
    g["pred"] = g[cols].to_numpy().argmax(1)
    return g.reset_index()


def resumir(segmentos, elecciones, d, cfg) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    n = len(d.clases)
    res = {"modelos": {}, "curva_observacion": {}}
    por_captura = {}
    for m, s in segmentos.groupby("modelo_eval"):
        cap = por_decision(s, 17, n).set_index("archivo")
        por_captura[m] = cap
        ic_a, ic_f = ic_bootstrap(cap["real"].to_numpy(), cap["pred"].to_numpy(), cap["unidad"].to_numpy(),
                                  semilla=cfg["semilla"])
        res["modelos"][m] = {"capturas": int(len(cap)), "accuracy": float(accuracy_score(cap["real"], cap["pred"])),
                             "f1_macro": float(f1_score(cap["real"], cap["pred"], average="macro")),
                             "accuracy_IC95": [round(float(v), 3) for v in ic_a],
                             "f1_IC95": [round(float(v), 3) for v in ic_f],
                             "accuracy_por_modelo": {d.clases[int(k)]: round(float(v), 3) for k, v in
                                                     cap.assign(a=cap["real"] == cap["pred"]).groupby("real")["a"].mean().items()}}
        res["curva_observacion"][m] = {}
        for k in cfg["curva_segmentos"]:
            dec = por_decision(s, k, n)
            res["curva_observacion"][m][f"{k}_segmentos_{80 * k}_ms"] = {
                "decisiones": int(len(dec)), "accuracy": float(accuracy_score(dec["real"], dec["pred"])),
                "f1_macro": float(f1_score(dec["real"], dec["pred"], average="macro"))}
    comp = pd.read_csv(RAIZ / cfg["comparacion"]["anidado"]).set_index("archivo")
    capturas = por_captura["procedimiento"].index
    acierta = {m: (c.loc[capturas, "real"] == c.loc[capturas, "pred"]).to_numpy() for m, c in por_captura.items()}
    for m in ("goat_v2_fija", "swinney"):
        acierta[f"anidado_{m}"] = (comp.loc[capturas, m] == comp.loc[capturas, "real"]).to_numpy()
    otra = cfg["comparacion"].get("redes_por_segmento")
    if otra:                                     # otra corrida con los mismos pliegues (p. ej., Matplotlib frente a NumPy)
        o = pd.read_csv(RAIZ / otra)
        cap_o = por_decision(o[o["modelo_eval"] == cfg["comparacion"]["modelo_eval"]], 17, n).set_index("archivo")
        acierta["referencia_misma_red"] = (cap_o.loc[capturas, "real"] == cap_o.loc[capturas, "pred"]).to_numpy()
        res["referencia_misma_red_accuracy"] = float(acierta["referencia_misma_red"].mean())
    pares = [("procedimiento", "vgg16_mejor"), ("procedimiento", "anidado_goat_v2_fija"), ("procedimiento", "anidado_swinney"),
             ("mobilenet_v3_small_mejor", "vgg16_mejor"), ("mobilenet_v3_large_mejor", "vgg16_mejor"),
             ("mobilenet_v3_small_mejor", "anidado_goat_v2_fija"), ("procedimiento", "referencia_misma_red")]
    res["mcnemar"] = {f"{a}_vs_{b}": mcnemar_exacta(acierta[a], acierta[b]) for a, b in pares
                      if a in acierta and b in acierta}
    if cfg.get("aceptacion"):
        umbral = cfg["aceptacion"]["f1_matplotlib"] - cfg["aceptacion"]["tolerancia_f1"]
        res["aceptacion"] = {"umbral_f1": umbral, "f1_procedimiento": res["modelos"]["procedimiento"]["f1_macro"],
                             "se_adopta": res["modelos"]["procedimiento"]["f1_macro"] >= umbral}
    res["referencias_anidado"] = {m: float(acierta[f"anidado_{m}"].mean()) for m in ("goat_v2_fija", "swinney")}
    res["estabilidad_procedimiento"] = elecciones["elegido"].value_counts().to_dict()
    res["estabilidad_por_red"] = {red: elecciones[f"{red}_mejor"].value_counts().to_dict() for red in cfg["redes"]}
    res["costo_estimado_gflops_por_segmento"] = {red: cfg["costo_frontal_estimado_gflops"] + v["gflops_documentados"]
                                                 for red, v in cfg["redes"].items()}
    return res


def permutacion(d, cfg, elecciones) -> dict:
    """Nota crítica: con las etiquetas barajadas entre los drones de entrenamiento, la configuración elegida con más
    frecuencia debe caer al azar en cada dron excluido."""
    from sklearn.metrics import accuracy_score

    nombre = elecciones["elegido"].mode().iloc[0]
    hiper = Counter(elecciones.loc[elecciones["elegido"] == nombre, "hiper"]).most_common(1)[0][0]
    c = tuple(nombre.split("|"))
    unidades = sorted(set(d.unidad))
    acc = []
    for p in range(cfg["permutaciones"]):
        reales, pred = [], []
        for h in unidades:
            tr, va = d.unidad != h, d.unidad == h
            y = d.y.copy()
            y[tr] = permutar_por_unidad(d.unidad[tr], d.y[tr], semilla=cfg["semilla"] + p)
            P = d.probas(c, tr, va, y=y)[hiper]          # 7.0 y 7 son la misma clave de diccionario
            capturas, Pc = proba_por_captura(P, d.archivo[va])
            reales += [d.y[va][d.archivo[va] == a][0] for a in capturas]
            pred += list(Pc.argmax(1))
        acc.append(float(accuracy_score(reales, pred)))
    return {"configuracion": nombre, "hiper": hiper, "permutaciones": len(acc), "accuracy_media": float(np.mean(acc)),
            "accuracy_rango": [min(acc), max(acc)]}


def ruta_pesos(nombre, pesos="IMAGENET1K_V1") -> Path:
    """Archivo local de los pesos de torchvision (se descarga una vez a la caché de torch)."""
    import torch
    import torchvision

    url = torchvision.models.get_model_weights(nombre)[pesos].url
    return Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[1]


def exportar(cfg, nombre=None):
    """Entrena con los 14 drones de entrenamiento la configuración que eligió la validación anidada (MobileNetV3-Small
    congelada, espectrograma de 80 ms, promedio global y regresión logística), con C elegido con los 3 pliegues por dron,
    y la guarda en models/ con sus metadatos y huellas SHA-256 (clasificador y pesos de la red)."""
    import hashlib

    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rep = cfg["representaciones"][0]
    numpy_directo = rep == "espectrograma_numpy"
    nombre = nombre or cfg.get("modelo_exportado", "mobilenet_small_logistica")
    combo = ("mobilenet_v3_small", rep, "global", "logistica")
    d = Datos(cfg)
    swinney = cargar_config(RAIZ / "configs" / "referencia_swinney.yaml")
    asignacion = {u: int(i) for i, us in swinney["validacion"]["pliegues"].items() for u in us}
    interno = d.f1_interno(combo, asignacion)                       # solo los 14 drones de entrenamiento
    C = float(interno["hiper"])
    ent = (d.seg["particion"] == "entrenamiento").to_numpy()
    X = np.asarray(d.X(*combo[:3]))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=cfg["semilla"]))
    clf.fit(X[ent], d.y[ent])
    capturas, P = proba_por_captura(clf.predict_proba(X[~ent]), d.archivo[~ent])
    y_cap = np.array([d.y[~ent][d.archivo[~ent] == a][0] for a in capturas])

    dir_modelos = RAIZ / "models"
    ruta = dir_modelos / f"{nombre}.joblib"
    joblib.dump(clf, ruta)
    pesos = ruta_pesos(combo[0], cfg["redes"][combo[0]]["pesos"])
    huella = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    anidado = json.loads((RAIZ / cfg["reportes"] / "resumen.json").read_text(encoding="utf-8"))
    sw = swinney["segmento"], swinney["espectro"], swinney["imagen"]
    metadatos = {
        "modelo": ruta.name, "tipo": "red_preentrenada",
        "descripcion": "Identificación del modelo de dron: MobileNetV3-Small de ImageNet congelada (promedio global, "
                       "576 rasgos) sobre el espectrograma de 80 ms y regresión logística; elegida por la validación "
                       "anidada sobre los 20 drones (configs/redes_preentrenadas.yaml)",
        "clases": d.clases,
        "red": {"nombre": combo[0], "pesos": cfg["redes"][combo[0]]["pesos"], "archivo_pesos": pesos.name,
                "sha256_pesos": huella(pesos), "parte": "features (congelada)", "agregacion": "promedio global"},
        "preprocesamiento": {"fs_hz": sw[0]["fs_hz"], "duracion_segmento_s": sw[0]["duracion_s"],
                             "combinar_iq": sw[0]["combinar_iq"], "representacion": rep,
                             "nfft": sw[1]["nfft"], "traslape": sw[1]["traslape"], "pixeles": sw[2]["pixeles"],
                             "dibujo": ("cálculo directo con NumPy (drffr2.espectrograma_rapido), sin Matplotlib"
                                        if numpy_directo else "Matplotlib (Agg), sin ejes, como en Swinney y Woods (2022)"),
                             "normalizacion": "ImageNet",
                             **({"colores": __import__("drffr2.espectrograma_rapido", fromlist=["x"]).tabla_viridis().tolist()}
                                if numpy_directo else {})},
        "clasificador": {"tipo": "StandardScaler + LogisticRegression", "C": C,
                         "f1_interno_3_pliegues_por_dron": interno["f1"]},
        "decision": "promedio de log-probabilidades de los segmentos de 80 ms de la captura (17 por captura)",
        "entrenamiento": "dataset3-single_drone_hover de DRFF-R2, 14 unidades (partición en data/manifests/particion_por_unidad.csv)",
        "resultados": {
            "validacion_anidada_20_drones_por_captura": anidado["modelos"]["mobilenet_v3_small_mejor"]["accuracy"],
            "validacion_anidada_IC95": anidado["modelos"]["mobilenet_v3_small_mejor"]["accuracy_IC95"],
            "validacion_anidada_1_segmento_80_ms": anidado["curva_observacion"]["mobilenet_v3_small_mejor"]["1_segmentos_80_ms"]["accuracy"],
            "costo_estimado_gflops_por_segmento": anidado["costo_estimado_gflops_por_segmento"]["mobilenet_v3_small"]},
        "referencia_prueba": {"accuracy": float(accuracy_score(y_cap, P.argmax(1))),
                              "f1_macro": float(f1_score(y_cap, P.argmax(1), average="macro")),
                              "fuente": "rasgos en caché de las 42 capturas de prueba (export de este modelo)"},
        "reporte_verificacion": f"{cfg['reportes']}/verificacion_predecir.json",
        "dependencias": ("torch y torchvision (red); numpy y scipy (espectrograma, sin matplotlib)" if numpy_directo
                         else "torch y torchvision (red), matplotlib (espectrograma)") + "; ONNX Runtime para ARM está pendiente",
        "limitaciones": [
            "Solo distingue mavicAir2, mavicAir2s y mini4PRO (conjunto cerrado); otro modelo de dron se asigna igual a uno "
            "de los tres.",
            "Supone que hay un dron transmitiendo: no es un detector.",
            "Entrenado con drones en vuelo estacionario (hover) a 5,745 GHz, con un solo tipo de receptor.",
            "Costo medido en un i5-1235U (reports/costo/); falta medirlo en una placa ARM.",
        ],
    }
    (dir_modelos / f"{nombre}.json").write_text(json.dumps(metadatos, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
    sumas = dir_modelos / "SHA256SUMS"
    lineas = [l for l in sumas.read_text(encoding="utf-8").splitlines() if l.strip() and ruta.name not in l]
    sumas.write_text("\n".join(lineas + [f"{huella(ruta)} *models/{ruta.name}"]) + "\n", encoding="utf-8")
    print(f"{ruta.name}: C = {C} (F1 interno {interno['f1']:.3f}), {ruta.stat().st_size / 1024:.0f} KB | prueba con "
          f"rasgos en caché: {metadatos['referencia_prueba']['accuracy']:.4f}")
    return metadatos


def main(argv=None):
    ap = argparse.ArgumentParser(description="MobileNetV3 frente a la VGG16 de Swinney con validación anidada")
    ap.add_argument("paso", choices=["extraer", "anidada", "exportar"])
    ap.add_argument("--config", default="configs/redes_preentrenadas.yaml")
    a = ap.parse_args(argv)
    cfg = cargar_config(RAIZ / a.config)
    if a.paso == "extraer":
        extraer(cfg)
    elif a.paso == "exportar":
        exportar(cfg)
    else:
        print(json.dumps(anidada(cfg)["modelos"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
