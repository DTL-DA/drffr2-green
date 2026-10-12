"""Referencia de comparación: el método de Swinney y Woods (2022), replicado sobre DRFF-R2 (protocolo B).

Swinney, C. J. y Woods, J. C. (2022). Low-Cost Raspberry-Pi-Based UAS Detection and Classification System Using
Machine Learning. Aerospace, 9, 738. https://doi.org/10.3390/aerospace9120738

Se replica su MÉTODO; sus cifras no se comparan (otro conjunto, otra banda y una partición no declarada):
  1. segmentos de 80 ms en los que la parte real y la imaginaria se suman ("added together");
  2. espectrograma y PSD con Matplotlib (FFT de 1024, ventana Hanning y traslape de 120) como imágenes de 224 x 224;
  3. VGG16 con pesos de ImageNet, congelada, hasta la última capa de pooling (25 088 rasgos);
  4. regresión logística (C en 100, 10, 1, 0,1 y 0,01) y kNN.
Adaptaciones declaradas: imágenes sin ejes ni títulos; la variante y los hiperparámetros se eligen con los tres pliegues
por unidad del cuaderno GOAT (el artículo usa validación cruzada sin grupos); la prueba son las 6 unidades no vistas de
N0 y la decisión por captura promedia las log-probabilidades de sus segmentos, como N0.
matplotlib y torch se importan solo donde se usan, para que el módulo cargue en la imagen ligera y en el CI.

Uso:  python -m drffr2.referencia_swinney imagenes [--max-archivos 2] [--procesos 3]
      python -m drffr2.referencia_swinney rasgos
      python -m drffr2.referencia_swinney evaluar
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from drffr2.config import cargar_config, dir_cache, dir_datos

REPRESENTACIONES = ("psd", "espectrograma")
RAIZ = Path(__file__).resolve().parents[2]


def inicios_segmentos(n_muestras, muestras_segmento) -> np.ndarray:
    """Inicios de los segmentos contiguos y sin traslape que caben completos en la captura."""
    return np.arange(n_muestras // muestras_segmento, dtype=np.int64) * muestras_segmento


def imagenes_segmento(x, fs, nfft=1024, traslape=120, pixeles=224, representaciones=REPRESENTACIONES) -> dict:
    """Espectrograma y PSD de una señal real dibujados con Matplotlib, sin ejes, como imágenes RGB uint8."""
    from matplotlib import mlab
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    salida = {}
    for rep in representaciones:
        fig = Figure(figsize=(pixeles / 100, pixeles / 100), dpi=100)
        lienzo = FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1))
        if rep == "psd":
            ax.psd(x, NFFT=nfft, Fs=fs, window=mlab.window_hanning, noverlap=traslape)
        else:
            ax.specgram(x, NFFT=nfft, Fs=fs, window=mlab.window_hanning, noverlap=traslape)
        ax.set_axis_off()
        lienzo.draw()
        salida[rep] = np.asarray(lienzo.buffer_rgba())[..., :3].copy()
    return salida


def _procesar_captura(tarea):
    ruta, destino, muestras_segmento, fs, nfft, traslape, pixeles = tarea
    destino = Path(destino)
    if destino.exists():
        return destino.name, 0.0, True
    t0 = time.perf_counter()
    with h5py.File(ruta, "r") as f:
        I, Q = f["RF0_I"], f["RF0_Q"]
        inicios = inicios_segmentos(I.shape[0], muestras_segmento)
        imagenes = {rep: np.empty((len(inicios), pixeles, pixeles, 3), np.uint8) for rep in REPRESENTACIONES}
        for j, s in enumerate(inicios):
            x = I[s:s + muestras_segmento, 0] + Q[s:s + muestras_segmento, 0]      # I + Q, como en el artículo
            for rep, img in imagenes_segmento(x, fs, nfft, traslape, pixeles).items():
                imagenes[rep][j] = img
    temporal = destino.with_name(destino.stem + ".tmp.npz")
    np.savez(temporal, inicios=inicios, **imagenes)
    os.replace(temporal, destino)
    return destino.name, time.perf_counter() - t0, False


def extraer_imagenes(cfg, procesos=3, max_archivos=None):
    """Guarda un .npz por captura con las imágenes de sus segmentos (PSD y espectrograma); retoma lo ya hecho."""
    manifiesto = pd.read_csv(RAIZ / cfg["datos"]["particion"])
    raiz = dir_datos() / cfg["datos"]["subconjunto"]
    destino = dir_cache() / cfg["cache"]["subcarpeta"] / "imagenes"
    destino.mkdir(parents=True, exist_ok=True)
    s, e, im = cfg["segmento"], cfg["espectro"], cfg["imagen"]
    m = int(round(s["fs_hz"] * s["duracion_s"]))
    tareas = [(str(raiz / a), str(destino / f"{Path(a).stem}.npz"), m, s["fs_hz"], e["nfft"], e["traslape"],
               im["pixeles"]) for a in manifiesto["archivo"]]
    if max_archivos:
        tareas = tareas[:max_archivos]
    t0, hechos = time.perf_counter(), 0
    ejecutor = ProcessPoolExecutor(max_workers=procesos) if procesos > 1 else None
    resultados = (map(_procesar_captura, tareas) if ejecutor is None else
                  (f.result() for f in as_completed([ejecutor.submit(_procesar_captura, t) for t in tareas])))
    try:
        for nombre, segundos, omitido in resultados:
            hechos += 1
            transcurrido = time.perf_counter() - t0
            print(f"[{hechos}/{len(tareas)}] {nombre} | {'ya existía' if omitido else f'{segundos:.1f} s'} | "
                  f"transcurrido {transcurrido / 60:.1f} min | faltan ~{transcurrido / hechos * (len(tareas) - hechos) / 60:.1f} min",
                  flush=True)
    finally:
        if ejecutor is not None:
            ejecutor.shutdown()


def extractor_vgg16(pesos="IMAGENET1K_V1"):
    """VGG16 congelada hasta la última capa de pooling (salida 512 x 7 x 7 para una entrada de 224 x 224)."""
    import torchvision

    red = torchvision.models.vgg16(weights=pesos).features.eval()
    for p in red.parameters():
        p.requires_grad_(False)
    return red


def rasgos_vgg16(imagenes, red, lote=32) -> np.ndarray:
    """Imágenes RGB uint8 (n, 224, 224, 3) -> rasgos (n, 25 088) en float32, con la normalización de ImageNet."""
    import torch

    media = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    desv = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    salida = []
    with torch.inference_mode():
        for i in range(0, len(imagenes), lote):
            x = torch.from_numpy(np.ascontiguousarray(imagenes[i:i + lote])).permute(0, 3, 1, 2).float().div_(255)
            salida.append(red((x - media) / desv).flatten(1).numpy())
    return np.concatenate(salida).astype(np.float32)


def extraer_rasgos(cfg, lote=32):
    """Rasgos VGG16 de todos los segmentos, en el orden del manifiesto, más una tabla con una fila por segmento."""
    manifiesto = pd.read_csv(RAIZ / cfg["datos"]["particion"])
    base = dir_cache() / cfg["cache"]["subcarpeta"]
    red = extractor_vgg16(cfg["extractor"]["pesos"])
    filas, rasgos, t0 = [], {rep: [] for rep in REPRESENTACIONES}, time.perf_counter()
    for k, fila in manifiesto.iterrows():
        with np.load(base / "imagenes" / f"{Path(fila['archivo']).stem}.npz") as z:
            for rep in REPRESENTACIONES:
                rasgos[rep].append(rasgos_vgg16(z[rep], red, lote))
            for j, s in enumerate(z["inicios"]):
                filas.append({"archivo": fila["archivo"], "modelo": fila["modelo"], "unidad": fila["unidad"],
                              "particion": fila["particion"], "segmento": j, "inicio_muestra": int(s)})
        print(f"[{k + 1}/{len(manifiesto)}] {fila['archivo']} | {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(filas).to_csv(base / "segmentos.csv", index=False)
    for rep in REPRESENTACIONES:
        np.save(base / f"rasgos_{rep}.npy", np.concatenate(rasgos[rep]))
    return time.perf_counter() - t0


def clasificador(nombre, valor, semilla=42):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier

    if nombre == "logistica":
        return LogisticRegression(C=valor, max_iter=5000, random_state=semilla)
    return KNeighborsClassifier(n_neighbors=int(valor))


def proba_por_captura(proba, archivos):
    """Decisión por captura: promedio de las log-probabilidades de sus segmentos (la regla de N0)."""
    archivos = np.asarray(archivos)
    unicos = list(dict.fromkeys(archivos))
    P = np.stack([np.exp(np.log(np.clip(proba[archivos == a], 1e-9, 1)).mean(axis=0)) for a in unicos])
    return unicos, P / P.sum(axis=1, keepdims=True)


def metricas(y, proba) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    pred = proba.argmax(1)
    return {"accuracy": accuracy_score(y, pred),
            "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0)}


def ic_bootstrap(y, pred, grupos, B=1000, semilla=42):
    """IC del 95 % de accuracy y F1 macro remuestreando grupos completos (la misma función del cuaderno GOAT)."""
    from sklearn.metrics import accuracy_score, f1_score

    rng = np.random.default_rng(semilla)
    unicos = np.unique(grupos)
    pos = {a: np.flatnonzero(grupos == a) for a in unicos}
    acc, f1 = [], []
    for _ in range(B):
        i = np.concatenate([pos[a] for a in rng.choice(unicos, size=len(unicos), replace=True)])
        acc.append(accuracy_score(y[i], pred[i]))
        f1.append(f1_score(y[i], pred[i], average="macro", zero_division=0))
    return np.percentile(acc, [2.5, 97.5]), np.percentile(f1, [2.5, 97.5])


def mcnemar_exacta(acierta_a, acierta_b) -> dict:
    """Prueba de McNemar exacta (binomial sobre los pares discordantes)."""
    from scipy.stats import binomtest

    a, b = np.asarray(acierta_a, bool), np.asarray(acierta_b, bool)
    solo_a, solo_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = binomtest(solo_a, solo_a + solo_b, 0.5).pvalue if solo_a + solo_b else 1.0
    return {"solo_acierta_a": solo_a, "solo_acierta_b": solo_b, "p_valor": float(p)}


def permutar_por_unidad(unidades, y, semilla=42) -> np.ndarray:
    """Baraja las etiquetas entre unidades: cada unidad conserva una sola etiqueta, ahora la de otra unidad."""
    unidades = np.asarray(unidades)
    unicas = list(dict.fromkeys(unidades))
    etiqueta = np.array([y[unidades == u][0] for u in unicas])
    nueva = dict(zip(unicas, np.random.default_rng(semilla).permutation(etiqueta)))
    return np.array([nueva[u] for u in unidades])


def metricas_con_ic(y, proba, grupos, semilla=42) -> dict:
    ic_a, ic_f = ic_bootstrap(y, proba.argmax(1), grupos, semilla=semilla)
    return {**metricas(y, proba), "accuracy_IC95": [round(float(v), 3) for v in ic_a],
            "f1_IC95": [round(float(v), 3) for v in ic_f]}


def seleccionar(X, y, pliegue, cfg) -> pd.DataFrame:
    """F1 macro por segmento en cada pliegue de validación para cada representación, clasificador e hiperparámetro."""
    from sklearn.metrics import f1_score

    filas = []
    for rep in REPRESENTACIONES:
        for nombre, valores in cfg["clasificadores"].items():
            for valor in valores:
                f1s, t0 = [], time.perf_counter()
                for i in sorted(set(pliegue[pliegue >= 0])):
                    tr, va = (pliegue >= 0) & (pliegue != i), pliegue == i
                    clf = clasificador(nombre, valor, cfg["semilla"]).fit(X[rep][tr], y[tr])
                    f1s.append(f1_score(y[va], clf.predict(X[rep][va]), average="macro"))
                filas.append({"representacion": rep, "clasificador": nombre, "hiperparametro": valor,
                              **{f"f1_pliegue_{i}": f for i, f in enumerate(f1s)}, "f1_medio": float(np.mean(f1s)),
                              "sn_db": float(-10 * np.log10(np.mean(1 / np.square(f1s)))),
                              "segundos": time.perf_counter() - t0})
                print(f"{rep:<14} {nombre:<10} {valor:<6} F1 medio {np.mean(f1s):.3f}", flush=True)
    return pd.DataFrame(filas)


def evaluar(cfg):
    """Elige la variante con los pliegues por unidad, la evalúa una sola vez en las 6 unidades de prueba y la compara
    con N0 por captura (McNemar)."""
    from sklearn.metrics import confusion_matrix

    base = dir_cache() / cfg["cache"]["subcarpeta"]
    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    seg = pd.read_csv(base / "segmentos.csv")
    X = {rep: np.load(base / f"rasgos_{rep}.npy") for rep in REPRESENTACIONES}
    clases = sorted(seg["modelo"].unique())
    y = seg["modelo"].map({c: i for i, c in enumerate(clases)}).to_numpy()
    unidad_pliegue = {u: int(i) for i, us in cfg["validacion"]["pliegues"].items() for u in us}
    entrenamiento = (seg["particion"] == "entrenamiento").to_numpy()
    pliegue = np.where(entrenamiento, seg["unidad"].map(unidad_pliegue).fillna(-1).to_numpy(), -1).astype(int)
    if (entrenamiento & (pliegue < 0)).any():
        raise ValueError("Hay unidades de entrenamiento sin pliegue asignado")

    tabla = seleccionar(X, y, pliegue, cfg)
    tabla.to_csv(salida / "validacion_por_unidad.csv", index=False)
    mejor = tabla.loc[tabla["f1_medio"].idxmax()]
    print(f"Elegida por validación: {mejor['representacion']}, {mejor['clasificador']} = {mejor['hiperparametro']} "
          f"(F1 medio {mejor['f1_medio']:.3f})", flush=True)

    t0 = time.perf_counter()
    clf = clasificador(mejor["clasificador"], mejor["hiperparametro"], cfg["semilla"]).fit(
        X[mejor["representacion"]][entrenamiento], y[entrenamiento])
    segundos_ajuste = time.perf_counter() - t0
    prueba = ~entrenamiento
    proba = clf.predict_proba(X[mejor["representacion"]][prueba])
    y_pr, arch_pr = y[prueba], seg.loc[prueba, "archivo"].to_numpy()
    np.save(base / "proba_prueba_segmentos.npy", proba.astype(np.float32))

    s = cfg["semilla"]
    por_segmento = {**metricas_con_ic(y_pr, proba, arch_pr, s), "segmentos": int(prueba.sum())}
    capturas, P = proba_por_captura(proba, arch_pr)
    y_cap = np.array([y_pr[arch_pr == a][0] for a in capturas])
    grupos_cap = np.arange(len(capturas))
    por_captura = {**metricas_con_ic(y_cap, P, grupos_cap, s), "capturas": len(capturas)}

    # Línea base trivial de la ruta A: siempre la clase más frecuente del entrenamiento
    from sklearn.dummy import DummyClassifier
    dummy = DummyClassifier(strategy="most_frequent").fit(X[mejor["representacion"]][entrenamiento], y[entrenamiento])
    proba_dummy = dummy.predict_proba(X[mejor["representacion"]][prueba])
    dummy_res = {"por_segmento": metricas_con_ic(y_pr, proba_dummy, arch_pr, s),
                 "por_captura": metricas_con_ic(y_cap, proba_por_captura(proba_dummy, arch_pr)[1], grupos_cap, s),
                 "clase_predicha": clases[int(proba_dummy[0].argmax())]}

    n0 = pd.read_csv(RAIZ / cfg["comparacion"]["n0_por_captura"]).set_index("archivo").loc[capturas]
    detalle = pd.DataFrame({"archivo": capturas, "real": [clases[i] for i in y_cap],
                            "swinney": [clases[i] for i in P.argmax(1)], "confianza_swinney": P.max(1),
                            "n0": n0["predicho"].to_numpy()})
    detalle.to_csv(salida / "prueba_por_captura.csv", index=False)
    pred_n0 = detalle["n0"].map({c: i for i, c in enumerate(clases)}).to_numpy()
    n0_res = metricas_con_ic(y_cap, np.eye(len(clases))[pred_n0], grupos_cap, s)

    # Nota crítica de la ruta A (desempeño alto): con las etiquetas barajadas entre unidades debe caer al azar
    unidades_ent = seg.loc[entrenamiento, "unidad"].to_numpy()
    acc_perm = []
    for k in range(cfg.get("permutaciones", 20)):
        y_perm = permutar_por_unidad(unidades_ent, y[entrenamiento], semilla=s + k)
        clf_p = clasificador(mejor["clasificador"], mejor["hiperparametro"], s).fit(
            X[mejor["representacion"]][entrenamiento], y_perm)
        acc_perm.append(float((proba_por_captura(clf_p.predict_proba(X[mejor["representacion"]][prueba]),
                                                 arch_pr)[1].argmax(1) == y_cap).mean()))
    permutacion = {"permutaciones": len(acc_perm), "accuracy_por_captura_media": float(np.mean(acc_perm)),
                   "accuracy_por_captura_rango": [min(acc_perm), max(acc_perm)]}
    resumen = {
        "referencia": "Swinney y Woods (2022), Aerospace 9, 738, https://doi.org/10.3390/aerospace9120738",
        "variante_elegida": {"representacion": mejor["representacion"], "clasificador": mejor["clasificador"],
                             "hiperparametro": float(mejor["hiperparametro"]), "f1_validacion": float(mejor["f1_medio"])},
        "clases": clases, "prueba_por_segmento": por_segmento, "prueba_por_captura": por_captura,
        "matriz_confusion_por_captura": confusion_matrix(y_cap, P.argmax(1)).tolist(),
        "dummy": dummy_res,
        "n0_por_captura": n0_res,
        "mcnemar_n0_vs_swinney": mcnemar_exacta(detalle["n0"] == detalle["real"], detalle["swinney"] == detalle["real"]),
        "permutacion_por_unidad": permutacion,
        "segundos_ajuste_final": segundos_ajuste,
    }
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Swinney por segmento: {por_segmento['accuracy']:.3f} {por_segmento['accuracy_IC95']} | por captura: "
          f"{por_captura['accuracy']:.3f} {por_captura['accuracy_IC95']} | N0 por captura {n0_res['accuracy']:.3f} "
          f"{n0_res['accuracy_IC95']} | Dummy por captura {dummy_res['por_captura']['accuracy']:.3f} | McNemar p = "
          f"{resumen['mcnemar_n0_vs_swinney']['p_valor']:.3f} | permutación por unidad "
          f"{permutacion['accuracy_por_captura_media']:.3f}")
    return resumen


def main(argv=None):
    ap = argparse.ArgumentParser(description="Referencia de Swinney y Woods (2022) sobre DRFF-R2, protocolo B")
    ap.add_argument("paso", choices=["imagenes", "rasgos", "evaluar"])
    ap.add_argument("--config", default="configs/referencia_swinney.yaml")
    ap.add_argument("--procesos", type=int, default=None)
    ap.add_argument("--max-archivos", type=int, default=None, help="limita las capturas (prueba rápida)")
    a = ap.parse_args(argv)
    cfg = cargar_config(RAIZ / a.config if not Path(a.config).is_absolute() else a.config)
    if a.paso == "imagenes":
        extraer_imagenes(cfg, a.procesos or cfg["cache"]["procesos"], a.max_archivos)
    elif a.paso == "rasgos":
        print(f"Rasgos VGG16 listos en {extraer_rasgos(cfg) / 60:.1f} min")
    else:
        evaluar(cfg)


if __name__ == "__main__":
    main()
