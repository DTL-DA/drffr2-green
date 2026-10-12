"""Ablación de la referencia de Swinney: el mismo espectrograma de 80 ms clasificado SIN la VGG16.

Pregunta: ¿la exactitud de la referencia viene de la red de ImageNet (lo caro) o del espectrograma de 80 ms (lo
barato)? Se reutilizan las imágenes ya extraídas por `drffr2.referencia_swinney`: cada una se pasa a gris
(luminancia; el mapa viridis es monótono en luminancia), se reduce por promedio de bloques (16, 32 o 56 píxeles de
lado) y sus píxeles van directo a la regresión logística o al kNN. La variante se elige con los pliegues por unidad y
se evalúa una sola vez en las 6 unidades de prueba, contra N0 y contra la referencia (McNemar).

Uso:  python -m drffr2.ablacion_sin_vgg
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2 import referencia_swinney as rs
from drffr2.config import cargar_config, dir_cache

RAIZ = Path(__file__).resolve().parents[2]


def reducir(imagenes, lado) -> np.ndarray:
    """Imágenes RGB uint8 (n, 224, 224, 3) -> gris reducido por promedio de bloques, aplanado (n, lado * lado)."""
    n, alto, ancho, _ = imagenes.shape
    if alto % lado or ancho % lado:
        raise ValueError(f"{lado} no divide {alto} x {ancho}")
    gris = imagenes.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255
    return gris.reshape(n, lado, alto // lado, lado, ancho // lado).mean(axis=(2, 4)).reshape(n, -1)


def cargar_pixeles(cfg_base, representacion, resoluciones):
    """Píxeles reducidos de todos los segmentos, en el orden de `segmentos.csv` de la referencia."""
    base = dir_cache() / cfg_base["cache"]["subcarpeta"]
    seg = pd.read_csv(base / "segmentos.csv")
    X = {r: [] for r in resoluciones}
    for archivo in dict.fromkeys(seg["archivo"]):
        with np.load(base / "imagenes" / f"{Path(archivo).stem}.npz") as z:
            for r in resoluciones:
                X[r].append(reducir(z[representacion], r))
    return seg, {r: np.concatenate(v) for r, v in X.items()}


def evaluar(cfg, cfg_base):
    from sklearn.metrics import confusion_matrix

    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    s = cfg["semilla"]
    t0 = time.perf_counter()
    seg, X = cargar_pixeles(cfg_base, cfg["representacion"], cfg["resoluciones"])
    print(f"Píxeles de {len(seg)} segmentos en {time.perf_counter() - t0:.0f} s", flush=True)
    clases = sorted(seg["modelo"].unique())
    y = seg["modelo"].map({c: i for i, c in enumerate(clases)}).to_numpy()
    unidad_pliegue = {u: int(i) for i, us in cfg_base["validacion"]["pliegues"].items() for u in us}
    entrenamiento = (seg["particion"] == "entrenamiento").to_numpy()
    pliegue = np.where(entrenamiento, seg["unidad"].map(unidad_pliegue).fillna(-1).to_numpy(), -1).astype(int)

    # Selección con los pliegues por unidad (la prueba no se mira)
    from sklearn.metrics import f1_score
    filas = []
    for r in cfg["resoluciones"]:
        for nombre, valores in cfg["clasificadores"].items():
            for valor in valores:
                f1s = []
                for i in sorted(set(pliegue[pliegue >= 0])):
                    tr, va = (pliegue >= 0) & (pliegue != i), pliegue == i
                    clf = rs.clasificador(nombre, valor, s).fit(X[r][tr], y[tr])
                    f1s.append(f1_score(y[va], clf.predict(X[r][va]), average="macro"))
                filas.append({"resolucion": r, "rasgos": r * r, "clasificador": nombre, "hiperparametro": valor,
                              **{f"f1_pliegue_{i}": f for i, f in enumerate(f1s)}, "f1_medio": float(np.mean(f1s))})
                print(f"{r:>3} px  {nombre:<10} {valor:<6} F1 medio {np.mean(f1s):.3f}", flush=True)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(salida / "validacion_por_unidad.csv", index=False)
    mejor = tabla.loc[tabla["f1_medio"].idxmax()]
    r = int(mejor["resolucion"])
    print(f"Elegida por validación: {r} px, {mejor['clasificador']} = {mejor['hiperparametro']} "
          f"(F1 medio {mejor['f1_medio']:.3f})", flush=True)

    # Evaluación única en las 6 unidades de prueba
    clf = rs.clasificador(mejor["clasificador"], mejor["hiperparametro"], s).fit(X[r][entrenamiento], y[entrenamiento])
    prueba = ~entrenamiento
    t0 = time.perf_counter()
    proba = clf.predict_proba(X[r][prueba])
    ms_por_segmento = 1000 * (time.perf_counter() - t0) / prueba.sum()
    y_pr, arch_pr = y[prueba], seg.loc[prueba, "archivo"].to_numpy()
    capturas, P = rs.proba_por_captura(proba, arch_pr)
    y_cap = np.array([y_pr[arch_pr == a][0] for a in capturas])
    grupos_cap = np.arange(len(capturas))

    ref = pd.read_csv(RAIZ / cfg["comparacion_swinney"]).set_index("archivo").loc[capturas]
    detalle = pd.DataFrame({"archivo": capturas, "real": [clases[i] for i in y_cap],
                            "sin_vgg": [clases[i] for i in P.argmax(1)], "confianza_sin_vgg": P.max(1),
                            "swinney": ref["swinney"].to_numpy(), "n0": ref["n0"].to_numpy()})
    detalle.to_csv(salida / "prueba_por_captura.csv", index=False)
    acierta = {m: (detalle[m] == detalle["real"]).to_numpy() for m in ("sin_vgg", "swinney", "n0")}

    acc_perm = []
    for k in range(cfg["permutaciones"]):
        y_perm = rs.permutar_por_unidad(seg.loc[entrenamiento, "unidad"].to_numpy(), y[entrenamiento], semilla=s + k)
        clf_p = rs.clasificador(mejor["clasificador"], mejor["hiperparametro"], s).fit(X[r][entrenamiento], y_perm)
        acc_perm.append(float((rs.proba_por_captura(clf_p.predict_proba(X[r][prueba]), arch_pr)[1].argmax(1)
                               == y_cap).mean()))

    resumen = {
        "pregunta": "¿La exactitud de la referencia de Swinney viene de la VGG16 o del espectrograma de 80 ms?",
        "variante_elegida": {"representacion": cfg["representacion"], "resolucion_px": r, "rasgos": r * r,
                             "clasificador": mejor["clasificador"], "hiperparametro": float(mejor["hiperparametro"]),
                             "f1_validacion": float(mejor["f1_medio"])},
        "clases": clases,
        "prueba_por_segmento": {**rs.metricas_con_ic(y_pr, proba, arch_pr, s), "segmentos": int(prueba.sum())},
        "prueba_por_captura": {**rs.metricas_con_ic(y_cap, P, grupos_cap, s), "capturas": len(capturas)},
        "matriz_confusion_por_captura": confusion_matrix(y_cap, P.argmax(1)).tolist(),
        "accuracy_por_captura": {m: float(a.mean()) for m, a in acierta.items()},
        "mcnemar_sin_vgg_vs_swinney": rs.mcnemar_exacta(acierta["sin_vgg"], acierta["swinney"]),
        "mcnemar_sin_vgg_vs_n0": rs.mcnemar_exacta(acierta["sin_vgg"], acierta["n0"]),
        "permutacion_por_unidad": {"permutaciones": len(acc_perm), "accuracy_por_captura_media": float(np.mean(acc_perm)),
                                   "accuracy_por_captura_rango": [min(acc_perm), max(acc_perm)]},
        "ms_clasificador_por_segmento_en_lote": ms_por_segmento,
        "nota": "Los píxeles salen de las imágenes de Matplotlib de la referencia; un despliegue calcularía el "
                "espectrograma reducido directamente, sin dibujarlo.",
    }
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    pc = resumen["prueba_por_captura"]
    print(f"Sin VGG16 por segmento: {resumen['prueba_por_segmento']['accuracy']:.3f} "
          f"{resumen['prueba_por_segmento']['accuracy_IC95']} | por captura: {pc['accuracy']:.3f} {pc['accuracy_IC95']} | "
          f"Swinney {acierta['swinney'].mean():.3f} | N0 {acierta['n0'].mean():.3f} | McNemar frente a Swinney p = "
          f"{resumen['mcnemar_sin_vgg_vs_swinney']['p_valor']:.3f} | permutación {np.mean(acc_perm):.3f}")
    return resumen


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ablación: espectrograma de 80 ms sin la VGG16 (protocolo B)")
    ap.add_argument("--config", default="configs/ablacion_sin_vgg.yaml")
    a = ap.parse_args(argv)
    cfg = cargar_config(RAIZ / a.config)
    evaluar(cfg, cargar_config(RAIZ / cfg["base"]))


if __name__ == "__main__":
    main()
