"""Clasificadores clásicos sobre los 14 rasgos de N0 frente a los rasgos profundos, con la validación anidada (un dron fuera).

Cada pliegue externo deja fuera un dron. Con los 19 restantes, cada clasificador elige su hiperparámetro con los 3
pliegues internos por dron de drffr2.goat_anidado (F1 macro por captura), se entrena y decide las capturas del dron
excluido. Se reportan accuracy, precisión, recall, F1 macro y AUC macro (uno contra todos) por captura sobre las 113.

Uso:  python -m drffr2.comparacion_clasificadores
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2.config import cargar_config, dir_cache
from drffr2.goat_anidado import Datos, pliegues_internos
from drffr2.referencia_swinney import ic_bootstrap, mcnemar_exacta, proba_por_captura

RAIZ = Path(__file__).resolve().parents[2]
NOMBRES = {"dummy": "Clase mayoritaria (Dummy)", "logistica": "Regresión logística", "lda": "LDA", "knn": "kNN",
           "svm_rbf": "SVM (kernel RBF)", "random_forest": "Random Forest", "xgboost": "XGBoost",
           "gradient_boosting": "Gradient boosting (N0)", "vgg16_knn": "VGG16 + kNN (Swinney y Woods)",
           "mobilenet_logistica": "MobileNetV3-Small + regresión logística"}
REPRESENTACION = {"dummy": "—", "vgg16_knn": "Espectrograma de 80 ms", "mobilenet_logistica": "Espectrograma de 80 ms"}


def crear(nombre, valor, cfg):
    """Clasificador sin entrenar; `valor` es el hiperparámetro de la grilla (None si no tiene)."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    s = cfg["semilla"]
    if nombre == "logistica":
        return make_pipeline(StandardScaler(), LogisticRegression(C=valor, max_iter=2000))
    if nombre == "lda":
        return LinearDiscriminantAnalysis()
    if nombre == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=int(valor)))
    if nombre == "svm_rbf":
        return make_pipeline(StandardScaler(), SVC(C=valor, gamma="scale", probability=True, random_state=s))
    if nombre == "random_forest":
        return RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=int(valor), n_jobs=-1,
                                      random_state=s)
    if nombre == "xgboost":                 # solo en requirements.txt: la imagen ligera y el CI no lo instalan
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=300, max_depth=int(valor), learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=s)
    if nombre == "gradient_boosting":
        from drffr2 import goat_green as gg
        return gg.boosting(cfg, cfg["fijos"]["arboles"])
    raise ValueError(nombre)


class Rasgos:
    """Los 14 rasgos de N0 por ventana, con la submuestra fija de ventanas que usa la SVM para entrenar."""

    def __init__(self, d: Datos, cfg):
        self.X, L = d.matriz("N0")
        self.y, self.unidad, self.archivo = d.y[L], d.unidad[L], d.archivo[L]
        self.real = pd.Series(self.y, index=self.archivo).groupby(level=0).first()
        rng = np.random.default_rng(cfg["semilla"])
        n = cfg["svm_ventanas_por_captura"]
        self.sub_svm = np.zeros(len(self.X), bool)
        for a in np.unique(self.archivo):
            i = np.flatnonzero(self.archivo == a)
            self.sub_svm[rng.choice(i, size=min(n, len(i)), replace=False)] = True

    def decidir(self, nombre, valor, cfg, entrenar, evaluar):
        """Entrena con las unidades `entrenar` y decide las capturas de `evaluar`: (capturas, probabilidades)."""
        tr, va = np.isin(self.unidad, entrenar), np.isin(self.unidad, evaluar)
        if nombre == "svm_rbf":
            tr &= self.sub_svm
        modelo = crear(nombre, valor, cfg).fit(self.X[tr], self.y[tr])
        return proba_por_captura(modelo.predict_proba(self.X[va]), self.archivo[va])

    def f1_interno(self, nombre, valor, cfg, asignacion) -> float:
        from sklearn.metrics import f1_score

        reales, predichas = [], []
        for i in sorted(set(asignacion.values())):
            entrenar = [u for u, p in asignacion.items() if p != i]
            evaluar = [u for u, p in asignacion.items() if p == i]
            capturas, P = self.decidir(nombre, valor, cfg, entrenar, evaluar)
            reales.append(self.real.loc[capturas].to_numpy())
            predichas.append(P.argmax(1))
        return float(f1_score(np.concatenate(reales), np.concatenate(predichas), average="macro"))


def grilla(cfg, nombre) -> list:
    g = cfg["clasificadores"][nombre]
    return list(g.values())[0] if g else [None]


def proba_mobilenet(cfg, clases) -> dict:
    """Probabilidades por captura del modelo desplegado (procedimiento de drffr2.redes_preentrenadas, mismos pliegues)."""
    seg = pd.read_csv(RAIZ / cfg["profundos"]["mobilenet"])
    seg = seg[seg["modelo_eval"] == "procedimiento"]
    capturas, P = proba_por_captura(seg[[f"p{i}" for i in range(len(clases))]].to_numpy(), seg["archivo"].to_numpy())
    return dict(zip(capturas, P))


def correr(cfg):
    from sklearn.neighbors import KNeighborsClassifier

    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    d = Datos(cfg)
    r = Rasgos(d, cfg)
    manifiesto = pd.read_csv(RAIZ / cfg["datos"]["particion"])
    modelo_de = manifiesto.groupby("unidad")["modelo"].first()
    unidades = sorted(modelo_de.index)
    base_sw = dir_cache() / cfg["swinney"]["cache"]
    seg = pd.read_csv(base_sw / "segmentos.csv")
    X_sw = np.load(base_sw / f"rasgos_{cfg['swinney']['representacion']}.npy", mmap_mode="r")
    y_sw = seg["modelo"].map({c: i for i, c in enumerate(d.clases)}).to_numpy()

    proba = {k: {} for k in NOMBRES}
    proba["mobilenet_logistica"] = proba_mobilenet(cfg, d.clases)
    elecciones, t0 = [], time.perf_counter()
    for n, h in enumerate(unidades, start=1):
        resto = [u for u in unidades if u != h]
        asignacion = pliegues_internos(resto, modelo_de.loc[resto].to_numpy(), cfg["interno"]["pliegues"], cfg["semilla"])
        for nombre in cfg["clasificadores"]:
            valores = grilla(cfg, nombre)
            f1s = [r.f1_interno(nombre, v, cfg, asignacion) for v in valores] if len(valores) > 1 else [np.nan]
            elegido = valores[int(np.nanargmax(f1s))] if len(valores) > 1 else valores[0]
            proba[nombre].update(zip(*r.decidir(nombre, elegido, cfg, resto, [h])))
            elecciones.append({"unidad_fuera": h, "clasificador": nombre, "hiperparametro": elegido,
                               "f1_interno": float(np.nanmax(f1s)) if len(valores) > 1 else None})
        tr, va = seg["unidad"].isin(resto).to_numpy(), (seg["unidad"] == h).to_numpy()
        knn = KNeighborsClassifier(n_neighbors=cfg["swinney"]["k"]).fit(np.asarray(X_sw[tr]), y_sw[tr])
        proba["vgg16_knn"].update(zip(*proba_por_captura(knn.predict_proba(np.asarray(X_sw[va])),
                                                         seg.loc[va, "archivo"].to_numpy())))
        previa = manifiesto[manifiesto["unidad"].isin(resto)]["modelo"].value_counts(normalize=True)
        P_dummy = np.array([previa.get(c, 0.0) for c in d.clases])
        proba["dummy"].update({a: P_dummy for a in manifiesto.loc[manifiesto["unidad"] == h, "archivo"]})
        print(f"[{n}/20] {h} | {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    capturas = manifiesto["archivo"].tolist()
    filas = []
    for a, u, m in manifiesto[["archivo", "unidad", "modelo"]].itertuples(index=False):
        fila = {"archivo": a, "unidad": u, "real": m}
        for k in NOMBRES:
            fila.update({f"{k}_p{i}": float(p) for i, p in enumerate(proba[k][a])})
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(salida / "por_captura.csv", index=False)
    pd.DataFrame(elecciones).to_csv(salida / "elecciones.csv", index=False)
    resumen = resumir(tabla, d.clases, cfg)
    resumen["minutos"] = (time.perf_counter() - t0) / 60
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tabla_metricas(resumen).to_csv(salida / "tabla.csv", index=False)
    return resumen


def resumir(tabla, clases, cfg) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

    y = tabla["real"].map({c: i for i, c in enumerate(clases)}).to_numpy()
    grupos = tabla["unidad"].to_numpy()
    res = {"capturas": int(len(tabla)), "drones": int(tabla["unidad"].nunique()), "clases": clases, "modelos": {}}
    acierta = {}
    for k in NOMBRES:
        P = tabla[[f"{k}_p{i}" for i in range(len(clases))]].to_numpy()
        pred = P.argmax(1)
        acierta[k] = pred == y
        ic_a, ic_f = ic_bootstrap(y, pred, grupos, semilla=cfg["semilla"])
        res["modelos"][k] = {"nombre": NOMBRES[k], "representacion": REPRESENTACION.get(k, "14 rasgos escalares"),
                             "accuracy": float(accuracy_score(y, pred)),
                             "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
                             "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
                             "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
                             "auc_macro_ovr": float(roc_auc_score(y, P, multi_class="ovr", average="macro")),
                             "accuracy_IC95": [round(float(v), 3) for v in ic_a],
                             "f1_IC95": [round(float(v), 3) for v in ic_f]}
    res["mcnemar_vs_gradient_boosting"] = {k: mcnemar_exacta(acierta[k], acierta["gradient_boosting"])
                                           for k in NOMBRES if k not in ("gradient_boosting", "dummy")}
    return res


def tabla_metricas(resumen) -> pd.DataFrame:
    """Una fila por modelo. El AUC del Dummy no se reporta: su clase previa cambia con el dron excluido y queda
    anticorrelacionada con la verdad (AUC ~0), cuando un clasificador sin información vale 0,5 por definición."""
    tabla = pd.DataFrame([{"modelo": m["nombre"], "representacion": m["representacion"],
                           **{c: round(m[c], 3) for c in ("accuracy", "precision_macro", "recall_macro", "f1_macro",
                                                          "auc_macro_ovr")}}
                          for m in resumen["modelos"].values()])
    tabla.loc[tabla["modelo"] == NOMBRES["dummy"], "auc_macro_ovr"] = np.nan
    return tabla


def figura(tabla: pd.DataFrame, ruta):
    """Tabla de métricas con filetes de libro (booktabs): rasgos escalares arriba, rasgos profundos abajo."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
    columnas = [("modelo", "Modelo", 0.0, "left"), ("representacion", "Representación", 0.36, "left"),
                ("accuracy", "Accuracy", 0.62, "center"), ("precision_macro", "Precision", 0.70, "center"),
                ("recall_macro", "Recall", 0.78, "center"), ("f1_macro", "F1-score", 0.86, "center"),
                ("auc_macro_ovr", "AUC", 0.94, "center")]
    metricas = [c for c, *_ in columnas[2:]]
    mejor = {c: tabla[c].max() for c in metricas}
    alto = 0.32
    filas = len(tabla) + 1
    fig = plt.figure(figsize=(11, alto * (filas + 1.6)))
    ax = fig.add_axes([0.01, 0, 0.98, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(filas - 0.4, -0.6)
    ax.axis("off")
    linea = dict(color="black", lw=1.2)
    ax.plot([0, 1], [-0.5, -0.5], **linea)
    for _, titulo, x, al in columnas:
        ax.text(x + (0.035 if al == "center" else 0), 0, titulo, ha=al, va="center", fontsize=13)
    ax.plot([0, 1], [0.5, 0.5], color="black", lw=0.7)
    for i, (_, f) in enumerate(tabla.iterrows(), start=1):
        if i > 1 and f["representacion"] != tabla.iloc[i - 2]["representacion"] and "Espectrograma" in f["representacion"]:
            ax.plot([0, 1], [i - 0.5, i - 0.5], color="black", lw=0.5)
        for c, _, x, al in columnas:
            v = f[c]
            texto = ("—" if pd.isna(v) else f"{v:.3f}".replace(".", ",")) if c in metricas else str(v)
            negrita = c in metricas and not pd.isna(v) and np.isclose(v, mejor[c])
            ax.text(x + (0.035 if al == "center" else 0), i, texto, ha=al, va="center", fontsize=13,
                    fontweight="bold" if negrita else "normal")
    ax.plot([0, 1], [filas - 0.5, filas - 0.5], **linea)
    fig.savefig(ruta, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Clasificadores clásicos frente a rasgos profundos (un dron fuera)")
    ap.add_argument("--config", default="configs/comparacion_clasificadores.yaml")
    ap.add_argument("--solo-figura", action="store_true", help="redibuja la tabla desde tabla.csv sin volver a correr")
    a = ap.parse_args(argv)
    propia = cargar_config(RAIZ / a.config)
    anidado = cargar_config(RAIZ / propia["base"])
    base = cargar_config(RAIZ / anidado["base"])
    cfg = {**base, **anidado, **propia, "base_reportes": Path(base["reportes"])}
    salida = RAIZ / cfg["reportes"]
    tabla = pd.read_csv(salida / "tabla.csv") if a.solo_figura else tabla_metricas(correr(cfg))
    figura(tabla, salida / "tabla_metricas.png")
    print(tabla.to_string(index=False))


if __name__ == "__main__":
    main()
