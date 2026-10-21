"""Control del confusor de H1: preentrenamiento frente a representación tiempo-frecuencia, con los mismos pliegues.

Compara, sobre la misma imagen del espectrograma de 80 ms, la MobileNetV3-Small preentrenada del modelo desplegado con
tres representaciones sin preentrenamiento: la misma red con pesos aleatorios, los píxeles reducidos a 32 x 32 y una
PCA de los píxeles ajustada dentro de cada pliegue. El clasificador y la validación anidada son los del modelo
desplegado (estandarización + regresión logística, C elegido con 3 pliegues internos por dron).

Uso:  python -m drffr2.control_representacion
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2.config import cargar_config, dir_cache
from drffr2.goat_anidado import pliegues_internos
from drffr2.referencia_swinney import ic_bootstrap, mcnemar_exacta, proba_por_captura

RAIZ = Path(__file__).resolve().parents[2]
REPRESENTACIONES = ("preentrenada", "aleatoria", "pixeles_32", "pca_pixeles")


def reducir(imagenes, lado=32) -> np.ndarray:
    """(n, 224, 224, 3) -> (n, lado * lado * 3) promediando celdas de (224 / lado) x (224 / lado) píxeles."""
    n, p = len(imagenes), imagenes.shape[1] // lado
    return imagenes.reshape(n, lado, p, lado, p, 3).mean(axis=(2, 4)).reshape(n, -1).astype(np.float32)


def red_aleatoria(semilla=42):
    """MobileNetV3-Small con la inicialización aleatoria de torchvision, congelada (mismas capas que la preentrenada)."""
    import torch
    import torchvision

    torch.manual_seed(semilla)
    red = torchvision.models.mobilenet_v3_small(weights=None).features.eval()
    for p in red.parameters():
        p.requires_grad_(False)
    return red


class Imagenes:
    """Imágenes y rasgos de los 1 921 segmentos, en el orden de `segmentos.csv`, con caché propia."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.base_img = dir_cache() / cfg["imagenes"]["cache"]
        self.cache = dir_cache() / cfg["nombre"]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.seg = pd.read_csv(self.base_img / "segmentos.csv")
        self.archivos = list(dict.fromkeys(self.seg["archivo"]))
        self.rep = cfg["representaciones_base"][0]

    def _recorrer(self):
        for a in self.archivos:
            with np.load(self.base_img / "imagenes" / f"{Path(a).stem}.npz") as z:
                yield z[self.rep]

    def pixeles(self) -> np.ndarray:
        ruta = self.cache / "pixeles_224.npy"
        if not ruta.exists():
            np.save(ruta, np.concatenate([im.reshape(len(im), -1) for im in self._recorrer()]))
        return np.load(ruta, mmap_mode="r")

    def rasgos(self, nombre) -> np.ndarray:
        if nombre == "preentrenada":
            return np.load(dir_cache() / self.cfg["cache"]["subcarpeta"] /
                           f"mobilenet_v3_small_{self.rep}_global.npy")
        ruta = self.cache / f"{nombre}.npy"
        if not ruta.exists():
            if nombre == "aleatoria":
                from drffr2.redes_preentrenadas import rasgos_red

                red = red_aleatoria(self.cfg["semilla"])
                X = np.concatenate([rasgos_red(im, red)[1] for im in self._recorrer()])
            else:
                X = np.concatenate([reducir(im) for im in self._recorrer()])
            np.save(ruta, X)
        return np.load(ruta)


def probas(nombre, X, tr, va, y, cfg) -> dict:
    """{C: probabilidades de los segmentos `va`} entrenando con `tr`; la PCA se ajusta solo con `tr`."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Xtr, Xva = np.asarray(X[tr], dtype=np.float32), np.asarray(X[va], dtype=np.float32)
    if nombre == "pca_pixeles":
        pca = PCA(n_components=cfg["pca_componentes"], svd_solver="randomized", random_state=cfg["semilla"]).fit(Xtr)
        Xtr, Xva = pca.transform(Xtr), pca.transform(Xva)
    return {C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, random_state=cfg["semilla"]))
            .fit(Xtr, y[tr]).predict_proba(Xva) for C in cfg["logistica"]}


def correr(cfg):
    from sklearn.metrics import f1_score

    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    im = Imagenes(cfg)
    seg = im.seg
    clases = sorted(seg["modelo"].unique())
    y = seg["modelo"].map({c: i for i, c in enumerate(clases)}).to_numpy()
    unidad, archivo = seg["unidad"].to_numpy(), seg["archivo"].to_numpy()
    real_cap = pd.Series(y, index=archivo).groupby(level=0).first()
    modelo_de = seg.groupby("unidad")["modelo"].first()
    unidades = sorted(modelo_de.index)
    X = {n: (im.pixeles() if n == "pca_pixeles" else im.rasgos(n)) for n in REPRESENTACIONES}

    proba, elecciones, t0 = {n: {} for n in REPRESENTACIONES}, [], time.perf_counter()
    for k, h in enumerate(unidades, start=1):
        resto = [u for u in unidades if u != h]
        asignacion = pliegues_internos(resto, modelo_de.loc[resto].to_numpy(), cfg["interno"]["pliegues"], cfg["semilla"])
        pliegue = pd.Series(unidad).map(asignacion).fillna(-1).astype(int).to_numpy()
        for n in REPRESENTACIONES:
            reales, pred = [], {C: [] for C in cfg["logistica"]}
            for i in sorted(set(asignacion.values())):
                tr, va = (pliegue >= 0) & (pliegue != i), pliegue == i
                for C, P in probas(n, X[n], tr, va, y, cfg).items():
                    capturas, Pc = proba_por_captura(P, archivo[va])
                    pred[C].append(Pc.argmax(1))
                reales.append(real_cap.loc[capturas].to_numpy())
            f1 = {C: f1_score(np.concatenate(reales), np.concatenate(p), average="macro") for C, p in pred.items()}
            C = max(f1, key=f1.get)
            tr, va = np.isin(unidad, resto), unidad == h
            proba[n].update(zip(*proba_por_captura(probas(n, X[n], tr, va, y, {**cfg, "logistica": [C]})[C],
                                                   archivo[va])))
            elecciones.append({"unidad_fuera": h, "representacion": n, "C": C, "f1_interno": f1[C]})
        aciertos = {n: np.mean([proba[n][a].argmax() == real_cap[a] for a in seg.loc[seg.unidad == h, "archivo"].unique()])
                    for n in REPRESENTACIONES}
        print(f"[{k}/20] {h} | " + " ".join(f"{n} {v:.2f}" for n, v in aciertos.items()) +
              f" | {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    capturas = list(real_cap.index)
    tabla = pd.DataFrame({"archivo": capturas, "unidad": [seg.loc[seg.archivo == a, "unidad"].iloc[0] for a in capturas],
                          "real": real_cap.loc[capturas].to_numpy()})
    for n in REPRESENTACIONES:
        P = np.stack([proba[n][a] for a in capturas])
        for j in range(len(clases)):
            tabla[f"{n}_p{j}"] = P[:, j]
    tabla.to_csv(salida / "por_captura.csv", index=False)
    pd.DataFrame(elecciones).to_csv(salida / "elecciones.csv", index=False)
    resumen = resumir(tabla, clases, cfg)
    resumen["minutos"] = (time.perf_counter() - t0) / 60
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return resumen


def signos_por_dron(acierta_a, acierta_b, grupos) -> dict:
    """Prueba de signos sobre la exactitud por dron (la unidad independiente), sin contar los empates."""
    from scipy.stats import binomtest

    d = pd.DataFrame({"a": acierta_a, "b": acierta_b, "g": grupos}).groupby("g")[["a", "b"]].mean()
    mejor_a, mejor_b = int((d.a > d.b).sum()), int((d.a < d.b).sum())
    p = binomtest(mejor_a, mejor_a + mejor_b).pvalue if mejor_a + mejor_b else 1.0
    return {"drones_mejor_a": mejor_a, "drones_mejor_b": mejor_b, "empates": int(len(d) - mejor_a - mejor_b),
            "p_valor": float(p)}


def resumir(tabla, clases, cfg) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    y, grupos = tabla["real"].to_numpy(), tabla["unidad"].to_numpy()
    res = {"capturas": int(len(tabla)), "drones": int(tabla["unidad"].nunique()), "modelos": {}}
    acierta = {}
    for n in REPRESENTACIONES:
        pred = tabla[[f"{n}_p{j}" for j in range(len(clases))]].to_numpy().argmax(1)
        acierta[n] = pred == y
        ic_a, ic_f = ic_bootstrap(y, pred, grupos, semilla=cfg["semilla"])
        res["modelos"][n] = {"accuracy": float(accuracy_score(y, pred)), "f1_macro": float(f1_score(y, pred, average="macro")),
                             "accuracy_IC95": [round(float(v), 3) for v in ic_a],
                             "accuracy_por_modelo": {clases[c]: round(float(acierta[n][y == c].mean()), 3)
                                                     for c in range(len(clases))}}
    n0 = pd.read_csv(RAIZ / "reports/goat_anidado/por_captura.csv").set_index("archivo").loc[tabla["archivo"]]
    acierta["gradient_boosting_14_rasgos"] = (n0["n0"] == n0["real"]).to_numpy()
    res["modelos"]["gradient_boosting_14_rasgos"] = {"accuracy": float(acierta["gradient_boosting_14_rasgos"].mean())}
    res["frente_a_preentrenada"] = {n: {"mcnemar_capturas": mcnemar_exacta(acierta["preentrenada"], acierta[n]),
                                        "signos_por_dron": signos_por_dron(acierta["preentrenada"], acierta[n], grupos)}
                                    for n in acierta if n != "preentrenada"}
    res["frente_a_rasgos_escalares"] = {n: signos_por_dron(acierta[n], acierta["gradient_boosting_14_rasgos"], grupos)
                                        for n in REPRESENTACIONES}
    mejor_control = max(res["modelos"][n]["accuracy"] for n in REPRESENTACIONES if n != "preentrenada")
    res["decision"] = {"mejor_control_sin_preentrenamiento": mejor_control,
                       "conclusion": ("reformular H1: el salto viene de la representación tiempo-frecuencia"
                                      if mejor_control >= 0.95 else
                                      "H1 se sostiene: el preentrenamiento aporta" if mejor_control <= 0.90 else
                                      "contribuciones mixtas: reportar ambas por separado")}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Control de H1: preentrenamiento frente a representación")
    ap.add_argument("--config", default="configs/control_representacion.yaml")
    a = ap.parse_args(argv)
    propia = cargar_config(RAIZ / a.config)
    base = cargar_config(RAIZ / propia["base"])
    cfg = {**base, **propia, "representaciones_base": base["representaciones"]}
    print(json.dumps(correr(cfg)["decision"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
