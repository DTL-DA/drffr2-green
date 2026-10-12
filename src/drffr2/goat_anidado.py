"""Validación cruzada anidada del benchmark del protocolo B: dejando un dron fuera sobre los 20.

Cada pliegue externo deja fuera un dron. Con los 19 restantes se corre el procedimiento GOAT v2 completo (L9, modelo
aditivo y hasta 3 confirmaciones, con 3 pliegues internos por dron); la configuración elegida, N0, la configuración fija
de 3 rasgos de GOAT v2, la referencia de Swinney y el Dummy se entrenan con los 19 y deciden las capturas del dron
excluido. Así cada una de las 113 capturas se decide una vez sin que su dron haya participado en la selección.

Uso:  python -m drffr2.goat_anidado
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2 import goat_green as gg
from drffr2 import goat_v2 as g2
from drffr2.config import cargar_config, dir_cache
from drffr2.referencia_swinney import ic_bootstrap, mcnemar_exacta, proba_por_captura

RAIZ = Path(__file__).resolve().parents[2]
MODELOS = ("goat_procedimiento", "n0", "goat_v2_fija", "swinney", "dummy")


def pliegues_internos(unidades, modelos, k=3, semilla=42) -> dict:
    """Asigna cada unidad a uno de `k` pliegues, estratificando por modelo de dron."""
    from sklearn.model_selection import StratifiedGroupKFold

    u, y = np.asarray(unidades), np.asarray(modelos)
    asignacion = {}
    for i, (_, va) in enumerate(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=semilla).split(u, y, u)):
        asignacion.update({x: i for x in u[va]})
    return asignacion


def candidatas_a_confirmar(candidatas: pd.DataFrame, umbral, maximo) -> pd.DataFrame:
    """Las `maximo` más baratas cuyo F1 predicho alcanza el umbral (regla de GOAT v2)."""
    return candidatas[candidatas["f1_predicho"] >= umbral].sort_values("costo_predicho").head(maximo)


class Datos:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cache, self.meta = gg.cargar_cache(cfg)
        self.clases = sorted(self.meta[16384]["modelo"].dropna().unique())
        self.y = {L: m["modelo"].map({c: i for i, c in enumerate(self.clases)}).to_numpy() for L, m in self.meta.items()}
        self.unidad = {L: m["unidad"].to_numpy() for L, m in self.meta.items()}
        self.archivo = {L: m["archivo"].to_numpy() for L, m in self.meta.items()}
        self.tabla_costo = pd.read_csv(RAIZ / cfg["costo_por_grupo"])
        self.ms_modelo = float(pd.read_csv(RAIZ / cfg["base_reportes"] / "l9.csv")["ms_modelo_por_ventana"].median())

    def costo(self, c) -> float:
        """Milisegundos por decisión (rasgos más modelo) con el presupuesto de observación."""
        if c == "N0":
            return gg.ventanas_por_decision(self.cfg, 16384) * (gg.costo_rasgos(self.tabla_costo, gg.CONFIG_N0)
                                                                 + self.ms_modelo)
        return gg.ventanas_por_decision(self.cfg, c["A_longitud"]) * (g2.costo_rasgos(self.tabla_costo, c) + self.ms_modelo)

    def matriz(self, c):
        return (gg.matriz(self.cache, gg.CONFIG_N0), 16384) if c == "N0" else (g2.matriz(self.cache, c), c["A_longitud"])

    def f1_interno(self, c, asignacion) -> float:
        """F1 por captura fuera de pliegue sobre las unidades de `asignacion` (pliegues internos)."""
        from sklearn.metrics import f1_score

        X, L = self.matriz(c)
        pliegue = pd.Series(self.unidad[L]).map(asignacion).fillna(-1).astype(int).to_numpy()
        reales, predichas = [], []
        for i in sorted(set(asignacion.values())):
            tr, va = (pliegue >= 0) & (pliegue != i), pliegue == i
            modelo = gg.boosting(self.cfg, self.cfg["fijos"]["arboles"]).fit(X[tr], self.y[L][tr])
            capturas, P = proba_por_captura(modelo.predict_proba(X[va]), self.archivo[L][va])
            reales.append(np.array([self.y[L][va][self.archivo[L][va] == a][0] for a in capturas]))
            predichas.append(P.argmax(1))
        return float(f1_score(np.concatenate(reales), np.concatenate(predichas), average="macro"))

    def decidir(self, c, entrenar, evaluar):
        """Entrena con las unidades `entrenar` y decide las capturas de `evaluar`: (capturas, probabilidades)."""
        X, L = self.matriz(c)
        tr, va = np.isin(self.unidad[L], entrenar), np.isin(self.unidad[L], evaluar)
        modelo = gg.boosting(self.cfg, self.cfg["fijos"]["arboles"]).fit(X[tr], self.y[L][tr])
        return proba_por_captura(modelo.predict_proba(X[va]), self.archivo[L][va])


def procedimiento_goat(d: Datos, asignacion) -> dict:
    """GOAT v2 dentro de un pliegue externo: umbral de N0, L9, modelo aditivo y confirmación en orden de costo."""
    cfg, factores = d.cfg, list(d.cfg["factores"])
    f1_n0 = d.f1_interno("N0", asignacion)
    umbral = f1_n0 - cfg["decision"]["tolerancia_f1"]
    l9 = pd.DataFrame([{**c, "f1": d.f1_interno(c, asignacion)} for c in g2.configuraciones_l9(cfg)])
    efe, media = g2.efectos(l9, factores)
    candidatas = pd.DataFrame([{**c, "f1_predicho": media + sum(efe[f][c[f]] for f in factores),
                                "costo_predicho": d.costo(c)} for c in g2.todas(cfg)])
    hechos = {g2.clave(r[factores].to_dict()): r["f1"] for _, r in l9.iterrows()}
    eleccion, confirmadas = None, 0
    for _, fila in candidatas_a_confirmar(candidatas, umbral, cfg["decision"]["confirmaciones_max"]).iterrows():
        c = g2.nativo({f: fila[f] for f in factores})
        k = g2.clave(c)
        if k not in hechos:
            hechos[k] = d.f1_interno(c, asignacion)
            confirmadas += 1
        if hechos[k] >= umbral:
            eleccion = c
            break
    return {"f1_interno_n0": f1_n0, "umbral": umbral, "eleccion": eleccion, "confirmaciones_nuevas": confirmadas,
            "corridas_goat": len(hechos)}


def correr(cfg):
    from sklearn.neighbors import KNeighborsClassifier

    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    d = Datos(cfg)
    manifiesto = pd.read_csv(RAIZ / cfg["datos"]["particion"])
    modelo_de = manifiesto.groupby("unidad")["modelo"].first()
    unidades = sorted(modelo_de.index)
    base_sw = dir_cache() / cfg["swinney"]["cache"]
    seg = pd.read_csv(base_sw / "segmentos.csv")
    X_sw = np.load(base_sw / f"rasgos_{cfg['swinney']['representacion']}.npy", mmap_mode="r")
    y_sw = seg["modelo"].map({c: i for i, c in enumerate(d.clases)}).to_numpy()
    fija = cfg["goat_v2_fija"]

    filas, elecciones, t0 = [], [], time.perf_counter()
    for n, h in enumerate(unidades, start=1):
        resto = [u for u in unidades if u != h]
        asignacion = pliegues_internos(resto, modelo_de.loc[resto].to_numpy(), cfg["interno"]["pliegues"], cfg["semilla"])
        g = procedimiento_goat(d, asignacion)
        elegida = g["eleccion"] or "N0"
        predicciones = {"goat_procedimiento": d.decidir(elegida, resto, [h]), "n0": d.decidir("N0", resto, [h]),
                        "goat_v2_fija": d.decidir(fija, resto, [h])}
        tr, va = seg["unidad"].isin(resto).to_numpy(), (seg["unidad"] == h).to_numpy()
        knn = KNeighborsClassifier(n_neighbors=cfg["swinney"]["k"]).fit(np.asarray(X_sw[tr]), y_sw[tr])
        predicciones["swinney"] = proba_por_captura(knn.predict_proba(np.asarray(X_sw[va])), seg.loc[va, "archivo"].to_numpy())
        de_resto = manifiesto[manifiesto["unidad"].isin(resto)]
        mayoritaria = d.clases.index(de_resto["modelo"].value_counts().idxmax())
        capturas = manifiesto.loc[manifiesto["unidad"] == h, "archivo"].tolist()
        por_modelo = {k: dict(zip(c, P)) for k, (c, P) in predicciones.items()}
        for a in capturas:
            fila = {"archivo": a, "unidad": h, "real": modelo_de[h]}
            for k in MODELOS[:-1]:
                P = por_modelo[k].get(a)
                fila[k] = d.clases[int(np.argmax(P))] if P is not None else None
                fila[f"confianza_{k}"] = float(np.max(P)) if P is not None else None
            fila["dummy"] = d.clases[mayoritaria]
            filas.append(fila)
        elecciones.append({"unidad_fuera": h, **{k: v for k, v in g.items() if k != "eleccion"},
                           "eleccion": "N0" if g["eleccion"] is None else g2.clave(g["eleccion"]),
                           "rasgos": d.matriz(elegida)[0].shape[1], "costo_ms_decision": d.costo(elegida)})
        acierto = np.mean([f["goat_procedimiento"] == f["real"] for f in filas if f["unidad"] == h])
        print(f"[{n}/20] {h}: GOAT eligió {elecciones[-1]['eleccion']} ({elecciones[-1]['corridas_goat']} corridas) | "
              f"acierta {acierto:.2f} de sus capturas | {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    tabla = pd.DataFrame(filas)
    tabla.to_csv(salida / "por_captura.csv", index=False)
    el = pd.DataFrame(elecciones)
    el.to_csv(salida / "elecciones.csv", index=False)
    resumen = resumir(tabla, el, d, cfg)
    resumen["minutos"] = (time.perf_counter() - t0) / 60
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return resumen


def resumir(tabla, elecciones, d, cfg) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    grupos = tabla["unidad"].to_numpy()
    y = tabla["real"].to_numpy()
    res = {"capturas": int(len(tabla)), "drones": int(tabla["unidad"].nunique()), "modelos": {}}
    for k in MODELOS:
        pred = tabla[k].to_numpy()
        ic_a, ic_f = ic_bootstrap(y, pred, grupos, semilla=cfg["semilla"])
        res["modelos"][k] = {"accuracy": float(accuracy_score(y, pred)), "f1_macro": float(f1_score(y, pred, average="macro")),
                             "accuracy_IC95": [round(float(v), 3) for v in ic_a], "f1_IC95": [round(float(v), 3) for v in ic_f],
                             "accuracy_por_modelo": tabla.assign(a=pred == y).groupby("real")["a"].mean().round(3).to_dict()}
    costos = {"n0": d.costo("N0"), "goat_v2_fija": d.costo(cfg["goat_v2_fija"]),
              "goat_procedimiento": float(elecciones["costo_ms_decision"].mean())}
    for k, v in costos.items():
        res["modelos"][k]["costo_ms_decision"] = v
    acierta = {k: tabla[k].to_numpy() == y for k in MODELOS}
    res["mcnemar"] = {f"{a}_vs_{b}": mcnemar_exacta(acierta[a], acierta[b])
                      for a, b in (("goat_procedimiento", "n0"), ("goat_procedimiento", "swinney"), ("n0", "swinney"),
                                   ("goat_v2_fija", "n0"), ("goat_v2_fija", "swinney"))}
    res["estabilidad_goat"] = elecciones["eleccion"].value_counts().to_dict()
    res["sesgos_declarados"] = cfg["sesgos_declarados"]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validación cruzada anidada (un dron fuera) del benchmark del protocolo B")
    ap.add_argument("--config", default="configs/goat_anidado.yaml")
    a = ap.parse_args(argv)
    propia = cargar_config(RAIZ / a.config)
    base = cargar_config(RAIZ / propia["base"])
    cfg = {**base, **propia, "base_reportes": Path(base["reportes"])}
    print(json.dumps(correr(cfg)["modelos"], indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
