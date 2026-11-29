"""Pipeline por etapas sobre los 14 rasgos escalares: modelos base (etapa 1) por técnicas de balanceo (etapa 2).

Etapa 1: KNN, Naive Bayes, regresión logística (L1 o L2), árbol de decisión y Random Forest. Etapa 2: sin balanceo,
SMOTE, ADASYN y class_weight='balanced'. Cada combinación es un Pipeline de imblearn (estandarización, remuestreo y
clasificador) que se ajusta solo con los drones de entrenamiento: el remuestreo nunca ve al dron evaluado y en la
predicción no actúa. La validación es la de la Tabla II: un dron fuera (20 pliegues externos) y 3 pliegues internos por
dron para elegir el hiperparámetro (F1 macro por captura). Cada captura se decide con el promedio de las
log-probabilidades de sus ventanas.

El EDA del balance mide el desbalance en los tres niveles del dato (ventana, captura y dron) y en cada pliegue, la
dependencia entre ventanas de una misma captura y de dónde salen los vecinos que interpolan SMOTE y ADASYN. Es
descriptivo: no elige nada, porque las cuatro técnicas se corren igual y la que gane la decide la validación anidada.

Uso:  python -m drffr2.pipeline_etapas eda       # reports/pipeline_etapas/eda_balanceo.json y eda_balanceo.png
      python -m drffr2.pipeline_etapas correr    # 19 combinaciones: tabla_maestra.csv y comparacion_balanceo.csv
      python -m drffr2.pipeline_etapas figura    # redibuja balanceo.png desde tabla_maestra.csv
"""
import argparse
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2 import goat_green as gg
from drffr2.comparaciones_multiples import diferencia_bootstrap, holm
from drffr2.config import cargar_config
from drffr2.control_representacion import signos_por_dron
from drffr2.goat_anidado import pliegues_internos
from drffr2.referencia_swinney import ic_bootstrap, mcnemar_exacta, proba_por_captura

RAIZ = Path(__file__).resolve().parents[2]
MODELOS = {"knn": "KNN", "naive_bayes": "Naive Bayes", "logistica": "Regresión logística (L1/L2)",
           "arbol": "Árbol de decisión", "random_forest": "Random Forest"}
BALANCEOS = {"sin_balanceo": "Sin balanceo", "smote": "SMOTE", "adasyn": "ADASYN",
             "class_weight": "class_weight='balanced'"}
TABLA_II = {"knn": 0.699, "random_forest": 0.796}   # exactitud por captura de la Tabla II (control de reproducción)


# ---------------------------------------------------------------- etapas

def combinaciones(cfg) -> list:
    """Producto de la etapa 1 por la etapa 2, sin los pares que no existen (KNN no tiene pérdida que ponderar)."""
    fuera = {tuple(p) for p in cfg.get("no_aplica", [])}
    return [(m, b) for m in cfg["etapa1_modelos"] for b in cfg["etapa2_balanceo"] if (m, b) not in fuera]


def grilla(cfg, modelo) -> list:
    """Todas las combinaciones de hiperparámetros del modelo, como diccionarios ([{}] si no tiene)."""
    g = cfg["etapa1_modelos"][modelo] or {}
    return [dict(zip(g, v)) for v in itertools.product(*g.values())]


class ADASYNPorClase:
    """ADASYN de imblearn aplicado clase por clase hasta el tamaño de la mayoritaria. En una clase casi balanceada, las
    pocas ventanas que faltan, repartidas según r_i y redondeadas, pueden dar cero en todas, e imblearn lanza ValueError
    en vez de dejarla igual; aquí esa clase queda como está y se anota en `omitidas_`. En las demás clases el algoritmo
    es el mismo: vecinos sobre el entrenamiento original y la misma cantidad de ventanas sintéticas."""

    def __init__(self, n_neighbors=5, random_state=None):
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def get_params(self, deep=True):
        return {"n_neighbors": self.n_neighbors, "random_state": self.random_state}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit_resample(self, X, y):
        from imblearn.over_sampling import ADASYN

        clases, n = np.unique(y, return_counts=True)
        Xs, ys, self.omitidas_ = [X], [y], []
        for c in clases[n < n.max()]:
            try:
                Xr, yr = ADASYN(sampling_strategy={c: int(n.max())}, n_neighbors=self.n_neighbors,
                                random_state=self.random_state).fit_resample(X, y)
            except ValueError:
                self.omitidas_.append(c.item())
                continue
            Xs.append(Xr[len(X):])
            ys.append(yr[len(y):])
        return np.vstack(Xs), np.concatenate(ys)


def crear(modelo, balanceo, params, cfg, n_clases=3):
    """Pipeline sin entrenar: estandarización, remuestreo (o nada) y clasificador. La estandarización va primero porque
    SMOTE y ADASYN buscan vecinos por distancia; a los árboles no les cambia nada."""
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    s = cfg["semilla"]
    peso = "balanced" if balanceo == "class_weight" else None
    opciones = cfg["etapa2_balanceo"].get(balanceo) or {}
    if balanceo == "smote":
        muestreo = SMOTE(random_state=s, **opciones)
    elif balanceo == "adasyn":
        muestreo = ADASYNPorClase(random_state=s, **opciones)
    elif balanceo in ("sin_balanceo", "class_weight"):
        muestreo = "passthrough"
    else:
        raise ValueError(balanceo)
    if modelo == "knn":
        if peso:
            raise ValueError("KNN no admite class_weight")
        clf = KNeighborsClassifier(**params)
    elif modelo == "naive_bayes":            # pesos balanceados en un modelo generativo = previas uniformes
        clf = GaussianNB(priors=np.full(n_clases, 1 / n_clases) if peso else None, **params)
    elif modelo == "logistica":
        clf = LogisticRegression(solver="saga", tol=cfg["logistica_tol"], max_iter=3000, class_weight=peso,
                                 random_state=s, **params)
    elif modelo == "arbol":
        clf = DecisionTreeClassifier(class_weight=peso, random_state=s, **params)
    elif modelo == "random_forest":
        clf = RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight=peso, n_jobs=1,
                                     random_state=s, **params)
    else:
        raise ValueError(modelo)
    return Pipeline([("escala", StandardScaler()), ("balanceo", muestreo), ("clasificador", clf)])


class Ventanas:
    """Los 14 rasgos de N0 por ventana (16 384 muestras) con su clase, su dron y su captura."""

    def __init__(self, X, y, unidad, archivo, clases):
        self.X, self.y, self.unidad, self.archivo, self.clases = X, y, unidad, archivo, list(clases)
        self.real = pd.Series(y, index=archivo).groupby(level=0).first()

    @classmethod
    def desde_cache(cls, cfg):
        cache, meta = gg.cargar_cache({**cfg, "extraccion": {**cfg["extraccion"], "longitudes": [16384]}})
        m = meta[16384]
        clases = sorted(m["modelo"].dropna().unique())
        y = m["modelo"].map({c: i for i, c in enumerate(clases)}).to_numpy()
        return cls(gg.matriz(cache, gg.CONFIG_N0), y, m["unidad"].to_numpy(), m["archivo"].to_numpy(), clases)

    def decidir(self, modelo, balanceo, params, cfg, entrenar, evaluar):
        """Entrena con las unidades `entrenar` y decide las capturas de `evaluar`. Devuelve (capturas, probabilidades,
        segundos de ajuste, milisegundos de inferencia por ventana, clases que ADASYN dejó sin sobremuestrear)."""
        tr, va = np.isin(self.unidad, entrenar), np.isin(self.unidad, evaluar)
        t0 = time.perf_counter()
        p = crear(modelo, balanceo, params, cfg, len(self.clases)).fit(self.X[tr], self.y[tr])
        t1 = time.perf_counter()
        P = p.predict_proba(self.X[va])
        ms = 1000 * (time.perf_counter() - t1) / va.sum()
        omitidas = [self.clases[c] for c in getattr(p.named_steps["balanceo"], "omitidas_", [])]
        return (*proba_por_captura(P, self.archivo[va]), t1 - t0, ms, omitidas)

    def f1_interno(self, modelo, balanceo, params, cfg, asignacion) -> float:
        """F1 macro por captura fuera de pliegue sobre las unidades de `asignacion` (pliegues internos)."""
        from sklearn.metrics import f1_score

        reales, predichas = [], []
        for i in sorted(set(asignacion.values())):
            entrenar = [u for u, p in asignacion.items() if p != i]
            evaluar = [u for u, p in asignacion.items() if p == i]
            capturas, P, *_ = self.decidir(modelo, balanceo, params, cfg, entrenar, evaluar)
            reales.append(self.real.loc[capturas].to_numpy())
            predichas.append(P.argmax(1))
        return float(f1_score(np.concatenate(reales), np.concatenate(predichas), average="macro"))


def pliegue_externo(v: Ventanas, cfg, combos, h, unidades, modelo_de) -> tuple:
    """Elige el hiperparámetro de cada combinación con los otros 19 drones y decide las capturas del dron `h`."""
    resto = [u for u in unidades if u != h]
    asignacion = pliegues_internos(resto, modelo_de.loc[resto].to_numpy(), cfg["interno"]["pliegues"], cfg["semilla"])
    decisiones, elecciones = [], []
    for modelo, balanceo in combos:
        valores = grilla(cfg, modelo)
        t0 = time.perf_counter()
        f1s = [v.f1_interno(modelo, balanceo, p, cfg, asignacion) for p in valores] if len(valores) > 1 else [np.nan]
        elegido = valores[int(np.nanargmax(f1s))] if len(valores) > 1 else valores[0]
        busqueda = time.perf_counter() - t0
        capturas, P, ajuste, ms, omitidas = v.decidir(modelo, balanceo, elegido, cfg, resto, [h])
        decisiones += [{"archivo": a, "modelo": modelo, "balanceo": balanceo,
                        **{f"p{i}": float(x) for i, x in enumerate(p)}} for a, p in zip(capturas, P)]
        elecciones.append({"unidad_fuera": h, "modelo": modelo, "balanceo": balanceo,
                           "hiperparametros": json.dumps(elegido, sort_keys=True),
                           "f1_interno": float(np.nanmax(f1s)) if len(valores) > 1 else None,
                           "s_busqueda": busqueda, "s_ajuste_final": ajuste, "ms_inferencia_por_ventana": ms,
                           "adasyn_sin_sobremuestrear": ",".join(omitidas)})
    return decisiones, elecciones


# ---------------------------------------------------------------- métricas y comparación

def metricas(d: pd.DataFrame, clases, semilla=42) -> dict:
    """Métricas por captura de una combinación, la exactitud por dron (media ± DE de los pliegues externos) y los IC del
    95 % por bootstrap de drones."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

    y = d["real"].map({c: i for i, c in enumerate(clases)}).to_numpy()
    P = d[[f"p{i}" for i in range(len(clases))]].to_numpy()
    pred, g = P.argmax(1), d["unidad"].to_numpy()
    por_dron = pd.Series(pred == y).groupby(g).mean()
    ic_a, ic_f = ic_bootstrap(y, pred, g, semilla=semilla)
    recall = recall_score(y, pred, labels=list(range(len(clases))), average=None, zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
            "auc_macro_ovr": float(roc_auc_score(y, P, multi_class="ovr", average="macro")),
            **{f"recall_{c}": float(r) for c, r in zip(clases, recall)},
            "exactitud_dron_media": float(por_dron.mean()), "exactitud_dron_de": float(por_dron.std(ddof=1)),
            "accuracy_IC95": [round(float(x), 3) for x in ic_a], "f1_IC95": [round(float(x), 3) for x in ic_f]}


def tabla_maestra(decisiones, elecciones, clases, cfg) -> pd.DataFrame:
    """Una fila por combinación: métricas del bucle externo, hiperparámetro más elegido, tiempos y semilla."""
    filas = []
    for (modelo, balanceo), d in decisiones.groupby(["modelo", "balanceo"], sort=False):
        e = elecciones[(elecciones["modelo"] == modelo) & (elecciones["balanceo"] == balanceo)]
        moda = e["hiperparametros"].value_counts()
        filas.append({"modelo": modelo, "balanceo": balanceo, **metricas(d, clases, cfg["semilla"]),
                      "hiperparametro_modal": moda.index[0], "pliegues_con_el_modal": int(moda.iloc[0]),
                      "s_busqueda_total": float(e["s_busqueda"].sum()),
                      "s_ajuste_final_medio": float(e["s_ajuste_final"].mean()),
                      "ms_inferencia_por_ventana": float(e["ms_inferencia_por_ventana"].median()),
                      "semilla": cfg["semilla"]})
    return pd.DataFrame(filas)


def comparar_balanceo(decisiones, clases, cfg, B=1000) -> pd.DataFrame:
    """Cada técnica frente a sin_balanceo del mismo modelo: diferencia de exactitud con IC por bootstrap de drones,
    McNemar sobre capturas y signos por dron con Holm en la familia de todos los pares."""
    from sklearn.metrics import f1_score, recall_score

    d = decisiones.assign(pred=np.asarray(clases)[decisiones[[f"p{i}" for i in range(len(clases))]].to_numpy()
                                                  .argmax(1)])
    d["acierta"] = d["pred"] == d["real"]
    acierta = d.pivot(index="archivo", columns=["modelo", "balanceo"], values="acierta")
    pred = d.pivot(index="archivo", columns=["modelo", "balanceo"], values="pred")
    info = d.drop_duplicates("archivo").set_index("archivo").loc[acierta.index]
    g, real = info["unidad"].to_numpy(), info["real"].to_numpy()
    minoritaria = d.drop_duplicates("archivo")["real"].value_counts().idxmin()
    filas = []
    for modelo, balanceo in acierta.columns:
        if balanceo == "sin_balanceo" or (modelo, "sin_balanceo") not in acierta.columns:
            continue
        a, b = acierta[(modelo, balanceo)].to_numpy(bool), acierta[(modelo, "sin_balanceo")].to_numpy(bool)
        pa, pb = pred[(modelo, balanceo)].to_numpy(), pred[(modelo, "sin_balanceo")].to_numpy()
        dif, ic = diferencia_bootstrap(a, b, g, B, cfg["semilla"])
        f1 = lambda p: f1_score(real, p, average="macro", zero_division=0)
        rec = lambda p: recall_score(real, p, labels=[minoritaria], average=None, zero_division=0)[0]
        mc, sg = mcnemar_exacta(a, b), signos_por_dron(a, b, g)
        filas.append({"modelo": modelo, "balanceo": balanceo, "delta_exactitud_puntos": dif,
                      "IC95_inf": float(ic[0]), "IC95_sup": float(ic[1]), "delta_f1_macro": f1(pa) - f1(pb),
                      f"delta_recall_{minoritaria}": rec(pa) - rec(pb),
                      "capturas_solo_balanceo": mc["solo_acierta_a"], "capturas_solo_sin_balanceo": mc["solo_acierta_b"],
                      "p_mcnemar": mc["p_valor"], "drones_mejor": sg["drones_mejor_a"],
                      "drones_peor": sg["drones_mejor_b"], "p_signos": sg["p_valor"]})
    tabla = pd.DataFrame(filas)
    if len(tabla):
        tabla["p_signos_holm"] = holm(tabla["p_signos"])
    return tabla


def entorno() -> dict:
    """Arquitectura y versiones: lo que hay que igualar para reproducir la corrida en otra máquina (x86 o ARM)."""
    import imblearn
    import scipy
    import sklearn

    return {"arquitectura": platform.machine(), "sistema": platform.system(), "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "imbalanced-learn": imblearn.__version__}


def huella(decisiones, clases) -> dict:
    """SHA-256 de las clases decididas (debe coincidir exacta entre arquitecturas) y de las probabilidades a 4 decimales
    (puede diferir en algún redondeo por la aritmética de punto flotante de cada procesador)."""
    d = decisiones.sort_values(["modelo", "balanceo", "archivo"])
    P = d[[f"p{i}" for i in range(len(clases))]].to_numpy()
    etiquetas = "\n".join(f"{m},{b},{a},{clases[k]}" for m, b, a, k in
                          zip(d["modelo"], d["balanceo"], d["archivo"], P.argmax(1)))
    return {"clases_decididas": hashlib.sha256(etiquetas.encode()).hexdigest(),
            "probabilidades_4d": hashlib.sha256(np.round(P, 4).tobytes()).hexdigest()}


def correr(cfg) -> dict:
    from joblib import Parallel, delayed

    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    v = Ventanas.desde_cache(cfg)
    manifiesto = pd.read_csv(RAIZ / cfg["datos"]["particion"])
    modelo_de = manifiesto.groupby("unidad")["modelo"].first()
    unidades = sorted(modelo_de.index)
    combos = combinaciones(cfg)
    t0 = time.perf_counter()
    partes = Parallel(n_jobs=cfg["procesos"], verbose=10)(
        delayed(pliegue_externo)(v, cfg, combos, h, unidades, modelo_de) for h in unidades)
    real = manifiesto[["archivo", "unidad", "modelo"]].rename(columns={"modelo": "real"})
    decisiones = pd.DataFrame([x for p, _ in partes for x in p]).merge(real, on="archivo")
    elecciones = pd.DataFrame([x for _, p in partes for x in p])
    decisiones.to_csv(salida / "por_captura.csv", index=False)
    elecciones.to_csv(salida / "elecciones.csv", index=False)
    maestra = tabla_maestra(decisiones, elecciones, v.clases, cfg)
    maestra.to_csv(salida / "tabla_maestra.csv", index=False)
    comparacion = comparar_balanceo(decisiones, v.clases, cfg)
    comparacion.to_csv(salida / "comparacion_balanceo.csv", index=False)
    control = {m: {"tabla_II": TABLA_II[m], "aqui": round(float(maestra.query("modelo == @m and balanceo == 'sin_balanceo'")
                                                                ["accuracy"].iloc[0]), 3)} for m in TABLA_II}
    resumen = {"combinaciones": len(combos), "capturas": int(decisiones["archivo"].nunique()),
               "drones": len(unidades), "clases": v.clases, "minutos": (time.perf_counter() - t0) / 60,
               "control_tabla_II": control, "entorno": entorno(), "huella": huella(decisiones, v.clases)}
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumen


# ---------------------------------------------------------------- EDA del balance

def niveles(y, unidad, archivo, clases) -> pd.DataFrame:
    """Ventanas, capturas y drones de cada clase."""
    d = pd.DataFrame({"clase": np.asarray(clases)[y], "unidad": unidad, "archivo": archivo})
    return pd.DataFrame({"ventanas": d["clase"].value_counts(), "capturas": d.groupby("clase")["archivo"].nunique(),
                         "drones": d.groupby("clase")["unidad"].nunique()}).reindex(clases)


def desbalance_por_pliegue(y, unidad, clases) -> pd.DataFrame:
    """Ventanas de cada clase con las que entrena cada pliegue externo y su razón de desbalance (mayor / menor)."""
    filas = []
    for h in sorted(set(unidad)):
        n = np.bincount(y[unidad != h], minlength=len(clases))
        filas.append({"unidad_fuera": h, **dict(zip(clases, n.tolist())), "razon_desbalance": n.max() / n.min()})
    return pd.DataFrame(filas)


def concentracion_por_dron(y, unidad, clases) -> pd.DataFrame:
    """Peso del dron que más ventanas aporta a su clase y número efectivo de drones (1 / suma de pesos al cuadrado):
    el desbalance entre drones de una misma clase, que ninguna técnica de balanceo por clase corrige."""
    d = pd.DataFrame({"clase": np.asarray(clases)[y], "unidad": unidad})
    peso = d.groupby(["clase", "unidad"]).size().div(d.groupby("clase").size(), level="clase")
    return pd.DataFrame({"drones": peso.groupby(level="clase").size(),
                         "dron_mayor": peso.groupby(level="clase").idxmax().str[1],
                         "peso_mayor": peso.groupby(level="clase").max(),
                         "drones_efectivos": 1 / (peso ** 2).groupby(level="clase").sum()}).reindex(clases)


def icc(x, grupos) -> float:
    """Correlación intraclase ICC(1) de un rasgo dentro de `grupos` (ANOVA de una vía con grupos de distinto tamaño)."""
    d = pd.DataFrame({"x": np.asarray(x, float), "g": grupos})
    n, k = len(d), d["g"].nunique()
    gr = d.groupby("g")["x"]
    m, medias = gr.size().to_numpy(), gr.mean().to_numpy()
    msb = (m * (medias - d["x"].mean()) ** 2).sum() / (k - 1)
    msw = ((d["x"] - gr.transform("mean")) ** 2).sum() / (n - k)
    m0 = (n - (m ** 2).sum() / n) / (k - 1)
    return float((msb - msw) / (msb + (m0 - 1) * msw))


def dependencia(X, archivo, nombres) -> dict:
    """ICC de cada rasgo por captura y tamaño efectivo de muestra n / (1 + (m - 1) ICC), con m ventanas por captura:
    SMOTE y ADASYN tratan las ventanas como independientes, y no lo son."""
    n, k = len(X), len(np.unique(archivo))
    valores = {r: icc(X[:, j], archivo) for j, r in enumerate(nombres)}
    m = n / k
    resumen = {"icc_por_captura": {r: round(v, 3) for r, v in valores.items()}, "ventanas": n, "capturas": k,
               "ventanas_por_captura_media": round(m, 1)}
    for nombre, rho in [("mediana", float(np.median(list(valores.values())))), ("maximo", max(valores.values()))]:
        resumen[f"icc_{nombre}"] = round(rho, 3)
        resumen[f"efecto_de_diseno_{nombre}"] = round(1 + (m - 1) * rho, 1)
        resumen[f"ventanas_efectivas_{nombre}"] = round(n / (1 + (m - 1) * rho), 1)
    resumen["rasgo_icc_maximo"] = max(valores, key=valores.get)
    return resumen


def procedencia_vecinos(X, y, archivo, unidad, clases, k=5) -> pd.DataFrame:
    """De los k vecinos de la misma clase que SMOTE usa para interpolar, el porcentaje que es de la misma captura, de
    otra captura del mismo dron o de otro dron. Si casi todos son de la misma captura, las ventanas sintéticas repiten
    al dron que ya está y no agregan la variedad entre drones que el modelo necesita para generalizar."""
    from sklearn.neighbors import NearestNeighbors

    filas = []
    for c, nombre in enumerate(clases):
        i = np.flatnonzero(y == c)
        vec = i[NearestNeighbors(n_neighbors=k + 1).fit(X[i]).kneighbors(X[i], return_distance=False)[:, 1:]]
        misma_captura = archivo[vec] == archivo[i][:, None]
        mismo_dron = (unidad[vec] == unidad[i][:, None]) & ~misma_captura
        filas.append({"clase": nombre, "misma_captura": 100 * misma_captura.mean(),
                      "otra_captura_mismo_dron": 100 * mismo_dron.mean(),
                      "otro_dron": 100 * (1 - misma_captura.mean() - mismo_dron.mean())})
    return pd.DataFrame(filas).set_index("clase")


def dificultad_adasyn(X, y, clases, k=5) -> pd.DataFrame:
    """r_i de ADASYN: fracción de los k vecinos (de cualquier clase) que son de otra clase. ADASYN reparte las ventanas
    sintéticas en proporción a r_i: ninguna donde r_i = 0 y la mayoría en la frontera entre clases."""
    from sklearn.neighbors import NearestNeighbors

    vec = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    r = (y[vec] != y[:, None]).mean(axis=1)
    return pd.DataFrame([{"clase": nombre, "r_media": float(r[y == c].mean()),
                          "porcentaje_r_cero": 100 * float((r[y == c] == 0).mean()),
                          "porcentaje_r_uno": 100 * float((r[y == c] == 1).mean())}
                         for c, nombre in enumerate(clases)]).set_index("clase")


def eda(cfg) -> dict:
    from sklearn.preprocessing import StandardScaler

    from drffr2.eda import NOMBRES_N0

    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    v = Ventanas.desde_cache(cfg)
    Z = StandardScaler().fit_transform(v.X)        # SMOTE y ADASYN buscan vecinos después de estandarizar
    k = cfg["etapa2_balanceo"]["smote"]["k_neighbors"]
    t = niveles(v.y, v.unidad, v.archivo, v.clases)
    pliegues = desbalance_por_pliegue(v.y, v.unidad, v.clases)
    vecinos = procedencia_vecinos(Z, v.y, v.archivo, v.unidad, v.clases, k)
    adasyn = dificultad_adasyn(Z, v.y, v.clases, cfg["etapa2_balanceo"]["adasyn"]["n_neighbors"])
    resumen = {"niveles": t.to_dict(), "razon_desbalance": (t.max() / t.min()).round(2).to_dict(),
               "proporcion_por_nivel_%": (100 * t / t.sum()).round(1).to_dict(),
               "por_pliegue": {"razon_min": round(float(pliegues["razon_desbalance"].min()), 2),
                               "razon_max": round(float(pliegues["razon_desbalance"].max()), 2),
                               "pliegue_mas_desbalanceado": pliegues.loc[pliegues["razon_desbalance"].idxmax(),
                                                                         "unidad_fuera"]},
               "concentracion_por_dron": concentracion_por_dron(v.y, v.unidad, v.clases).round(3).to_dict("index"),
               "dependencia": dependencia(v.X, v.archivo, NOMBRES_N0),
               "vecinos_smote_%": vecinos.round(1).to_dict("index"),
               "dificultad_adasyn": adasyn.round(3).to_dict("index"),
               "nota": "Descriptivo, con los 20 drones: no elige técnica; la elige la validación anidada."}
    pliegues.to_csv(salida / "eda_desbalance_por_pliegue.csv", index=False)
    (salida / "eda_balanceo.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str),
                                              encoding="utf-8")
    figura_eda(t, vecinos, adasyn, salida / "eda_balanceo.png")
    return resumen


# ---------------------------------------------------------------- figuras

def _barra_apilada(ax, filas, etiquetas, colores, tinta_clara):
    """Barras horizontales al 100 % con separación blanca entre segmentos y el porcentaje dentro si cabe."""
    for i, fila in enumerate(filas):
        izq = 0.0
        for j, x in enumerate(fila):
            ax.barh(i, x, left=izq, height=0.62, color=colores[j], edgecolor="white", linewidth=1.2)
            if x >= 16:
                ax.text(izq + x / 2, i, f"{x:.0f} %", ha="center", va="center", fontsize=7,
                        color="white" if tinta_clara[j] else "#0b0b0b")
            izq += x
    ax.set_yticks(range(len(etiquetas)), etiquetas)
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xlabel("%")


def figura_eda(t, vecinos, adasyn, ruta):
    from drffr2.figuras_paper import AQUA, AZUL, NARANJA, TINTA2, estilo, limpiar

    plt = estilo()
    fig, ejes = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1.1, 1.1, 0.8], "wspace": 0.55})
    clases = list(t.index)
    colores_clase = [AZUL, NARANJA, AQUA]
    ax = ejes[0]
    _barra_apilada(ax, (100 * t / t.sum()).T.to_numpy(), ["Ventanas", "Capturas", "Drones"], colores_clase,
                   [True, True, True])
    ax.set_title("(a) Proporción de cada clase", fontsize=8, loc="left")
    for j, c in enumerate(clases):
        ax.scatter([], [], marker="s", color=colores_clase[j], label=c)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.12), ncol=3, frameon=False, fontsize=7, handletextpad=0.3,
              columnspacing=0.8)
    ax = ejes[1]
    azules = ["#1c5cab", "#6da7ec", "#cde2fb"]
    _barra_apilada(ax, vecinos.to_numpy(), clases, azules, [True, False, False])
    ax.set_title("(b) Vecinos que interpola SMOTE", fontsize=8, loc="left")
    for j, n in enumerate(["misma captura", "mismo dron", "otro dron"]):
        ax.scatter([], [], marker="s", color=azules[j], label=n)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.12), ncol=3, frameon=False, fontsize=7, handletextpad=0.3,
              columnspacing=0.8)
    ax = ejes[2]
    r = adasyn["r_media"].to_numpy()
    ax.barh(range(len(clases)), r, height=0.62, color=colores_clase, edgecolor="white", linewidth=1.2)
    for i, x in enumerate(r):
        ax.text(x + 0.01, i, f"{x:.2f}".replace(".", ","), va="center", fontsize=7, color=TINTA2)
    ax.set_yticks(range(len(clases)), clases)
    ax.invert_yaxis()
    ax.set_xlim(0, max(0.5, r.max() * 1.3))
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}".replace(".", ","))
    ax.set_xlabel("r media (vecinos de otra clase)")
    ax.set_title("(c) Dificultad para ADASYN", fontsize=8, loc="left")
    for a in ejes:
        limpiar(a)
        a.grid(axis="y", visible=False)
    fig.savefig(ruta, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figura_balanceo(maestra: pd.DataFrame, ruta, minoritaria):
    """F1 macro y recall de la clase minoritaria de cada modelo con cada técnica (bucle externo, 113 capturas)."""
    from drffr2.figuras_paper import AQUA, AZUL, GRIS, NARANJA, estilo, limpiar

    plt = estilo()
    colores = {"sin_balanceo": GRIS, "smote": AZUL, "adasyn": NARANJA, "class_weight": AQUA}
    modelos = list(dict.fromkeys(maestra["modelo"]))
    fig, ejes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (col, titulo) in zip(ejes, [("f1_macro", "F1 macro por captura"),
                                        (f"recall_{minoritaria}", f"Recall de {minoritaria} (clase minoritaria)")]):
        for j, (b, color) in enumerate(colores.items()):
            d = maestra[maestra["balanceo"] == b].set_index("modelo").reindex(modelos)
            yy = np.arange(len(modelos)) + (j - 1.5) * 0.16
            vacio = b == "sin_balanceo"
            ax.scatter(d[col], yy, s=26, facecolor="white" if vacio else color, edgecolor=color,
                       linewidth=1.4 if vacio else 1.0, zorder=3, label=BALANCEOS[b])
        ax.set_title(titulo, fontsize=8, loc="left")
        ax.set_xlim(0, 1)
        limpiar(ax)
    ejes[0].set_yticks(range(len(modelos)), [MODELOS[m] for m in modelos])
    ejes[0].invert_yaxis()
    ejes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=4, frameon=False, fontsize=7, handletextpad=0.2)
    fig.savefig(ruta, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pipeline por etapas: modelos base por técnicas de balanceo")
    ap.add_argument("paso", choices=["eda", "correr", "figura"])
    ap.add_argument("--config", default="configs/pipeline_etapas.yaml")
    a = ap.parse_args(argv)
    propia = cargar_config(RAIZ / a.config)
    anidado = cargar_config(RAIZ / propia["base"])
    base = cargar_config(RAIZ / anidado["base"])
    cfg = {**base, **anidado, **propia}
    salida = RAIZ / cfg["reportes"]
    if a.paso == "eda":
        print(json.dumps(eda(cfg), indent=2, ensure_ascii=False, default=str))
        return
    if a.paso == "correr":
        print(json.dumps(correr(cfg), indent=2, ensure_ascii=False))
    maestra = pd.read_csv(salida / "tabla_maestra.csv")
    minoritaria = pd.read_csv(RAIZ / cfg["datos"]["particion"])["modelo"].value_counts().idxmin()
    figura_balanceo(maestra, salida / "balanceo.png", minoritaria)
    columnas = ["modelo", "balanceo", "accuracy", "f1_macro", "auc_macro_ovr", f"recall_{minoritaria}",
                "exactitud_dron_media", "exactitud_dron_de"]
    print(maestra[columnas].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
