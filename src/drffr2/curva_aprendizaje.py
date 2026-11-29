"""Curva de aprendizaje del modelo propuesto: si sobreajusta, si el optimizador convergió y si le servirían más datos.

MobileNetV3-Small está congelada (pesos de ImageNet): no se entrena con DRFF-R2, así que no tiene curva por épocas. Lo
único que aprende de este conjunto de datos es su última capa, la regresión logística (softmax) sobre los 576 rasgos, y
eso es lo que se evalúa aquí, con un dron fuera (20 pliegues), comparando entrenamiento con fuera de pliegue en
exactitud (por segmento y por captura) y en entropía cruzada por segmento, sobre cuatro ejes:

- drones de entrenamiento: k de los 19 restantes, al azar con al menos uno por modelo (el dron es la unidad independiente);
- segmentos por captura: los 19 drones con m de sus 17 segmentos (más réplicas de la misma grabación, no unidades nuevas);
- iteraciones de L-BFGS: lo más parecido a las épocas, porque cada iteración recorre todos los segmentos;
- regularización C: solo diagnóstico, no cambia el C que eligió la validación anidada.

Usa los rasgos del espectrograma de NumPy y, en cada pliegue, el C que eligió la validación anidada sin ver al dron
excluido (reports/espectrograma_numpy/elecciones.csv); con k = 19 reproduce sobreajuste.json. No cambia ninguna decisión.
Como sensibilidad, repite la curva de drones con C = 10 fijo (`drones_C10`), porque ese C elegido se fijó con 19 drones.

Uso:  python -m drffr2.curva_aprendizaje            # necesita DRFFR2_CACHE con la caché redes_numpy
      python -m drffr2.curva_aprendizaje --figura   # rehace las pendientes y la figura desde los reportes
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2.figuras_paper import AQUA, AZUL, GRIS, NARANJA, TINTA, TINTA2, estilo, limpiar
from drffr2.sobreajuste import por_captura

RAIZ = Path(__file__).resolve().parents[2]
TAMANOS = (3, 4, 5, 6, 8, 11, 14, 17, 19)
SEGMENTOS = (1, 2, 4, 8, 17)
VALORES_C = (1e-4, 1e-3, 0.01, 0.1, 1, 10, 100)
ITERACIONES = (*range(1, 31), 40, 50, 65, 80, 100, 125, 150, 175)
REPETICIONES = 30
CONTRASTES = ((3, 19), (8, 19), (14, 19), (17, 19))


def ajustar(X, y, tr, C, semilla=42, max_iter=2000, tol=1e-4):
    """StandardScaler + regresión logística como en la validación anidada; max_iter puede cortar el camino a propósito."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    modelo = make_pipeline(StandardScaler(), LogisticRegression(C=float(C), max_iter=max_iter, tol=tol,
                                                                random_state=semilla))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return modelo.fit(X[tr], y[tr])


def medir(modelo, X, y, archivo, mascara, prefijo) -> dict:
    """Conteos de aciertos por segmento y por captura y entropía cruzada acumulada (se suman entre pliegues al resumir)."""
    P = modelo.predict_proba(X[mascara]).astype(np.float64)
    reales, decididas = por_captura(P, archivo[mascara], y[mascara])
    return {f"{prefijo}_n_segmento": int(mascara.sum()), f"{prefijo}_aciertos_segmento": int((P.argmax(1) == y[mascara]).sum()),
            f"{prefijo}_n_captura": len(reales), f"{prefijo}_aciertos_captura": int((reales == decididas).sum()),
            f"{prefijo}_entropia": float(-np.log(np.clip(P[np.arange(len(P)), y[mascara]], 1e-9, 1)).sum())}


def evaluar(X, y, archivo, tr, va, C, semilla=42, **ajuste) -> dict:
    modelo = ajustar(X, y, tr, C, semilla, **ajuste)
    return {**medir(modelo, X, y, archivo, tr, "ent"), **medir(modelo, X, y, archivo, va, "val")}


def elegir_drones(unidades, modelo_de, fuera, k, rng) -> list:
    """k drones al azar distintos del excluido, con al menos uno de cada modelo."""
    resto = [u for u in unidades if u != fuera]
    while True:
        elegidos = list(rng.choice(resto, size=k, replace=False))
        if len({modelo_de[u] for u in elegidos}) == len(set(modelo_de.values())):
            return elegidos


def elegir_segmentos(archivo, mascara, m, rng) -> np.ndarray:
    """Máscara con m segmentos al azar de cada captura de `mascara`."""
    salida = np.zeros(len(archivo), dtype=bool)
    for a in np.unique(archivo[mascara]):
        pos = np.flatnonzero(archivo == a)
        salida[rng.choice(pos, size=min(m, len(pos)), replace=False)] = True
    return salida


def curva_drones(X, y, unidad, archivo, elegido, modelo_de, tamanos=TAMANOS, repeticiones=REPETICIONES, semilla=42):
    rng = np.random.default_rng(semilla)
    unidades, filas = sorted(elegido), []
    for k in tamanos:
        for rep in range(1 if k == len(unidades) - 1 else repeticiones):
            for h in unidades:
                tr = np.isin(unidad, elegir_drones(unidades, modelo_de, h, k, rng))
                filas.append({"drones": k, "repeticion": rep, "dron_fuera": h,
                              **evaluar(X, y, archivo, tr, unidad == h, elegido[h], semilla)})
        print(f"{k} drones listos", flush=True)
    return pd.DataFrame(filas)


def curva_segmentos(X, y, unidad, archivo, elegido, valores=SEGMENTOS, repeticiones=REPETICIONES, semilla=42):
    rng = np.random.default_rng(semilla)
    maximo, filas = int(pd.Series(archivo).value_counts().max()), []
    for m in valores:
        for rep in range(1 if m >= maximo else repeticiones):
            for h in sorted(elegido):
                tr = elegir_segmentos(archivo, unidad != h, m, rng)
                filas.append({"segmentos": m, "repeticion": rep, "dron_fuera": h,
                              **evaluar(X, y, archivo, tr, unidad == h, elegido[h], semilla)})
    return pd.DataFrame(filas)


def camino_lbfgs(X, y, unidad, archivo, elegido, iteraciones=ITERACIONES, semilla=42):
    """L-BFGS parte de cero y es determinista, así que max_iter = t da el iterado t de un mismo camino. Con tolerancia de
    1e-8 y doble precisión, para ver también lo que pasa después de donde para la tolerancia por defecto (1e-4)."""
    X64 = X.astype(np.float64)
    return pd.DataFrame([{"iteracion": t, "repeticion": 0, "dron_fuera": h,
                          **evaluar(X64, y, archivo, unidad != h, unidad == h, elegido[h], semilla, max_iter=t, tol=1e-8)}
                         for t in iteraciones for h in sorted(elegido)])


def curva_regularizacion(X, y, unidad, archivo, elegido, valores=VALORES_C, semilla=42):
    return pd.DataFrame([{"C": c, "repeticion": 0, "dron_fuera": h,
                          **evaluar(X, y, archivo, unidad != h, unidad == h, c, semilla)}
                         for c in valores for h in sorted(elegido)])


def verificar_convergencia(X, y, unidad, archivo, elegido, semilla=42) -> dict:
    """Iteraciones hasta parar y qué cambia fuera de pliegue al apretar la tolerancia (1e-8, doble precisión)."""
    X64, iteraciones, finas, filas, segmentos, capturas = X.astype(np.float64), [], [], [], 0, 0
    for h in sorted(elegido):
        tr, va = unidad != h, unidad == h
        base = ajustar(X, y, tr, elegido[h], semilla)
        fino = ajustar(X64, y, tr, elegido[h], semilla, max_iter=20000, tol=1e-8)
        Pb, Pf = base.predict_proba(X[va]), fino.predict_proba(X64[va])
        iteraciones.append(int(base[-1].n_iter_[0]))
        finas.append(int(fino[-1].n_iter_[0]))
        segmentos += int((Pb.argmax(1) != Pf.argmax(1)).sum())
        capturas += int((por_captura(Pb, archivo[va], y[va])[1] != por_captura(Pf, archivo[va], y[va])[1]).sum())
        for nombre, modelo, Z in (("1e-4", base, X), ("1e-8", fino, X64)):
            filas.append({"tolerancia": nombre, "repeticion": 0, "dron_fuera": h,
                          **medir(modelo, Z, y, archivo, tr, "ent"), **medir(modelo, Z, y, archivo, va, "val")})
    return {"iteraciones": {"minimo": min(iteraciones), "mediana": float(np.median(iteraciones)), "maximo": max(iteraciones)},
            "iteraciones_tolerancia_1e-8": {"minimo": min(finas), "mediana": float(np.median(finas)), "maximo": max(finas)},
            "decisiones_que_cambian": {"segmentos": segmentos, "capturas": capturas},
            "por_tolerancia": resumir(pd.DataFrame(filas), "tolerancia")}


def resumir(filas, eje) -> list:
    """Por valor de `eje`: tasas acumuladas sobre los pliegues de cada repetición; media y percentiles 5 y 95 entre ellas."""
    rep = filas.groupby([eje, "repeticion"]).sum(numeric_only=True)
    tasas = pd.DataFrame(index=rep.index)
    for p in ("ent", "val"):
        tasas[f"{p}_exactitud_segmento"] = 100 * rep[f"{p}_aciertos_segmento"] / rep[f"{p}_n_segmento"]
        tasas[f"{p}_exactitud_captura"] = 100 * rep[f"{p}_aciertos_captura"] / rep[f"{p}_n_captura"]
        tasas[f"{p}_entropia"] = rep[f"{p}_entropia"] / rep[f"{p}_n_segmento"]
    g = tasas.groupby(eje)
    salida = g.mean()
    for col in tasas.columns:
        salida[f"{col}_p5"], salida[f"{col}_p95"] = g[col].quantile(0.05), g[col].quantile(0.95)
    salida["segmentos_entrenamiento"] = filas.groupby(eje)["ent_n_segmento"].mean()
    return salida.reset_index().to_dict("records")


def ganancia(filas, desde, hasta, unidad="captura", eje="drones", B=10000, semilla=42) -> dict:
    """Exactitud fuera de pliegue que se gana de `desde` a `hasta` (puntos), con IC 95 % remuestreando drones completos."""
    aciertos = filas.pivot_table(index="dron_fuera", columns=eje, values=f"val_aciertos_{unidad}")   # media entre repeticiones
    n = filas.groupby("dron_fuera")[f"val_n_{unidad}"].first().loc[aciertos.index].to_numpy()
    a, b = aciertos[desde].to_numpy(), aciertos[hasta].to_numpy()
    i = np.random.default_rng(semilla).integers(0, len(n), size=(B, len(n)))
    dif = 100 * (b[i].sum(1) - a[i].sum(1)) / n[i].sum(1)
    return {"desde": desde, "hasta": hasta, "unidad": unidad, "puntos": float(100 * (b.sum() - a.sum()) / n.sum()),
            "IC95": np.percentile(dif, [2.5, 97.5]).tolist()}


def pendiente_error(filas, desde, hasta, metrica="segmento", B=5000, semilla=42) -> dict:
    """Pendiente del error por segmento (o de la entropía) entre dos tamaños en ejes log-log, con IC 95 % remuestreando
    drones. Una curva plana tiene pendiente 0; la exactitud cerca de 100 % no sirve para verlo, porque se aplana por el
    techo de la escala."""
    valores = "val_entropia" if metrica == "entropia" else "val_aciertos_segmento"
    tabla = filas.pivot_table(index="dron_fuera", columns="drones", values=valores)                 # media entre repeticiones
    n = filas.groupby("dron_fuera")["val_n_segmento"].first().loc[tabla.index].to_numpy()
    a, b = tabla[desde].to_numpy(), tabla[hasta].to_numpy()
    if metrica != "entropia":
        a, b = n - a, n - b
    i = np.random.default_rng(semilla).integers(0, len(n), size=(B, len(n)))
    ea, eb = a[i].sum(1) / n[i].sum(1), b[i].sum(1) / n[i].sum(1)
    validas = (ea > 0) & (eb > 0)
    pendientes = np.log(eb[validas] / ea[validas]) / np.log(hasta / desde)
    return {"desde": desde, "hasta": hasta, "metrica": metrica, "pendiente": float(np.log(b.sum() / a.sum()) / np.log(hasta / desde)),
            "IC95": np.percentile(pendientes, [2.5, 97.5]).tolist()}


def agregar_pendientes(res, drones):
    """Pendientes log-log del error: últimos tramos de la curva de drones, con y sin el peor dron, y el final de la de segmentos."""
    sin_peor = drones[drones["dron_fuera"] != res["peor_dron"]]
    error = {f["segmentos"]: 100 - f["val_exactitud_segmento"] for f in res["segmentos"]}
    res["pendientes"] = {nombre: [pendiente_error(filas, x, z, m) for x, z in ((8, 14), (14, 19)) for m in ("segmento", "entropia")]
                         for nombre, filas in (("drones", drones), ("drones_sin_peor", sin_peor))}
    res["pendientes"]["segmentos_8_a_17"] = float(np.log(error[17] / error[8]) / np.log(17 / 8))


def por_dron(filas, tamanos=(3, 8, 14, 19)) -> list:
    """Exactitud por segmento fuera de pliegue de cada dron con k drones de entrenamiento, de peor a mejor con k = 19."""
    t = filas[filas["drones"].isin(tamanos)]
    tabla = (100 * t.pivot_table(index="dron_fuera", columns="drones", values="val_aciertos_segmento")
             .div(t.groupby("dron_fuera")["val_n_segmento"].first(), axis=0)).sort_values(max(tamanos))
    tabla.columns = [f"k_{c}" for c in tabla.columns]
    return tabla.reset_index().to_dict("records")


def _serie(ax, filas, x, col, color, etiqueta, marcador, linea="-", banda=False):
    xs = [f[x] for f in filas]
    if banda:
        ax.fill_between(xs, [f[f"{col}_p5"] for f in filas], [f[f"{col}_p95"] for f in filas], color=color, alpha=0.15,
                        linewidth=0)
    ax.plot(xs, [f[col] for f in filas], linea, color=color, marker=marcador, markersize=3, linewidth=1.2, label=etiqueta)


def _rotulo(ax, filas, x, col, formato, abajo=False, indice=-1):
    """Valor de un punto de la serie, con coma decimal y en la tinta del texto."""
    f = filas[indice]
    ax.annotate(formato.format(f[col]).replace(".", ","), (f[x], f[col]), xytext=(0, -9 if abajo else 5),
                textcoords="offset points", fontsize=7, color=TINTA, ha="right" if indice == -1 else "left")


def figura(res, ruta):
    plt = estilo()
    fig, ejes = plt.subplots(3, 2, figsize=(7.16, 6.9), constrained_layout=True)
    (a, b), (c, d), (e, f) = ejes
    dr, pc = res["drones"], "{:.1f} %"

    _serie(a, dr, "drones", "ent_exactitud_captura", NARANJA, "Entrenamiento", "^")
    _serie(a, dr, "drones", "val_exactitud_captura", AZUL, "Dron no visto, por captura (banda P5-P95)", "o", banda=True)
    _serie(a, dr, "drones", "val_exactitud_segmento", AZUL, "Dron no visto, por segmento", "s", "--")
    _rotulo(a, dr, "drones", "ent_exactitud_captura", "{:.0f} %")
    _rotulo(a, dr, "drones", "val_exactitud_captura", pc)
    _rotulo(a, dr, "drones", "val_exactitud_segmento", pc, abajo=True)
    a.set(xlabel="Drones de entrenamiento", ylabel="Exactitud (%)", ylim=(83, 102),
          title="(a) Exactitud según los drones de entrenamiento")

    _serie(b, dr, "drones", "ent_entropia", NARANJA, "Entrenamiento", "^")
    _serie(b, dr, "drones", "val_entropia", AZUL, "Dron no visto (banda P5-P95)", "o", banda=True)
    _rotulo(b, dr, "drones", "ent_entropia", "{:.4f}")
    _rotulo(b, dr, "drones", "val_entropia", "{:.3f}")
    b.set(xlabel="Drones de entrenamiento", ylabel="Entropía cruzada por segmento", yscale="log",
          title="(b) Entropía cruzada según los drones de entrenamiento")

    x = "segmentos_entrenamiento"
    con_error = lambda filas: [{**p, "error": 100 - p["val_exactitud_segmento"]} for p in filas]
    _serie(c, con_error(dr), x, "error", AZUL, "Más drones (todos sus segmentos)", "o")
    _serie(c, con_error(res["segmentos"]), x, "error", AQUA, "Más segmentos por captura (19 drones)", "s", "--")
    _rotulo(c, con_error(dr), x, "error", pc, indice=0)
    _rotulo(c, con_error(res["segmentos"]), x, "error", pc, indice=0)
    _rotulo(c, con_error(dr), x, "error", pc, abajo=True)
    c.set(xlabel="Segmentos de entrenamiento por pliegue", ylabel="Error por segmento, dron no visto (%)", xscale="log",
          yscale="log", ylim=(2.6, 17), title="(c) Más drones sigue bajando el error; más segmentos por captura, no")
    c.set_yticks((3, 4, 6, 8, 10, 13), labels=("3", "4", "6", "8", "10", "13"))
    c.set_xticks((100, 200, 500, 1000, 2000), labels=("100", "200", "500", "1000", "2000"))
    c.minorticks_off()

    peor = res["peor_dron"]
    _serie(d, res["drones_resto"], "drones", "val_exactitud_segmento", AZUL, "Los otros 19 drones", "o")
    _serie(d, res["drones_peor"], "drones", "val_exactitud_segmento", AQUA, peor, "s", "--")
    _rotulo(d, res["drones_resto"], "drones", "val_exactitud_segmento", pc, abajo=True)
    _rotulo(d, res["drones_peor"], "drones", "val_exactitud_segmento", pc)
    d.set(xlabel="Drones de entrenamiento", ylabel="Exactitud por segmento, dron no visto (%)", ylim=(0, 105),
          title="(d) El error restante se concentra en un dron")

    it, parada = res["iteraciones"], res["convergencia"]["iteraciones"]
    _serie(e, it, "iteracion", "ent_entropia", NARANJA, "Entrenamiento", "^")
    _serie(e, it, "iteracion", "val_entropia", AZUL, "Dron no visto", "o")
    e.axvspan(parada["minimo"], parada["maximo"], color=GRIS, alpha=0.15, linewidth=0)
    e.annotate(f"parada por defecto:\n{parada['minimo']} a {parada['maximo']} iteraciones", (parada["maximo"], 1),
               xycoords=("data", "axes fraction"), xytext=(3, -3), textcoords="offset points", fontsize=7, color=TINTA2,
               va="top")
    _rotulo(e, it, "iteracion", "ent_entropia", "{:.4f}")
    _rotulo(e, it, "iteracion", "val_entropia", "{:.3f}")
    _rotulo(e, it, "iteracion", "val_entropia", "{:.3f}", abajo=True, indice=int(np.argmin([p["val_entropia"] for p in it])))
    e.set(xlabel="Iteración de L-BFGS", ylabel="Entropía cruzada por segmento", xscale="log", yscale="log",
          title="(e) Convergencia de la capa softmax (19 drones)")

    rg = res["regularizacion"]
    _serie(f, rg, "C", "ent_entropia", NARANJA, "Entrenamiento", "^")
    _serie(f, rg, "C", "val_entropia", AZUL, "Dron no visto", "o")
    f.axvline(1, color=TINTA2, linewidth=0.7, linestyle=":")
    f.annotate("C = 1 (elegido en 15 de 20 pliegues)", (1, 1), xycoords=("data", "axes fraction"), xytext=(-3, -3),
               textcoords="offset points", fontsize=7, color=TINTA2, ha="right", va="top")
    f.set(xlabel="C (mayor = menos regularización)", ylabel="Entropía cruzada por segmento", xscale="log", yscale="log",
          title="(f) Regularización (19 drones)")

    lugares = ("lower right", "center right", "lower left", "center right", "lower left", "lower left")
    for ax, lugar in zip((a, b, c, d, e, f), lugares):
        limpiar(ax)
        ax.title.set(fontsize=8, ha="left", x=0)
        ax.legend(frameon=False, fontsize=7, loc=lugar)
    for ax in (a, b, d):
        ax.set_xticks((3, 5, 8, 11, 14, 17, 19))
    fig.savefig(ruta)
    plt.close(fig)


def main(argv=None):
    from drffr2.config import cargar_config
    from drffr2.redes_preentrenadas import Datos

    ap = argparse.ArgumentParser(description="Curva de aprendizaje del modelo propuesto")
    ap.add_argument("--config", default="configs/espectrograma_numpy.yaml")
    ap.add_argument("--repeticiones", type=int, default=REPETICIONES)
    ap.add_argument("--figura", action="store_true", help="solo rehace las pendientes y la figura desde los reportes")
    a = ap.parse_args(argv)
    salida = RAIZ / "reports" / "curva_aprendizaje"
    salida.mkdir(parents=True, exist_ok=True)
    if a.figura:
        res = json.loads((salida / "resumen.json").read_text(encoding="utf-8"))
        agregar_pendientes(res, pd.read_csv(salida / "drones.csv"))
        (salida / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        figura(res, salida / "curva_aprendizaje.png")
        return

    cfg = cargar_config(RAIZ / a.config)
    d = Datos(cfg)
    X = np.array(d.X("mobilenet_v3_small", "espectrograma_numpy", "global"))
    origen = RAIZ / cfg["reportes"]
    elegido = pd.read_csv(origen / "elecciones.csv").set_index("unidad_fuera")["hiper"].to_dict()
    modelo_de = d.seg.groupby("unidad")["modelo"].first().to_dict()
    semilla = cfg["semilla"]

    drones = curva_drones(X, d.y, d.unidad, d.archivo, elegido, modelo_de, repeticiones=a.repeticiones, semilla=semilla)
    drones.to_csv(salida / "drones.csv", index=False)
    segmentos = curva_segmentos(X, d.y, d.unidad, d.archivo, elegido, repeticiones=a.repeticiones, semilla=semilla)
    iteraciones = camino_lbfgs(X, d.y, d.unidad, d.archivo, elegido, semilla=semilla)
    regularizacion = curva_regularizacion(X, d.y, d.unidad, d.archivo, elegido, semilla=semilla)

    res = {"repeticiones": a.repeticiones, "drones": resumir(drones, "drones"), "segmentos": resumir(segmentos, "segmentos"),
           "iteraciones": resumir(iteraciones, "iteracion"), "regularizacion": resumir(regularizacion, "C"),
           "ganancias": [ganancia(drones, x, z, u, semilla=semilla) for x, z in CONTRASTES for u in ("captura", "segmento")],
           "por_dron": por_dron(drones),
           "convergencia": verificar_convergencia(X, d.y, d.unidad, d.archivo, elegido, semilla)}
    peor = res["por_dron"][0]["dron_fuera"]
    sin_peor = drones[drones["dron_fuera"] != peor]
    c_alto = curva_drones(X, d.y, d.unidad, d.archivo, {u: 10.0 for u in elegido}, modelo_de, repeticiones=a.repeticiones,
                          semilla=semilla)                                 # mismos subconjuntos, por la semilla
    res |= {"peor_dron": peor, "drones_peor": resumir(drones[drones["dron_fuera"] == peor], "drones"),
            "drones_resto": resumir(sin_peor, "drones"), "drones_C10": resumir(c_alto, "drones"),
            "ganancias_sin_peor": [ganancia(sin_peor, x, z, u, semilla=semilla) for x, z in CONTRASTES
                                   for u in ("captura", "segmento")]}
    agregar_pendientes(res, drones)
    previo = json.loads((origen / "sobreajuste.json").read_text(encoding="utf-8"))["fuera_de_pliegue"]
    final = res["drones"][-1]
    res["reproduce_sobreajuste"] = bool(np.isclose(final["val_exactitud_segmento"], 100 * previo["segmento"])
                                        and np.isclose(final["val_exactitud_captura"], 100 * previo["captura"]))
    (salida / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    figura(res, salida / "curva_aprendizaje.png")
    print("Reproduce sobreajuste.json:", res["reproduce_sobreajuste"])
    print(pd.DataFrame(res["drones"])[["drones", "ent_exactitud_captura", "val_exactitud_captura", "val_exactitud_segmento",
                                       "ent_entropia", "val_entropia"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
