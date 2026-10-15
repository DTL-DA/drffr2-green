"""Auditoría de los resultados (registro previo en configs/auditoria.yaml): las métricas y figuras se fijaron antes de
calcularlas y se reportan todas. Lee solo reportes versionados; no entrena ni elige nada.

  A. Raspberry Pi 4: equivalencia con el portátil, latencia, requisito y sensibilidad, estado de la placa y frontera
     exactitud-costo en las dos máquinas.
  B. Validez del modelo: forest plot de la exactitud en cada condición, matrices de confusión, permutación,
     calibración (ECE, Brier, log-loss) y ROC/precisión-recall uno contra el resto.
  C. Conjunto abierto: ROC de la confianza para separar los modelos conocidos de los no vistos.
  Trazabilidad: cada cifra con su archivo y el commit que lo dejó así.

Uso:  python -m drffr2.auditoria
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from drffr2.config import cargar_config

RAIZ = Path(__file__).resolve().parents[2]
CLASES = ["mavicAir2", "mavicAir2s", "mini4PRO"]
SERIE = ["#2a78d6", "#eb6834", "#1baf7a"]          # paleta categórica validada, en orden fijo
FONDO, TEXTO, TEXTO2, REJILLA, EJE, MARCA = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#898781"


# ---------------------------------------------------------------- métricas (sin datos, con pruebas)

def ece(confianza, acierto, bins=10) -> float:
    """Error de calibración esperado: promedio ponderado de |exactitud - confianza| en bins de igual ancho."""
    confianza, acierto = np.asarray(confianza, float), np.asarray(acierto, float)
    idx = np.minimum((confianza * bins).astype(int), bins - 1)
    return float(sum(np.mean(idx == b) * abs(acierto[idx == b].mean() - confianza[idx == b].mean())
                     for b in range(bins) if np.any(idx == b)))


def brier(P, y) -> float:
    """Brier multiclase: promedio de la suma de (p - indicadora)^2."""
    P = np.asarray(P, float)
    return float(np.mean(np.sum((P - np.eye(P.shape[1])[np.asarray(y)]) ** 2, axis=1)))


def logloss(P, y) -> float:
    P = np.asarray(P, float)
    return float(-np.mean(np.log(np.clip(P[np.arange(len(P)), np.asarray(y)], 1e-12, 1))))


def proba_captura(seg) -> pd.DataFrame:
    """Probabilidades por captura: promedio de las log-probabilidades de sus segmentos, renormalizado."""
    cols = [f"p{i}" for i in range(len(CLASES))]
    lp = seg.assign(**{c: np.log(np.clip(seg[c], 1e-9, 1)) for c in cols})
    cap = lp.groupby("archivo").agg({**{c: "mean" for c in cols}, "real": "first", "unidad": "first"})
    P = np.exp(cap[cols].to_numpy())
    cap[cols] = P / P.sum(axis=1, keepdims=True)
    cap["pred"] = cap[cols].to_numpy().argmax(1)
    return cap.reset_index()


def remuestra_estratificada(grupos, estratos, rng) -> np.ndarray:
    """Índices de un bootstrap por grupo (dron o unidad) dentro de cada estrato (clase), para no perder clases."""
    grupos, estratos = np.asarray(grupos), np.asarray(estratos)
    idx = []
    for e in np.unique(estratos):
        unidades = np.unique(grupos[estratos == e])
        for u in rng.choice(unidades, size=len(unidades), replace=True):
            idx.append(np.flatnonzero(grupos == u))
    return np.concatenate(idx)


def metricas_por_clase(cap, B=1000, semilla=42) -> dict:
    """Recall, precisión y F1 por clase con IC al 95 % por bootstrap por dron, estratificado por clase."""
    from sklearn.metrics import precision_recall_fscore_support

    y, p, g = cap["real"].to_numpy(), cap["pred"].to_numpy(), cap["unidad"].to_numpy()
    etiquetas = list(range(len(CLASES)))
    base = np.array(precision_recall_fscore_support(y, p, labels=etiquetas, zero_division=0)[:3])
    rng = np.random.default_rng(semilla)
    boots = np.array([precision_recall_fscore_support(y[i], p[i], labels=etiquetas, zero_division=0)[:3]
                      for i in (remuestra_estratificada(g, y, rng) for _ in range(B))])
    salida = {}
    for k, nombre in enumerate(("precision", "recall", "f1")):
        for c, clase in enumerate(CLASES):
            lo, hi = np.percentile(boots[:, k, c], [2.5, 97.5])
            salida.setdefault(clase, {})[nombre] = {"valor": round(float(base[k, c]), 3),
                                                    "IC95": [round(float(lo), 3), round(float(hi), 3)]}
    return salida


def auroc_abierto(conf_conocidos, unidades_conocidos, conf_no_vistos, unidades_no_vistos, B=1000, semilla=42) -> dict:
    """AUROC de la confianza máxima para separar conocidos (positivo) de no vistos, con IC por bootstrap por unidad."""
    from sklearn.metrics import roc_auc_score

    conf = np.concatenate([conf_conocidos, conf_no_vistos])
    y = np.r_[np.ones(len(conf_conocidos)), np.zeros(len(conf_no_vistos))]
    g = np.r_[np.asarray(unidades_conocidos, dtype=object), np.asarray(unidades_no_vistos, dtype=object)]
    rng = np.random.default_rng(semilla)
    boots = [roc_auc_score(y[i], conf[i]) for i in (remuestra_estratificada(g, y, rng) for _ in range(B))]
    return {"auroc": float(roc_auc_score(y, conf)),
            "IC95": [round(float(v), 3) for v in np.percentile(boots, [2.5, 97.5])],
            "conocidos": int(len(conf_conocidos)), "no_vistos": int(len(conf_no_vistos))}


def commit_de(ruta) -> str:
    r = subprocess.run(["git", "log", "-1", "--format=%h", "--", str(ruta)], cwd=RAIZ, capture_output=True, text=True)
    return r.stdout.strip() or "sin commit"


# ---------------------------------------------------------------- estilo

def _figura(filas, columnas, ancho, alto):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(filas, columnas, figsize=(ancho, alto), dpi=150, squeeze=False)
    fig.patch.set_facecolor(FONDO)
    for ax in axes.flat:
        ax.set_facecolor(FONDO)
        ax.grid(True, color=REJILLA, linewidth=0.6)
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(EJE)
        ax.tick_params(colors=MARCA, labelsize=8)
        ax.xaxis.label.set_color(TEXTO2)
        ax.yaxis.label.set_color(TEXTO2)
    return fig, axes


def _c(v, d=3) -> str:
    """Número con coma decimal, como en el resto de la tesis."""
    return f"{v:.{d}f}".replace(".", ",")


def _comas(ax, ejes="xy"):
    from matplotlib.ticker import FuncFormatter

    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    if "x" in ejes:
        ax.xaxis.set_major_formatter(f)
    if "y" in ejes:
        ax.yaxis.set_major_formatter(f)


def _titulo(ax, texto):
    ax.set_title(texto, fontsize=9.5, color=TEXTO, loc="left")


def _guardar(fig, salida, nombre):
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(salida / f"{nombre}.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def _leer(cfg, clave):
    ruta = RAIZ / cfg["fuentes"][clave]
    if ruta.suffix == ".json":
        return json.loads(ruta.read_text(encoding="utf-8"))
    return pd.read_csv(ruta)


# ---------------------------------------------------------------- A. Raspberry Pi 4

def a1_equivalencia(cfg, salida, res):
    fig, axes = _figura(1, 2, 9.6, 4.4)
    for ax, (nombre, x86, pi) in zip(axes[0], [("MobileNetV3-Small (desplegado)", "verificacion_x86", "verificacion_pi"),
                                               ("3 rasgos (GOAT v2)", "verificacion_goat3_x86", "verificacion_goat3_pi")]):
        a, b = _leer(cfg, x86).set_index("archivo"), _leer(cfg, pi).set_index("archivo")
        b = b.loc[a.index]
        misma = int((a["predicho"] == b["predicho"]).sum())
        dif = float(np.abs(a["confianza"] - b["confianza"]).max())
        ax.plot([0.3, 1], [0.3, 1], color=EJE, linewidth=1, zorder=1)
        ax.scatter(a["confianza"], b["confianza"], s=36, color=SERIE[0], edgecolor=FONDO, linewidth=1.5, zorder=3)
        ax.set_xlim(0.3, 1.01), ax.set_ylim(0.3, 1.01)
        ax.set_xlabel("Confianza en el portátil (x86)"), ax.set_ylabel("Confianza en la Raspberry Pi 4 (ARM)")
        _comas(ax)
        _titulo(ax, f"{nombre}\nmisma clase en {misma} de {len(a)} capturas\n"
                    f"diferencia máxima de confianza: {format(dif, '.2g').replace('.', ',')}")
        res.setdefault("equivalencia", {})[nombre] = {"misma_clase": f"{misma} de {len(a)}", "max_dif_confianza": dif}
    _guardar(fig, salida, "A1_equivalencia")


def _latencias(cfg):
    from drffr2.costo import medicion_valida

    filas = []
    for f in sorted((RAIZ / cfg["fuentes"]["latencia_pi"]).glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        filas.append({"archivo": f.name, "hilos": r["hilos"], "valida": medicion_valida(r), "segundos": r["segundos"]})
    return filas


def a2_latencia(cfg, salida, res):
    filas = [f for f in _latencias(cfg) if f["valida"]]
    fig, axes = _figura(1, 1, 7.6, 4.2)
    ax = axes[0, 0]
    for k, hilos in enumerate(sorted({f["hilos"] for f in filas})):
        s = np.sort(np.concatenate([f["segundos"] for f in filas if f["hilos"] == hilos]))
        p50, p95 = np.percentile(s, [50, 95])
        ax.step(s, np.arange(1, len(s) + 1) / len(s), where="post", color=SERIE[k], linewidth=2,
                label=f"{hilos} hilo{'s' if hilos > 1 else ''}: p50 {_c(p50)} s, p95 {_c(p95)} s ({len(s)} segmentos)")
        ax.scatter([p95], [0.95], s=40, color=SERIE[k], edgecolor=FONDO, linewidth=1.5, zorder=3)
        res.setdefault("latencia", {})[f"hilos_{hilos}"] = {"segmentos": int(len(s)), "p50_s": float(p50),
                                                            "p95_s": float(p95), "max_s": float(s.max())}
    ax.axhline(0.95, color=EJE, linewidth=1, linestyle="--")
    ax.set_xlabel("Tiempo de una decisión con un segmento de 80 ms (s, sin la lectura del disco)")
    ax.set_ylabel("Fracción de segmentos")
    ax.legend(fontsize=7.5, frameon=False, labelcolor=TEXTO2, loc="lower right")
    _comas(ax)
    _titulo(ax, "Latencia por segmento en la Raspberry Pi 4 (corridas válidas juntas)")
    _guardar(fig, salida, "A2_latencia")


def a3_requisito(cfg, salida, res):
    from drffr2.costo import evaluar_requisito

    req = _leer(cfg, "requisito")
    filas = pd.DataFrame(req["filas"])
    p95 = req["p95_segmento_s_por_hilos"][str(req["hilos_despliegue"])]
    fig, axes = _figura(1, 3, 13.2, 4.0)
    x = np.arange(len(filas))
    elegido = filas["segmentos"] == req["unidad_decision_segmentos"]
    a = axes[0, 0]
    a.bar(x, filas["latencia_s"], color=[SERIE[0] if e else EJE for e in elegido], width=0.6)
    a.axhline(req["latencia_max_s"], color=SERIE[1], linewidth=2)
    a.text(-0.45, req["latencia_max_s"], f"requisito {_c(req['latencia_max_s'], 2)} s (p95)", color=TEXTO2,
           fontsize=7.5, ha="left", va="bottom")
    for i, v in zip(x, filas["latencia_s"]):
        a.text(i, v, f"{_c(v, 2)} s", ha="center", va="bottom", fontsize=7.5, color=TEXTO2)
    _comas(a, "y")
    a.set_xticks(x, [f"{n}" for n in filas["segmentos"]]), a.set_xlabel("Segmentos de 80 ms por decisión")
    a.set_ylabel("L(N) = N x (0,08 s + p95)  (s)")
    _titulo(a, f"Latencia por decisión (p95 por segmento {_c(p95)} s)")
    b = axes[0, 1]
    b.plot(x, 100 * filas["exactitud"], color=SERIE[0], linewidth=2, marker="o", markersize=6)
    for i, v in zip(x, filas["exactitud"]):
        b.text(i, 100 * v + 0.15, f"{_c(100 * v, 1)} %", ha="center", va="bottom", fontsize=7.5, color=TEXTO2)
    b.set_xticks(x, [f"{n}" for n in filas["segmentos"]]), b.set_xlabel("Segmentos de 80 ms por decisión")
    b.set_ylabel("Exactitud con drones no vistos (%)"), b.set_ylim(95.5, 99)
    _comas(b, "y")
    _titulo(b, "Exactitud de la validación anidada (x86)")
    g = cfg["sensibilidad_grilla"]
    curva = filas["segmentos"].tolist()
    M = np.array([[evaluar_requisito(p95, curva, 0.08, t / F)["unidad_decision_segmentos"] or 0
                   for F in g["factor_seguridad"]] for t in g["t_reaccion_s"]])
    c = axes[0, 2]
    c.grid(False)
    c.imshow(np.log2(np.maximum(M, 1)), cmap="Blues", vmin=-1, vmax=5, aspect="auto")
    for i, t in enumerate(g["t_reaccion_s"]):
        for j, F in enumerate(g["factor_seguridad"]):
            n = M[i, j]
            limite = f"{t / F:.2f}".rstrip("0").rstrip(".").replace(".", ",")
            c.text(j, i, f"N = {n}\n{limite} s" if n else f"ninguno\n{limite} s", ha="center", va="center",
                   fontsize=8, color=TEXTO if n < 8 else FONDO)
            if t == 13.5 and F == 2:                   # el escenario registrado
                from matplotlib.patches import Rectangle

                c.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, edgecolor=SERIE[1],
                                      linewidth=2))
    c.set_xticks(range(len(g["factor_seguridad"])), [str(F).replace(".", ",") for F in g["factor_seguridad"]])
    c.set_yticks(range(len(g["t_reaccion_s"])), [str(t).replace(".", ",") for t in g["t_reaccion_s"]])
    c.set_xlabel("Factor de seguridad F"), c.set_ylabel("Tiempo de reacción T_reac (s)")
    _titulo(c, "Sensibilidad: N elegida y límite T_reac / F\n(recuadro: el escenario registrado)")
    res["requisito"] = {"p95_segmento_s": p95, "unidad_decision": req["unidad_decision_segmentos"],
                        "cumple": req["cumple"], "sensibilidad": {f"T{t}_F{F}": int(M[i, j]) for i, t in
                                                                 enumerate(g["t_reaccion_s"]) for j, F in
                                                                 enumerate(g["factor_seguridad"])}}
    _guardar(fig, salida, "A3_requisito")


def a4_placa(cfg, salida, res):
    base = RAIZ / cfg["fuentes"]["mediciones_pi"]
    fig, axes = _figura(1, 1, 8.4, 4.0)
    ax = axes[0, 0]
    maximo, n = 0.0, 0
    for k, carpeta in enumerate(sorted(p for p in base.iterdir() if p.is_dir())):
        corrida = int(re.sub(r"\D", "", carpeta.name))
        latencia = sorted((RAIZ / cfg["fuentes"]["latencia_pi"]).glob(f"corrida{corrida}_*.json"))
        for j, f in enumerate(latencia + sorted(carpeta.glob("*.json"))):
            r = json.loads(f.read_text(encoding="utf-8"))
            t0, t1 = r["placa_antes"]["temperatura_c"], r["placa_despues"]["temperatura_c"]
            ax.plot([n, n], [t0, t1], color=SERIE[k % 3], linewidth=2)
            ax.scatter([n], [t1], s=24, color=SERIE[k % 3], zorder=3,
                       label=f"corrida {corrida}" if j == 0 else None)
            maximo, n = max(maximo, t0, t1), n + 1
        n += 1
    ax.axhline(80, color=SERIE[1], linewidth=1.5, linestyle="--")
    ax.text(0, 79, "límite de validez 80 °C", fontsize=7.5, color=TEXTO2, va="top")
    logs = sorted((RAIZ / cfg["fuentes"]["logs_pi"]).glob("corrida*.log"))
    estados = [m for f in logs for m in re.findall(r"throttled=(0x[0-9a-fA-F]+)", f.read_text(encoding="utf-8"))]
    ax.set_xticks([]), ax.set_ylabel("Temperatura de la CPU (°C)"), ax.set_ylim(40, 85)
    ax.legend(fontsize=7.5, frameon=False, labelcolor=TEXTO2, loc="lower right")
    _titulo(ax, f"Estado de la placa en cada medición (antes y después); get_throttled en los logs: "
                f"{', '.join(sorted(set(estados)))} en {len(estados)} lecturas")
    res["placa"] = {"temperatura_max_c": maximo, "lecturas_get_throttled": len(estados),
                    "valores_get_throttled": sorted(set(estados))}
    _guardar(fig, salida, "A4_placa")


def a5_frontera(cfg, salida, res):
    x86, pi = _leer(cfg, "costo_x86"), _leer(cfg, "costo_pi")
    sel = lambda t: t[(t["hilos"] == 1) & (t["unidad_decision"] == "captura")].set_index("modelo")
    x86, pi = sel(x86), sel(pi)
    comunes = [m for m in pi.index if m in x86.index and pd.notna(pi.loc[m, "exactitud"])]
    fig, axes = _figura(1, 1, 8.6, 4.8)
    ax = axes[0, 0]
    for k, m in enumerate(comunes):
        y = 100 * pi.loc[m, "exactitud"]
        ax.plot([x86.loc[m, "cpu_ms_decision"], pi.loc[m, "cpu_ms_decision"]], [y, y], color=EJE, linewidth=1)
        ax.scatter(x86.loc[m, "cpu_ms_decision"], y, s=50, color=SERIE[0], edgecolor=FONDO, linewidth=1.5, zorder=3,
                   label="Portátil i5-1235U" if k == 0 else None)
        ax.scatter(pi.loc[m, "cpu_ms_decision"], y, s=50, color=SERIE[1], marker="s", edgecolor=FONDO,
                   linewidth=1.5, zorder=3, label="Raspberry Pi 4 (Cortex-A72)" if k == 0 else None)
        ax.annotate(pi.loc[m, "nombre"], (pi.loc[m, "cpu_ms_decision"], y), xytext=(8, -3),
                    textcoords="offset points", fontsize=7.5, color=TEXTO2)
    ax.set_xscale("log")
    ax.set_xlabel("Tiempo de CPU por decisión con la captura completa (ms, 1 hilo; escala logarítmica)")
    ax.set_ylabel("Exactitud con drones no vistos (%)")
    ax.legend(fontsize=7.5, frameon=False, labelcolor=TEXTO2, loc="upper left")
    ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] * 4)
    _comas(ax, "y")
    _titulo(ax, "Frontera exactitud-costo en las dos máquinas")
    res["frontera"] = {m: {"cpu_ms_x86": float(x86.loc[m, "cpu_ms_decision"]),
                           "cpu_ms_pi": float(pi.loc[m, "cpu_ms_decision"]),
                           "veces_mas_lento_pi": float(pi.loc[m, "cpu_ms_decision"] / x86.loc[m, "cpu_ms_decision"]),
                           "veces_menos_cpu_que_vgg16_pi": float(pi.loc[m, "veces_menos_cpu_que_vgg16"])}
                       for m in comunes}
    _guardar(fig, salida, "A5_frontera")


# ---------------------------------------------------------------- B. validez del modelo

def _anidada(cfg, clave):
    seg = _leer(cfg, clave)
    return seg[seg["modelo_eval"] == "procedimiento"]


def b1_forest(cfg, salida, res):
    from drffr2.generalizacion import wilson

    filas = []
    for clave, etiqueta in (("resumen_100mhz", "Validación anidada, 100 MHz (113 capturas, 20 drones)"),
                            ("resumen_50mhz", "Validación anidada, 50 MHz simulado (113 capturas, 20 drones)")):
        if (RAIZ / cfg["fuentes"][clave]).exists():
            m = _leer(cfg, clave)["modelos"]["procedimiento"]
            filas.append((etiqueta, m["accuracy"], *m["accuracy_IC95"], "bootstrap por dron"))
    v = _leer(cfg, "verificacion_pi")
    k = int((v["real"] == v["predicho"]).sum())
    filas.append((f"Raspberry Pi 4, capturas de prueba ({len(v)}, 6 drones)", k / len(v), *wilson(k, len(v)), "Wilson"))
    gen = _leer(cfg, "generalizacion")
    nombres = {"dataset1": "dataset1: 26 estados de vuelo", "dataset4": "dataset4: doble frecuencia",
               "dataset6": "dataset6: 2,437 GHz con Wi-Fi"}
    for conjunto, g in gen.groupby("conjunto", sort=False):
        k = int((g["real"] == g["pred"]).sum())
        filas.append((f"{nombres[conjunto.split('-')[0]]} ({len(g)} capturas)", k / len(g), *wilson(k, len(g)),
                      "Wilson"))
    fig, axes = _figura(1, 1, 9.0, 0.55 * len(filas) + 1.6)
    ax = axes[0, 0]
    y = np.arange(len(filas))[::-1]
    for yi, (etiqueta, acc, lo, hi, metodo) in zip(y, filas):
        ax.plot([lo, hi], [yi, yi], color=SERIE[0], linewidth=2, clip_on=False)
        ax.scatter([acc], [yi], s=46, color=SERIE[0], edgecolor=FONDO, linewidth=1.5, zorder=3, clip_on=False)
        ax.text(1.025, yi, f"{_c(acc)} ({_c(lo)} a {_c(hi)})", va="center", fontsize=7.5, color=TEXTO2)
    for v_, txt in ((cfg["bandas"]["sin_perdida"], "0,935"), (cfg["bandas"]["con_perdida"], "0,80"),
                    (1 / 3, "azar (1/3)")):
        ax.axvline(v_, color=EJE, linewidth=1, linestyle="--")
        ax.text(v_, -0.85, txt, fontsize=7, color=MARCA, ha="center", va="center")
    ax.set_ylim(-1.1, len(filas) - 0.5)
    ax.set_yticks(y, [f[0] for f in filas], fontsize=8, color=TEXTO2)
    ax.set_xlim(0.25, 1.0), ax.set_xlabel("Exactitud por captura (IC 95 %)")
    _comas(ax, "x")
    _titulo(ax, "Modelo desplegado en cada condición evaluada")
    res["forest"] = [{"condicion": f[0], "exactitud": f[1], "IC95": [f[2], f[3]], "metodo_IC": f[4]} for f in filas]
    _guardar(fig, salida, "B1_forest")


def _matriz(ax, real, pred, titulo):
    from sklearn.metrics import confusion_matrix

    M = confusion_matrix(real, pred, labels=range(len(CLASES)))
    R = M / np.maximum(M.sum(axis=1, keepdims=True), 1)
    ax.grid(False)
    ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASES)):
        for j in range(len(CLASES)):
            ax.text(j, i, f"{M[i, j]}\n{100 * R[i, j]:.0f} %", ha="center", va="center", fontsize=7.5,
                    color=FONDO if R[i, j] > 0.6 else TEXTO)
    ax.set_xticks(range(len(CLASES)), CLASES, fontsize=7), ax.set_yticks(range(len(CLASES)), CLASES, fontsize=7)
    ax.set_xlabel("Predicho"), ax.set_ylabel("Real")
    _titulo(ax, titulo)
    return M.tolist()


def b2_confusion(cfg, salida, res):
    seg = _anidada(cfg, "anidada_100mhz")
    cap = proba_captura(seg)
    v = _leer(cfg, "verificacion_pi")
    gen = _leer(cfg, "generalizacion")
    paneles = [(cap["real"], cap["pred"], "Anidada, por captura (113)"),
               (seg["real"], seg[["p0", "p1", "p2"]].to_numpy().argmax(1), "Anidada, por segmento (1 921)"),
               (v["real"].map(CLASES.index), v["predicho"].map(CLASES.index), "Raspberry Pi 4, prueba (42)")]
    for conjunto, g in gen.groupby("conjunto", sort=False):
        paneles.append((g["real"], g["pred"], f"{conjunto.split('-')[0]} ({len(g)})"))
    fig, axes = _figura(2, 3, 11.4, 7.2)
    res["confusion"] = {t: _matriz(ax, r, p, t) for ax, (r, p, t) in zip(axes.flat, paneles)}
    res["por_clase_anidada"] = metricas_por_clase(cap, cfg["bootstrap"], cfg["semilla"])
    _guardar(fig, salida, "B2_confusion")


def b3_permutacion(cfg, salida, res):
    filas = []
    for clave, etiqueta in (("resumen_100mhz", "100 MHz"), ("resumen_50mhz", "50 MHz simulado")):
        if (RAIZ / cfg["fuentes"][clave]).exists():
            r = _leer(cfg, clave)
            filas.append((etiqueta, r["modelos"]["procedimiento"]["accuracy"], r["permutacion"]))
    fig, axes = _figura(1, 1, 8.2, 1.2 * len(filas) + 1.4)
    ax = axes[0, 0]
    for yi, (etiqueta, obs, perm) in zip(range(len(filas))[::-1], filas):
        lo, hi = perm["accuracy_rango"]
        ax.plot([lo, hi], [yi, yi], color=MARCA, linewidth=6, solid_capstyle="round", alpha=0.5)
        ax.scatter([perm["accuracy_media"]], [yi], s=40, color=MARCA, zorder=3,
                   label="etiquetas barajadas entre drones (media y rango)" if yi == len(filas) - 1 else None)
        ax.scatter([obs], [yi], s=60, color=SERIE[0], edgecolor=FONDO, linewidth=1.5, zorder=4,
                   label="observada" if yi == len(filas) - 1 else None)
        ax.text(obs, yi + 0.18, _c(obs), ha="center", fontsize=7.5, color=TEXTO2)
        ax.text(perm["accuracy_media"], yi + 0.18, f"{_c(perm['accuracy_media'])} ({perm['permutaciones']} perm.)",
                ha="center", fontsize=7.5, color=TEXTO2)
    ax.axvline(1 / 3, color=EJE, linewidth=1, linestyle="--")
    ax.set_yticks(range(len(filas))[::-1], [f[0] for f in filas], fontsize=8, color=TEXTO2)
    ax.set_xlim(0, 1.05), ax.set_ylim(-0.6, len(filas) - 0.2), ax.set_xlabel("Exactitud por captura")
    ax.legend(fontsize=7.5, frameon=False, labelcolor=TEXTO2, loc="lower right")
    _comas(ax, "x")
    _titulo(ax, "Prueba de permutación: el modelo cae al azar (1/3, línea) sin la etiqueta real")
    res["permutacion"] = {f[0]: {"observada": f[1], **f[2]} for f in filas}
    _guardar(fig, salida, "B3_permutacion")


def b4_calibracion(cfg, salida, res):
    seg = _anidada(cfg, "anidada_100mhz")
    cap = proba_captura(seg)
    fig, axes = _figura(1, 2, 9.6, 4.4)
    res["calibracion"] = {}
    for ax, (nombre, df) in zip(axes[0], (("por segmento", seg), ("por captura", cap))):
        P = df[["p0", "p1", "p2"]].to_numpy()
        y = df["real"].to_numpy()
        conf, acierto = P.max(1), (P.argmax(1) == y)
        bins = np.minimum((conf * 10).astype(int), 9)
        xs, ys, ns = [], [], []
        for b in range(10):
            if np.any(bins == b):
                xs.append(conf[bins == b].mean()), ys.append(acierto[bins == b].mean()), ns.append(int(np.sum(bins == b)))
        ax.plot([0, 1], [0, 1], color=EJE, linewidth=1)
        ax.plot(xs, ys, color=SERIE[0], linewidth=2, marker="o", markersize=5)
        for x_, y_, n_ in zip(xs, ys, ns):
            ax.text(x_, y_ - 0.05, str(n_), fontsize=6.5, color=MARCA, ha="center", va="top")
        m = {"ece": ece(conf, acierto), "brier": brier(P, y), "log_loss": logloss(P, y), "n": int(len(y))}
        res["calibracion"][nombre] = m
        ax.set_xlim(0.3, 1.02), ax.set_ylim(0.3, 1.02)
        ax.set_xlabel("Confianza media del bin"), ax.set_ylabel("Exactitud del bin")
        _comas(ax)
        _titulo(ax, f"Calibración {nombre} (fuera de pliegue)\nECE {_c(m['ece'])} | Brier {_c(m['brier'])} | "
                    f"log-loss {_c(m['log_loss'])}")
    _guardar(fig, salida, "B4_calibracion")


def b5_roc_pr(cfg, salida, res):
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    seg = _anidada(cfg, "anidada_100mhz")
    P, y = seg[["p0", "p1", "p2"]].to_numpy(), seg["real"].to_numpy()
    fig, axes = _figura(1, 2, 9.6, 4.4)
    res["roc_pr"] = {"auc_macro": float(roc_auc_score(y, P, multi_class="ovr", average="macro")), "por_clase": {}}
    for c, clase in enumerate(CLASES):
        fpr, tpr, _ = roc_curve(y == c, P[:, c])
        pr, rc, _ = precision_recall_curve(y == c, P[:, c])
        a, ap = auc(fpr, tpr), average_precision_score(y == c, P[:, c])
        axes[0, 0].plot(fpr, tpr, color=SERIE[c], linewidth=2, label=f"{clase}: AUC {_c(a, 4)}")
        axes[0, 1].plot(rc, pr, color=SERIE[c], linewidth=2, label=f"{clase}: AP {_c(ap, 4)}")
        res["roc_pr"]["por_clase"][clase] = {"auc": float(a), "ap": float(ap)}
    axes[0, 0].plot([0, 1], [0, 1], color=EJE, linewidth=1, linestyle="--")
    axes[0, 0].set_xlabel("Tasa de falsos positivos"), axes[0, 0].set_ylabel("Recall (tasa de verdaderos positivos)")
    axes[0, 1].set_xlabel("Recall"), axes[0, 1].set_ylabel("Precisión")
    for ax in axes[0]:
        _comas(ax)
        ax.legend(fontsize=7.5, frameon=False, labelcolor=TEXTO2, loc="lower right" if ax is axes[0, 0] else "lower left")
    _titulo(axes[0, 0], f"ROC uno contra el resto, por segmento (AUC macro {_c(res['roc_pr']['auc_macro'], 4)})")
    _titulo(axes[0, 1], "Precisión-recall uno contra el resto, por segmento")
    _guardar(fig, salida, "B5_roc_pr")


# ---------------------------------------------------------------- C. conjunto abierto

def c1_abierto(cfg, salida, res):
    from sklearn.metrics import roc_curve

    if not (RAIZ / cfg["fuentes"]["no_vistos"]).exists():
        res["abierto"] = "sin datos de modelos no vistos"
        return
    con, nv = _leer(cfg, "verificacion_x86"), _leer(cfg, "no_vistos")
    r = auroc_abierto(con["confianza"], con["unidad"], nv["confianza"], nv["unidad"], cfg["bootstrap"], cfg["semilla"])
    fig, axes = _figura(1, 2, 9.6, 4.4)
    y = np.r_[np.ones(len(con)), np.zeros(len(nv))]
    fpr, tpr, _ = roc_curve(y, np.r_[con["confianza"], nv["confianza"]])
    axes[0, 0].plot(fpr, tpr, color=SERIE[0], linewidth=2)
    axes[0, 0].plot([0, 1], [0, 1], color=EJE, linewidth=1, linestyle="--")
    axes[0, 0].set_xlabel("Fracción de no vistos aceptados como conocidos")
    axes[0, 0].set_ylabel("Fracción de conocidos aceptados")
    _comas(axes[0, 0])
    _titulo(axes[0, 0], f"Conocidos frente a no vistos con la confianza\nAUROC {_c(r['auroc'])} "
                        f"(IC 95 % {_c(r['IC95'][0])} a {_c(r['IC95'][1])}, bootstrap por unidad)")
    ax = axes[0, 1]
    bins = np.linspace(0.3, 1, 15)
    ax.hist(con["confianza"], bins=bins, histtype="step", color=SERIE[0], linewidth=2,
            label=f"conocidos ({len(con)} capturas de prueba)")
    ax.hist(nv["confianza"], bins=bins, histtype="step", color=SERIE[1], linewidth=2,
            label=f"no vistos ({len(nv)} capturas)")
    _comas(ax, "x")
    ax.set_xlabel("Confianza del modelo desplegado"), ax.set_ylabel("Capturas")
    ax.legend(fontsize=7.5, frameon=False, labelcolor=TEXTO2, loc="upper left")
    _titulo(ax, "Distribución de la confianza")
    res["abierto"] = r
    _guardar(fig, salida, "C1_abierto")


# ---------------------------------------------------------------- trazabilidad

def trazabilidad(cfg, res) -> pd.DataFrame:
    f = cfg["fuentes"]
    filas = [("Exactitud anidada por captura, 100 MHz", res["forest"][0]["exactitud"], f["resumen_100mhz"]),
             ("Misma clase en la Pi que en x86 (desplegado)", res["equivalencia"]["MobileNetV3-Small (desplegado)"]
              ["misma_clase"], f["verificacion_pi"]),
             ("Misma clase en la Pi que en x86 (3 rasgos)", res["equivalencia"]["3 rasgos (GOAT v2)"]["misma_clase"],
              f["verificacion_goat3_pi"]),
             ("p95 por segmento en la Pi (s)", res["requisito"]["p95_segmento_s"], f["requisito"]),
             ("Unidad de decisión (segmentos)", res["requisito"]["unidad_decision"], f["requisito"]),
             ("Temperatura máxima en la Pi (°C)", res["placa"]["temperatura_max_c"], f["mediciones_pi"]),
             ("ECE por captura", res["calibracion"]["por captura"]["ece"], f["anidada_100mhz"]),
             ("AUC macro por segmento", res["roc_pr"]["auc_macro"], f["anidada_100mhz"])]
    for p in res["permutacion"].values():
        filas.append(("Exactitud con etiquetas barajadas (media)", p["accuracy_media"], f["resumen_100mhz"]))
        break
    for fila in res["forest"][1:]:
        fuente = f["resumen_50mhz"] if "50 MHz" in fila["condicion"] else (
            f["verificacion_pi"] if "Raspberry" in fila["condicion"] else f["generalizacion"])
        filas.append((f"Exactitud: {fila['condicion']}", fila["exactitud"], fuente))
    for m, v in res["frontera"].items():
        filas.append((f"Veces menos CPU que la VGG16 en la Pi: {m}", v["veces_menos_cpu_que_vgg16_pi"], f["costo_pi"]))
    if isinstance(res.get("abierto"), dict):
        filas.append(("AUROC conocidos frente a no vistos", res["abierto"]["auroc"], f["no_vistos"]))
    return pd.DataFrame([{"afirmacion": a, "valor": v, "archivo": ar, "commit": commit_de(RAIZ / ar)}
                         for a, v, ar in filas])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Auditoría de los resultados (registro previo)")
    ap.add_argument("--config", default="configs/auditoria.yaml")
    cfg = cargar_config(RAIZ / ap.parse_args(argv).config)
    salida = RAIZ / cfg["reportes"]
    salida.mkdir(parents=True, exist_ok=True)
    res = {}
    for paso in (a1_equivalencia, a2_latencia, a3_requisito, a4_placa, a5_frontera, b1_forest, b2_confusion,
                 b3_permutacion, b4_calibracion, b5_roc_pr, c1_abierto):
        paso(cfg, salida, res)
        print(f"{paso.__name__}: listo", flush=True)
    trazabilidad(cfg, res).to_csv(RAIZ / cfg["trazabilidad"], index=False)
    (salida / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
