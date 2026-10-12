"""EDA del protocolo B (Entregable 1, ruta A con entidades repetidas): calidad de datos, tamaño efectivo y atípicos.

Todo lo que podría guiar una decisión se calcula solo con las 14 unidades de entrenamiento; los conteos y la
calidad de los archivos se revisan en las 113 capturas porque no usan la variable objetivo.

Uso:  python -m drffr2.eda calidad      # encabezados de los .mat y rasgos de la caché de GOAT con exactitud y costo
      python -m drffr2.eda atipicos     # Mahalanobis robusta e Isolation Forest sobre los 14 rasgos de N0
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from drffr2 import goat_green as gg
from drffr2 import rasgos
from drffr2.config import cargar_config, dir_datos

RAIZ = Path(__file__).resolve().parents[2]
NOMBRES_N0 = gg.TIEMPO + rasgos.NOMBRES_ESPECTRALES

# Rangos posibles de cada rasgo (por construcción); un valor fuera de ellos indica un error de cálculo o de datos
RANGOS = {"snr_dB": (10, np.inf), "papr_dB": (0, np.inf), "curtosis_amplitud": (-2, np.inf), "C20": (0, 1),
          "C40": (0, np.inf), "C41": (0, np.inf), "C60": (0, np.inf), "C63": (0, np.inf),
          "centroide_MHz": (-50, 50), "ancho_banda_99_MHz": (0, 100), "planitud": (0, 1), "entropia_espectral": (0, 1)}


def _texto(d):
    return "".join(map(chr, np.asarray(d).ravel()))


def encabezado(ruta) -> dict:
    with h5py.File(ruta, "r") as f:
        return {"Fs": float(f["Fs"][0, 0]), "frecuencia_central": float(f["CenterFrequence"][0, 0]),
                "muestras_I": int(f["RF0_I"].shape[0]), "muestras_Q": int(f["RF0_Q"].shape[0]),
                "tipo_I": str(f["RF0_I"].dtype), "estado": _texto(f["State"]), "canal": f"c{int(f['C'][0, 0])}",
                "receptor": _texto(f["U"]), "distancia": _texto(f["D"]), "altura": _texto(f["Height"]),
                "fecha": _texto(f["TD"])}


def calidad(cfg) -> dict:
    manifiesto = pd.read_csv(RAIZ / cfg["datos"]["particion"])
    raiz = dir_datos() / cfg["datos"]["subconjunto"]
    enc = pd.DataFrame([{"archivo": a, **encabezado(raiz / a)} for a in manifiesto["archivo"]])
    enc = enc.merge(manifiesto, on="archivo", suffixes=("", "_nombre"))
    problemas = {
        "Fs_distinta_de_100_MS/s": int((enc["Fs"] != 1e8).sum()),
        "frecuencia_central_distinta_de_5,745_GHz": int((enc["frecuencia_central"] != 5.745e9).sum()),
        "I_y_Q_de_distinto_largo": int((enc["muestras_I"] != enc["muestras_Q"]).sum()),
        "estado_distinto_de_hover": int((enc["estado"] != "hover").sum()),
        "canal_distinto_del_nombre": int((enc["canal"] != enc["canal_nombre"]).sum()),
        "receptor_distinto_del_nombre": int((enc["receptor"] != enc["u"]).sum()),
    }
    salida = RAIZ / "reports" / "eda"
    salida.mkdir(parents=True, exist_ok=True)
    enc.to_csv(salida / "encabezados.csv", index=False)

    cache, meta = gg.cargar_cache(cfg)
    rasgos_q = {}
    for L in cfg["extraccion"]["longitudes"]:
        c, m = cache[L], meta[L]
        X = pd.DataFrame(np.column_stack([c["tiempo"], c["esp128"]]), columns=NOMBRES_N0)
        fuera = {n: int(((X[n] < lo) | (X[n] > hi)).sum()) for n, (lo, hi) in RANGOS.items()}
        por_captura = m.groupby("archivo").size().reindex(manifiesto["archivo"], fill_value=0)
        rasgos_q[L] = {"ventanas": int(len(X)), "no_finitos": int((~np.isfinite(X.to_numpy())).sum()),
                       "filas_duplicadas": int(X.duplicated().sum()), "fuera_de_rango": fuera,
                       "capturas_con_menos_de_200_ventanas": por_captura[por_captura < 200].to_dict()}
    m = meta[16384]
    tam = {"capturas": int(len(manifiesto)), "unidades": int(manifiesto["unidad"].nunique()),
           "capturas_por_unidad": manifiesto.groupby("unidad").size().describe()[["min", "50%", "max"]].to_dict(),
           "ventanas_por_particion_y_modelo": m.groupby(["particion", "modelo"]).size().unstack().to_dict(),
           "unidades_por_particion_y_modelo": manifiesto.groupby(["particion", "modelo"])["unidad"].nunique()
                                                        .unstack().to_dict(),
           "n_entrenamiento_sobre_p_N0": float((m["particion"] == "entrenamiento").sum() / len(NOMBRES_N0))}
    resumen = {"archivos": problemas, "valores_de_encabezado": {
                   c: sorted(enc[c].astype(str).unique().tolist()) for c in ("Fs", "frecuencia_central", "muestras_I",
                                                                             "tipo_I", "estado", "distancia", "altura")},
               "rasgos": rasgos_q, "tamano_efectivo": tam}
    (salida / "calidad.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str),
                                         encoding="utf-8")
    return resumen


def atipicos(cfg) -> pd.DataFrame:
    """Ventanas atípicas multivariadas en entrenamiento (14 rasgos de N0, 16 384 muestras) y su reparto por captura."""
    from scipy.stats import chi2
    from sklearn.covariance import MinCovDet
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import RobustScaler

    cache, meta = gg.cargar_cache(cfg)
    m = meta[16384]
    ent = (m["particion"] == "entrenamiento").to_numpy()
    X = RobustScaler().fit_transform(gg.matriz(cache, gg.CONFIG_N0)[ent])
    mcd = MinCovDet(random_state=cfg["semilla"]).fit(X)
    maha = mcd.mahalanobis(X) > chi2.ppf(0.999, X.shape[1])
    iso = IsolationForest(random_state=cfg["semilla"]).fit_predict(X) == -1
    d = m.loc[ent, ["archivo", "unidad", "modelo"]].assign(mahalanobis=maha, isolation_forest=iso, ambos=maha & iso)
    por_captura = d.groupby(["archivo", "unidad", "modelo"])[["mahalanobis", "isolation_forest", "ambos"]].mean()
    por_captura = (100 * por_captura).round(1).reset_index().sort_values("ambos", ascending=False)
    salida = RAIZ / "reports" / "eda"
    salida.mkdir(parents=True, exist_ok=True)
    por_captura.to_csv(salida / "atipicos_por_captura.csv", index=False)
    resumen = {"ventanas_entrenamiento": int(ent.sum()),
               "porcentaje_global": {c: float(100 * d[c].mean()) for c in ("mahalanobis", "isolation_forest", "ambos")},
               "por_unidad_ambos_%": (100 * d.groupby("unidad")["ambos"].mean()).round(1).to_dict(),
               "por_modelo_ambos_%": (100 * d.groupby("modelo")["ambos"].mean()).round(1).to_dict(),
               "umbral_mahalanobis": "chi2 al 99,9 % con 14 grados de libertad (covarianza robusta MCD)"}
    (salida / "atipicos.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return por_captura


def main(argv=None):
    ap = argparse.ArgumentParser(description="EDA del protocolo B: calidad de datos y atípicos")
    ap.add_argument("paso", choices=["calidad", "atipicos"])
    ap.add_argument("--config", default="configs/goat_green.yaml")
    a = ap.parse_args(argv)
    cfg = cargar_config(RAIZ / a.config)
    if a.paso == "calidad":
        print(json.dumps(calidad(cfg), indent=2, ensure_ascii=False, default=str))
    else:
        print(atipicos(cfg).head(10).to_string())


if __name__ == "__main__":
    main()
