"""Detección dron / no dron, versión 2: las dos grabaciones sin dron cruzadas, ambas bandas y normalización tipo CFAR.

La v1 no pasó las sondas de atajos: con una sola grabación sin dron, N2 aprendió "esta grabación" y marcaba como dron
el ruido puro. La v2:
  - usa drones de las dos bandas (dataset6 a 2,4 GHz y dataset1 a 5,745 GHz), con la misma partición por unidad;
  - entrena con UNA grabación real sin dron y mide las falsas alarmas en la OTRA, que el modelo nunca vio (2 pliegues);
  - resta a cada espectrograma el fondo por frecuencia (percentil bajo en el tiempo dentro de su grupo: tramo,
    archivo o bloque de 100 ms), como haría el equipo con su propio fondo, para quitar la firma del receptor;
  - agrega negativos sintéticos difíciles (ruido coloreado, Wi-Fi 802.11, tonos) solo en entrenamiento y validación;
  - fija el umbral con la validación real, mira la prueba una sola vez y aplica criterios de aceptación declarados
    antes de correr (configs/deteccion_v2.yaml).
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from drffr2 import deteccion_sondas as ds
from drffr2 import n2
from drffr2.config import cargar_config, dir_cache, dir_datos
from drffr2.deteccion_eval import agregar, umbral_por_falsas_alarmas
from drffr2.espectrogramas import espectrograma_bloques

MUESTRAS_CORTE = 100_000


# ----------------------------------------------------------------------------------------------- normalización CFAR
def fondo(S, percentil):
    """Fondo por frecuencia (F,) de un grupo de espectrogramas (n, F, T) en dB: percentil en el tiempo y los cortes."""
    S = np.asarray(S, dtype=np.float32)
    return np.percentile(S.transpose(1, 0, 2).reshape(S.shape[1], -1), percentil, axis=1)


def cfar_por_grupos(S, grupos, percentil, rango):
    """Resta a cada espectrograma el fondo de su grupo y recorta el exceso al `rango` (dB). Devuelve float16."""
    S = np.asarray(S)
    salida = np.empty(S.shape, dtype=np.float16)
    grupos = np.asarray(grupos)
    for g in pd.unique(grupos):
        idx = np.flatnonzero(grupos == g)
        exceso = S[idx].astype(np.float32) - fondo(S[idx], percentil)[None, :, None]
        salida[idx] = np.clip(exceso, *rango)
    return salida


def bloques_de(n, tam, desde=0):
    """Etiqueta de grupo para n cortes consecutivos en bloques de `tam`; el resto final se une al último bloque."""
    g = np.arange(n) // tam
    if n % tam and n > tam:
        g[g == g.max()] = g.max() - 1
    return [f"b{desde + k}" for k in g]


# ------------------------------------------------------------------------------------------------ fuentes de datos
def espectrogramas_grabacion(ruta, n_cortes, tam_bloque, nfft):
    """Espectrogramas de los primeros `n_cortes` cortes de 1 ms de una grabación, leyendo corte por corte."""
    with h5py.File(ruta, "r") as f:
        n = min(n_cortes, f["RF0_I"].shape[0] // MUESTRAS_CORTE)
        salida = np.empty((n, nfft, MUESTRAS_CORTE // tam_bloque), dtype=np.float16)
        for k in range(n):
            s = slice(k * MUESTRAS_CORTE, (k + 1) * MUESTRAS_CORTE)
            salida[k] = espectrograma_bloques(f["RF0_I"][s, 0], f["RF0_Q"][s, 0], tam_bloque, nfft)
    return salida


def ruido_coloreado(n_cortes, rng, muestras=MUESTRAS_CORTE):
    """Ruido con una forma espectral suave al azar (montículos de hasta 10 dB y caída en los bordes de la banda)."""
    f = np.fft.fftfreq(muestras, 1 / 100e6) / 1e6
    forma = np.ones(muestras)
    for _ in range(rng.integers(1, 4)):
        forma += rng.uniform(0.5, 9.0) * np.exp(-0.5 * ((f - rng.uniform(-45, 45)) / rng.uniform(2, 15)) ** 2)
    borde = rng.uniform(40, 50)
    forma *= np.where(np.abs(f) > borde, 10 ** (-rng.uniform(0, 2) * (np.abs(f) - borde) / 5), 1.0)
    amp = np.sqrt(forma / forma.mean())
    salida = np.empty((n_cortes, 2, muestras), dtype=np.float32)
    for k in range(n_cortes):
        z = np.fft.ifft((rng.normal(size=muestras) + 1j * rng.normal(size=muestras)) * amp)
        salida[k, 0], salida[k, 1] = z.real, z.imag
    return salida


def tonos(n_cortes, rng, muestras=MUESTRAS_CORTE):
    """Interferencia de banda angosta: 1 a 3 portadoras (algunas intermitentes) sobre ruido coloreado."""
    base = ruido_coloreado(n_cortes, rng, muestras)
    t = np.arange(muestras) / 100e6
    frecuencias = rng.uniform(-48e6, 48e6, rng.integers(1, 4))
    for k in range(n_cortes):
        z = np.zeros(muestras, dtype=np.complex64)
        for fr in frecuencias:
            env = np.ones(muestras) if rng.random() < 0.5 else (np.sin(2 * np.pi * rng.uniform(1e3, 2e4) * t) > 0)
            z += (10 ** (rng.uniform(5, 25) / 20) * env * np.exp(2j * np.pi * fr * t)).astype(np.complex64)
        base[k, 0] += z.real
        base[k, 1] += z.imag
    return base


def grabacion_sintetica(tipo, n_cortes, rng):
    if tipo == "ruido":
        return ruido_coloreado(n_cortes, rng)
    if tipo == "wifi":
        return ds.wifi_sintetico(n_cortes, rng)[0]
    return tonos(n_cortes, rng)


def construir_fuentes(cfg, base):
    """Escribe en `base` un .npy por fuente (espectrogramas con CFAR) y devuelve el catálogo de cortes."""
    base.mkdir(parents=True, exist_ok=True)
    tb, nfft = cfg["espectrograma"]["tam_bloque"], cfg["espectrograma"]["nfft"]
    c = cfg["cfar"]
    per, rango = c["percentil_fondo"], tuple(c["rango_db"])
    f = cfg["fuentes"]
    catalogo = []

    def guardar(nombre, S, filas):
        np.save(base / f"{nombre}.npy", S)
        catalogo.append(pd.DataFrame(filas).assign(archivo=f"{nombre}.mat"))

    # Drones a 2,4 GHz (dataset6): fondo por tramo de 100 ms
    base24 = dir_cache() / f["positivos_24ghz"]
    m24 = pd.read_csv(base24 / "manifiesto_cortes.csv")
    for archivo, g in m24[m24["clase"] == "dron"].groupby("archivo", sort=False):
        S = np.load(base24 / f"{Path(archivo).stem}.npy")
        guardar(f"d6_{Path(archivo).stem}", cfar_por_grupos(S, g["tramo"].to_numpy(), per, rango),
                {"clase": "dron", "banda": "2.4", "fuente": "dataset6", "unidad": g["unidad"].to_numpy(),
                 "tramo": g["tramo"].to_numpy(), "indice_corte": g["indice_corte"].to_numpy()})
    # Drones a 5,745 GHz (dataset1): los primeros cortes de cada archivo en el orden del manifiesto; fondo por archivo
    base58 = dir_cache() / f["positivos_58ghz"]
    m58 = pd.read_csv(base58 / "manifiesto_cortes.csv", usecols=["archivo", "unidad", "indice_corte"])
    n58 = f["positivos_58ghz_cortes_por_archivo"]
    for archivo, g in m58.groupby("archivo", sort=False):
        g = g.iloc[:n58]
        S = np.load(base58 / f"{Path(archivo).stem}.npy", mmap_mode="r")[:n58]
        orden = np.argsort(g["indice_corte"].to_numpy(), kind="stable")      # en orden de tiempo dentro del archivo
        guardar(f"d1_{Path(archivo).stem}", cfar_por_grupos(np.asarray(S)[orden], np.zeros(len(g)), per, rango),
                {"clase": "dron", "banda": "5.8", "fuente": "dataset1", "unidad": g["unidad"].to_numpy()[orden],
                 "tramo": f"d1_{Path(archivo).stem}", "indice_corte": g["indice_corte"].to_numpy()[orden]})
    # Grabaciones reales sin dron: crudas una vez; dos variantes de CFAR según el papel en el pliegue
    fr, margen = cfg["negativo_fraccion_validacion"], 10
    tam = c["cortes_por_grupo_negativo"]
    for clave, banda in (("interior", "2.4"), ("exterior", "5.8")):
        S = espectrogramas_grabacion(dir_datos() / f[f"negativo_{clave}"], 1400, tb, nfft)
        n = len(S)
        # Como prueba: bloques de 100 ms sobre toda la grabación
        guardar(f"neg_{clave}_prueba", cfar_por_grupos(S, bloques_de(n, tam), per, rango),
                {"clase": "no_dron", "banda": banda, "fuente": f"ambiente_{clave}", "unidad": f"ambiente_{clave}",
                 "tramo": f"neg_{clave}_prueba", "indice_corte": np.arange(n), "segmento": "prueba"})
        # Como entrenamiento: segmento de entrenamiento, margen y segmento de validación, con grupos separados
        n_val = int(round(fr * n))
        fin_ent = n - n_val - margen
        segmento = np.array(["entrenamiento"] * fin_ent + ["margen"] * margen + ["validacion"] * n_val)
        grupos = np.array(bloques_de(fin_ent, tam) + ["margen"] * margen + bloques_de(n_val, tam, desde=1000))
        guardar(f"neg_{clave}_entrena", cfar_por_grupos(S, grupos, per, rango),
                {"clase": "no_dron", "banda": banda, "fuente": f"ambiente_{clave}", "unidad": f"ambiente_{clave}",
                 "tramo": [f"neg_{clave}_entrena_{s}" for s in segmento], "indice_corte": np.arange(n),
                 "segmento": segmento})
    # Negativos sintéticos: grabaciones de 50 cortes de ruido coloreado, Wi-Fi 802.11 o tonos; fondo por grabación
    s = cfg["sinteticos"]
    rng = np.random.default_rng(cfg["semilla"])
    for papel, n_grab in (("entrenamiento", s["grabaciones_entrenamiento"]), ("validacion", s["grabaciones_validacion"])):
        S_todas, filas = [], []
        for k in range(n_grab):
            tipo = ("ruido", "wifi", "tonos")[k % 3]
            S = ds.espectrogramas_de_cortes(grabacion_sintetica(tipo, s["cortes_por_grabacion"], rng), tb, nfft)
            S_todas.append(cfar_por_grupos(S, np.zeros(len(S)), per, rango))
            filas += [{"tipo": tipo, "grabacion": f"sint_{papel}_{k}", "indice_corte": j} for j in range(len(S))]
            print(f"sintéticos de {papel}: {k + 1}/{n_grab} ({tipo})", flush=True)
        filas = pd.DataFrame(filas)
        guardar(f"sint_{papel}", np.concatenate(S_todas),
                {"clase": "no_dron", "banda": "sintetica", "fuente": "sintetico_" + filas["tipo"], "unidad": "sintetico",
                 "tramo": filas["grabacion"], "indice_corte": filas["indice_corte"], "segmento": papel})
    catalogo = pd.concat(catalogo, ignore_index=True)
    catalogo.to_csv(base / "catalogo.csv", index=False)
    return catalogo


# ------------------------------------------------------------------------------------------------------- pliegues
def manifiesto_pliegue(catalogo, cfg, pliegue):
    """Asigna la partición de cada corte para un pliegue. Las filas quedan agrupadas por archivo y cada archivo usado
    aparece completo (los cortes que no se usan quedan como 'excluido')."""
    p = cfg["particion_unidades"]
    roles = cfg["pliegues"][pliegue]
    usar = (catalogo["clase"] == "dron") | catalogo["archivo"].isin(
        [f"neg_{roles['entrenamiento']}_entrena.mat", f"neg_{roles['prueba']}_prueba.mat",
         "sint_entrenamiento.mat", "sint_validacion.mat"])
    m = catalogo[usar].copy()
    dron = m["clase"] == "dron"
    m["particion"] = "entrenamiento"
    m.loc[dron & m["unidad"].isin(p["validacion"]), "particion"] = "validacion"
    m.loc[dron & m["unidad"].isin(p["prueba"]), "particion"] = "prueba"
    m.loc[~dron, "particion"] = m.loc[~dron, "segmento"].map(
        {"entrenamiento": "entrenamiento", "validacion": "validacion", "margen": "excluido", "prueba": "prueba"})
    return m.reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------ evaluación
def puntaje_energia(base, m):
    """Línea base: exceso de energía del corte sobre su fondo, en dB (sobre el espectrograma con CFAR)."""
    puntajes = np.empty(len(m))
    for archivo, g in m.groupby("archivo", sort=False):
        X = np.load(base / f"{Path(archivo).stem}.npy", mmap_mode="r")    # el archivo aparece completo y en orden
        puntajes[g.index] = 10 * np.log10((10 ** (np.asarray(X[:len(g)], np.float32) / 10)).mean(axis=(1, 2)))
    return puntajes


def evaluar_pliegue(puntajes, m, objetivo, acumulaciones):
    """Umbral con los negativos REALES de validación (1 % de falsas alarmas); métricas en la prueba."""
    val = (m["particion"] == "validacion").to_numpy()
    pru = (m["particion"] == "prueba").to_numpy()
    neg_real_val = val & (m["clase"] == "no_dron").to_numpy() & ~m["fuente"].str.startswith("sintetico").to_numpy()
    filas = []
    for K in acumulaciones:
        v = agregar(puntajes[neg_real_val], m[neg_real_val], K, paso=1)
        p = agregar(puntajes[pru], m[pru], K, paso=1)
        umbral = umbral_por_falsas_alarmas(v["puntaje"], objetivo)
        dron = (p["clase"] == "dron").to_numpy()
        alarma = (p["puntaje"] > umbral).to_numpy()
        fila = {"K_ms": K, "umbral": float(umbral), "pd_prueba": float(alarma[dron].mean()),
                "pfa_grabacion_no_vista": float(alarma[~dron].mean()), "auc_prueba": float(roc_auc_score(dron, p["puntaje"])),
                "pfa_validacion_real": float((v["puntaje"] > umbral).mean()),
                "decisiones_con_dron": int(dron.sum()), "decisiones_sin_dron": int((~dron).sum())}
        if K == 1:
            q = m[pru].reset_index(drop=True)
            al = puntajes[pru] > umbral
            d = (q["clase"] == "dron").to_numpy()
            fila["pd_por_banda"] = {b: float(al[d & (q["banda"] == b).to_numpy()].mean()) for b in ("2.4", "5.8")}
            fila["pd_por_unidad"] = {u: float(al[d & (q["unidad"] == u).to_numpy()].mean())
                                     for u in sorted(q.loc[d, "unidad"].unique())}
        filas.append(fila)
    return filas


def sondas_cfar(modelo, r, umbral, cfg, rng):
    """Sondas con la misma normalización CFAR (grabaciones de 50 cortes): deben dar 'no dron'."""
    tb, nfft = cfg["espectrograma"]["tam_bloque"], cfg["espectrograma"]["nfft"]
    c = cfg["cfar"]
    per, rango = c["percentil_fondo"], tuple(c["rango_db"])

    def marcar(cortes):
        S = cfar_por_grupos(ds.espectrogramas_de_cortes(cortes, tb, nfft), np.zeros(len(cortes)), per, rango)
        z, _ = ds.puntaje_log_odds(modelo, r, S)
        return float((z > umbral).mean())

    resultado = {"ruido_blanco": float(np.mean([marcar(ds.ruido_complejo(50, rng)) for _ in range(4)])),
                 "ruido_coloreado_nuevo": float(np.mean([marcar(ruido_coloreado(50, rng)) for _ in range(4)])),
                 "wifi_sintetico_nuevo": float(np.mean([marcar(ds.wifi_sintetico(50, rng)[0]) for _ in range(4)]))}
    for clave in ("interior", "exterior"):    # ruido con la forma espectral promedio de cada grabación real
        S = espectrogramas_grabacion(dir_datos() / cfg["fuentes"][f"negativo_{clave}"], 200, tb, nfft)
        P = (10 ** (S.astype(np.float64) / 10)).mean(axis=(0, 2))
        f128 = (np.arange(128) - 64) * 100e6 / 128
        f = np.fft.fftfreq(MUESTRAS_CORTE, 1 / 100e6)
        amp = np.sqrt(np.interp(f, f128, P / P.mean()))
        cortes = np.empty((50, 2, MUESTRAS_CORTE), np.float32)
        for k in range(50):
            z = np.fft.ifft((rng.normal(size=MUESTRAS_CORTE) + 1j * rng.normal(size=MUESTRAS_CORTE)) * amp)
            cortes[k, 0], cortes[k, 1] = z.real, z.imag
        resultado[f"ruido_forma_{clave}"] = marcar(cortes)
    return resultado


def correr_pliegue(cfg, base, catalogo, pliegue, dir_reportes, dir_rapida, epocas):
    m = manifiesto_pliegue(catalogo, cfg, pliegue)
    ruta_m = base / f"manifiesto_{pliegue}.csv"
    m.to_csv(ruta_m, index=False)
    print(f"\n=== Pliegue {pliegue} ===", flush=True)
    print(m.groupby(["particion", "clase"]).size().unstack(fill_value=0).to_string(), flush=True)
    etiqueta = f"_{pliegue}"
    n2.correr(base, "deteccion", dir_reportes, Path(dir_rapida) / pliegue, epocas=epocas, semilla=cfg["semilla"],
              por_corte=False, ruta_manifiesto=ruta_m, etiqueta_salida=etiqueta)
    nombre = f"n2_deteccion_ancho8{etiqueta}"
    modelo, r = ds.cargar_detector(base, dir_reportes, nombre)
    i_dron = r["clases"].index("dron")
    puntaje_n2 = np.full(len(m), np.nan)
    for p in ("validacion", "prueba"):
        proba = np.clip(np.load(base / "modelos" / f"{nombre}_proba_{p}.npy")[:, i_dron].astype(np.float64), 1e-7,
                        1 - 1e-7)
        puntaje_n2[(m["particion"] == p).to_numpy()] = np.log(proba / (1 - proba))
    ev = cfg["evaluacion"]
    resultado = {"pliegue": pliegue, "roles": cfg["pliegues"][pliegue], "detectores": {}}
    for det, puntajes in (("n2", puntaje_n2), ("energia_cfar", puntaje_energia(base, m))):
        resultado["detectores"][det] = evaluar_pliegue(puntajes, m, ev["tasa_falsas_alarmas_objetivo"],
                                                       ev["acumulacion_cortes"])
        k1 = resultado["detectores"][det][0]
        print(f"{det:<13} K=1: detecta {100 * k1['pd_prueba']:.1f} % | falsas alarmas en la grabación no vista "
              f"{100 * k1['pfa_grabacion_no_vista']:.1f} % | AUC {k1['auc_prueba']:.3f} | por banda {k1['pd_por_banda']}",
              flush=True)
    umbral_n2 = resultado["detectores"]["n2"][0]["umbral"]
    resultado["sondas_n2"] = sondas_cfar(modelo, r, umbral_n2, cfg, np.random.default_rng(cfg["semilla"] + 1))
    print("sondas (fracción marcada como dron):", {k: round(v, 3) for k, v in resultado["sondas_n2"].items()}, flush=True)
    a, k1 = cfg["aceptacion"], resultado["detectores"]["n2"][0]
    ruido = max(resultado["sondas_n2"][k] for k in ("ruido_blanco", "ruido_forma_interior", "ruido_forma_exterior"))
    resultado["aceptacion"] = {
        "pfa_grabacion_no_vista": k1["pfa_grabacion_no_vista"] <= a["pfa_grabacion_no_vista_max"],
        "sondas_ruido": ruido <= a["sonda_ruido_max"], "auc_prueba": k1["auc_prueba"] >= a["auc_prueba_min"]}
    resultado["aceptado"] = all(resultado["aceptacion"].values())
    print(f"ACEPTACIÓN {pliegue}: {resultado['aceptacion']} -> {'ACEPTADO' if resultado['aceptado'] else 'NO ACEPTADO'}",
          flush=True)
    (Path(dir_reportes) / f"evaluacion_{pliegue}.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False),
                                                                   encoding="utf-8")
    return resultado


def main(argv=None):
    ap = argparse.ArgumentParser(description="Detección dron / no dron v2 (rediseño)")
    ap.add_argument("--config", default="configs/deteccion_v2.yaml")
    ap.add_argument("--dir-rapida", required=True, help="carpeta en un SSD para consolidar los datos de cada pliegue")
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--solo-fuentes", action="store_true")
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    base = dir_cache() / cfg["nombre"]
    catalogo = (pd.read_csv(base / "catalogo.csv") if (base / "catalogo.csv").exists()
                else construir_fuentes(cfg, base))
    print(catalogo.groupby(["fuente", "clase"]).size().to_string(), flush=True)
    if a.solo_fuentes:
        return
    dir_reportes = Path(f"reports/{cfg['nombre']}")
    resultados = {p: correr_pliegue(cfg, base, catalogo, p, dir_reportes, a.dir_rapida, a.epocas)
                  for p in cfg["pliegues"]}
    resumen = {p: {"aceptado": r["aceptado"], "n2_K1": {k: r["detectores"]["n2"][0][k] for k in
                                                        ("pd_prueba", "pfa_grabacion_no_vista", "auc_prueba")}}
               for p, r in resultados.items()}
    (dir_reportes / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nRESUMEN:", json.dumps(resumen, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
