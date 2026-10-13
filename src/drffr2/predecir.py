"""Inferencia: recibe una captura I/Q y responde qué modelo de dron es ("mavicAir2 con 85 %").

Modelo por defecto: `mobilenet_small_numpy_logistica`, MobileNetV3-Small de ImageNet congelada sobre el espectrograma de
80 ms y regresión logística (98,2 % por captura en la validación anidada sobre los 20 drones):
  1. cada segmento de 80 ms de la captura (I + Q, como en Swinney y Woods, 2022) se convierte en un espectrograma de
     224 x 224 calculado con NumPy (FFT de 1 024, Hann, traslape de 120; `drffr2.espectrograma_rapido`), que reproduce
     la imagen de Matplotlib sin dibujarla; `mobilenet_small_logistica` es la versión dibujada con Matplotlib;
  2. la red da 576 rasgos por segmento (promedio global) y la regresión logística, las probabilidades;
  3. decisión de la captura = promedio de las log-probabilidades de sus segmentos (17 por captura, o los que se pidan).
Necesita torch y torchvision (matplotlib solo para la versión dibujada); los pesos de la red se verifican con su huella
SHA-256.

Modelos de rasgos (sin torch, para la imagen ligera de ARM): `goat3_boosting`, 3 rasgos (PAPR, curtosis y C42) elegidos
por GOAT v2, y `n0_boosting` (14 rasgos). Usan el preprocesamiento del cuaderno GOAT:
  1. lectura de 32 bloques de 262 144 muestras repartidos a lo largo de la captura;
  2. piso de ruido = percentil 5 de la potencia en ventanas de 1 024 muestras;
  3. ventanas de 16 384 muestras con ráfaga (potencia de al menos 10 dB sobre el piso), hasta 200 elegidas al azar;
  4. solo los rasgos que pide el modelo (lista en sus metadatos) y probabilidades por ventana;
  5. decisión de la captura = promedio de las log-probabilidades de sus ventanas.
Los modelos de rasgos solo necesitan numpy, scipy, scikit-learn y h5py.

Uso:  python -m drffr2.predecir captura1.mat [captura2.mat ...] [--segmentos 1] [--modelo goat3_boosting]
      python -m drffr2.predecir --verificar [--modelo goat3_boosting]   # reproduce las 42 capturas de prueba
      python -m drffr2.predecir --verificar --salida reports/arm/verificacion.json   # en la Raspberry Pi
"""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import h5py
import joblib
import numpy as np

from drffr2 import rasgos

DIR_MODELOS = Path(__file__).resolve().parents[2] / "models"
MODELO_POR_DEFECTO = "mobilenet_small_numpy_logistica"
MODELO_RASGOS = "goat3_boosting"          # modelo por defecto de `predecir(captura_iq)`, que trabaja con rasgos
MODELOS = ["mobilenet_small_numpy_logistica", "mobilenet_small_logistica", "goat3_boosting", "n0_boosting"]


def _huella(ruta) -> str:
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def cargar_red(meta):
    """Parte convolucional de la red preentrenada, con los pesos verificados contra la huella de los metadatos."""
    import torch
    import torchvision

    r = meta["red"]
    ruta = Path(torch.hub.get_dir()) / "checkpoints" / r["archivo_pesos"]
    if not ruta.exists():
        torchvision.models.get_model_weights(r["nombre"])[r["pesos"]].get_state_dict(progress=False)
    if _huella(ruta) != r["sha256_pesos"]:
        raise ValueError(f"La huella SHA-256 de {ruta.name} no coincide con los metadatos: los pesos fueron alterados")
    red = getattr(torchvision.models, r["nombre"])(weights=None)
    red.load_state_dict(torch.load(ruta, map_location="cpu"))
    red = red.features.eval()
    for p in red.parameters():
        p.requires_grad_(False)
    return red


def cargar_modelo(nombre=MODELO_POR_DEFECTO, dir_modelos=DIR_MODELOS, verificar_huella=True):
    """Carga un modelo y sus metadatos; si `verificar_huella`, comprueba el SHA-256 de `SHA256SUMS`."""
    dir_modelos = Path(dir_modelos)
    meta = json.loads((dir_modelos / f"{nombre}.json").read_text(encoding="utf-8"))
    ruta = dir_modelos / meta["modelo"]
    if verificar_huella:
        esperadas = {linea.split()[1].lstrip("*").split("/")[-1]: linea.split()[0]
                     for linea in (dir_modelos / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if linea.strip()}
        if esperadas.get(ruta.name) != _huella(ruta):
            raise ValueError(f"La huella SHA-256 de {ruta.name} no coincide con SHA256SUMS: el modelo fue alterado")
    if meta.get("tipo") == "red_preentrenada":
        return {"clasificador": joblib.load(ruta), "red": cargar_red(meta)}, meta
    return joblib.load(ruta), meta


def cargar_n0(dir_modelos=DIR_MODELOS, verificar_huella=True):
    return cargar_modelo("n0_boosting", dir_modelos, verificar_huella)


def leer_captura(ruta, bloques=32, muestras_bloque=2 ** 18) -> np.ndarray:
    """Lee `bloques` tramos de `muestras_bloque` repartidos a lo largo de un .mat (MATLAB 7.3) y los concatena."""
    with h5py.File(ruta, "r") as f:
        I, Q = f["RF0_I"], f["RF0_Q"]
        n = I.shape[0]
        inicios = np.linspace(0, n - muestras_bloque, bloques).astype(np.int64)
        return np.concatenate([I[i:i + muestras_bloque, 0] + 1j * Q[i:i + muestras_bloque, 0]
                               for i in inicios]).astype(np.complex64)


def _potencia_db(x):
    return 10 * np.log10(np.mean(np.abs(x) ** 2, axis=1) + 1e-20)


def ventanas_con_rafaga(iq, p, semilla):
    """Ventanas con ráfaga elegidas como en GOAT. Devuelve (ventanas complejas, SNR en dB, piso, n con ráfaga)."""
    iq = np.asarray(iq, dtype=np.complex64)
    L, Lp = p["muestras_por_ventana"], p["muestras_ventana_piso"]
    piso = np.percentile(_potencia_db(iq[:len(iq) // Lp * Lp].reshape(-1, Lp)), p["percentil_piso"])
    x = iq[:len(iq) // L * L].reshape(-1, L)
    pot = _potencia_db(x)
    rafagas = np.flatnonzero(pot >= piso + p["umbral_rafaga_db"])
    elegidas = np.sort(np.random.default_rng(semilla).choice(rafagas, size=min(p["max_ventanas"], rafagas.size),
                                                             replace=False))
    return x[elegidas], pot[elegidas] - piso, float(piso), int(rafagas.size)


def rasgos_modelo(ventanas, snr, meta):
    """Los rasgos que pide el modelo, en el orden de sus metadatos; calcula solo los grupos necesarios."""
    p, nombres = meta["preprocesamiento"], meta["rasgos"]
    z = rasgos.normalizar(np.stack([ventanas.real, ventanas.imag], axis=1).astype(np.float32))
    otros = [n for n in nombres if n != "snr_dB"]
    valores = dict(zip(otros, rasgos.rasgos_por_nombre(z, otros, fs=p["fs_hz"], bandas=p["bandas_welch"]).T))
    valores["snr_dB"] = snr
    return np.column_stack([valores[n] for n in nombres]).astype(np.float32)


def leer_segmentos(ruta, meta, n_segmentos=None):
    """Segmentos consecutivos de la captura (señal real I + Q), desde el inicio; todos los que caben si no se indica."""
    p = meta["preprocesamiento"]
    m = int(round(p["fs_hz"] * p["duracion_segmento_s"]))
    with h5py.File(ruta, "r") as f:
        I, Q = f["RF0_I"], f["RF0_Q"]
        total = I.shape[0] // m
        for k in range(total if n_segmentos is None else min(n_segmentos, total)):
            yield I[k * m:(k + 1) * m, 0] + Q[k * m:(k + 1) * m, 0]


def predecir_segmentos(segmentos, modelo, meta) -> dict:
    """Identifica el modelo de dron con una red preentrenada a partir de segmentos de 80 ms (señal real I + Q)."""
    from drffr2.redes_preentrenadas import rasgos_red

    p, clases = meta["preprocesamiento"], meta["clases"]
    t0 = time.perf_counter()
    if p["representacion"] == "espectrograma_numpy":          # cálculo directo, sin matplotlib
        from drffr2.espectrograma_rapido import imagen_espectrograma

        colores = np.asarray(p["colores"], dtype=np.uint8)
        imagenes = np.stack([imagen_espectrograma(x, p["nfft"], p["traslape"], p["pixeles"], colores) for x in segmentos])
    else:
        from drffr2.referencia_swinney import imagenes_segmento

        imagenes = np.stack([imagenes_segmento(x, p["fs_hz"], p["nfft"], p["traslape"], p["pixeles"],
                                               representaciones=(p["representacion"],))[p["representacion"]]
                             for x in segmentos])
    proba = modelo["clasificador"].predict_proba(rasgos_red(imagenes, modelo["red"])[1])
    P = np.exp(np.log(np.clip(proba, 1e-9, 1)).mean(axis=0))
    P = P / P.sum()
    return {"estado": "ok", "modelo": clases[int(P.argmax())], "confianza": float(P.max()),
            "probabilidades": {c: float(v) for c, v in zip(clases, P)}, "segmentos_usados": int(len(imagenes)),
            "proba_segmentos": proba, "segundos": time.perf_counter() - t0}


def predecir(captura_iq, modelo=None, meta=None, semilla=42) -> dict:
    """Identifica el modelo de dron de una captura I/Q compleja (1-D, a 100 MS/s) con un modelo de rasgos.

    Devuelve el modelo más probable, las probabilidades de cada clase y datos para auditar la decisión. Si no hay
    ninguna ventana con ráfaga, responde "sin_rafagas" en lugar de adivinar.
    """
    if modelo is None or meta is None:
        modelo, meta = cargar_modelo(MODELO_RASGOS)
    p, clases = meta["preprocesamiento"], meta["clases"]
    t0 = time.perf_counter()
    ventanas, snr, piso, n_rafagas = ventanas_con_rafaga(captura_iq, p, semilla)
    if len(ventanas) == 0:
        return {"estado": "sin_rafagas", "modelo": None, "probabilidades": None, "ventanas_usadas": 0,
                "ventanas_con_rafaga": 0, "piso_dB": piso, "segundos": time.perf_counter() - t0}
    proba_ventanas = modelo.predict_proba(rasgos_modelo(ventanas, snr, meta))
    P = np.exp(np.log(np.clip(proba_ventanas, 1e-9, 1)).mean(axis=0))
    P = P / P.sum()
    return {"estado": "ok", "modelo": clases[int(P.argmax())], "confianza": float(P.max()),
            "probabilidades": {c: float(v) for c, v in zip(clases, P)}, "ventanas_usadas": int(len(ventanas)),
            "ventanas_con_rafaga": n_rafagas, "piso_dB": piso, "snr_mediana_dB": float(np.median(snr)),
            "proba_ventanas": proba_ventanas, "segundos": time.perf_counter() - t0}


def predecir_archivo(ruta, modelo=None, meta=None, semilla=42, n_segmentos=None) -> dict:
    if modelo is None or meta is None:
        modelo, meta = cargar_modelo()
    if meta.get("tipo") == "red_preentrenada":
        t0 = time.perf_counter()
        r = predecir_segmentos(list(leer_segmentos(ruta, meta, n_segmentos)), modelo, meta)
        r["segundos_con_lectura"] = time.perf_counter() - t0
        return r
    p = meta["preprocesamiento"]
    return predecir(leer_captura(ruta, p["bloques_por_captura"], p["muestras_por_bloque"]), modelo, meta, semilla)


def _usadas(r) -> str:
    return (f"{r['segmentos_usados']} segmentos de 80 ms" if "segmentos_usados" in r
            else f"{r['ventanas_usadas']} ventanas con ráfaga")


def verificar(dir_datos, nombre=MODELO_POR_DEFECTO, salida=None):
    """Repite la predicción de las 42 capturas de prueba con las semillas del cuaderno GOAT (42 + fila del
    manifiesto) y compara con las métricas de prueba guardadas en los metadatos del modelo (`referencia_prueba`)."""
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score

    raiz = Path(__file__).resolve().parents[2]
    manifiesto = pd.read_csv(raiz / "data" / "manifests" / "particion_por_unidad.csv")
    modelo, meta = cargar_modelo(nombre)
    filas = []
    for k, fila in manifiesto.iterrows():
        if fila["particion"] != "prueba":
            continue
        r = predecir_archivo(Path(dir_datos) / "dataset3-single_drone_hover" / fila["archivo"], modelo, meta, 42 + k)
        filas.append({"archivo": fila["archivo"], "unidad": fila["unidad"], "real": fila["modelo"],
                      "predicho": r["modelo"], "confianza": r.get("confianza"), "unidades": _usadas(r),
                      "segundos": r["segundos"]})
        print(f"{fila['archivo']:<40} real {fila['modelo']:<11} predicho {r['modelo']:<11} "
              f"({100 * (r.get('confianza') or 0):.0f} %, {_usadas(r)})", flush=True)
    t = pd.DataFrame(filas)
    ref = meta["referencia_prueba"]
    resumen = {"modelo": nombre, "capturas": len(t), "accuracy": accuracy_score(t["real"], t["predicho"]),
               "f1_macro": f1_score(t["real"], t["predicho"], average="macro"),
               "accuracy_referencia": ref["accuracy"], "f1_macro_referencia": ref["f1_macro"], "fuente": ref["fuente"],
               "segundos_medianos_por_captura": float(t["segundos"].median())}
    resumen["coincide"] = bool(np.isclose(resumen["accuracy"], ref["accuracy"]) and
                               np.isclose(resumen["f1_macro"], ref["f1_macro"]))
    resumen["maquina"], resumen["plataforma"] = platform.machine(), platform.platform()
    # En otro equipo (por ejemplo ARM), además de la exactitud se compara captura por captura con la verificación
    # versionada del modelo: misma clase predicha y diferencia máxima de confianza.
    propio = raiz / meta["reporte_verificacion"]
    ref_csv = propio.with_suffix(".csv")
    if salida and Path(salida).resolve() != propio.resolve() and ref_csv.exists():
        previa = pd.read_csv(ref_csv).set_index("archivo")
        comunes = t[t["archivo"].isin(previa.index)]
        antes = previa.loc[comunes["archivo"]]
        iguales = int((comunes["predicho"].to_numpy() == antes["predicho"].to_numpy()).sum())
        resumen["misma_clase_que_referencia"] = f"{iguales} de {len(comunes)}"
        conf = lambda s: pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        dif = np.abs(conf(comunes["confianza"]) - conf(antes["confianza"]))
        resumen["max_dif_confianza"] = float(np.nanmax(dif)) if np.isfinite(dif).any() else None
    print(f"\nAccuracy {resumen['accuracy']:.4f} (referencia {ref['accuracy']:.4f}) | F1 macro "
          f"{resumen['f1_macro']:.4f} (referencia {ref['f1_macro']:.4f}) | coincide: {resumen['coincide']} | "
          f"{resumen['segundos_medianos_por_captura']:.2f} s por captura (mediana)"
          + (f" | misma clase que la referencia: {resumen['misma_clase_que_referencia']}"
             if "misma_clase_que_referencia" in resumen else ""))
    if salida:
        Path(salida).parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(Path(salida).with_suffix(".csv"), index=False)
        Path(salida).write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumen


def main(argv=None):
    ap = argparse.ArgumentParser(description="Identifica el modelo de dron de una o más capturas .mat")
    ap.add_argument("capturas", nargs="*", help="archivos .mat (MATLAB 7.3 con RF0_I y RF0_Q)")
    ap.add_argument("--modelo", default=MODELO_POR_DEFECTO, choices=MODELOS)
    ap.add_argument("--segmentos", type=int, default=None,
                    help="solo para la red: segmentos de 80 ms por decisión (por defecto, toda la captura)")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--verificar", action="store_true", help="reproduce las 42 capturas de prueba")
    ap.add_argument("--salida", help="solo con --verificar: JSON de resultados (por defecto, el reporte versionado del "
                                     "modelo); en otro equipo se compara captura por captura con ese reporte")
    a = ap.parse_args(argv)
    if a.verificar:
        verificar(os.environ["DRFFR2_DATA"], a.modelo, a.salida or cargar_modelo(a.modelo)[1]["reporte_verificacion"])
        return
    if not a.capturas:
        ap.error("indique al menos una captura o use --verificar")
    modelo, meta = cargar_modelo(a.modelo)
    for ruta in a.capturas:
        r = predecir_archivo(ruta, modelo, meta, a.semilla, a.segmentos)
        if r["estado"] != "ok":
            print(f"{Path(ruta).name}: sin ráfagas suficientes para identificar (¿hay un dron transmitiendo?)")
            continue
        detalle = ", ".join(f"{c} {100 * v:.0f} %" for c, v in r["probabilidades"].items())
        extra = f", SNR mediana {r['snr_mediana_dB']:.1f} dB" if "snr_mediana_dB" in r else ""
        print(f"{Path(ruta).name}: es un {r['modelo']} con {100 * r['confianza']:.0f} % ({detalle}) | "
              f"{_usadas(r)}{extra}, {r['segundos']:.2f} s")
    print(f"Aviso: el modelo solo distingue {', '.join(meta['clases'])}; otro modelo de dron se asigna igual a uno de "
          "ellos.")


if __name__ == "__main__":
    main()
