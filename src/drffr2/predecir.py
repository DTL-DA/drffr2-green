"""Inferencia con N0: recibe una captura I/Q y responde qué modelo de dron es ("mavicAir2 con 85 %").

Reproduce el preprocesamiento del cuaderno GOAT con el que se entrenó y evaluó el modelo:
  1. lectura de 32 bloques de 262 144 muestras repartidos a lo largo de la captura;
  2. piso de ruido = percentil 5 de la potencia en ventanas de 1 024 muestras;
  3. ventanas de 16 384 muestras con ráfaga (potencia de al menos 10 dB sobre el piso), hasta 200 elegidas al azar;
  4. 14 rasgos por ventana (la SNR sobre el piso más los 13 de `drffr2.rasgos`) y probabilidades del modelo;
  5. decisión de la captura = promedio de las log-probabilidades de sus ventanas.
Solo necesita numpy, scipy, scikit-learn y h5py (no usa torch), así que corre igual en una placa ARM.

Uso:  python -m drffr2.predecir captura1.mat [captura2.mat ...]
      python -m drffr2.predecir --verificar      # reproduce las 42 capturas de prueba de GOAT
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import h5py
import joblib
import numpy as np

from drffr2 import rasgos

DIR_MODELOS = Path(__file__).resolve().parents[2] / "models"


def cargar_n0(dir_modelos=DIR_MODELOS, verificar_huella=True):
    """Carga el modelo y sus metadatos; si `verificar_huella`, comprueba el SHA-256 de `SHA256SUMS`."""
    dir_modelos = Path(dir_modelos)
    meta = json.loads((dir_modelos / "n0_boosting.json").read_text(encoding="utf-8"))
    ruta = dir_modelos / meta["modelo"]
    if verificar_huella:
        esperadas = {linea.split()[1].lstrip("*").split("/")[-1]: linea.split()[0]
                     for linea in (dir_modelos / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if linea.strip()}
        real = hashlib.sha256(ruta.read_bytes()).hexdigest()
        if esperadas.get(ruta.name) != real:
            raise ValueError(f"La huella SHA-256 de {ruta.name} no coincide con SHA256SUMS: el modelo fue alterado")
    return joblib.load(ruta), meta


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


def rasgos_n0(ventanas, snr, p):
    """Los 14 rasgos del modelo, en el orden de los metadatos: SNR + los 13 de `drffr2.rasgos`."""
    v = np.stack([ventanas.real, ventanas.imag], axis=1).astype(np.float32)
    return np.column_stack([snr, rasgos.rasgos_escalares(v, fs=p["fs_hz"], bandas=p["bandas_welch"])]).astype(np.float32)


def predecir(captura_iq, modelo=None, meta=None, semilla=42) -> dict:
    """Identifica el modelo de dron de una captura I/Q compleja (1-D, a 100 MS/s).

    Devuelve el modelo más probable, las probabilidades de cada clase y datos para auditar la decisión. Si no hay
    ninguna ventana con ráfaga, responde "sin_rafagas" en lugar de adivinar.
    """
    if modelo is None or meta is None:
        modelo, meta = cargar_n0()
    p, clases = meta["preprocesamiento"], meta["clases"]
    t0 = time.perf_counter()
    ventanas, snr, piso, n_rafagas = ventanas_con_rafaga(captura_iq, p, semilla)
    if len(ventanas) == 0:
        return {"estado": "sin_rafagas", "modelo": None, "probabilidades": None, "ventanas_usadas": 0,
                "ventanas_con_rafaga": 0, "piso_dB": piso, "segundos": time.perf_counter() - t0}
    proba_ventanas = modelo.predict_proba(rasgos_n0(ventanas, snr, p))
    P = np.exp(np.log(np.clip(proba_ventanas, 1e-9, 1)).mean(axis=0))
    P = P / P.sum()
    return {"estado": "ok", "modelo": clases[int(P.argmax())], "confianza": float(P.max()),
            "probabilidades": {c: float(v) for c, v in zip(clases, P)}, "ventanas_usadas": int(len(ventanas)),
            "ventanas_con_rafaga": n_rafagas, "piso_dB": piso, "snr_mediana_dB": float(np.median(snr)),
            "proba_ventanas": proba_ventanas, "segundos": time.perf_counter() - t0}


def predecir_archivo(ruta, modelo=None, meta=None, semilla=42) -> dict:
    if modelo is None or meta is None:
        modelo, meta = cargar_n0()
    p = meta["preprocesamiento"]
    return predecir(leer_captura(ruta, p["bloques_por_captura"], p["muestras_por_bloque"]), modelo, meta, semilla)


def verificar_contra_goat(dir_datos, salida=None):
    """Repite la predicción de las 42 capturas de prueba con las semillas del cuaderno GOAT (42 + fila del
    manifiesto) y compara con las métricas guardadas en reports/protocolo_B_goat/metricas_prueba_por_captura.csv."""
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score

    raiz = Path(__file__).resolve().parents[2]
    manifiesto = pd.read_csv(raiz / "data" / "manifests" / "particion_por_unidad.csv")
    modelo, meta = cargar_n0()
    filas = []
    for k, fila in manifiesto.iterrows():
        if fila["particion"] != "prueba":
            continue
        r = predecir_archivo(Path(dir_datos) / "dataset3-single_drone_hover" / fila["archivo"], modelo, meta, 42 + k)
        filas.append({"archivo": fila["archivo"], "unidad": fila["unidad"], "real": fila["modelo"],
                      "predicho": r["modelo"], "confianza": r.get("confianza"), "ventanas": r["ventanas_usadas"],
                      "segundos": r["segundos"]})
        print(f"{fila['archivo']:<40} real {fila['modelo']:<11} predicho {r['modelo']:<11} "
              f"({100 * (r.get('confianza') or 0):.0f} %, {r['ventanas_usadas']} ventanas)", flush=True)
    t = pd.DataFrame(filas)
    guardadas = pd.read_csv(raiz / "reports" / "protocolo_B_goat" / "metricas_prueba_por_captura.csv", index_col=0)
    ref = guardadas.loc["Afinado con GOAT"]
    resumen = {"capturas": len(t), "accuracy": accuracy_score(t["real"], t["predicho"]),
               "f1_macro": f1_score(t["real"], t["predicho"], average="macro"),
               "accuracy_cuaderno_goat": float(ref["accuracy"]), "f1_macro_cuaderno_goat": float(ref["f1_macro"]),
               "segundos_medianos_por_captura": float(t["segundos"].median())}
    resumen["coincide_con_goat"] = bool(np.isclose(resumen["accuracy"], resumen["accuracy_cuaderno_goat"]) and
                                        np.isclose(resumen["f1_macro"], resumen["f1_macro_cuaderno_goat"]))
    print(f"\nAccuracy {resumen['accuracy']:.4f} (cuaderno GOAT {resumen['accuracy_cuaderno_goat']:.4f}) | F1 macro "
          f"{resumen['f1_macro']:.4f} (cuaderno {resumen['f1_macro_cuaderno_goat']:.4f}) | coincide: "
          f"{resumen['coincide_con_goat']} | {resumen['segundos_medianos_por_captura']:.2f} s por captura (mediana)")
    if salida:
        Path(salida).parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(Path(salida).with_suffix(".csv"), index=False)
        Path(salida).write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumen


def main(argv=None):
    ap = argparse.ArgumentParser(description="N0: identifica el modelo de dron de una o más capturas .mat")
    ap.add_argument("capturas", nargs="*", help="archivos .mat (MATLAB 7.3 con RF0_I y RF0_Q)")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--verificar", action="store_true", help="reproduce las 42 capturas de prueba de GOAT")
    a = ap.parse_args(argv)
    if a.verificar:
        verificar_contra_goat(os.environ["DRFFR2_DATA"], "reports/protocolo_B_goat/verificacion_predecir.json")
        return
    if not a.capturas:
        ap.error("indique al menos una captura o use --verificar")
    modelo, meta = cargar_n0()
    for ruta in a.capturas:
        r = predecir_archivo(ruta, modelo, meta, a.semilla)
        if r["estado"] != "ok":
            print(f"{Path(ruta).name}: sin ráfagas suficientes para identificar (¿hay un dron transmitiendo?)")
            continue
        detalle = ", ".join(f"{c} {100 * v:.0f} %" for c, v in r["probabilidades"].items())
        print(f"{Path(ruta).name}: es un {r['modelo']} con {100 * r['confianza']:.0f} % ({detalle}) | "
              f"{r['ventanas_usadas']} ventanas con ráfaga, SNR mediana {r['snr_mediana_dB']:.1f} dB, "
              f"{r['segundos']:.2f} s")
    print("Aviso: N0 solo distingue mavicAir2, mavicAir2s y mini4PRO; otro modelo de dron se asigna igual a uno de "
          "los tres.")


if __name__ == "__main__":
    main()
