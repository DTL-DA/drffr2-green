"""Sondas de atajos para el detector N2 de 2,4 GHz: ¿aprendió "dron" o aprendió "esta grabación" o "hay Wi-Fi"?

El único negativo real de la banda (indoor_environment) casi no tiene actividad en la zona donde transmiten los
positivos (dron + Wi-Fi), así que la prueba de unidades nunca vistas no basta. Se aplican al detector, con el umbral
fijado en validación (1 % de falsas alarmas por corte), señales que no vio nunca:
  1. ruido gaussiano complejo (debe dar "no dron");
  2. otra grabación sin dron: outdoor_environment, a 5,745 GHz (debe dar "no dron");
  3. Wi-Fi SINTÉTICO tipo 802.11a/g, OFDM de 20 MHz a ráfagas (un detector específico de drones debería dar "no dron");
  4. drones reales de otra banda: cortes de prueba de dataset1 a 5,745 GHz (deberían dar "dron").
Las sondas 1 y 3 son sintéticas: orientan, no reemplazan negativos reales de Wi-Fi solo, que DRFF-R2 no trae.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

from drffr2.config import cargar_config, dir_cache, dir_datos
from drffr2.deteccion_eval import umbral_por_falsas_alarmas
from drffr2.espectrogramas import espectrograma_bloques
from drffr2.n2 import CNN2DDiminuta, predecir

FS = 100e6
MUESTRAS_CORTE = 100_000


def ruido_complejo(n_cortes, rng, muestras=MUESTRAS_CORTE):
    """Cortes de ruido blanco gaussiano complejo de potencia unitaria, forma (n, 2, muestras)."""
    return rng.normal(scale=np.sqrt(0.5), size=(n_cortes, 2, muestras)).astype(np.float32)


def _simbolo_ofdm_80211(rng):
    """Un símbolo OFDM de 802.11a/g a 20 MS/s: 52 subportadoras activas (-26..26 sin la 0), QPSK, prefijo de 16."""
    X = np.zeros(64, dtype=np.complex64)
    activas = np.r_[1:27, 38:64]
    X[activas] = (rng.choice([-1, 1], 52) + 1j * rng.choice([-1, 1], 52)) / np.sqrt(2)
    x = np.fft.ifft(X) * 8
    return np.concatenate([x[-16:], x])


def wifi_sintetico(n_cortes, rng, snr_db=(10, 30), muestras=MUESTRAS_CORTE):
    """Ráfagas OFDM de 20 MHz (paquetes de 0,1 a 1,5 ms, separaciones de 30 a 300 µs) en el canal 1, 6 u 11
    (desplazamiento de -25, 0 o +25 MHz), sobre ruido. Devuelve (n, 2, muestras) y el desplazamiento de cada corte."""
    salida = np.empty((n_cortes, 2, muestras), dtype=np.float32)
    desplazamientos = rng.choice([-25e6, 0.0, 25e6], n_cortes)
    t = np.arange(muestras) / FS
    for k in range(n_cortes):
        senal = np.zeros(muestras, dtype=np.complex64)
        pos = int(rng.integers(0, 30_000))
        while pos < muestras:
            n_simbolos = int(rng.uniform(100e-6, 1500e-6) / 4e-6)
            paquete = np.concatenate([_simbolo_ofdm_80211(rng) for _ in range(n_simbolos)])
            paquete = resample_poly(paquete, 5, 1)                 # 20 MS/s -> 100 MS/s
            fin = min(pos + len(paquete), muestras)
            senal[pos:fin] = paquete[:fin - pos]
            pos = fin + int(rng.uniform(30e-6, 300e-6) * FS)
        potencia = np.mean(np.abs(senal[senal != 0]) ** 2) if np.any(senal != 0) else 1.0
        snr = 10 ** (rng.uniform(*snr_db) / 10)
        z = senal / np.sqrt(potencia) * np.sqrt(snr) * np.exp(2j * np.pi * desplazamientos[k] * t)
        z = z + (rng.normal(size=muestras) + 1j * rng.normal(size=muestras)) * np.sqrt(0.5)
        salida[k, 0], salida[k, 1] = z.real, z.imag
    return salida, desplazamientos


def espectrogramas_de_cortes(cortes, tam_bloque=1024, nfft=128):
    return np.stack([espectrograma_bloques(c[0], c[1], tam_bloque, nfft) for c in cortes]).astype(np.float16)


def leer_grabacion(ruta, n_cortes, muestras=MUESTRAS_CORTE):
    with h5py.File(ruta, "r") as f:
        total = min(n_cortes, f["RF0_I"].shape[0] // muestras)
        return np.stack([np.stack([f["RF0_I"][k * muestras:(k + 1) * muestras, 0],
                                   f["RF0_Q"][k * muestras:(k + 1) * muestras, 0]]) for k in range(total)])


def cargar_detector(base, dir_reportes, nombre):
    r = json.loads((Path(dir_reportes) / f"{nombre}.json").read_text(encoding="utf-8"))
    modelo = CNN2DDiminuta(len(r["clases"]), r["ancho"])
    modelo.load_state_dict(torch.load(Path(base) / "modelos" / f"{nombre}.pt"))
    return modelo.eval(), r


def puntaje_log_odds(modelo, r, S):
    i_dron = r["clases"].index("dron")
    logits = predecir(modelo, S, r["mu"], r["sd"], r["normalizacion_por_corte"])
    p = np.clip(torch.softmax(torch.from_numpy(logits), dim=1).numpy()[:, i_dron].astype(np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)), p


def main(argv=None):
    ap = argparse.ArgumentParser(description="Sondas de atajos del detector N2 de 2,4 GHz")
    ap.add_argument("--config", default="configs/deteccion_24ghz.yaml")
    ap.add_argument("--modelo", default="n2_deteccion_ancho8")
    ap.add_argument("--n-sinteticos", type=int, default=500)
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    base = dir_cache() / cfg["espectrograma"]["subcarpeta"]
    dir_reportes = Path(f"reports/{cfg['espectrograma']['subcarpeta']}")
    modelo, r = cargar_detector(base, dir_reportes, a.modelo)
    torch.set_num_threads(8)
    rng = np.random.default_rng(cfg["semilla"])

    # Umbral de 1 % de falsas alarmas por corte, fijado con los negativos de validación (igual que deteccion_eval)
    manifiesto = pd.read_csv(base / "manifiesto_cortes.csv")
    val = manifiesto[manifiesto["particion"] == "validacion"].reset_index(drop=True)
    p_val = np.clip(np.load(base / "modelos" / f"{a.modelo}_proba_validacion.npy")[:, r["clases"].index("dron")]
                    .astype(np.float64), 1e-7, 1 - 1e-7)
    umbral = umbral_por_falsas_alarmas(np.log(p_val / (1 - p_val))[(val["clase"] == "no_dron").to_numpy()],
                                       cfg["evaluacion"]["tasa_falsas_alarmas_objetivo"])

    resultados = {"umbral_log_odds": umbral, "nota": "fracción de cortes que el detector marca como 'dron'"}

    def registrar(nombre, S, esperado, extra=None):
        z, p = puntaje_log_odds(modelo, r, S)
        fila = {"cortes": int(len(S)), "esperado": esperado, "marcados_dron_umbral": float((z > umbral).mean()),
                "marcados_dron_p05": float((p > 0.5).mean()), "p_dron_mediana": float(np.median(p))}
        fila.update(extra(z, p) if extra else {})
        resultados[nombre] = fila
        print(f"{nombre:<34} esperado {esperado:<8} | marcados 'dron': {100 * fila['marcados_dron_umbral']:5.1f} % "
              f"(con P>0,5: {100 * fila['marcados_dron_p05']:5.1f} %) | P(dron) mediana {fila['p_dron_mediana']:.3f}",
              flush=True)

    tb, nfft = cfg["espectrograma"]["tam_bloque"], cfg["espectrograma"]["nfft"]
    registrar("1_ruido_gaussiano", espectrogramas_de_cortes(ruido_complejo(a.n_sinteticos, rng), tb, nfft), "no_dron")

    exterior = leer_grabacion(dir_datos() / "dataset7-environment" / "outdoor_environment.mat", 1400)
    registrar("2_ambiente_exterior_5_8GHz", espectrogramas_de_cortes(exterior, tb, nfft), "no_dron")

    cortes_wifi, desp = wifi_sintetico(a.n_sinteticos, rng)
    registrar("3_wifi_sintetico_80211", espectrogramas_de_cortes(cortes_wifi, tb, nfft), "no_dron",
              lambda z, p: {"por_canal": {f"{int(d / 1e6):+d}MHz": float((z[desp == d] > umbral).mean())
                                          for d in np.unique(desp)}})

    base_58 = dir_cache() / "protocolo_A_espectro"
    m58 = pd.read_csv(base_58 / "manifiesto_cortes.csv")
    m58 = m58[m58["particion"] == "prueba"]
    S58, modelos58 = [], []
    for archivo, g in m58.groupby("archivo", sort=False):
        S = np.load(base_58 / f"{Path(archivo).stem}.npy", mmap_mode="r")
        S58.append(np.asarray(S[_posiciones_en_archivo(base_58, g.index)]))
        modelos58 += list(g["modelo"])
    S58, modelos58 = np.concatenate(S58), np.array(modelos58)
    registrar("4_drones_5_8GHz_dataset1", S58, "dron",
              lambda z, p: {"por_modelo": {m: float((z[modelos58 == m] > umbral).mean()) for m in np.unique(modelos58)}})

    dir_reportes.mkdir(parents=True, exist_ok=True)
    (dir_reportes / f"sondas_atajos_{a.modelo}.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False),
                                                                 encoding="utf-8")


_CACHE_POSICIONES = {}


def _posiciones_en_archivo(base, indices_globales):
    """Fila dentro del .npy de un archivo para cada índice global del manifiesto (el .npy sigue el orden del manifiesto)."""
    if base not in _CACHE_POSICIONES:
        m = pd.read_csv(Path(base) / "manifiesto_cortes.csv", usecols=["archivo"])
        _CACHE_POSICIONES[base] = m.groupby("archivo").cumcount().to_numpy()
    return _CACHE_POSICIONES[base][np.asarray(indices_globales)]


if __name__ == "__main__":
    main()
