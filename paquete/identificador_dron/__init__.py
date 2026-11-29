"""Identificación del modelo de dron por RF: MobileNetV3-Small + regresión logística (L2), empaquetado para reusar.

Es el modelo `mobilenet_small_numpy_logistica` de drffr2-green, sin depender del repositorio:
  1. cada segmento de 80 ms (8 000 000 muestras a 100 MS/s; señal real I + Q) se convierte en un espectrograma RGB de
     224 x 224 calculado con NumPy (FFT de 1 024, Hann, traslape de 120, potencia unilateral en dB, viridis);
  2. MobileNetV3-Small de ImageNet, congelada, da 576 rasgos por segmento (promedio global);
  3. StandardScaler + regresión logística multinomial con penalización L2 (C = 1) da las probabilidades de cada clase;
  4. la decisión de la captura promedia las log-probabilidades de sus segmentos.

La regresión logística viaja como parámetros en JSON (sin pickle ni scikit-learn) y los pesos de la red van incluidos;
ambos se verifican con su huella SHA-256 al cargar. Necesita numpy, scipy, torch y torchvision (h5py solo para .mat).

Uso:
    from identificador_dron import IdentificadorDron
    ident = IdentificadorDron()
    r = ident.predecir_iq(iq)               # iq complejo a 100 MS/s (o predecir_iq(I, Q)); 80 ms o más
    print(r["modelo"], r["confianza"], r["probabilidades"])
    ident.predecir_mat("captura.mat")       # MATLAB 7.3 con RF0_I y RF0_Q, como DRFF-R2

Límites: conjunto cerrado (mavicAir2, mavicAir2s, mini4PRO: otro modelo de dron se asigna igual a uno de los tres);
supone que hay un dron transmitiendo (no es un detector); entrenado en vuelo estacionario a 5,745 GHz con un receptor.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy import fft as sfft

__all__ = ["IdentificadorDron", "imagen_espectrograma"]
__version__ = "1.0.0"

DIR_MODELO = Path(__file__).resolve().parent / "modelo"
MEDIA_IMAGENET = (0.485, 0.456, 0.406)
DESV_IMAGENET = (0.229, 0.224, 0.225)


def _huella(ruta) -> str:
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def _bordes(n, partes) -> np.ndarray:
    return np.linspace(0, n, partes + 1).round().astype(int)[:-1]


def potencia_db(x, nfft=1024, traslape=120) -> np.ndarray:
    """Potencia unilateral en dB (frecuencias x tiempo), con las frecuencias altas en la primera fila."""
    x = np.asarray(x, dtype=np.float32)
    marcos = np.lib.stride_tricks.sliding_window_view(x, nfft)[::nfft - traslape]
    P = np.abs(sfft.rfft(marcos * np.hanning(nfft).astype(np.float32), axis=1, workers=1)) ** 2
    P[:, 1:-1] *= 2                                         # unilateral, como mlab.specgram con señal real
    return 10 * np.log10(P.T[::-1] + 1e-30)


def imagen_espectrograma(x, colores, nfft=1024, traslape=120, pixeles=224) -> np.ndarray:
    """Imagen RGB uint8 (pixeles, pixeles, 3) del espectrograma de una señal real, con la tabla de colores dada."""
    Z = potencia_db(x, nfft, traslape)
    vmin, vmax = float(Z.min()), float(Z.max())             # como Matplotlib: escala con la matriz completa
    bf, bt = _bordes(Z.shape[0], pixeles), _bordes(Z.shape[1], pixeles)
    suma = np.add.reduceat(np.add.reduceat(Z, bf, axis=0), bt, axis=1)
    Z = suma / np.outer(np.diff(np.append(bf, Z.shape[0])), np.diff(np.append(bt, Z.shape[1])))   # promedio por celda
    norma = (Z - vmin) / max(vmax - vmin, 1e-12)
    return np.asarray(colores, dtype=np.uint8)[np.clip((norma * 256).astype(int), 0, 255)]


class IdentificadorDron:
    """Carga el modelo una vez y predice el modelo de dron de segmentos, capturas I/Q o archivos .mat."""

    def __init__(self, dir_modelo=DIR_MODELO, hilos=None, verificar_huella=True):
        dir_modelo = Path(dir_modelo)
        self.meta = json.loads((dir_modelo / "metadatos.json").read_text(encoding="utf-8"))
        if verificar_huella:
            esperadas = {l.split()[1].lstrip("*"): l.split()[0]
                         for l in (dir_modelo / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if l.strip()}
            for nombre in ("clasificador.json", self.meta["red"]["archivo_pesos"]):
                if esperadas.get(nombre) != _huella(dir_modelo / nombre):
                    raise ValueError(f"La huella SHA-256 de {nombre} no coincide con SHA256SUMS: el archivo fue alterado")
        c = json.loads((dir_modelo / "clasificador.json").read_text(encoding="utf-8"))
        self.clases = list(c["clases"])
        self._media, self._escala = np.asarray(c["media"]), np.asarray(c["escala"])
        self._coef, self._intercepto = np.asarray(c["coef"]), np.asarray(c["intercepto"])
        p = self.meta["preprocesamiento"]
        self.fs_hz = p["fs_hz"]
        self.muestras_segmento = int(round(p["fs_hz"] * p["duracion_segmento_s"]))
        self._colores = np.asarray(p["colores"], dtype=np.uint8)
        self._ruta_pesos, self._hilos, self._red_cargada = dir_modelo / self.meta["red"]["archivo_pesos"], hilos, None

    @property
    def red(self):
        """Parte convolucional de la red, congelada; se carga en el primer uso (torch solo hace falta desde ahí)."""
        if self._red_cargada is None:
            import torch
            import torchvision

            if self._hilos:
                torch.set_num_threads(self._hilos)
            red = getattr(torchvision.models, self.meta["red"]["nombre"])(weights=None)
            red.load_state_dict(torch.load(self._ruta_pesos, map_location="cpu", weights_only=True))
            red = red.features.eval()
            for p in red.parameters():
                p.requires_grad_(False)
            self._red_cargada = red
        return self._red_cargada

    # ------------------------------------------------------------ pasos del modelo

    def espectrograma(self, segmento) -> np.ndarray:
        """Segmento real de 80 ms (I + Q) -> imagen RGB uint8 de 224 x 224."""
        p = self.meta["preprocesamiento"]
        if len(segmento) != self.muestras_segmento:
            raise ValueError(f"cada segmento debe tener {self.muestras_segmento} muestras (80 ms a 100 MS/s), "
                             f"no {len(segmento)}")
        return imagen_espectrograma(segmento, self._colores, p["nfft"], p["traslape"], p["pixeles"])

    def rasgos(self, imagenes, lote=34) -> np.ndarray:
        """Imágenes RGB uint8 (n, 224, 224, 3) -> 576 rasgos por imagen (promedio global de la red), float32."""
        import torch

        red = self.red
        media = torch.tensor(MEDIA_IMAGENET).view(1, 3, 1, 1)
        desv = torch.tensor(DESV_IMAGENET).view(1, 3, 1, 1)
        salida = []
        with torch.inference_mode():
            for i in range(0, len(imagenes), lote):
                x = torch.from_numpy(np.ascontiguousarray(imagenes[i:i + lote])).permute(0, 3, 1, 2).float().div_(255)
                salida.append(red((x - media) / desv).mean(dim=(2, 3)).numpy())
        return np.concatenate(salida).astype(np.float32)

    def probabilidades(self, rasgos) -> np.ndarray:
        """Rasgos (n, 576) -> probabilidades (n, 3) en el orden de `self.clases` (StandardScaler + softmax)."""
        z = (np.asarray(rasgos, dtype=np.float64) - self._media) / self._escala
        logits = z @ self._coef.T + self._intercepto
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------ decisiones

    def predecir_segmentos(self, segmentos) -> dict:
        """Decide la captura a partir de segmentos reales (I + Q) de 80 ms: promedio de log-probabilidades."""
        t0 = time.perf_counter()
        imagenes = np.stack([self.espectrograma(x) for x in segmentos])
        proba = self.probabilidades(self.rasgos(imagenes))
        P = np.exp(np.log(np.clip(proba, 1e-9, 1)).mean(axis=0))
        P = P / P.sum()
        return {"estado": "ok", "modelo": self.clases[int(P.argmax())], "confianza": float(P.max()),
                "probabilidades": {c: float(v) for c, v in zip(self.clases, P)}, "segmentos_usados": len(imagenes),
                "proba_segmentos": proba, "segundos": time.perf_counter() - t0}

    def segmentar(self, iq, q=None, n_segmentos=None) -> list:
        """Captura a 100 MS/s (compleja, I y Q por separado o ya sumada como señal real) -> segmentos consecutivos de
        80 ms de la señal I + Q."""
        x = (np.asarray(iq).real + np.asarray(iq).imag) if q is None else np.asarray(iq) + np.asarray(q)
        m = self.muestras_segmento
        total = len(x) // m if n_segmentos is None else min(n_segmentos, len(x) // m)
        if total == 0:
            raise ValueError(f"la captura tiene {len(x)} muestras: hacen falta al menos {m} (80 ms a 100 MS/s)")
        return [x[k * m:(k + 1) * m] for k in range(total)]

    def predecir_iq(self, iq, q=None, n_segmentos=None) -> dict:
        """Identifica el modelo de dron de una captura I/Q a 100 MS/s; usa todos sus segmentos de 80 ms si no se
        indica `n_segmentos` (con 1 segmento: 96,6 % por segmento en la validación anidada; con 17: 98,2 %)."""
        return self.predecir_segmentos(self.segmentar(iq, q, n_segmentos))

    def predecir_mat(self, ruta, n_segmentos=None) -> dict:
        """Identifica el modelo de dron de un .mat de MATLAB 7.3 con RF0_I y RF0_Q (formato DRFF-R2); necesita h5py."""
        import h5py

        t0 = time.perf_counter()
        m = self.muestras_segmento
        with h5py.File(ruta, "r") as f:
            I, Q = f["RF0_I"], f["RF0_Q"]
            total = I.shape[0] // m if n_segmentos is None else min(n_segmentos, I.shape[0] // m)
            segmentos = [I[k * m:(k + 1) * m, 0] + Q[k * m:(k + 1) * m, 0] for k in range(total)]
        r = self.predecir_segmentos(segmentos)
        r["segundos_con_lectura"] = time.perf_counter() - t0
        return r
