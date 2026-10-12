"""Rasgos escalares de una ventana I/Q: estadísticos en el tiempo, cumulantes y forma espectral.

Portado de `caracteristicas` del cuaderno GOAT (protocolo B), sin `snr_dB`: la SNR depende de la distancia y del
canal y no del dron, y en GOAT quitarla no empeoró el modelo (F1 de validación de 0,594 frente a 0,574).
"""
import numpy as np
from scipy import signal

NOMBRES_TIEMPO = ["papr_dB", "curtosis_amplitud", "desbalance_IQ_dB", "C20", "C40", "C41", "C42", "C60", "C63"]
NOMBRES_ESPECTRALES = ["centroide_MHz", "ancho_banda_99_MHz", "planitud", "entropia_espectral"]
NOMBRES_RASGOS = NOMBRES_TIEMPO + NOMBRES_ESPECTRALES    # 13 rasgos, en este orden


def cumulantes(z):
    """Cumulantes normalizados de orden 2, 4 y 6 de señales complejas con potencia unitaria."""
    z = z - z.mean(axis=1, keepdims=True)
    a2 = np.abs(z)
    a2 = a2 * a2
    a4 = a2 * a2
    c21 = a2.mean(axis=1)
    z2 = z * z
    z4 = z2 * z2
    m20 = z2.mean(axis=1)
    m40 = z4.mean(axis=1)
    m41 = (z2 * a2).mean(axis=1)
    m42 = a4.mean(axis=1)
    m60 = (z4 * z2).mean(axis=1)
    m63 = (a4 * a2).mean(axis=1)
    c40 = m40 - 3 * m20 ** 2
    c41 = m41 - 3 * m20 * c21
    c42 = m42 - np.abs(m20) ** 2 - 2 * c21 ** 2
    c60 = m60 - 15 * m40 * m20 + 30 * m20 ** 3
    c63 = m63 - 9 * c42 * c21 - 6 * c21 ** 3
    return np.stack([np.abs(m20) / c21, np.abs(c40) / c21 ** 2, np.abs(c41) / c21 ** 2, c42.real / c21 ** 2,
                     np.abs(c60) / c21 ** 3, np.abs(c63) / c21 ** 3], axis=1)


def normalizar(ventanas) -> np.ndarray:
    """Ventanas (n, 2, L) con I y Q -> señal compleja de potencia unitaria (n, L) en complex128."""
    xc = (ventanas[:, 0].astype(np.float32) + 1j * ventanas[:, 1].astype(np.float32)).astype(np.complex64)
    return (xc / np.sqrt(np.mean(np.abs(xc) ** 2, axis=1, keepdims=True))).astype(np.complex128)


def amplitud(z, con_desbalance=True) -> np.ndarray:
    """PAPR, curtosis de la envolvente y, si se pide, desbalance I/Q de señales de potencia unitaria."""
    amp = np.abs(z)
    amp2 = amp * amp
    d = amp - amp.mean(axis=1, keepdims=True)
    d2 = d * d
    curtosis = (d2 * d2).mean(axis=1) / d2.mean(axis=1) ** 2 - 3     # igual a scipy.stats.kurtosis (Fisher, sesgada)
    columnas = [10 * np.log10(amp2.max(axis=1) / amp2.mean(axis=1)), curtosis]
    if con_desbalance:
        columnas.append(10 * np.log10(z.real.var(axis=1) / z.imag.var(axis=1)))
    return np.column_stack(columnas)


def c42(z) -> np.ndarray:
    """Solo el cumulante C42 normalizado (las mismas operaciones que `cumulantes`, sin los otros cinco)."""
    z = z - z.mean(axis=1, keepdims=True)
    a2 = np.abs(z)
    a2 = a2 * a2
    c21 = a2.mean(axis=1)
    m20 = (z * z).mean(axis=1)
    return ((a2 * a2).mean(axis=1) - np.abs(m20) ** 2 - 2 * c21 ** 2).real / c21 ** 2


def rasgos_tiempo(z) -> np.ndarray:
    """Los 9 rasgos de tiempo (PAPR, curtosis, desbalance I/Q y 6 cumulantes) de señales de potencia unitaria."""
    return np.column_stack([amplitud(z), cumulantes(z)])


def rasgos_espectrales(z, fs=100e6, bandas=128) -> np.ndarray:
    """Los 4 rasgos de forma espectral sobre el espectro de Welch con `bandas` puntos (Hann, 50 % de traslape)."""
    f = np.fft.fftshift(np.fft.fftfreq(bandas, d=1 / fs)) / 1e6
    _, P = signal.welch(z, fs=fs, window="hann", nperseg=bandas, noverlap=bandas // 2, return_onesided=False,
                        detrend=False, axis=-1)
    P = np.fft.fftshift(P, axes=-1)
    pn = P / P.sum(axis=1, keepdims=True)
    acum = np.cumsum(pn, axis=1)
    return np.column_stack([
        (pn * f).sum(axis=1), f[np.argmax(acum >= 0.995, axis=1)] - f[np.argmax(acum >= 0.005, axis=1)],
        np.exp(np.log(P + 1e-30).mean(axis=1)) / P.mean(axis=1),
        -(pn * np.log(pn + 1e-30)).sum(axis=1) / np.log(bandas)])


def rasgos_escalares(ventanas, fs=100e6, bandas=128) -> np.ndarray:
    """Calcula los 13 rasgos de cada ventana. `ventanas` tiene forma (n, 2, L) con I y Q; devuelve (n, 13) float32."""
    z = normalizar(ventanas)
    return np.column_stack([rasgos_tiempo(z), rasgos_espectrales(z, fs, bandas)]).astype(np.float32)


def rasgos_por_nombre(z, nombres, fs=100e6, bandas=128) -> np.ndarray:
    """Calcula solo los grupos de rasgos que piden `nombres` (sin la SNR) y los devuelve en ese orden."""
    pedidos, valores = set(nombres), {}
    if pedidos & set(NOMBRES_TIEMPO[:3]):
        valores.update(zip(NOMBRES_TIEMPO[:3], amplitud(z, "desbalance_IQ_dB" in pedidos).T))
    if pedidos & set(NOMBRES_TIEMPO[3:]) == {"C42"}:
        valores["C42"] = c42(z)
    elif pedidos & set(NOMBRES_TIEMPO[3:]):
        valores.update(zip(NOMBRES_TIEMPO[3:], cumulantes(z).T))
    if pedidos & set(NOMBRES_ESPECTRALES):
        valores.update(zip(NOMBRES_ESPECTRALES, rasgos_espectrales(z, fs, bandas).T))
    return np.column_stack([valores[n] for n in nombres])


def potencia_dB(ventanas) -> np.ndarray:
    """Potencia media absoluta de cada ventana (n, 2, L) en dB. No es parte de los 13 rasgos: depende de la
    distancia y del canal, así que no se usa para identificar el modelo, pero sí informa el estado de vuelo."""
    v = ventanas.astype(np.float32)
    return (10 * np.log10(np.mean(v[:, 0] ** 2 + v[:, 1] ** 2, axis=1) + 1e-20)).astype(np.float32)


def rasgos_en_lotes(ventanas, lote=500, **parametros) -> np.ndarray:
    """Igual que `rasgos_escalares`, por lotes, para acotar la memoria (cada ventana ocupa ~0,3 MB en complex128)."""
    return np.concatenate([rasgos_escalares(ventanas[i:i + lote], **parametros)
                           for i in range(0, len(ventanas), lote)])
