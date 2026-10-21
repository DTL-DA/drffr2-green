# ============================================================================================
# COPIA DE ESTUDIO, ANOTADA LÍNEA POR LÍNEA — NO ES PARTE DEL PIPELINE
# ============================================================================================
# Este archivo es una copia comentada de src/drffr2/rasgos.py, pensada para entender (y poder
# explicarle a la tutora) qué hace cada línea. El original NO se tocó: sigue sin comentarios de
# "qué hace cada línea" porque el resto del proyecto mantiene ese estilo limpio. Este archivo no
# se importa desde ningún otro módulo del pipeline; es solo material de referencia.
#
# QUÉ VA A HACER ESTE ARCHIVO (introducción general):
# `rasgos.py` recibe ventanas de señal I/Q (la parte real e imaginaria de la señal de radio
# capturada) y calcula, para cada ventana, un vector de 13 números — los "rasgos" (features) que
# después entran a los modelos de machine learning (N0, GOAT, goat3_boosting). Estos 13 rasgos se
# dividen en dos grupos:
#   - 9 rasgos de "tiempo": miden la forma de la envolvente de la señal (PAPR, curtosis,
#     desbalance IQ) y su estructura estadística de orden superior (6 cumulantes). Son la "huella"
#     de las imperfecciones del hardware del transmisor (amplificador, mezclador, osciladores).
#   - 4 rasgos "espectrales": miden la forma del espectro de frecuencia (centroide, ancho de
#     banda, planitud, entropía), calculados con el método de Welch.
# La idea de fondo (igual que en el artículo de Swinney y Woods que este proyecto replica) es que
# estas imperfecciones de hardware son distintas entre modelos de dron, aunque transmitan la misma
# información, y por eso sirven para identificar qué modelo de dron está transmitiendo.
# ============================================================================================

"""Rasgos escalares de una ventana I/Q: estadísticos en el tiempo, cumulantes y forma espectral.

Portado de `caracteristicas` del cuaderno GOAT (protocolo B), sin `snr_dB`: la SNR depende de la distancia y del
canal y no del dron, y en GOAT quitarla no empeoró el modelo (F1 de validación de 0,594 frente a 0,574).
"""
# Docstring original del módulo (sin tocar): ya explica por qué NO está `snr_dB` en este archivo —
# la relación señal/ruido depende de qué tan lejos y en qué canal se midió, no del dron en sí, así
# que meterla como rasgo sería "hacer trampa" (el modelo aprendería la distancia, no el hardware).
# GOAT confirmó esto de forma empírica: quitarla no empeoró el resultado.

import numpy as np
# Descarga/carga de la librería NumPy para hacer cálculo numérico vectorizado (arreglos, FFT,
# operaciones matemáticas sobre miles de ventanas a la vez, sin escribir bucles en Python puro).
# Es la base de casi todas las cuentas de este archivo.

from scipy import signal
# Carga el submódulo `signal` de SciPy, que trae `signal.welch`: el método de Welch para estimar
# la densidad espectral de potencia (cuánta energía hay en cada banda de frecuencia). Se usa solo
# dentro de `rasgos_espectrales`.

NOMBRES_TIEMPO = ["papr_dB", "curtosis_amplitud", "desbalance_IQ_dB", "C20", "C40", "C41", "C42", "C60", "C63"]
# Lista con el NOMBRE de cada uno de los 9 rasgos de "tiempo", en el mismo orden en que los
# calcula `rasgos_tiempo()` más abajo. No contiene números: es solo la "etiqueta" de cada columna,
# para que el resto del proyecto (tablas, reportes, selección de rasgos en GOAT) sepa qué es cada
# valor sin tener que recordar el orden de memoria.

NOMBRES_ESPECTRALES = ["centroide_MHz", "ancho_banda_99_MHz", "planitud", "entropia_espectral"]
# Lo mismo que la lista anterior, pero para los 4 rasgos espectrales que calcula
# `rasgos_espectrales()` más abajo.

NOMBRES_RASGOS = NOMBRES_TIEMPO + NOMBRES_ESPECTRALES    # 13 rasgos, en este orden
# Se concatenan las dos listas en una sola, de 13 nombres. Este es el orden "oficial" de columnas
# que usa todo el proyecto cuando guarda o lee la matriz de 13 rasgos (por ejemplo en
# rasgos_cache.py, al construir el archivo rasgos.npy que después entrena los modelos).


def cumulantes(z):
    """Cumulantes normalizados de orden 2, 4 y 6 de señales complejas con potencia unitaria."""
    # QUÉ ES: los cumulantes son estadísticos de orden superior (parecidos a la varianza, pero de
    # orden 4 y 6) muy usados en reconocimiento de huella de RF y clasificación de modulación,
    # porque capturan "forma" de la señal que la media y la varianza no alcanzan a describir.
    # DÓNDE SE USA: la llama `rasgos_tiempo()` (más abajo, para calcular los 6 cumulantes de los 13
    # rasgos) y también `goat_green.py` (línea 126), al medir el costo computacional de incluir
    # "los_6" cumulantes como grupo de rasgos dentro del diseño de experimentos de Taguchi/GOAT.
    z = z - z.mean(axis=1, keepdims=True)
    # Le resta a cada ventana su propio promedio (quita el componente DC / offset), para que los
    # cumulantes midan la forma de la señal y no un desplazamiento constante.
    a2 = np.abs(z)
    # Magnitud (valor absoluto) de cada muestra compleja: |z|.
    a2 = a2 * a2
    # Reutiliza la variable `a2` para guardar |z|² (la potencia instantánea de cada muestra).
    a4 = a2 * a2
    # |z|⁴, para los cumulantes de orden más alto (C42, C60, C63).
    c21 = a2.mean(axis=1)
    # Promedio de |z|² en toda la ventana: esto es la potencia media, se usa para normalizar todos
    # los cumulantes al final (para que no dependan de qué tan "fuerte" se recibió la señal).
    z2 = z * z
    # z² (sin conjugar), ingrediente de los momentos de orden 4 y 6.
    z4 = z2 * z2
    # z⁴, ingrediente del momento de orden 8 usado en C60/C63.
    m20 = z2.mean(axis=1)
    # Momento M20 = promedio de z² en la ventana.
    m40 = z4.mean(axis=1)
    # Momento M40 = promedio de z⁴.
    m41 = (z2 * a2).mean(axis=1)
    # Momento M41 = promedio de z² · |z|².
    m42 = a4.mean(axis=1)
    # Momento M42 = promedio de |z|⁴.
    m60 = (z4 * z2).mean(axis=1)
    # Momento M60 = promedio de z⁶.
    m63 = (a4 * a2).mean(axis=1)
    # Momento M63 = promedio de |z|⁶.
    c40 = m40 - 3 * m20 ** 2
    # Cumulante de orden 4 (C40), a partir de la fórmula estándar en función de los momentos.
    c41 = m41 - 3 * m20 * c21
    # Cumulante C41.
    c42 = m42 - np.abs(m20) ** 2 - 2 * c21 ** 2
    # Cumulante C42 (el más usado en la literatura de huella de RF; también es el único que usa el
    # modelo final de 3 rasgos, `goat3_boosting`).
    c60 = m60 - 15 * m40 * m20 + 30 * m20 ** 3
    # Cumulante de orden 6 (C60).
    c63 = m63 - 9 * c42 * c21 - 6 * c21 ** 3
    # Cumulante C63.
    return np.stack([np.abs(m20) / c21, np.abs(c40) / c21 ** 2, np.abs(c41) / c21 ** 2, c42.real / c21 ** 2,
                     np.abs(c60) / c21 ** 3, np.abs(c63) / c21 ** 3], axis=1)
    # Devuelve los 6 cumulantes YA NORMALIZADOS (cada uno dividido entre una potencia de `c21`, la
    # potencia media), en una sola matriz de 6 columnas — ese es el orden C20, C40, C41, C42, C60,
    # C63 que aparece en `NOMBRES_TIEMPO`. Normalizar así los hace comparables entre ventanas con
    # distinta potencia recibida (distinta distancia/ganancia), que es justo el objetivo: que el
    # rasgo hable del hardware del dron, no de qué tan cerca estaba la antena.


def normalizar(ventanas) -> np.ndarray:
    """Ventanas (n, 2, L) con I y Q -> señal compleja de potencia unitaria (n, L) en complex128."""
    # QUÉ ES: junta las dos componentes I y Q en un solo número complejo por muestra, y además
    # reescala cada ventana para que tenga potencia promedio 1 (potencia "unitaria"). Este paso es
    # el primero que corre sobre cualquier ventana cruda, antes de calcular cualquier rasgo.
    # DÓNDE SE USA: `rasgos_escalares()` (más abajo, para la extracción estándar de los 13 rasgos),
    # `goat_green.py` (líneas 57, 170 y 172, al extraer rasgos para el diseño de experimentos
    # GOAT) y `predecir.py` (línea 118, cada vez que el sistema predice sobre una captura nueva).
    xc = (ventanas[:, 0].astype(np.float32) + 1j * ventanas[:, 1].astype(np.float32)).astype(np.complex64)
    # Toma el canal 0 (componente I) y el canal 1 (componente Q) de cada ventana y arma el número
    # complejo z = I + jQ, en precisión complex64 para ahorrar memoria.
    return (xc / np.sqrt(np.mean(np.abs(xc) ** 2, axis=1, keepdims=True))).astype(np.complex128)
    # Calcula la potencia media de cada ventana (promedio de |z|²), saca su raíz cuadrada y divide
    # la señal entre ese valor: así, después de esta línea, toda ventana tiene potencia promedio
    # exactamente 1, sin importar qué tan fuerte llegó la señal originalmente. Al final convierte a
    # complex128 (más precisión) para los cálculos que siguen.


def amplitud(z, con_desbalance=True) -> np.ndarray:
    """PAPR, curtosis de la envolvente y, si se pide, desbalance I/Q de señales de potencia unitaria."""
    # QUÉ ES: calcula 2 o 3 rasgos relacionados con la ENVOLVENTE (la magnitud) de la señal, no con
    # su fase. PAPR mide qué tan "picuda" es la potencia instantánea frente al promedio; la
    # curtosis mide qué tan pesada es la cola de la distribución de amplitud; el desbalance I/Q
    # mide si el hardware del transmisor trata distinto la rama I y la rama Q (un defecto de
    # fabricación típico de cada modelo de amplificador/mezclador).
    # DÓNDE SE USA: la llama `rasgos_tiempo()` (para los 3 primeros de los 9 rasgos de tiempo) y
    # `rasgos_por_nombre()` (cuando un modelo entrenado solo necesita estos 2-3 rasgos, sin los
    # cumulantes ni los espectrales — así se ahorra cómputo en inferencia).
    amp = np.abs(z)
    # Envolvente (magnitud) de la señal compleja en cada muestra: |z|.
    amp2 = amp * amp
    # Potencia instantánea: |z|².
    d = amp - amp.mean(axis=1, keepdims=True)
    # Desviación de la envolvente respecto a su propio promedio dentro de la ventana.
    d2 = d * d
    # Esa desviación al cuadrado, ingrediente de la curtosis.
    curtosis = (d2 * d2).mean(axis=1) / d2.mean(axis=1) ** 2 - 3     # igual a scipy.stats.kurtosis (Fisher, sesgada)
    # Curtosis de Fisher: cuarto momento centrado dividido entre el cuadrado del segundo momento,
    # menos 3 (para que una distribución normal dé curtosis 0). El comentario original ya aclara
    # que es matemáticamente igual a `scipy.stats.kurtosis`, solo que calculada a mano por
    # velocidad (evita la sobrecarga de llamar a SciPy miles de veces).
    columnas = [10 * np.log10(amp2.max(axis=1) / amp2.mean(axis=1)), curtosis]
    # Arma la lista de columnas: primero el PAPR en decibeles (pico de potencia entre potencia
    # promedio, en escala logarítmica), luego la curtosis ya calculada.
    if con_desbalance:
        columnas.append(10 * np.log10(z.real.var(axis=1) / z.imag.var(axis=1)))
        # Si se pidió (parámetro `con_desbalance`), agrega una tercera columna: la razón entre la
        # varianza de la parte real (I) y la parte imaginaria (Q), en dB. Si el hardware tratara
        # igual ambas ramas, esta razón sería 0 dB; que no lo sea es la "huella" del desbalance.
    return np.column_stack(columnas)
    # Junta las 2 o 3 columnas en una sola matriz (una fila por ventana).


def c42(z) -> np.ndarray:
    """Solo el cumulante C42 normalizado (las mismas operaciones que `cumulantes`, sin los otros cinco)."""
    # QUÉ ES: una versión recortada de `cumulantes()` que calcula ÚNICAMENTE C42 (el cumulante más
    # informativo, según la literatura y según lo que confirmó GOAT en este proyecto), evitando
    # calcular los otros 5 cuando no se necesitan. Es una optimización de velocidad, no un rasgo
    # distinto: el número que devuelve es idéntico a la columna C42 de `cumulantes()`.
    # DÓNDE SE USA: solo dentro de `rasgos_por_nombre()`, cuando el modelo que está prediciendo
    # (por ejemplo `goat3_boosting`, el modelo de 3 rasgos) pide C42 pero no los otros 5
    # cumulantes — así la inferencia en la Raspberry Pi es más rápida.
    z = z - z.mean(axis=1, keepdims=True)
    # Igual que en `cumulantes()`: quita el offset DC de cada ventana.
    a2 = np.abs(z)
    # Magnitud |z|.
    a2 = a2 * a2
    # |z|², la potencia instantánea.
    c21 = a2.mean(axis=1)
    # Potencia media de la ventana (el mismo "c21" que en `cumulantes()`, usado para normalizar).
    m20 = (z * z).mean(axis=1)
    # Momento M20 = promedio de z².
    return ((a2 * a2).mean(axis=1) - np.abs(m20) ** 2 - 2 * c21 ** 2).real / c21 ** 2
    # Calcula M42 (promedio de |z|⁴), le resta |M20|² y 2·c21², toma la parte real y normaliza
    # dividiendo entre c21² — exactamente la misma fórmula de C42 que hay dentro de `cumulantes()`,
    # pero sin calcular de paso C40, C41, C60 ni C63.


def rasgos_tiempo(z) -> np.ndarray:
    """Los 9 rasgos de tiempo (PAPR, curtosis, desbalance I/Q y 6 cumulantes) de señales de potencia unitaria."""
    # QUÉ ES: la función "ensambladora" de todo el bloque de rasgos en el dominio del tiempo: junta
    # los 3 de `amplitud()` con los 6 de `cumulantes()` para formar los 9 primeros de los 13 rasgos
    # totales.
    # DÓNDE SE USA: la llama `rasgos_escalares()` (más abajo) y también se llama directamente desde
    # `goat_green.py` (línea 58), al construir la caché de rasgos para el diseño de experimentos.
    return np.column_stack([amplitud(z), cumulantes(z)])
    # Pone en columnas, una al lado de la otra: las 3 columnas de `amplitud()` y las 6 de
    # `cumulantes()`, en ese orden — coincide exactamente con el orden de `NOMBRES_TIEMPO`.


def rasgos_espectrales(z, fs=100e6, bandas=128) -> np.ndarray:
    """Los 4 rasgos de forma espectral sobre el espectro de Welch con `bandas` puntos (Hann, 50 % de traslape)."""
    # QUÉ ES: calcula la forma del espectro de frecuencia de cada ventana usando el método de
    # Welch (que promedia varios sub-espectros para que la estimación sea menos ruidosa), y de ahí
    # saca 4 números que resumen esa forma: dónde está centrada la energía, qué tan ancha es,
    # qué tan "plana"/tonal es, y qué tan dispersa (entropía).
    # DÓNDE SE USA: la llama `rasgos_escalares()` (para los últimos 4 de los 13 rasgos),
    # `goat_green.py` (líneas 59 y 138, extracción y evaluación dentro del diseño GOAT) e
    # indirectamente `predecir.py`, a través de `rasgos_por_nombre()`.
    f = np.fft.fftshift(np.fft.fftfreq(bandas, d=1 / fs)) / 1e6
    # Arma el eje de frecuencias correspondiente a `bandas` puntos de FFT, a la frecuencia de
    # muestreo `fs`, lo reordena para que vaya de negativo a positivo (`fftshift`) y lo convierte
    # de Hz a MHz.
    _, P = signal.welch(z, fs=fs, window="hann", nperseg=bandas, noverlap=bandas // 2, return_onesided=False,
                        detrend=False, axis=-1)
    # Calcula la densidad espectral de potencia con el método de Welch: divide la ventana en
    # segmentos de tamaño `bandas` con 50 % de traslape, aplica una ventana de Hann a cada
    # segmento (para suavizar los bordes) y promedia los espectros resultantes. `return_onesided
    # =False` conserva frecuencias negativas y positivas (necesario porque la señal es compleja,
    # no solo real); `detrend=False` evita que SciPy le quite una tendencia que no corresponde
    # quitar aquí (ya se normalizó la señal antes).
    P = np.fft.fftshift(P, axes=-1)
    # Reordena el espectro de potencia `P` para que coincida con el orden del eje de frecuencias
    # `f` (de negativo a positivo).
    pn = P / P.sum(axis=1, keepdims=True)
    # Normaliza el espectro para que sume 1 en cada ventana: así `pn` se puede tratar como una
    # distribución de probabilidad de energía por frecuencia.
    acum = np.cumsum(pn, axis=1)
    # Suma acumulada de `pn`: en qué frecuencia se ha acumulado tal o cual porcentaje de la
    # energía total. Se usa para encontrar el ancho de banda al 99 %.
    return np.column_stack([
        (pn * f).sum(axis=1), f[np.argmax(acum >= 0.995, axis=1)] - f[np.argmax(acum >= 0.005, axis=1)],
        np.exp(np.log(P + 1e-30).mean(axis=1)) / P.mean(axis=1),
        -(pn * np.log(pn + 1e-30)).sum(axis=1) / np.log(bandas)])
    # Arma las 4 columnas finales, en el orden de `NOMBRES_ESPECTRALES`:
    #  1) Centroide espectral: promedio ponderado de la frecuencia por la energía en cada banda —
    #     el "centro de masa" del espectro.
    #  2) Ancho de banda al 99 %: la distancia entre la frecuencia donde se acumula el 0,5 % de la
    #     energía y donde se acumula el 99,5 % — así el 99 % central de la energía queda adentro.
    #  3) Planitud espectral: razón entre la media geométrica y la media aritmética de la potencia
    #     por banda (el "+1e-30" evita log(0)); cerca de 1 es un espectro parejo/ruidoso, cerca de
    #     0 es un espectro con picos (tonal).
    #  4) Entropía espectral: entropía de Shannon de la distribución `pn`, normalizada entre 0 y 1
    #     dividiendo entre log(bandas) — mide qué tan "dispersa" o concentrada está la energía.


def rasgos_escalares(ventanas, fs=100e6, bandas=128) -> np.ndarray:
    """Calcula los 13 rasgos de cada ventana. `ventanas` tiene forma (n, 2, L) con I y Q; devuelve (n, 13) float32."""
    # QUÉ ES: la función de más alto nivel de este archivo — el "punto de entrada" normal para
    # calcular los 13 rasgos completos a partir de ventanas crudas I/Q, sin que quien la llama
    # tenga que saber nada de los pasos internos (normalizar, tiempo, espectrales).
    # DÓNDE SE USA: la llama `rasgos_en_lotes()` (más abajo), que es la que de verdad usa el resto
    # del proyecto para construir la caché de rasgos de todas las capturas.
    z = normalizar(ventanas)
    # Primer paso obligatorio: pasar de I/Q por separado a señal compleja de potencia unitaria.
    return np.column_stack([rasgos_tiempo(z), rasgos_espectrales(z, fs, bandas)]).astype(np.float32)
    # Junta los 9 rasgos de tiempo con los 4 espectrales (13 en total) y los convierte a float32
    # (basta esa precisión para entrenar los modelos, y ocupa la mitad de memoria que float64).


def rasgos_por_nombre(z, nombres, fs=100e6, bandas=128) -> np.ndarray:
    """Calcula solo los grupos de rasgos que piden `nombres` (sin la SNR) y los devuelve en ese orden."""
    # QUÉ ES: una versión "a la carta" de `rasgos_escalares()`: en vez de calcular siempre los 13
    # rasgos, calcula SOLO los que pide la lista `nombres` — útil en inferencia, cuando un modelo
    # ya entrenado (como `goat3_boosting`, que solo usa PAPR, curtosis y C42) no necesita gastar
    # tiempo calculando los otros 10.
    # DÓNDE SE USA: la llama `predecir.py` (línea 120), cada vez que el sistema predice sobre una
    # captura nueva con cualquier modelo basado en rasgos (no las redes neuronales).
    pedidos, valores = set(nombres), {}
    # Convierte la lista pedida en un conjunto (para buscar más rápido) y prepara un diccionario
    # vacío donde se irán guardando los rasgos ya calculados, por nombre.
    if pedidos & set(NOMBRES_TIEMPO[:3]):
        # Si lo pedido tiene intersección con los primeros 3 nombres de tiempo (PAPR, curtosis,
        # desbalance IQ), es necesario calcular `amplitud()`.
        valores.update(zip(NOMBRES_TIEMPO[:3], amplitud(z, "desbalance_IQ_dB" in pedidos).T))
        # Llama a `amplitud()`, pidiendo el desbalance IQ solo si de verdad se pidió (para no
        # calcular una columna de más), y guarda cada columna resultante bajo su nombre.
    if pedidos & set(NOMBRES_TIEMPO[3:]) == {"C42"}:
        # Caso especial: si de los 6 cumulantes SOLO se pidió C42 (ni uno más), usa el atajo
        # rápido `c42()` en vez de calcular los 6.
        valores["C42"] = c42(z)
    elif pedidos & set(NOMBRES_TIEMPO[3:]):
        # Si se pidió algún cumulante pero no es (únicamente) C42, calcula los 6 de una vez con
        # `cumulantes()` y guarda cada uno.
        valores.update(zip(NOMBRES_TIEMPO[3:], cumulantes(z).T))
    if pedidos & set(NOMBRES_ESPECTRALES):
        # Si se pidió algún rasgo espectral, calcula los 4 de una vez (no hay atajo parcial para
        # estos, a diferencia de los cumulantes).
        valores.update(zip(NOMBRES_ESPECTRALES, rasgos_espectrales(z, fs, bandas).T))
    return np.column_stack([valores[n] for n in nombres])
    # Arma la matriz final tomando de `valores` cada rasgo pedido, EN EL ORDEN en que vinieron en
    # `nombres` (no en el orden de `NOMBRES_RASGOS`) — importante porque el modelo entrenado espera
    # sus columnas en un orden específico.


def potencia_dB(ventanas) -> np.ndarray:
    """Potencia media absoluta de cada ventana (n, 2, L) en dB. No es parte de los 13 rasgos: depende de la
    distancia y del canal, así que no se usa para identificar el modelo, pero sí informa el estado de vuelo."""
    # QUÉ ES: a diferencia de todos los rasgos anteriores (que se calculan DESPUÉS de normalizar la
    # potencia a 1), esta función mide la potencia ABSOLUTA, sin normalizar — es decir, qué tan
    # fuerte llegó la señal de verdad. El propio docstring ya explica por qué no es uno de los 13
    # rasgos "oficiales": depende de la distancia a la antena y del canal usado, no del hardware
    # del dron, así que identificar el MODELO de dron con esto sería hacer trampa (aprendería
    # "qué tan lejos estaba", no "qué dron es"). Sí es útil para otra tarea: detectar el ESTADO de
    # vuelo (despegando, en hover, etc.), donde la potencia recibida sí es información relevante.
    # DÓNDE SE USA: `rasgos_cache.py` la agrega como una 14ª columna extra al construir la caché
    # completa de rasgos; `n0.py` la excluye explícitamente (`X[:, :-1]`) cuando la tarea es
    # identificar el modelo de dron, y la conserva cuando la tarea es el estado de vuelo.
    v = ventanas.astype(np.float32)
    # Convierte las ventanas crudas (I y Q) a float32.
    return (10 * np.log10(np.mean(v[:, 0] ** 2 + v[:, 1] ** 2, axis=1) + 1e-20)).astype(np.float32)
    # Calcula la potencia instantánea sumando I² + Q², promedia en toda la ventana, convierte a
    # decibeles (con un "+1e-20" para evitar log(0) si la ventana fuera silencio puro).


def rasgos_en_lotes(ventanas, lote=500, **parametros) -> np.ndarray:
    """Igual que `rasgos_escalares`, por lotes, para acotar la memoria (cada ventana ocupa ~0,3 MB en complex128)."""
    # QUÉ ES: hace exactamente lo mismo que `rasgos_escalares()`, pero procesando las ventanas en
    # grupos ("lotes") de 500 en vez de todas de una sola vez. Es necesario porque, como dice el
    # docstring, cada ventana en complex128 ocupa bastante memoria, y con miles de ventanas de
    # golpe se podría agotar la RAM del equipo que procesa los datos.
    # DÓNDE SE USA: `rasgos_cache.py` la usa para construir, de una sola vez, el archivo
    # `rasgos.npy` con los 13 rasgos de TODAS las ventanas de TODAS las capturas del dataset — el
    # insumo que después entrena los modelos N0, GOAT y goat3_boosting.
    return np.concatenate([rasgos_escalares(ventanas[i:i + lote], **parametros)
                           for i in range(0, len(ventanas), lote)])
    # Recorre `ventanas` de `lote` en `lote` (por defecto 500), calcula los rasgos de cada trozo
    # con `rasgos_escalares()`, y al final pega (`concatenate`) todos los resultados en una sola
    # matriz — como si se hubiera calculado todo de una vez, pero sin el pico de memoria.
