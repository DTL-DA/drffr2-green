# Modelos

## mobilenet_small_numpy_logistica.joblib (modelo por defecto de `predecir`)

La misma red y el mismo método que `mobilenet_small_logistica`, con el espectrograma calculado con NumPy (`drffr2.espectrograma_rapido`) en lugar de dibujado con Matplotlib, que era el cuello de botella medido.

- Espectrograma: FFT de 1 024, Hann, traslape de 120, potencia unilateral en dB, escala con la matriz completa y viridis (la tabla de 256 colores viaja en los metadatos); reproduce la imagen de Matplotlib con correlación de 0,99. No necesita matplotlib.
- Clasificador: `StandardScaler` y `LogisticRegression` (C = 1, elegido con los 3 pliegues por dron), entrenado con las 14 unidades de entrenamiento; 22 KB.
- Validación anidada sobre los 20 drones (`configs/espectrograma_numpy.yaml`, `reports/espectrograma_numpy/`): **98,2 %** por captura [93,5–100] y 96,6 % con un segmento de 80 ms, idéntico a la versión con Matplotlib (McNemar 0 contra 0); criterio de adopción registrado antes de correr y cumplido.
- Costo medido (`reports/costo/`, 1 hilo, i5-1235U): **185 ms por segmento de 80 ms** de punta a punta (espectrograma 162 ms, red 21 ms, logística 1 ms), 4,4 veces menos que con Matplotlib y 11,6 veces menos que la VGG16 de Swinney (2 143 ms); 0,56 GFLOPs por segmento (55 veces menos que la VGG16); memoria pico de 574 MB frente a 2 003 MB; 3,6 MB en disco frente a 172 MB.
- Se regenera con `python -m drffr2.redes_preentrenadas exportar --config configs/espectrograma_numpy.yaml` y se verifica con `python -m drffr2.predecir --verificar`.

## mobilenet_small_logistica.joblib (versión con Matplotlib: `--modelo mobilenet_small_logistica`)

Identificación del modelo de dron con una red preentrenada liviana, apta para ARM: MobileNetV3-Small de ImageNet, congelada, sobre el espectrograma de 80 ms, y regresión logística. Es el método de Swinney y Woods (2022) con la VGG16 reemplazada por una red diseñada para procesadores móviles.

- Entrada: cada segmento de 80 ms de la captura (8 000 000 muestras; señal I + Q) dibujado como espectrograma de 224 × 224 con Matplotlib (FFT de 1 024, Hanning, traslape de 120), con la normalización de ImageNet.
- Red: parte convolucional de `mobilenet_v3_small` de torchvision (pesos `IMAGENET1K_V1`, verificados con su SHA-256 en los metadatos), con promedio global: 576 rasgos por segmento.
- Clasificador: `StandardScaler` y `LogisticRegression` de scikit-learn (C = 10, elegido con los 3 pliegues por dron), entrenado con las 14 unidades de entrenamiento. Archivo de 22 KB.
- Decisión: promedio de las log-probabilidades de los segmentos de la captura (17 por captura, o los que se pidan con `--segmentos`).
- Selección: validación anidada sobre los 20 drones entre 3 redes, 2 representaciones y 3 variantes (`configs/redes_preentrenadas.yaml`, `reports/redes_preentrenadas/`).
- Desempeño por captura en la validación anidada: **98,2 %** [93,5–100] (96,7 % con un solo segmento de 80 ms), frente a 93,8–94,7 % de la VGG16 y 77,9 % del gradient boosting de 3 rasgos.
- Costo medido (`reports/costo/`, 1 hilo): 819 ms por segmento de punta a punta, de los cuales unos 800 ms son el dibujo con Matplotlib; por eso se reemplazó por la versión con NumPy.
- Limitaciones: conjunto cerrado (3 modelos de dron); supone que hay un dron transmitiendo; vuelo estacionario a 5,745 GHz con un solo tipo de receptor.
- Se regenera con `python -m drffr2.redes_preentrenadas exportar` y se verifica con `python -m drffr2.predecir --verificar`.

## goat3_boosting.joblib (alternativa sin torch: `--modelo goat3_boosting`)

Clasificador del protocolo B con 3 rasgos elegidos por GOAT v2, entrenado con las 14 unidades de entrenamiento: misma exactitud que N0 con 2,6 veces menos cómputo por decisión, y sin torch (corre en la imagen ligera de ARM).

- Tipo: `HistGradientBoostingClassifier` de scikit-learn 1.9.1, con los mismos hiperparámetros de N0 (7 hojas, 100 muestras mínimas por hoja, 50 % de las características, 200 iteraciones).
- Entrada: 3 rasgos de una ventana de 16 384 muestras I/Q (100 MS/s), en este orden: `papr_dB`, `curtosis_amplitud`, `C42`. Sin SNR ni rasgos espectrales.
- Salida: probabilidad de cada clase, en el orden `mavicAir2`, `mavicAir2s`, `mini4PRO`; la decisión de la captura promedia las log-probabilidades de hasta 200 ventanas con ráfaga.
- Selección: GOAT v2 (L9 y confirmación), la misma configuración que la búsqueda exhaustiva de 78 combinaciones (`configs/goat_v2.yaml`, `reports/goat_v2/`).
- Desempeño por captura: 78,6 % en las 6 unidades de prueba (segundo uso de la prueba) y 77,9 % en la validación anidada dejando un dron fuera sobre los 20 (`reports/goat_anidado/`), frente a 81,0 % y 77,0 % de N0. Costo por decisión: 172 ms frente a 447 ms de N0.
- Limitaciones: conjunto cerrado (otro modelo de dron se asigna igual a uno de los tres); mini4PRO es la clase débil (40 % en la validación anidada); supone que hay un dron transmitiendo; entrenado en vuelo estacionario a 5,745 GHz.
- Tamaño: 544 KB. Se regenera con `python -m drffr2.goat_v2 exportar` y se verifica con `python -m drffr2.predecir --verificar`.

## n0_boosting.joblib (alternativa: `--modelo n0_boosting`)

Clasificador N0 del protocolo B, entrenado con las 14 unidades de entrenamiento.

- Tipo: `HistGradientBoostingClassifier` de scikit-learn 1.9.1 (7 hojas, 100 muestras mínimas por hoja, 50 % de las características, 200 iteraciones).
- Entrada: 14 rasgos escalares de una ventana de 16 384 muestras I/Q (100 MS/s), en este orden: `snr_dB`, `papr_dB`, `curtosis_amplitud`, `desbalance_IQ_dB`, `C20`, `C40`, `C41`, `C42`, `C60`, `C63`, `centroide_MHz`, `ancho_banda_99_MHz`, `planitud`, `entropia_espectral` (los espectrales con 128 bandas de Welch).
- Salida: probabilidad de cada clase, en el orden `mavicAir2`, `mavicAir2s`, `mini4PRO`.
- Tamaño: 568 KB.
- Integridad: la huella SHA-256 está en `SHA256SUMS` y la verifica `tests/test_manifiestos.py`.

Los archivos `.joblib` son pickles: no se deben cargar si su huella no coincide con `SHA256SUMS`.
