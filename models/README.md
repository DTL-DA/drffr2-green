# Modelos

## goat3_boosting.joblib (modelo por defecto de `predecir`)

Clasificador del protocolo B con 3 rasgos elegidos por GOAT v2, entrenado con las 14 unidades de entrenamiento. Reemplaza a N0: misma exactitud con 2,6 veces menos cómputo por decisión.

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
