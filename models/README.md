# Modelos

## n0_boosting.joblib

Clasificador N0 del protocolo B, entrenado con las 14 unidades de entrenamiento.

- Tipo: `HistGradientBoostingClassifier` de scikit-learn 1.9.1 (7 hojas, 100 muestras mínimas por hoja, 50 % de las características, 200 iteraciones).
- Entrada: 14 rasgos escalares de una ventana de 16 384 muestras I/Q (100 MS/s), en este orden: `snr_dB`, `papr_dB`, `curtosis_amplitud`, `desbalance_IQ_dB`, `C20`, `C40`, `C41`, `C42`, `C60`, `C63`, `centroide_MHz`, `ancho_banda_99_MHz`, `planitud`, `entropia_espectral` (los espectrales con 128 bandas de Welch).
- Salida: probabilidad de cada clase, en el orden `mavicAir2`, `mavicAir2s`, `mini4PRO`.
- Tamaño: 568 KB.
- Integridad: la huella SHA-256 está en `SHA256SUMS` y la verifica `tests/test_manifiestos.py`.

Los archivos `.joblib` son pickles: no se deben cargar si su huella no coincide con `SHA256SUMS`.
