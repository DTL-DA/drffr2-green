# Índice del repositorio `drffr2-green`

Mapa de navegación: qué hace cada script, en qué orden corre el pipeline, qué config y qué carpeta de `reports/` le corresponde, y de dónde sale cada tabla/figura del paper IEEE. Pensado para que cualquier lector (tutora, jurado, tú mismo en seis meses) ubique un archivo sin tener que leer todo el código primero.

Verificado contra el código y, para las figuras, contra las imágenes generadas (no es un documento aparte: si el código cambia, este índice puede quedar desactualizado — ver la nota al final).

## 1. Mapa de carpetas

| Carpeta | Contenido |
|---|---|
| [src/drffr2/](src/drffr2/) | Los scripts del pipeline (uno por experimento o etapa) |
| [configs/](configs/) | Un YAML por experimento: semilla, partición, hiperparámetros — lo que hay que fijar *antes* de correr |
| [reports/](reports/) | Salida de cada experimento: `resumen.json`, CSVs y figuras `.png`, una subcarpeta por config |
| [models/](models/) | Los 4 modelos finales entrenados (`.joblib` + `.json` con metadata + `SHA256SUMS`) |
| [data/manifests/](data/manifests/) | Manifiestos CSV: qué archivo es qué dron, y la partición fija train/prueba |
| [tests/](tests/) | Un `test_<script>.py` por script de `src/drffr2/`, más pruebas de integridad transversales |
| [notebooks/](notebooks/) | `01_eda.ipynb` y `02_benchmark.ipynb` — donde se ensamblan las comparaciones finales entre modelos |
| [scripts/](scripts/) | `curva_en_vivo.py` (recalcula y dibuja la curva de aprendizaje sin escribir en `reports/`) y `corrida_pi.sh` (corrida en la Raspberry Pi 4) |
| [docker/](docker/) | `Dockerfile` (completo, con torch) y `Dockerfile.ligera` (sin torch, para ARM) |

## 2. El pipeline en orden lógico

| Fase | Script(s) | Config | Produce en `reports/` |
|---|---|---|---|
| 0. Utilidades | [config.py](src/drffr2/config.py) | — | lectura de YAML y rutas (`DRFFR2_DATA`) |
| 1. Ingesta y datos | [ingesta.py](src/drffr2/ingesta.py), [eda.py](src/drffr2/eda.py) | — | [eda/](reports/eda/) |
| 2. Rasgos escalares (14) | [rasgos.py](src/drffr2/rasgos.py), [rasgos_cache.py](src/drffr2/rasgos_cache.py) | — | caché `rasgos.npy` (no versionada) |
| 3. Protocolo A (paridad con los autores) | [n0.py](src/drffr2/n0.py), [n1.py](src/drffr2/n1.py), [n2.py](src/drffr2/n2.py) | `protocolo_A.yaml` | [protocolo_A/](reports/protocolo_A/), [protocolo_A_v2/](reports/protocolo_A_v2/), [protocolo_A_espectro/](reports/protocolo_A_espectro/) |
| 4. Referencia Swinney y Woods | [referencia_swinney.py](src/drffr2/referencia_swinney.py) | `referencia_swinney.yaml` | [protocolo_B_swinney/](reports/protocolo_B_swinney/) |
| 4b. Ablación (sin VGG16) | [ablacion_sin_vgg.py](src/drffr2/ablacion_sin_vgg.py) | `ablacion_sin_vgg.yaml` | [protocolo_B_sin_vgg/](reports/protocolo_B_sin_vgg/) |
| 5. Afinamiento GOAT (L18, 2 respuestas), fuera del paper | [goat_green.py](src/drffr2/goat_green.py) | `goat_green.yaml` | [goat_green/](reports/goat_green/) |
| 6. Afinamiento GOAT v2 (L9, costo), fuera del paper | [goat_v2.py](src/drffr2/goat_v2.py) | `goat_v2.yaml` | [goat_v2/](reports/goat_v2/) → modelo `goat3_boosting` |
| 7. Validación anidada con un dron fuera: pliegues internos, N0, VGG16 + kNN y clase mayoritaria (y el procedimiento GOAT, fuera del paper) | [goat_anidado.py](src/drffr2/goat_anidado.py) | `goat_anidado.yaml` | [goat_anidado/](reports/goat_anidado/) |
| 8. Espectrograma rápido (NumPy, sin Matplotlib); imágenes con `python -m drffr2.espectrograma_rapido` | [espectrograma_rapido.py](src/drffr2/espectrograma_rapido.py) | `espectrograma_numpy.yaml` | [espectrograma_numpy/](reports/espectrograma_numpy/) |
| 9. Redes preentrenadas (modelo final) | [redes_preentrenadas.py](src/drffr2/redes_preentrenadas.py) | `redes_preentrenadas.yaml` | [redes_preentrenadas/](reports/redes_preentrenadas/) → modelos `mobilenet_small_*` |
| 10. Costo (portátil y ARM) | [costo.py](src/drffr2/costo.py) | `costo.yaml`, `costo_arm.yaml` | [costo/](reports/costo/), [costo_arm/](reports/costo_arm/) |
| 10b. Clasificadores clásicos (logística, LDA, kNN, SVM, Random Forest, XGBoost) frente a rasgos profundos | [comparacion_clasificadores.py](src/drffr2/comparacion_clasificadores.py) | `comparacion_clasificadores.yaml` | [comparacion_clasificadores/](reports/comparacion_clasificadores/) |
| 10c. Control de H1: MobileNetV3-Small preentrenada frente a pesos aleatorios, píxeles 32 × 32 y PCA de píxeles | [control_representacion.py](src/drffr2/control_representacion.py) | `control_representacion.yaml` | [control_representacion/](reports/control_representacion/) |
| 10d. Comparaciones múltiples: Friedman, signos por dron con Holm y diferencias con IC (sobre las predicciones de 10b y 10c) | [comparaciones_multiples.py](src/drffr2/comparaciones_multiples.py) | — | [comparacion_clasificadores/comparaciones_multiples.json](reports/comparacion_clasificadores/comparaciones_multiples.json) |
| 11. Inferencia / despliegue | [predecir.py](src/drffr2/predecir.py) | — | verificación en [arm/](reports/arm/) |
| 12. Robustez — otros estados/bandas | [generalizacion.py](src/drffr2/generalizacion.py) | `generalizacion.yaml` | [generalizacion/](reports/generalizacion/) |
| 12b. Robustez — receptor simulado | [receptor_50mhz.py](src/drffr2/receptor_50mhz.py) | `receptor_50mhz.yaml` | [receptor_50mhz/](reports/receptor_50mhz/) |
| 12c. Robustez — modelos no vistos | [modelos_no_vistos.py](src/drffr2/modelos_no_vistos.py) | `modelos_no_vistos.yaml` | [modelos_no_vistos/](reports/modelos_no_vistos/) |
| 13. Verificación de fuga | [lodo.py](src/drffr2/lodo.py) | — | — |
| 14. Auditoría final (figuras del paper) | [auditoria.py](src/drffr2/auditoria.py) | `auditoria.yaml` | [auditoria/](reports/auditoria/) |
| 14b. Figuras 2 a 6 del artículo final | [figuras_paper.py](src/drffr2/figuras_paper.py) | — | [figuras_paper/](reports/figuras_paper/) |
| 14c. Sobreajuste (entrenamiento frente a fuera de pliegue) y matriz de confusión del modelo propuesto | [sobreajuste.py](src/drffr2/sobreajuste.py) | `espectrograma_numpy.yaml` | [espectrograma_numpy/sobreajuste.json](reports/espectrograma_numpy/sobreajuste.json) |
| 14d. Curva de aprendizaje (Fig. 5 del artículo final); verificación en vivo con [scripts/curva_en_vivo.py](scripts/curva_en_vivo.py) (README, "Reproducir la curva de aprendizaje") | [curva_aprendizaje.py](src/drffr2/curva_aprendizaje.py) | `espectrograma_numpy.yaml` (C elegido por pliegue) | [curva_aprendizaje/](reports/curva_aprendizaje/) |
| 14e. Balance de clases: EDA del desbalance y de los vecinos de SMOTE/ADASYN (sustenta que no se aplicó balanceo, sección IV.B) | [pipeline_etapas.py](src/drffr2/pipeline_etapas.py) | `pipeline_etapas.yaml` | [pipeline_etapas/](reports/pipeline_etapas/) (solo el EDA; la comparación de las 19 combinaciones no se corrió) |
| 14f. Trazabilidad: cada cifra del artículo final contra su reporte | [trazabilidad_articulo.py](src/drffr2/trazabilidad_articulo.py) | — | [auditoria/trazabilidad_articulo.csv](reports/auditoria/trazabilidad_articulo.csv) |
| 15. Paquete autónomo del modelo desplegado | [encapsular.py](src/drffr2/encapsular.py) | — | [paquete/identificador_dron/](paquete/identificador_dron/) (los pesos de la red se regeneran y se verifican con su `SHA256SUMS`) |

**Fuera del pipeline reportado (exploratorio / trabajo futuro):** [deteccion_datos.py](src/drffr2/deteccion_datos.py), [deteccion_eval.py](src/drffr2/deteccion_eval.py), [deteccion_sondas.py](src/drffr2/deteccion_sondas.py), [deteccion_v2.py](src/drffr2/deteccion_v2.py) — detección dron/no-dron a 2,4 GHz. El paper la deja explícitamente como trabajo futuro (sección VII), así que estos scripts no corresponden a ninguna tabla o figura del documento actual.

## 3. De cada tabla/figura del artículo a su origen

Numeración del artículo final (entregado el 12/11/2026). Los archivos de `reports/figuras_paper/` conservan los nombres de
una versión anterior (`fig1_*` a `fig5_*`); esta tabla da la correspondencia. **Cada cifra** del artículo, no solo las
figuras, está enlazada a su reporte y a su commit en
[reports/auditoria/trazabilidad_articulo.csv](reports/auditoria/trazabilidad_articulo.csv) ←
[trazabilidad_articulo.py](src/drffr2/trazabilidad_articulo.py), y la prueba
[test_trazabilidad_articulo.py](tests/test_trazabilidad_articulo.py) falla si alguna deja de coincidir.

| Elemento del artículo final | De dónde sale |
|---|---|
| Tabla I (distribución de drones y capturas) | [data/manifests/particion_por_unidad.csv](data/manifests/particion_por_unidad.csv) + [eda.py](src/drffr2/eda.py) |
| Figura 1 (dos representaciones de la señal: espectrograma de 80 ms y los 14 rasgos de una ventana) | Figura ilustrativa: su generador no está en el repositorio. Los rasgos salen de [rasgos.py](src/drffr2/rasgos.py) y el espectrograma de [espectrograma_rapido.py](src/drffr2/espectrograma_rapido.py) |
| Tabla II (etapas que aprenden de los datos y dónde se ajustan) | Tabla de diseño, no de resultados: [configs/redes_preentrenadas.yaml](configs/redes_preentrenadas.yaml), [configs/espectrograma_numpy.yaml](configs/espectrograma_numpy.yaml) y [redes_preentrenadas.py](src/drffr2/redes_preentrenadas.py) (`anidada`) |
| Figura 2 (esquema del modelo y espectrograma de cada tipo de dron) | [reports/figuras_paper/fig1_modelo.png](reports/figuras_paper/fig1_modelo.png) ← `python -m drffr2.figuras_paper --fig1`: el esquema ([fig1_esquema.png](reports/figuras_paper/fig1_esquema.png)) arriba y, abajo, el primer segmento de 80 ms de una captura de cada tipo desde la caché de [espectrograma_rapido.py](src/drffr2/espectrograma_rapido.py) |
| Figura 3 (exactitud con drones no vistos, IC 95 %) | [reports/figuras_paper/fig2_exactitud.png](reports/figuras_paper/fig2_exactitud.png) ← [figuras_paper.py](src/drffr2/figuras_paper.py), desde los `resumen.json` de [goat_anidado/](reports/goat_anidado/), [comparacion_clasificadores/](reports/comparacion_clasificadores/), [redes_preentrenadas/](reports/redes_preentrenadas/) y [espectrograma_numpy/](reports/espectrograma_numpy/) |
| Tabla III (clasificadores sobre rasgos escalares frente a redes preentrenadas) | [reports/comparacion_clasificadores/tabla.csv](reports/comparacion_clasificadores/tabla.csv) y [resumen.json](reports/comparacion_clasificadores/resumen.json) ← [comparacion_clasificadores.py](src/drffr2/comparacion_clasificadores.py) |
| Sección V.B (Friedman, signos por dron con Holm, McNemar y diferencias con IC) | [reports/comparacion_clasificadores/comparaciones_multiples.json](reports/comparacion_clasificadores/comparaciones_multiples.json) ← [comparaciones_multiples.py](src/drffr2/comparaciones_multiples.py) |
| Control de H1 (pesos aleatorios, píxeles 32 × 32 y PCA) | [reports/control_representacion/](reports/control_representacion/) ← [control_representacion.py](src/drffr2/control_representacion.py) |
| Figura 4 (matriz de confusión por dron) | [reports/figuras_paper/fig3_confusion_dron.png](reports/figuras_paper/fig3_confusion_dron.png) ← [figuras_paper.py](src/drffr2/figuras_paper.py), desde [espectrograma_numpy/por_segmento.csv](reports/espectrograma_numpy/por_segmento.csv). La curva ROC sigue en [reports/auditoria/B5_roc_pr.png](reports/auditoria/B5_roc_pr.png) |
| Sección V.C (cuánto infla la partición): N0 en la tarea de DRFF-R2, 59,3 % → 7,7 % | [reports/protocolo_A_v2/n0_estado_dron_fuera.json](reports/protocolo_A_v2/n0_estado_dron_fuera.json) ← [n0.py](src/drffr2/n0.py) |
| Sección V.C: logística sobre PSD, 51,3 / 62,0 / 64,7 % | **Sin reporte versionado**: el script original no se conservó (queda marcado `sin_respaldo` en la trazabilidad) |
| Secciones IV.C y V.D (sobreajuste) | [reports/espectrograma_numpy/sobreajuste.json](reports/espectrograma_numpy/sobreajuste.json) ← [sobreajuste.py](src/drffr2/sobreajuste.py) |
| Figura 5 (curva de aprendizaje) | [reports/figuras_paper/fig4_aprendizaje.png](reports/figuras_paper/fig4_aprendizaje.png) ← [figuras_paper.py](src/drffr2/figuras_paper.py), desde [reports/curva_aprendizaje/resumen.json](reports/curva_aprendizaje/resumen.json) ← [curva_aprendizaje.py](src/drffr2/curva_aprendizaje.py) |
| Tabla IV (costo por segmento en el portátil) | [reports/costo/tabla_costo.csv](reports/costo/tabla_costo.csv) ← [costo.py](src/drffr2/costo.py) |
| Figura 6 (frontera exactitud-costo) | [reports/figuras_paper/fig5_frontera.png](reports/figuras_paper/fig5_frontera.png) ← [figuras_paper.py](src/drffr2/figuras_paper.py), desde [reports/costo/tabla_costo.csv](reports/costo/tabla_costo.csv) |
| Figura 7 (foto del montaje) | Fotografía, no generada por código |
| Figura 8 (latencia por decisión en la Raspberry Pi 4) | [reports/auditoria/A3_requisito.png](reports/auditoria/A3_requisito.png) ← [auditoria.py:a3_requisito](src/drffr2/auditoria.py), desde [reports/costo_arm/requisito.json](reports/costo_arm/requisito.json) |
| Tabla V (costo en la Raspberry Pi 4) | [reports/costo_arm/tabla_costo.csv](reports/costo_arm/tabla_costo.csv) ← [costo.py](src/drffr2/costo.py) con `costo_arm.yaml` |
| Figura 9 (robustez fuera de la validación) | [reports/auditoria/B1_forest.png](reports/auditoria/B1_forest.png) ← [auditoria.py:b1_forest](src/drffr2/auditoria.py), que combina [generalizacion.py](src/drffr2/generalizacion.py), [receptor_50mhz.py](src/drffr2/receptor_50mhz.py) y [reports/arm/](reports/arm/) |
| Tabla VI (registros previos) | Los commits que lista la tabla (`git show <hash>`): cada uno fija el diseño y la regla de decisión antes de los resultados; la versión del artículo lleva la etiqueta `articulo-final` |

## 4. Los 4 modelos finales

| Modelo (`models/*.joblib`) | Entrenado por | Metadata |
|---|---|---|
| `mobilenet_small_logistica` | [redes_preentrenadas.py](src/drffr2/redes_preentrenadas.py) (versión Matplotlib) | [models/mobilenet_small_logistica.json](models/mobilenet_small_logistica.json) |
| `mobilenet_small_numpy_logistica` **(desplegado)** | [redes_preentrenadas.py](src/drffr2/redes_preentrenadas.py) + [espectrograma_rapido.py](src/drffr2/espectrograma_rapido.py) | [models/mobilenet_small_numpy_logistica.json](models/mobilenet_small_numpy_logistica.json) |
| `goat3_boosting` (fuera del paper) | [goat_v2.py](src/drffr2/goat_v2.py) (`exportar`) | [models/goat3_boosting.json](models/goat3_boosting.json) |
| `n0_boosting` | [n0.py](src/drffr2/n0.py) | [models/n0_boosting.json](models/n0_boosting.json) |

Integridad: [models/SHA256SUMS](models/SHA256SUMS). La inferencia ([predecir.py](src/drffr2/predecir.py)) verifica estos hashes antes de predecir.

## 4b. Dónde está cada modelo (para mostrar el código)

Las redes no se implementan en este repositorio: MobileNetV3 y VGG16 son las de `torchvision` con pesos de ImageNet, de las que solo se toma la parte convolucional (`.features`) congelada. Lo que se entrena es el clasificador clásico que va encima.

**Modelo propuesto: MobileNetV3-Small congelada + regresión logística**, en el orden en que fluye la señal:

| Paso | Dónde |
|---|---|
| 1. Espectrograma de 80 ms con NumPy (FFT de 1 024, Hann, traslape 120, imagen de 224 × 224) | [espectrograma_rapido.py:79-88](src/drffr2/espectrograma_rapido.py#L79-L88) (`potencia_db`, `imagen_espectrograma`) |
| 2. Red congelada: torchvision, `.features`, `requires_grad_(False)` | [redes_preentrenadas.py:29](src/drffr2/redes_preentrenadas.py#L29) (`extractor`) |
| 3. Normalización de ImageNet y promedio global (576 rasgos) | [redes_preentrenadas.py:39](src/drffr2/redes_preentrenadas.py#L39) (`rasgos_red`) |
| 4. Regresión logística con estandarización | [redes_preentrenadas.py:148](src/drffr2/redes_preentrenadas.py#L148) (validación anidada) y [redes_preentrenadas.py:344](src/drffr2/redes_preentrenadas.py#L344) (modelo exportado) |
| 5. Selección dentro de cada pliegue | [redes_preentrenadas.py:172](src/drffr2/redes_preentrenadas.py#L172) (`anidada`) |
| 6. Inferencia de punta a punta: segmentos → espectrograma → red → logística → promedio de log-probabilidades | [predecir.py:136](src/drffr2/predecir.py#L136) (`predecir_segmentos`) |
| 7. Carga con verificación SHA-256 de los pesos | [predecir.py:50](src/drffr2/predecir.py#L50) (`cargar_red`) |
| Modelo entrenado (22 KB) y metadatos | [models/mobilenet_small_numpy_logistica.joblib](models/mobilenet_small_numpy_logistica.joblib), [.json](models/mobilenet_small_numpy_logistica.json) |

**Demás modelos, comparaciones y GOAT (este último, fuera del paper desde el 26-oct):**

| Modelo o método | Dónde |
|---|---|
| VGG16 + kNN (Swinney y Woods) | [referencia_swinney.py:111](src/drffr2/referencia_swinney.py#L111) (VGG16 congelada), [referencia_swinney.py:155](src/drffr2/referencia_swinney.py#L155) (kNN o logística) |
| Gradient boosting con 14 rasgos (N0) | [n0.py:43](src/drffr2/n0.py#L43), [goat_green.py:237](src/drffr2/goat_green.py#L237) (`HistGradientBoostingClassifier`) |
| Los 14 rasgos escalares | [rasgos.py](src/drffr2/rasgos.py); versión comentada en [rasgos_explicado.py](rasgos_explicado.py) |
| Logística, LDA, kNN, SVM, Random Forest y XGBoost (Tabla II) | [comparacion_clasificadores.py:29](src/drffr2/comparacion_clasificadores.py#L29) (`crear`) |
| Friedman, signos por dron con Holm y diferencias con IC (sección V.B) | [comparaciones_multiples.py:29](src/drffr2/comparaciones_multiples.py#L29) (`holm`), [comparaciones_multiples.py:49](src/drffr2/comparaciones_multiples.py#L49) (`diferencia_bootstrap`), [comparaciones_multiples.py:60](src/drffr2/comparaciones_multiples.py#L60) (`comparar`) |
| GOAT: arreglo L9, efectos y modelo aditivo | [goat_v2.py:26](src/drffr2/goat_v2.py#L26), [goat_v2.py:115](src/drffr2/goat_v2.py#L115) (`efectos`) |
| GOAT: L18, S/N de Taguchi, ANOVA y análisis relacional gris | [goat_green.py:275](src/drffr2/goat_green.py#L275) (S/N), [goat_green.py:279-302](src/drffr2/goat_green.py#L279-L302) |
| GOAT repetido dentro de cada pliegue | [goat_anidado.py:87](src/drffr2/goat_anidado.py#L87) (`procedimiento_goat`) |

Demostración en vivo: `python -m drffr2.predecir ruta/a/captura.mat` devuelve el modelo de dron, la confianza y las probabilidades por clase.

## 5. Convenciones del proyecto

- **Partición fija:** [data/manifests/particion_por_unidad.csv](data/manifests/particion_por_unidad.csv) — 14 unidades de entrenamiento, 6 de prueba, por unidad física (nunca por captura). La reutilizan casi todos los experimentos.
- **Un config = un experimento:** el nombre del YAML en `configs/` coincide con la subcarpeta que crea en `reports/`.
- **Datos externos:** la variable de entorno `DRFFR2_DATA` apunta a la copia local del dataset DRFF-R2 (no vive en el repo).
- **Pruebas:** cada script de `src/drffr2/` tiene su `tests/test_<nombre>.py`; corren en CI sin los datos crudos ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

## Nota de trazabilidad

Desde el 29/11/2026 la curva de aprendizaje (Fig. 5 del artículo final) sale de un script propio,
[curva_aprendizaje.py](src/drffr2/curva_aprendizaje.py), y no solo del cuaderno. Las cifras del artículo final se
verifican una a una contra sus reportes en
[reports/auditoria/trazabilidad_articulo.csv](reports/auditoria/trazabilidad_articulo.csv): 68 de 68 cifras con reporte
coinciden; las 3 de la logística sobre PSD de la sección V.C quedan marcadas `sin_respaldo`, porque el script original
de ese experimento no se conservó. La versión del repositorio que respalda el artículo lleva la etiqueta `articulo-final`.
