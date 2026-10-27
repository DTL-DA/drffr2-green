# Índice del repositorio `drffr2-green`

Mapa de navegación: qué hace cada script, en qué orden corre el pipeline, qué config y qué carpeta de `reports/` le corresponde, y de dónde sale cada tabla/figura del paper IEEE. Pensado para que cualquier lector (tutora, jurado, tú mismo en seis meses) ubique un archivo sin tener que leer todo el código primero.

Verificado contra el código y, para las figuras, contra las imágenes generadas (no es un documento aparte: si el código cambia, este índice puede quedar desactualizado — ver la nota al final).

## 1. Mapa de carpetas

| Carpeta | Contenido |
|---|---|
| [src/drffr2/](src/drffr2/) | Los 32 scripts del pipeline (uno por experimento o etapa) |
| [configs/](configs/) | Un YAML por experimento: semilla, partición, hiperparámetros — lo que hay que fijar *antes* de correr |
| [reports/](reports/) | Salida de cada experimento: `resumen.json`, CSVs y figuras `.png`, una subcarpeta por config |
| [models/](models/) | Los 4 modelos finales entrenados (`.joblib` + `.json` con metadata + `SHA256SUMS`) |
| [data/manifests/](data/manifests/) | Manifiestos CSV: qué archivo es qué dron, y la partición fija train/prueba |
| [tests/](tests/) | Un `test_<script>.py` por script de `src/drffr2/`, más pruebas de integridad transversales |
| [notebooks/](notebooks/) | `01_eda.ipynb` y `02_benchmark.ipynb` — donde se ensamblan las comparaciones finales entre modelos |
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
| 8. Espectrograma rápido (NumPy, sin Matplotlib) | [espectrograma_rapido.py](src/drffr2/espectrograma_rapido.py) | `espectrograma_numpy.yaml` | [espectrograma_numpy/](reports/espectrograma_numpy/) |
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
| 14b. Figuras 1, 2 y 5 del paper | [figuras_paper.py](src/drffr2/figuras_paper.py) | — | [figuras_paper/](reports/figuras_paper/) |
| 14c. Sobreajuste (entrenamiento frente a fuera de pliegue) y matriz de confusión del modelo propuesto | [sobreajuste.py](src/drffr2/sobreajuste.py) | `espectrograma_numpy.yaml` | [espectrograma_numpy/sobreajuste.json](reports/espectrograma_numpy/sobreajuste.json) |

**Fuera del pipeline reportado (exploratorio / trabajo futuro):** [deteccion_datos.py](src/drffr2/deteccion_datos.py), [deteccion_eval.py](src/drffr2/deteccion_eval.py), [deteccion_sondas.py](src/drffr2/deteccion_sondas.py), [deteccion_v2.py](src/drffr2/deteccion_v2.py) — detección dron/no-dron a 2,4 GHz. El paper la deja explícitamente como trabajo futuro (sección VII), así que estos scripts no corresponden a ninguna tabla o figura del documento actual.

## 3. De cada tabla/figura del paper a su origen

| Elemento del paper | De dónde sale |
|---|---|
| Tabla I (distribución de drones) | [data/manifests/particion_por_unidad.csv](data/manifests/particion_por_unidad.csv) + [eda.py](src/drffr2/eda.py) |
| Figura 1 (esquema del modelo y espectrograma de cada modelo) | [reports/figuras_paper/fig1_modelo.png](reports/figuras_paper/fig1_modelo.png) ← `python -m drffr2.figuras_paper --fig1`: el esquema manual ([fig1_esquema.png](reports/figuras_paper/fig1_esquema.png)) arriba y, abajo, el primer segmento de 80 ms de una captura de cada modelo desde la caché de [espectrograma_rapido.py](src/drffr2/espectrograma_rapido.py) |
| Secciones IV.C y V.D (sobreajuste) y V.A (matriz de confusión) | [reports/espectrograma_numpy/sobreajuste.json](reports/espectrograma_numpy/sobreajuste.json) ← [sobreajuste.py](src/drffr2/sobreajuste.py); C elegido por pliegue en [elecciones.csv](reports/espectrograma_numpy/elecciones.csv) |
| Figura 2 (exactitud con drones no vistos, IC 95 %) | [reports/figuras_paper/fig2_exactitud.png](reports/figuras_paper/fig2_exactitud.png) ← [figuras_paper.py](src/drffr2/figuras_paper.py), desde los `resumen.json` de [goat_anidado/](reports/goat_anidado/) (gradient boosting con 14 rasgos, VGG16 + kNN, clase mayoritaria), [comparacion_clasificadores/](reports/comparacion_clasificadores/) (Random Forest), [redes_preentrenadas/](reports/redes_preentrenadas/) (MobileNetV3-Large + RL) y [espectrograma_numpy/](reports/espectrograma_numpy/) (MobileNetV3-Small + RL) *(verificado: idéntica a la del paper)* |
| Tabla II (clasificadores clásicos frente a rasgos profundos) | [reports/comparacion_clasificadores/tabla.csv](reports/comparacion_clasificadores/tabla.csv) ← [comparacion_clasificadores.py](src/drffr2/comparacion_clasificadores.py) |
| Sección V.B (Friedman, Holm y diferencias con IC por drones) | [reports/comparacion_clasificadores/comparaciones_multiples.json](reports/comparacion_clasificadores/comparaciones_multiples.json) ← [comparaciones_multiples.py](src/drffr2/comparaciones_multiples.py) |
| Figura 3 (matriz de confusión por dron) | [reports/figuras_paper/fig3_confusion_dron.png](reports/figuras_paper/fig3_confusion_dron.png) ← [figuras_paper.py](src/drffr2/figuras_paper.py), desde [espectrograma_numpy/por_segmento.csv](reports/espectrograma_numpy/por_segmento.csv). La curva ROC que antes ocupaba la Fig. 3 sigue en [reports/auditoria/B5_roc_pr.png](reports/auditoria/B5_roc_pr.png) y sus AUC están en el texto |
| Figura 4 (curva de aprendizaje) | **Solo en** [notebooks/02_benchmark.ipynb](notebooks/02_benchmark.ipynb), sección 6 — no tiene script equivalente en `src/drffr2/` |
| Tabla III (costo portátil) | [reports/costo/](reports/costo/) ← [costo.py](src/drffr2/costo.py) |
| Figura 5 (frontera exactitud-costo) | [reports/figuras_paper/fig5_frontera.png](reports/figuras_paper/fig5_frontera.png) ← [figuras_paper.py](src/drffr2/figuras_paper.py), desde [reports/costo/tabla_costo.csv](reports/costo/tabla_costo.csv) *(verificado: idéntica a la del paper)* |
| Figura 6 (foto del montaje) | Fotografía, no generada por código (archivo de imagen en la raíz del repo) |
| Figura 7 (latencia por decisión) | [reports/auditoria/A3_requisito.png](reports/auditoria/A3_requisito.png) ← [auditoria.py:a3_requisito](src/drffr2/auditoria.py) *(verificado: mismos valores)* |
| Tabla IV (costo en la Pi) | [reports/costo_arm/](reports/costo_arm/) ← [costo.py](src/drffr2/costo.py) con `costo_arm.yaml` |
| Figura 8 (robustez) | [reports/auditoria/B1_forest.png](reports/auditoria/B1_forest.png) ← [auditoria.py:b1_forest](src/drffr2/auditoria.py), que combina [generalizacion.py](src/drffr2/generalizacion.py), [receptor_50mhz.py](src/drffr2/receptor_50mhz.py) y [reports/arm/](reports/arm/) *(verificado: mismos valores)* |
| Tabla V (registros previos) | Los commits que lista la tabla (`git show <hash>`): cada uno fija el diseño y la regla de decisión antes de los resultados |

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

La Figura 4 (curva de aprendizaje) solo existe ensamblada en `notebooks/02_benchmark.ipynb`, no como salida directa de un script de `src/drffr2/` (la Figura 2 ya sale de [figuras_paper.py](src/drffr2/figuras_paper.py); la versión del cuaderno conserva los nombres anteriores de los modelos). Es la misma brecha que señalé en las recomendaciones MLOps: un índice de modelos/resultados centralizado (`models/REGISTRO.csv` o similar) cerraría esto. Mientras tanto, este archivo es la referencia más cercana a ese índice.
