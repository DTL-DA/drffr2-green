# DRFF-R2 Green: identificación de drones con un pipeline liviano

Trabajo de grado de la Maestría en Analítica de Datos (profundización), Universidad del Norte.
Autor: Donnys Torres Lozano. Asesora: Margarita Rosa Gamarra.

## Qué es

Pipeline de bajo costo computacional para identificar el modelo de un dron DJI a partir de su señal de radiofrecuencia (I/Q), construido sobre el conjunto DRFF-R2. El objetivo es que el modelo pueda correr en equipos portátiles de bajo consumo, pensados para tropas de infantería en Colombia, y que su exactitud y su costo (operaciones, memoria, latencia y tamaño) se comparen, en los mismos datos y el mismo equipo, con un método de referencia publicado para equipos de bajo costo: Swinney y Woods (2022), espectrograma con VGG16.

Este trabajo se cataloga como una prueba de concepto con validación experimental sobre señales reales previamente grabadas. La ruta hacia una validación en hardware embebido está descrita en la sección Estado.

## Estado

| Componente | Estado |
|---|---|
| **N0: identificación del modelo de dron** (14 rasgos y *gradient boosting*, afinado con GOAT; protocolo B, 3 modelos en hover) | **Hecho.** 67,0 % por ventana y 81,0 % por captura en 6 unidades no vistas |
| **Modelo desplegado: MobileNetV3-Small congelada sobre el espectrograma de 80 ms (calculado con NumPy) + regresión logística** | **Hecho.** 98,2 % por captura en la validación anidada sobre los 20 drones (96,6 % con 80 ms de señal), frente a 94,7 % de la VGG16 de Swinney y Woods; 185 ms por segmento de 80 ms de punta a punta (11,6 veces menos que la VGG16) y 55 veces menos FLOPs, medidos (`reports/espectrograma_numpy/`, `reports/costo/`) |
| Gradient boosting con 3 rasgos (PAPR, curtosis y C42) elegidos por GOAT v2, sin torch (fuera del paper desde el 26-oct) | **Hecho.** 78,6 % por captura en las 6 unidades de prueba y 77,9 % en la validación anidada sobre los 20 drones (N0: 81,0 % y 77,0 %); 430 ms por captura frente a 754 ms de N0, medidos con 1 hilo (`reports/costo/`) |
| **Inferencia `predecir(captura_iq)` y `python -m drffr2.predecir`** | **Hecho y verificado** con las capturas crudas: el modelo por defecto acierta las 42 capturas de prueba, igual que su referencia (`reports/espectrograma_numpy/verificacion_predecir.json`); los modelos de rasgos también reproducen sus cifras (`reports/goat_v2/`, `reports/protocolo_B_goat/`) |
| Cuadernos de la ruta A del Entregable 1 | Hechos: `notebooks/01_eda.ipynb` (análisis exploratorio) y `notebooks/02_benchmark.ipynb` (modelo base, comparación, nota crítica, curva de aprendizaje y costo) |
| Referencia de Swinney y Woods (2022) sobre DRFF-R2 | Hecho: 92,9 % por captura en la prueba y 94,7 % en la validación anidada (`reports/protocolo_B_swinney/`, `reports/goat_anidado/`) |
| Afinamiento con arreglos ortogonales de Taguchi (GOAT) | Hecho (`reports/protocolo_B_goat/`), pero el paper ya no lo usa: los rasgos escalares se comparan con los siete clasificadores de la Tabla III, cada uno con búsqueda en malla dentro de cada pliegue |
| **Trazabilidad del artículo final** (entregado el 12/11/2026, etiqueta `articulo-final`) | **Hecho:** cada cifra del artículo se lee de su reporte y se compara con el texto (`python -m drffr2.trazabilidad_articulo`, `reports/auditoria/trazabilidad_articulo.csv`, `INDICE.md`): 68 de 68 cifras con reporte coinciden; las 3 de la logística sobre PSD de la sección V.C no tienen reporte versionado |
| Curva de aprendizaje (Fig. 5 del artículo final) | Hecho: 88,8 % por captura con un dron por tipo y 98,2 % con 19 (`python -m drffr2.curva_aprendizaje`, `reports/curva_aprendizaje/`) |
| Comparaciones múltiples (sección V.B del paper) | Hecho: Friedman sobre la exactitud por dron (χ² = 42,8, p < 0,001) y MobileNetV3-Small frente a cada rival con prueba de signos y ajuste de Holm; supera a los siete clasificadores de rasgos (Holm ≤ 0,025) y no se separa de la VGG16 (p = 0,50) (`python -m drffr2.comparaciones_multiples`, `reports/comparacion_clasificadores/comparaciones_multiples.json`) |
| Protocolo A (estado de vuelo, partición de los autores): N0, N1 y N2 | Hecho. Mejor: N2, 0,629 frente al ≈0,96 de los autores; con un dron fuera, N0 cae de 0,593 a 0,077 |
| Detección dron / no dron, v1 (2,4 GHz, `configs/deteccion_24ghz.yaml`) | **Descartada:** no pasó las sondas de atajos (`reports/deteccion_24ghz/sondas_atajos_*.json`) |
| Detección dron / no dron, v2 (`configs/deteccion_v2.yaml`) | **No validada:** ningún pliegue pasó la aceptación (`reports/deteccion_v2/`). DRFF-R2 y DroneRFb-DIR traen una sola grabación de fondo por sesión; queda como trabajo futuro con grabaciones reales sin dron de varias sesiones |
| Exportación a ONNX Runtime para ARM (y cuantización INT8) | Pendiente |
| Medición de costo con una sola herramienta (latencia y CPU por etapa, FLOPs, memoria, tamaño) | Hecho: `reports/costo/` |
| Imágenes de Docker x86 y ARM64 (emulada) | Hechas y probadas |
| Validación en placa ARM (latencia y energía medidas) | Hecho en una Raspberry Pi 4 (latencia, memoria y costo; energía sin medidor): `reports/costo_arm/` |

## Identificar una captura

```
python -m drffr2.predecir ruta/a/captura.mat                    # MobileNetV3-Small con NumPy (por defecto), captura completa
python -m drffr2.predecir ruta/a/captura.mat --segmentos 1      # decide con 80 ms de señal
python -m drffr2.predecir ruta/a/captura.mat --modelo goat3_boosting   # 3 rasgos, sin torch
python -m drffr2.predecir ruta/a/captura.mat --modelo n0_boosting
python -m drffr2.predecir --verificar     # reproduce las 42 capturas de prueba (requiere DRFFR2_DATA)
```

El modelo por defecto (`mobilenet_small_numpy_logistica`) corta la captura en segmentos de 80 ms, calcula el espectrograma con NumPy, extrae 576 rasgos con MobileNetV3-Small congelada y decide con una regresión logística; necesita torch y torchvision (imagen completa de Docker). Antes de cargar se comprueban las huellas SHA-256 del clasificador y de los pesos de la red. Los modelos de rasgos (`goat3_boosting` y `n0_boosting`) solo usan numpy, scipy, scikit-learn y h5py, así que corren en la imagen ligera para ARM64; desde Python, `from drffr2.predecir import predecir` recibe un arreglo I/Q complejo a 100 MS/s y usa esos modelos. **Limitaciones:** solo distingue mavicAir2, mavicAir2s y mini4PRO (cualquier otro dron se asigna igual a uno de los tres) y supone que hay un dron transmitiendo; no es un detector.

## Datos

Los datos **no se incluyen** en este repositorio por su tamaño. Se descargan del repositorio original:

- Conjunto: DRFF-R2 (Zheng et al., 2026), Science Data Bank.
- DOI: [10.57760/sciencedb.36815](https://doi.org/10.57760/sciencedb.36815)
- Licencia: CC BY 4.0.

Se usan dos subconjuntos:

| Subconjunto | Uso | Tamaño |
|---|---|---|
| `dataset1-single_drone_states` | Protocolo A: 8 modelos y 26 estados de vuelo, 208 archivos | unos 100 GB |
| `dataset3-single_drone_hover` | Protocolo B: 20 unidades de 3 modelos (mavicAir2, mavicAir2s y mini4PRO), 113 capturas | 58,9 GB |

Los archivos son MATLAB 7.3 (HDF5), así que se leen con `h5py` y no con `scipy.io.loadmat`.

Tras descargar, se define la variable de entorno `DRFFR2_DATA` con la carpeta que contiene los directorios `dataset1-...` a `dataset7-...`:

```
# Windows (PowerShell)
$env:DRFFR2_DATA = "D:\ruta\a\DRFFR2"
$env:DRFFR2_CACHE = "D:\ruta\a\cache"     # cachés generadas; fuera de carpetas sincronizadas en la nube y con unos 7 GB libres
$env:PYTHONPATH = "src"

# Linux o macOS
export DRFFR2_DATA=/ruta/a/DRFFR2
export DRFFR2_CACHE=/ruta/a/cache
export PYTHONPATH=src
```

## Protocolo A: generar la caché

Reproduce la selección y la partición de cortes de `process.py` de los autores (500 cortes de 1 ms por archivo con semilla 42, partición 60/20/20 con `random_state=42`) y, dentro de cada corte de 1 ms, guarda la ventana de 16 384 muestras de mayor energía, elegida por un detector de energía en bloques de 1024 muestras (caché v2, subcarpeta `protocolo_A_v2`). La caché v1 tomaba las primeras 16 384 muestras del corte y el 41 % de sus ventanas cayó en huecos entre ráfagas; se conserva como registro (sus reportes están en `reports/protocolo_A/`):

```
python -m drffr2.ingesta --config configs/protocolo_A.yaml
```

Genera `manifiesto_cortes.csv` (104 000 cortes: 62 400 de entrenamiento, 20 800 de validación y 20 800 de prueba) y un archivo `.npy` por captura con forma (500, 2, 16384) en float16 (32,8 MB cada uno, unos 6,8 GB en total). La conversión a float16 introduce un error de cuantización de 73,9 dB de relación señal a ruido, medido en 10 ventanas. En la v2, el manifiesto agrega por corte el desplazamiento de la ventana elegida, su potencia y el piso de ruido del corte, y al terminar se imprime la fracción de ventanas débiles (diagnóstico obligatorio antes de entrenar). El proceso retoma lo ya extraído si se interrumpe. Con `--max-archivos 2` se hace una prueba rápida.

## Rasgos y modelo N0 sobre la caché

```
python -m drffr2.rasgos_cache                 # 13 rasgos + potencia_dB de las 104 000 ventanas (unos 3 min)
python -m drffr2.n0 --tarea estado            # paridad con los autores: 26 estados de vuelo, su partición
python -m drffr2.n0 --tarea modelo            # identificación del modelo de dron (sin potencia absoluta)
```

```
python -m drffr2.n1 --tarea estado --dir-rapida <carpeta en un SSD>   # CNN 1D (N1) sobre I/Q crudo, 20 épocas
```

N1 usa tres bloques Conv1D (stride 2, BatchNorm, ReLU y MaxPool) y una capa densa, con 437 194 parámetros (437 220 con la entrada extra de potencia en la tarea de estado). Consolida las ventanas en `--dir-rapida` y las lee con `mmap` para no ocupar la RAM. Si `codecarbon` está instalado, registra la energía estimada del entrenamiento (una estimación a partir de la potencia nominal de la CPU, no una medición). Hay checkpoints por época y el entrenamiento se reanuda si se interrumpe.

`rasgos.npy` queda alineado fila a fila con `manifiesto_cortes.csv`. `drffr2.n0` elige la configuración con la validación y mira la prueba una sola vez; escribe `reports/protocolo_A/n0_<tarea>.json` y la matriz de confusión normalizada. La tarea `estado` usa `potencia_dB` porque la potencia informa la altura y la distancia; la tarea `modelo` la excluye.

## Estructura del repositorio

```
configs/        un YAML por experimento (protocolos A y B, costo)
data/
  raw/          datos crudos (no se versionan; se leen desde DRFFR2_DATA)
  interim/      cortes reconstruidos (no se versionan)
  processed/    cachés de rasgos y ventanas (no se versionan)
  manifests/    partición por unidad física, con los archivos de prueba fijos
src/drffr2/     código del pipeline
models/         modelos entrenados, con SHA256SUMS
reports/        tablas y métricas de cada corrida
notebooks/      cuadernos de exploración
tests/          pruebas automáticas
docker/         Dockerfile
evidencias/     registros de energía y mediciones en placa
```

## Verificación rápida

Hoy se puede comprobar que los artefactos del repositorio están íntegros y son coherentes:

```
pip install -r requirements-ci.txt
pytest -q
```

Las pruebas verifican los hashes de los modelos, que el modelo N0 carga con 14 entradas y 3 clases, que la partición por unidad no mezcla unidades entre entrenamiento y prueba, y que la selección de cortes del protocolo A es idéntica a la lógica de `process.py` de los autores.

## Reproducir la curva de aprendizaje (Fig. 5)

La curva se comprueba en tres niveles, de menos a más exigente. `INDICE.md` (fila 14d) enlaza el script, su config y sus reportes.

1. **Sin datos, unos 5 s.** `pytest tests/test_curva_aprendizaje.py` verifica la lógica: el dron excluido nunca entra al entrenamiento, cada subconjunto tiene al menos un dron de cada tipo y la curva es reproducible con la misma semilla.
2. **Con la caché de rasgos** (`DRFFR2_CACHE` con la subcarpeta `redes_numpy`). `scripts/curva_en_vivo.py` recalcula la curva con `curva_drones`, la semilla 42 y el C que eligió la validación anidada en cada pliegue (`reports/espectrograma_numpy/elecciones.csv`), la compara punto por punto con `reports/curva_aprendizaje/resumen.json` y la dibuja, sin escribir en `reports/`:

   ```
   python scripts/curva_en_vivo.py rapida     # k = 3 y k = 19 sobre la curva publicada, unos 10 s
   python scripts/curva_en_vivo.py            # los 9 tamaños de la figura, unos 3 min
   ```

   `python -m drffr2.curva_aprendizaje` rehace la corrida completa del artículo, que incluye además las curvas de segmentos, iteraciones y regularización, y sobrescribe `reports/curva_aprendizaje/`; `git diff` muestra si algo cambió.
3. **Desde los datos crudos** (subconjunto hover, 58,9 GB, con `DRFFR2_DATA` y `DRFFR2_CACHE` definidos). La caché se genera en este orden:

   ```
   python -m drffr2.referencia_swinney imagenes     # segmentos de 80 ms e imágenes de Matplotlib del método de referencia
   python -m drffr2.referencia_swinney rasgos       # rasgos VGG16 y segmentos.csv, que fija el orden de los segmentos
   python -m drffr2.espectrograma_rapido            # imágenes del espectrograma calculadas con NumPy
   python -m drffr2.redes_preentrenadas extraer --config configs/espectrograma_numpy.yaml   # 576 rasgos por segmento
   python -m drffr2.redes_preentrenadas anidada --config configs/espectrograma_numpy.yaml   # validación anidada (98,2 %) y elecciones.csv
   python -m drffr2.curva_aprendizaje
   ```

## Entorno

- Python 3.14.7 (el de las corridas originales). Las versiones fijas están en `requirements.txt`.
- El modelo `models/n0_boosting.joblib` se serializó con scikit-learn 1.9.1; con otra versión puede no cargar.
- Todas las corridas se hicieron en CPU, sin GPU (Intel Core i5-1235U, 15,7 GB de RAM).

## Docker (modelo por defecto, sin internet)

La imagen completa trae torch y torchvision para CPU y los pesos de MobileNetV3-Small, así que identifica capturas sin conexión, como lo haría un equipo en campo. Las capturas se montan como volumen de solo lectura:

```
docker build -f docker/Dockerfile -t drffr2-green:0.2.0 .
docker run --rm drffr2-green:0.2.0                     # pruebas del repositorio
docker run --rm --network none -v "D:\ruta\a\DRFFR2:/datos:ro" drffr2-green:0.2.0 python -m drffr2.predecir /datos/dataset3-single_drone_hover/<captura>.mat
```

Verificado el 12 de octubre de 2026: 87 pruebas en verde dentro del contenedor y predicción de capturas reales con la red desactivada (`--network none`), unos 0,2 s por segmento de 80 ms.

## Compatibilidad con ARM64 (procesadores ARM de 64 bits con Linux)

El alcance es la clase de procesadores de aplicación ARM de 64 bits (ARMv8-A o posteriores) con Linux. No incluye microcontroladores Cortex-M ni sistemas de 32 bits (no hay paquetes precompilados de torch), y la memoria pico medida en la Raspberry Pi 4 (641 MB el modelo por defecto) descarta las placas de 512 MB, como la Raspberry Pi Zero 2 W. Las decisiones no dependen de la placa; la latencia sí, así que en otra placa se mide el p95 y se aplica la misma regla (sección siguiente).

La inferencia con los modelos de rasgos (`goat3_boosting` y `n0_boosting`) solo necesita NumPy, SciPy y scikit-learn (`requirements-ci.txt`), sin torch. El modelo por defecto necesita torch, que tiene paquetes precompilados para `aarch64` y corre en la imagen completa (medido en la Raspberry Pi 4); exportarlo a ONNX Runtime queda como trabajo futuro. La imagen ligera se construye y se prueba así:

```
docker buildx build --platform linux/arm64 -f docker/Dockerfile.ligera -t drffr2-green:ligera-arm64 --load .
docker run --rm --platform linux/arm64 drffr2-green:ligera-arm64
```

Bajo emulación (QEMU) en un portátil x86, con Python 3.14.8, numpy 2.5.3, scipy 1.18.1 y scikit-learn 1.9.1 instalados desde paquetes precompilados para `aarch64`, pasan las 24 pruebas aplicables (una se omite porque exige torch): el modelo `n0_boosting.joblib` carga y predice en ARM64 y los rasgos coinciden con los valores de referencia del cuaderno GOAT. **La emulación valida compatibilidad y resultados, no latencia ni consumo de energía**: esas mediciones requieren la placa real.

## Medición en la Raspberry Pi 4

El diseño está registrado antes de correr en `configs/costo_arm.yaml`: la misma captura y las mismas etapas que en el portátil, 3 corridas en momentos distintos, condiciones de validez (sin recorte por bajo voltaje o temperatura) y criterios de aceptación. Todas las versiones fijadas de `requirements.txt` tienen paquetes precompilados para `aarch64` con Python 3.14 (torch 2.14.1 y torchvision 0.29.1 incluidos), así que la imagen completa se construye en la placa sin compilar.

Requisitos: Raspberry Pi OS Lite de 64 bits, fuente oficial de 5,1 V y 3 A, disipador y ventilador, y el gobernador de la CPU en `performance`. Los datos se montan de solo lectura desde el disco externo.

```
docker build -f docker/Dockerfile -t drffr2-green:0.3.0 .
docker run --rm drffr2-green:0.3.0                                        # pruebas del repositorio
docker run --rm --network none -v /mnt/drffr2/DRFFR2/DRFFR2%22:/datos:ro -v "$PWD/reports:/app/reports" \
  drffr2-green:0.3.0 sh -c "python -m drffr2.predecir --verificar --salida reports/arm/verificacion.json && \
  python -m drffr2.costo medir --config configs/costo_arm.yaml --corrida 1 --modelos mobilenet_small_numpy,goat3,n0"
```

El requisito de latencia quedó registrado el 14 de octubre, con la placa en la mano y antes de medir en ella (sección `requisito` de `configs/costo_arm.yaml`): L_id ≤ T_reac / F = 13,5 / 2 = 6,75 s en el percentil 95, un requisito derivado con sus supuestos explícitos. `python -m drffr2.costo latencia --config configs/costo_arm.yaml --corrida N` mide el p95 por segmento del modelo desplegado sobre 100 segmentos de las capturas de prueba, con 1 y 4 hilos y sin la lectura del disco, y `python -m drffr2.costo requisito --config configs/costo_arm.yaml` aplica la regla registrada: la unidad de decisión del despliegue es el mayor número de segmentos (1, 2, 4, 8 o 17) con N × (0,08 s + p95) ≤ 6,75 s, con su tabla de sensibilidad. Las desviaciones frente al protocolo (fuente de CanaKit de 5,1 V y 3,5 A, sistema con escritorio que arranca en consola, microSD de 32 GB) quedaron declaradas antes de medir en la sección `desviaciones`.

**Resultados (14 de octubre de 2026, 3 corridas válidas con `v0.3.2-arm` e imagen `drffr2-green:0.3.2`; `reports/arm/` y `reports/costo_arm/`).** Raspberry Pi 4 Model B de 8 GB, Raspberry Pi OS de 64 bits en consola, gobernador en `performance`; `vcgencmd get_throttled` dio `0x0` al inicio y al final de cada corrida y la temperatura máxima fue 61 °C.

| Resultado | Valor |
|---|---|
| Verificación funcional | 42 de 42 capturas correctas y la misma clase que en x86 en las 42; el gradient boosting de 3 rasgos repite su 78,57 % con la misma clase en las 42 |
| p95 por segmento del modelo desplegado (300 segmentos) | 0,514 s con 4 hilos; 0,532 s con 1 |
| Requisito de 6,75 s (p95) | Cumple: la regla registrada elige 8 segmentos (640 ms de señal), L = 4,75 s y exactitud de 98,2 %; la captura completa (17 segmentos) daría 10,1 s |
| Costo por captura, 1 hilo | MobileNetV3-Small 7,5 s (0,44 s por segmento) y 641 MB; 3 rasgos 1,2 s y 499 MB; VGG16 de Swinney 108,6 s y 2 057 MB |
| Frente a la VGG16, en la Pi | 14,5 veces menos tiempo de CPU (12,2 en el portátil) y 55 veces menos FLOPs |

`--verificar --salida` compara captura por captura con la verificación versionada del portátil (misma clase y diferencia de confianza). Cada medición guarda la temperatura, la frecuencia y el estado de recorte de la placa antes y después; la memoria pico en Linux se toma de `getrusage`. Las corridas 2 y 3 se lanzan con `--corrida 2` y `--corrida 3`, y `python -m drffr2.costo tabla --config configs/costo_arm.yaml` escribe la tabla en `reports/costo_arm/` con la mediana de las corridas.

## Resultados de referencia (protocolo B, seis unidades de prueba no vistas)

Fuente: `reports/protocolo_B_goat/`.

| Modelo | Accuracy por ventana (IC 95 %) | Accuracy por captura (IC 95 %) |
|---|---|---|
| Línea de partida (regresión logística sobre PSD) | 0,513 (0,417 a 0,614) | 0,571 (0,429 a 0,738) |
| N0 afinado con GOAT | 0,670 (0,571 a 0,762) | 0,810 (0,690 a 0,929) |

El modelo N0 pesa 568 KB y procesa una ventana en 2,73 ms en lote (2,65 ms de rasgos y 0,08 ms de predicción), en este equipo.

**Limitaciones.** Son seis unidades de prueba y 42 capturas, por lo que los intervalos son amplios. mini4PRO tiene solo tres unidades de entrenamiento. Las cifras de costo se midieron en un portátil x86, no en el dispositivo objetivo.

## Generalización a condiciones no usadas (registro previo)

Diseño en `configs/generalizacion.yaml`, registrado antes de correr; resultados en `reports/generalizacion/`. Cada captura de mavicAir2, mavicAir2s y mini4PRO se decide con el modelo del pliegue anidado que excluyó a su unidad (MobileNetV3-Small con NumPy, promedio global y regresión logística). Ninguno de estos conjuntos se usó para entrenar ni para elegir el modelo; dataset1 y dataset6 sí se usaron antes en otras tareas (protocolo A y detección v2).

| Conjunto | Pregunta | Capturas | Exactitud por captura (IC 95 % de Wilson) | Un segmento | Veredicto registrado (hipótesis) |
|---|---|---|---|---|---|
| dataset1 | 26 estados de vuelo, 5,745 GHz | 78 | 0,910 (0,826 a 0,956) | 0,830 | Generaliza con pérdida (generaliza) |
| dataset4 | Enlace en doble frecuencia, 5,745 GHz | 24 | 0,792 (0,595 a 0,908) | 0,743 | No generaliza (generaliza) |
| dataset6 | 2,437 GHz con Wi-Fi | 48 | 0,688 (0,547 a 0,801) | 0,647 | No generaliza (falla) |

Bandas registradas: sin pérdida desde 0,935 (límite inferior del IC de vuelo estacionario), con pérdida desde 0,80. En dataset1, 5 de los 7 errores son del estado *Shading* (mavicAir2s_1 confundido con mini4PRO) y los estados de ascenso, descenso, despegue y aterrizaje no tienen errores; en dataset4 falla sobre todo mini4PRO (2 de 6), y mini4PRO_1 se asigna a mavicAir2 en sus 3 canales. En dataset6 el modelo falla como se esperaba, aunque queda por encima del azar (0,33). **Limitaciones:** dataset1 tiene una sola unidad por modelo (habla de estados de vuelo, no de unidades), las capturas de una unidad no son independientes y dataset4 tiene solo 24 capturas; los desgloses por estado y por unidad son exploratorios.

## Modelos de dron no vistos (registro previo)

Diseño en `configs/modelos_no_vistos.yaml`; resultados en `reports/modelos_no_vistos/`. El modelo desplegado decide las 52 capturas de dataset3 de los cinco modelos que nunca vio. Hipótesis registrada: si reconoce la generación del enlace de video (según las fichas de DJI) y no el modelo, mini3pro (O3), mavic3 y mavic3C (O3+) irían a mavicAir2s (O3), y mini5PRO (O4+) a mini4PRO (O4).

| Modelo no visto (enlace) | Unidades | Capturas | Asignación | Clase predicha por la hipótesis |
|---|---|---|---|---|
| mavic3 (O3+) | 1 | 12 | mavicAir2s 12 | mavicAir2s: 100 % |
| mavic3C (O3+) | 1 | 6 | mavicAir2s 6 | mavicAir2s: 100 % |
| mini3pro (O3) | 2 | 15 | mavicAir2s 9, mavicAir2 6 | mavicAir2s: 60 % |
| mini5PRO (O4+) | 1 | 12 | mavicAir2 6, mini4PRO 4, mavicAir2s 2 | mini4PRO: 33 % |
| mavic3S (sin verificar) | 1 | 7 | mini4PRO 7 | sin predicción |

Veredicto con el criterio registrado: **apoyada**, por poco (3 de 4 modelos y 0,689 de las capturas en la clase predicha, con un umbral de 2/3); la sostienen la familia Mavic 3 y en parte el Mini 3 Pro, y el Mini 5 Pro no la sigue. Con una o dos unidades por modelo es una asociación, no una prueba de causa. El modelo responde con confianza alta a drones que no conoce (mediana 0,988; 71 % de las capturas por encima de 0,9, frente a 95 % de las conocidas): el conjunto cerrado es un riesgo operativo.

## Receptor portátil simulado de 50 MHz (registro previo)

Diseño en `configs/receptor_50mhz.yaml`; resultados en `reports/receptor_50mhz/`. Cada segmento se filtra y se diezma de 100 a 50 MS/s (como un radio portátil del tipo B200) y se repite la validación anidada con los mismos pliegues.

| | 100 MHz | 50 MHz simulado |
|---|---|---|
| Exactitud por captura (IC 95 % por dron) | 0,982 (0,935 a 1,0) | 0,973 (0,903 a 1,0) |
| F1 macro por captura | 0,984 | 0,976 (criterio registrado: al menos 0,964; **se mantiene**) |
| Exactitud con un segmento de 80 ms | 0,966 | 0,970 |
| Etiquetas barajadas (10 permutaciones) | 0,293 | 0,270 |
| FFT por segmento | 8 849 | 4 424 |

McNemar con las mismas 113 capturas: solo una cambia (acierta a 100 MHz y falla a 50 MHz; p = 1,0). La identificación no depende del receptor de laboratorio de 100 MHz.

## Auditoría de los resultados (registro previo)

Métricas y figuras fijadas en `configs/auditoria.yaml` antes de calcularlas y reportadas todas; `python -m drffr2.auditoria` las regenera desde los reportes versionados, en `reports/auditoria/` (11 figuras, `resumen.json` y `trazabilidad.csv`, que enlaza cada cifra con su archivo y su commit).

| Auditoría | Resultado |
|---|---|
| Equivalencia Pi frente a x86 (A1) | Misma clase en 42 de 42 capturas; diferencia máxima de confianza 0,00074 (desplegado) y 0 (3 rasgos) |
| Estado de la placa (A4) | `get_throttled` 0x0 en las 10 lecturas de los logs; máximo 60,9 °C (límite 80 °C) |
| Recall por clase, anidada por captura (B2) | mavicAir2 1,0; mavicAir2s 0,947 (IC por dron 0,778 a 1,0); mini4PRO 1,0 |
| Permutación (B3) | 0,293 con etiquetas barajadas (100 MHz) y 0,270 (50 MHz), frente a 0,982 y 0,973 |
| Calibración, fuera de pliegue (B4) | ECE 0,014 por segmento y 0,023 por captura; Brier 0,054 y 0,035 |
| ROC uno contra el resto por segmento (B5) | AUC macro 0,994 (mavicAir2s 0,986) |
| Conocidos frente a no vistos con la confianza (C1) | AUROC 0,717 (IC por unidad 0,535 a 0,898): la confianza sola no basta para rechazar drones desconocidos |

## Cómo citar los datos

Zheng et al. (2026). DRFF-R2. Science Data Bank. https://doi.org/10.57760/sciencedb.36815

## Licencia

El código de este repositorio se distribuye con la licencia MIT (ver [LICENSE](LICENSE)). La licencia no cubre los
datos: el conjunto DRFF-R2 es de sus autores y se distribuye con su propia licencia, CC BY 4.0. Los pesos de
MobileNetV3-Small y VGG16 son los de torchvision, con su licencia.
