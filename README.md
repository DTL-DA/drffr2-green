# DRFF-R2 Green: identificación de drones con un pipeline liviano

Trabajo de grado de la Maestría en Analítica de Datos (profundización), Universidad del Norte.
Autor: Donnys Torres Lozano. Asesora: Margarita Rosa Gamarra.

## Qué es

Pipeline de bajo costo computacional para identificar el modelo de un dron DJI a partir de su señal de radiofrecuencia (I/Q), construido sobre el conjunto DRFF-R2. El objetivo es que el modelo pueda correr en equipos portátiles de bajo consumo, pensados para tropas de infantería en Colombia, y que su costo (operaciones, memoria, latencia y energía) pueda compararse con el del pipeline de referencia de los autores del conjunto de datos (STFT y EfficientNet-B0).

Este trabajo se cataloga como una prueba de concepto con validación experimental sobre señales reales previamente grabadas. La ruta hacia una validación en hardware embebido está descrita en la sección Estado.

## Estado

| Componente | Estado |
|---|---|
| Rasgos de 14 escalares y clasificador *gradient boosting* (N0), protocolo B | Hecho (en cuadernos; portado a `src/` pendiente) |
| Afinamiento con arreglos ortogonales de Taguchi (GOAT) | Hecho (resultados en `reports/protocolo_B_goat/`) |
| Protocolo A: partición de los autores sobre `dataset1` | Pendiente |
| CNN 1D cuantizada a INT8 (N1) | Pendiente |
| Medición de costo con una sola herramienta (parámetros, FLOPs, latencia, energía) | Pendiente |
| Validación en placa ARM (latencia y energía medidas) | Opcional, pendiente |
| Función de inferencia `predecir(captura_iq)` | Pendiente |
| Imagen de Docker verificada | Pendiente |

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

# Linux o macOS
export DRFFR2_DATA=/ruta/a/DRFFR2
```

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

Las pruebas verifican los hashes de los modelos, que el modelo N0 carga con 14 entradas y 3 clases, y que la partición por unidad no mezcla unidades entre entrenamiento y prueba.

## Entorno

- Python 3.14.7 (el de las corridas originales). Las versiones fijas están en `requirements.txt`.
- El modelo `models/n0_boosting.joblib` se serializó con scikit-learn 1.9.1; con otra versión puede no cargar.
- Todas las corridas se hicieron en CPU, sin GPU (Intel Core i5-1235U, 15,7 GB de RAM).

## Resultados de referencia (protocolo B, seis unidades de prueba no vistas)

Fuente: `reports/protocolo_B_goat/`.

| Modelo | Accuracy por ventana (IC 95 %) | Accuracy por captura (IC 95 %) |
|---|---|---|
| Línea de partida (regresión logística sobre PSD) | 0,513 (0,417 a 0,614) | 0,571 (0,429 a 0,738) |
| N0 afinado con GOAT | 0,670 (0,571 a 0,762) | 0,810 (0,690 a 0,929) |

El modelo N0 pesa 568 KB y procesa una ventana en 2,73 ms en lote (2,65 ms de rasgos y 0,08 ms de predicción), en este equipo.

**Limitaciones.** Son seis unidades de prueba y 42 capturas, por lo que los intervalos son amplios. mini4PRO tiene solo tres unidades de entrenamiento. Las cifras de costo se midieron en un portátil x86, no en el dispositivo objetivo.

## Cómo citar los datos

Zheng et al. (2026). DRFF-R2. Science Data Bank. https://doi.org/10.57760/sciencedb.36815

## Licencia

Por definir.
