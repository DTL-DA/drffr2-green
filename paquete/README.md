# identificador_dron

Modelo de identificación del modelo de dron por RF de drffr2-green, empaquetado para usarlo en otro proyecto sin el
repositorio: MobileNetV3-Small de ImageNet congelada sobre el espectrograma de 80 ms y regresión logística multinomial
con penalización L2 (C = 1). Es el `mobilenet_small_numpy_logistica` de `models/`, el que usa `drffr2.predecir` por
defecto.

## Instalación

```bash
pip install ./paquete            # o ./paquete[mat] para leer archivos .mat
```

También sirve copiar la carpeta `identificador_dron/` dentro del otro proyecto. Dependencias: numpy, scipy, torch y
torchvision (CPU basta); h5py solo para `predecir_mat`. No necesita scikit-learn, matplotlib ni conexión a internet: los
pesos de la red van incluidos.

## Uso

```python
from identificador_dron import IdentificadorDron

ident = IdentificadorDron(hilos=1)                 # la red se carga en la primera predicción

r = ident.predecir_iq(iq)                          # iq complejo a 100 MS/s; también predecir_iq(I, Q)
r = ident.predecir_iq(iq, n_segmentos=1)           # decisión con un solo segmento de 80 ms
r = ident.predecir_mat("captura.mat")              # MATLAB 7.3 con RF0_I y RF0_Q (formato DRFF-R2)

print(r["modelo"], r["confianza"], r["probabilidades"])
# mavicAir2 0.992 {'mavicAir2': 0.992, 'mavicAir2s': 0.007, 'mini4PRO': 0.001}
```

`r` trae además `segmentos_usados`, `proba_segmentos` (probabilidades de cada segmento) y `segundos`. Los pasos también
se pueden usar por separado: `espectrograma(segmento)` → imagen RGB de 224 × 224, `rasgos(imagenes)` → 576 rasgos por
imagen y `probabilidades(rasgos)` → probabilidades por clase.

## Qué espera la entrada

- Muestreo de 100 MS/s; cada segmento son 80 ms (8 000 000 muestras). La señal que entra a la red es la real I + Q,
  como en Swinney y Woods (2022). Si el receptor muestrea a otra tasa, hay que remuestrear antes: el modelo no se
  validó con otra resolución.
- Banda de 5,745 GHz, drones en vuelo estacionario, el mismo tipo de receptor de DRFF-R2.

## Desempeño (de drffr2-green)

- Validación anidada dejando un dron fuera sobre los 20 drones: **98,2 %** por captura [IC 95 %: 93,5–100] y 96,6 % con
  un solo segmento de 80 ms.
- 42 capturas de prueba: 42 de 42; el paquete reproduce la verificación del repositorio (misma clase en las 42).
- Costo por segmento de 80 ms: 185 ms en un i5-1235U con 1 hilo; p95 de 0,514 s en una Raspberry Pi 4 con 4 hilos
  (0,532 s con 1). En la Pi, con 8 segmentos la decisión tarda 4,75 s y conserva el 98,2 %.

## Límites

- **Conjunto cerrado:** solo distingue mavicAir2, mavicAir2s y mini4PRO. Cualquier otra señal, incluso ruido, se asigna
  a una de las tres, a veces con confianza alta: la confianza no sirve para rechazar desconocidos.
- **No es un detector:** supone que hay un dron transmitiendo.
- Entrenado con 14 unidades en vuelo estacionario a 5,745 GHz; fuera de esas condiciones pierde exactitud (91 % en otros
  estados de vuelo, 69 % a 2,437 GHz).

## Integridad y origen

`modelo/SHA256SUMS` guarda la huella de `clasificador.json` y de los pesos de la red; se comprueban al crear
`IdentificadorDron` (`verificar_huella=False` lo omite). `modelo/metadatos.json` dice de qué commit y de qué `.joblib`
salió. La regresión logística viaja como números en JSON (1 731 parámetros), no como pickle, así que no depende de la
versión de scikit-learn. El paquete se regenera con `python -m drffr2.encapsular` y se verifica con
`python -m drffr2.encapsular --verificar`.
