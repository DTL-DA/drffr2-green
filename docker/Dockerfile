# Imagen de CPU para reproducir el pipeline y correr el modelo por defecto. Los datos NO van en la imagen: se montan en
# /datos. Construir:  docker build -f docker/Dockerfile -t drffr2-green:0.2.0 .
# Identificar:        docker run --rm -v "D:\ruta\a\DRFFR2:/datos" drffr2-green:0.2.0 python -m drffr2.predecir /datos/dataset3-single_drone_hover/<captura>.mat --segmentos 1
ARG PYTHON_VERSION=3.14
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    DRFFR2_DATA=/datos \
    TORCH_HOME=/app/pesos

WORKDIR /app

COPY requirements.txt requirements-ci.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ci.txt

# Pesos de ImageNet de MobileNetV3-Small dentro de la imagen, para inferir sin internet (como un equipo en campo);
# predecir los verifica contra la huella SHA-256 de los metadatos del modelo antes de cargarlos.
RUN python -c "import torchvision; torchvision.models.mobilenet_v3_small(weights='IMAGENET1K_V1')"

COPY pytest.ini ./
COPY configs ./configs
COPY data/manifests ./data/manifests
COPY models ./models
COPY reports ./reports
COPY src ./src
COPY tests ./tests

# Por defecto verifica la integridad del repositorio (las pruebas que necesitan datos crudos se omiten)
CMD ["python", "-m", "pytest", "-q"]
