# Imagen de CPU para reproducir el pipeline. Los datos NO van en la imagen: se montan en /datos.
# Pendiente de verificar el build (el motor de Docker no estaba activo al crear este archivo).
ARG PYTHON_VERSION=3.14
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    DRFFR2_DATA=/datos

WORKDIR /app

COPY requirements.txt requirements-ci.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ci.txt

COPY pytest.ini ./
COPY configs ./configs
COPY data/manifests ./data/manifests
COPY models ./models
COPY reports ./reports
COPY src ./src
COPY tests ./tests

# Por defecto verifica la integridad del repositorio; los comandos del pipeline se agregan al implementarse
CMD ["python", "-m", "pytest", "-q"]
