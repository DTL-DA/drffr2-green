"""Lectura de configuraciones YAML y de las rutas externas (datos y cachés) definidas por variables de entorno."""
import os
from pathlib import Path

import yaml


def _expandir(valor):
    if isinstance(valor, str):
        return os.path.expandvars(valor)
    if isinstance(valor, dict):
        return {k: _expandir(v) for k, v in valor.items()}
    if isinstance(valor, list):
        return [_expandir(v) for v in valor]
    return valor


def cargar_config(ruta) -> dict:
    """Carga un YAML y expande las variables de entorno de sus cadenas (por ejemplo ${DRFFR2_DATA})."""
    with open(ruta, encoding="utf-8") as f:
        return _expandir(yaml.safe_load(f))


def _variable_obligatoria(nombre: str, ayuda: str) -> Path:
    valor = os.environ.get(nombre)
    if not valor:
        raise EnvironmentError(f"Falta la variable de entorno {nombre}: {ayuda}")
    return Path(valor)


def dir_datos() -> Path:
    """Carpeta que contiene dataset1-... a dataset7-... (se descarga del DOI del README)."""
    return _variable_obligatoria("DRFFR2_DATA", "carpeta que contiene los directorios dataset1-... a dataset7-...")


def dir_cache() -> Path:
    """Carpeta para las cachés (fuera de carpetas sincronizadas en la nube, con decenas de GB libres)."""
    return _variable_obligatoria("DRFFR2_CACHE", "carpeta local fuera de carpetas sincronizadas en la nube para las cachés")
