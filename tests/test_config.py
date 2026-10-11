"""Lectura de configuraciones y rutas externas."""
import pytest

from drffr2 import config


def test_expande_variables_de_entorno(tmp_path, monkeypatch):
    monkeypatch.setenv("DRFFR2_DATA", "/datos/drffr2")
    yaml_ruta = tmp_path / "c.yaml"
    yaml_ruta.write_text('datos:\n  raiz: ${DRFFR2_DATA}\n  lista: ["${DRFFR2_DATA}", 3]\n', encoding="utf-8")
    cfg = config.cargar_config(yaml_ruta)
    assert cfg["datos"]["raiz"] == "/datos/drffr2" and cfg["datos"]["lista"] == ["/datos/drffr2", 3]


def test_falta_variable_de_cache(monkeypatch):
    monkeypatch.delenv("DRFFR2_CACHE", raising=False)
    with pytest.raises(EnvironmentError):
        config.dir_cache()


def test_configs_del_repositorio_son_validas():
    from pathlib import Path
    raiz = Path(__file__).resolve().parents[1]
    for nombre in ("protocolo_A", "protocolo_B", "costo"):
        assert config.cargar_config(raiz / "configs" / f"{nombre}.yaml")["nombre"] == nombre
