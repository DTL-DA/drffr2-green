"""La partición por unidad física debe ser la fija del proyecto y no mezclar unidades."""
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
UNIDADES_PRUEBA = {"mavicAir2_1", "mavicAir2_7", "mavicAir2s_3", "mavicAir2s_4", "mini4PRO_1", "mini4PRO_4"}


def _particion():
    return pd.read_csv(RAIZ / "data" / "manifests" / "particion_por_unidad.csv")


def test_conteos():
    p = _particion()
    assert len(p) == 113
    assert p["unidad"].nunique() == 20
    assert set(p["modelo"]) == {"mavicAir2", "mavicAir2s", "mini4PRO"}


def test_unidades_de_prueba_fijas():
    p = _particion()
    assert set(p.loc[p["particion"] == "prueba", "unidad"]) == UNIDADES_PRUEBA
    assert p.loc[p["particion"] == "entrenamiento", "unidad"].nunique() == 14


def test_ninguna_unidad_en_ambas_particiones():
    p = _particion()
    por_unidad = p.groupby("unidad")["particion"].nunique()
    assert (por_unidad == 1).all(), "Hay unidades en más de una partición (fuga)"
