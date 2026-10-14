"""Generalización: lectura de los nombres de archivo, intervalo de Wilson y veredicto por bandas."""
import pytest

from drffr2 import generalizacion as g


def test_patron_separa_modelo_unidad_y_condicion():
    casos = {"mavicAir2s_1_Ascend_c17_u1_d2.mat": ("mavicAir2s", "1", "Ascend"),
             "mavicAir2_3_hover_c2_u2_d2.mat": ("mavicAir2", "3", "hover"),
             "mini4PRO_4_c6.mat": ("mini4PRO", "4", "c6")}
    for archivo, (modelo, n, condicion) in casos.items():
        m = g.PATRON.match(archivo)
        assert (m.group(1), m.group(2), m.group(3).split("_")[0]) == (modelo, n, condicion)
    assert g.PATRON.match("mavic3C_1_c1.mat") is None and g.PATRON.match("mini3pro_1_hover_c1_u1_d1.mat") is None


def test_wilson_conocido_y_extremos():
    assert g.wilson(78, 78)[1] == 1.0 and g.wilson(78, 78)[0] == pytest.approx(0.953, abs=1e-3)
    assert g.wilson(39, 78) == pytest.approx([0.392, 0.608], abs=1e-3)
    assert g.wilson(0, 0) == [None, None]


def test_veredicto_por_bandas():
    bandas = {"sin_perdida": 0.935, "con_perdida": 0.80}
    assert g.veredicto(0.95, bandas) == "generaliza sin pérdida apreciable"
    assert g.veredicto(0.85, bandas) == "generaliza con pérdida"
    assert g.veredicto(0.40, bandas) == "no generaliza"
