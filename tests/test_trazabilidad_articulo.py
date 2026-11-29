"""Cada cifra del artículo que tiene reporte versionado debe coincidir con él; las que no lo tienen quedan a la vista."""
from drffr2 import trazabilidad_articulo as ta


def test_las_cifras_con_reporte_coinciden_con_el_articulo():
    filas = ta.construir()
    difieren = [(f["elemento"], f["afirmacion"], f["articulo"], f["repositorio"]) for f in filas
                if f["estado"] == "difiere"]
    assert not difieren, difieren


def test_las_cifras_sin_respaldo_son_solo_las_declaradas():
    sin_respaldo = {f["afirmacion"] for f in ta.construir() if f["estado"] == "sin_respaldo"}
    assert sin_respaldo == {a for _, a, _, _, _, e in ta.AFIRMACIONES if e is None}
    assert all("PSD" in a for a in sin_respaldo)          # hoy solo el experimento de esquemas de la sección V.C


def test_cada_archivo_citado_existe():
    for _, afirmacion, _, _, archivo, extractor in ta.AFIRMACIONES:
        if extractor is not None:
            assert (ta.RAIZ / archivo).exists(), (afirmacion, archivo)


def test_redondeo_como_el_articulo():
    assert ta.redondear(59.25, 1) == 59.3 and ta.redondear(10.098, 2) == 10.10 and ta.redondear(0.5, 0) == 1.0
