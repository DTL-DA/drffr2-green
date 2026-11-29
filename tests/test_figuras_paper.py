"""Figuras del paper: los modelos se nombran por clasificador y representación, y los reportes de origen existen."""
from drffr2 import figuras_paper as fp

NOMBRES_VIEJOS = ("Procedimiento GOAT", "GOAT", "Línea base trivial")


def test_etiquetas_sin_nombres_de_metodo():
    etiquetas = [f[0] for f in fp.FILAS_FIG2] + [e for e, _ in fp.ETIQUETAS_FIG5.values()]
    assert not [e for e in etiquetas if any(v in e for v in NOMBRES_VIEJOS)]


def test_cada_fila_de_la_fig2_tiene_su_modelo_en_el_reporte():
    for _, reporte, clave, _ in fp.FILAS_FIG2:
        m = fp.leer(reporte)["modelos"][clave]
        assert 0 <= m["accuracy_IC95"][0] <= m["accuracy"] <= m["accuracy_IC95"][1] <= 1


def test_fig4_usa_la_curva_que_reproduce_la_validacion_anidada():
    r = fp.leer(fp.REPORTE_FIG4)
    assert r["reproduce_sobreajuste"] and r["drones"][-1]["drones"] == 19
