"""Validación anidada: pliegues internos por dron y regla de confirmación de GOAT v2."""
import pandas as pd

from drffr2 import goat_anidado as ga


def test_pliegues_internos_cubren_las_unidades_y_estratifican():
    unidades = [f"a{i}" for i in range(8)] + [f"b{i}" for i in range(7)] + [f"c{i}" for i in range(4)]
    modelos = ["a"] * 8 + ["b"] * 7 + ["c"] * 4
    asig = ga.pliegues_internos(unidades, modelos, k=3, semilla=42)
    assert set(asig) == set(unidades) and set(asig.values()) == {0, 1, 2}
    for m in "abc":
        assert len({asig[u] for u in unidades if u.startswith(m)}) == 3     # cada modelo aparece en los 3 pliegues
    assert asig == ga.pliegues_internos(unidades, modelos, k=3, semilla=42)


def test_candidatas_mas_baratas_que_alcanzan_el_umbral():
    c = pd.DataFrame({"f1_predicho": [0.9, 0.5, 0.8, 0.7], "costo_predicho": [400, 10, 200, 100]})
    r = ga.candidatas_a_confirmar(c, umbral=0.7, maximo=2)
    assert r["costo_predicho"].tolist() == [100, 200]
