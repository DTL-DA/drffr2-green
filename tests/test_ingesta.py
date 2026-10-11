"""Ingesta del protocolo A: partición de los autores, lectura de ventanas y caché."""
import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from drffr2 import ingesta

N_ARCHIVO = 140_000_000    # muestras de cada archivo de dataset1 (1400 cortes de 1 ms)


def _como_process_py(n_muestras):
    """Copia de la lógica de selección y partición de process.py de los autores."""
    validos = list(range(n_muestras // 100_000))
    if len(validos) > 500:
        np.random.seed(42)
        muestreados = np.random.choice(len(validos), 500, replace=False)
        validos = [validos[i] for i in muestreados]
    indices = np.arange(len(validos))
    ent, temp = train_test_split(indices, test_size=0.4, random_state=42)
    val, pru = train_test_split(temp, test_size=0.5, random_state=42)
    return {"entrenamiento": np.array([validos[i] for i in ent]), "validacion": np.array([validos[i] for i in val]),
            "prueba": np.array([validos[i] for i in pru])}


def _h5_sintetico(ruta, n):
    rng = np.random.default_rng(0)
    i, q = rng.normal(size=(n, 1)).astype("f4"), rng.normal(size=(n, 1)).astype("f4")
    with h5py.File(ruta, "w") as f:
        f.create_dataset("RF0_I", data=i, chunks=(1000, 1), compression="gzip")
        f.create_dataset("RF0_Q", data=q, chunks=(1000, 1), compression="gzip")
    return i[:, 0], q[:, 0]


def test_indices_iguales_a_process_py():
    for n in (N_ARCHIVO, 30_000_000, 10_000_000):    # con muestreo y sin él (100 y 300 cortes)
        propios, autores = ingesta.indices_cortes_autores(n), _como_process_py(n)
        for particion in ingesta.PARTICIONES:
            assert np.array_equal(propios[particion], autores[particion]), (n, particion)


def test_tamanos_y_ausencia_de_solapamiento():
    p = ingesta.indices_cortes_autores(N_ARCHIVO)
    assert [len(p[k]) for k in ingesta.PARTICIONES] == [300, 100, 100]
    todos = np.concatenate([p[k] for k in ingesta.PARTICIONES])
    assert len(np.unique(todos)) == 500 and todos.max() < 1400


def test_determinismo_y_estado_global_intacto():
    np.random.seed(7)
    esperado = np.random.rand()
    np.random.seed(7)
    a, b = ingesta.indices_cortes_autores(N_ARCHIVO), ingesta.indices_cortes_autores(N_ARCHIVO)
    assert np.array_equal(a["prueba"], b["prueba"])
    assert np.random.rand() == esperado     # no consume ni altera el generador global


def test_archivo_con_pocos_cortes_se_omite():
    assert ingesta.indices_cortes_autores(400_000) is None    # 4 cortes, menos de 5


def test_patron_y_listado(tmp_path):
    for nombre in ("mavic3C_1_Ascend_c17_u1_d2.mat", "mini3pro_2_Cruise_c1_u1_d2.mat", "otro.mat"):
        (tmp_path / nombre).touch()
    df = ingesta.listar_dataset1(tmp_path)
    assert list(df["archivo"]) == ["mavic3C_1_Ascend_c17_u1_d2.mat", "mini3pro_2_Cruise_c1_u1_d2.mat"]
    assert list(df["unidad"]) == ["mavic3C_1", "mini3pro_2"] and list(df["estado"]) == ["c17", "c1"]


def test_leer_ventanas_conserva_el_orden(tmp_path):
    i, q = _h5_sintetico(tmp_path / "a.h5", 20_000)
    inicios = [5000, 100, 3000]
    v = ingesta.leer_ventanas(tmp_path / "a.h5", inicios, longitud=256)
    assert v.shape == (3, 2, 256) and v.dtype == np.float16
    for k, s in enumerate(inicios):
        assert np.array_equal(v[k, 0], i[s:s + 256].astype(np.float16))
        assert np.array_equal(v[k, 1], q[s:s + 256].astype(np.float16))


def _archivos_sinteticos(tmp_path, n_archivos=2, n=1_000_000):
    filas = []
    for k in range(n_archivos):
        ruta = tmp_path / f"mavic3_1_Cruise_c{k + 1}_u1_d2.h5"
        _h5_sintetico(ruta, n)
        filas.append({"archivo": ruta.name, "ruta": str(ruta), "modelo": "mavic3", "unidad": "mavic3_1",
                      "fase": "Cruise", "estado": f"c{k + 1}"})
    return pd.DataFrame(filas)


def test_manifiesto(tmp_path):
    archivos = _archivos_sinteticos(tmp_path)
    n = {a: 1_000_000 for a in archivos["archivo"]}
    m = ingesta.construir_manifiesto(archivos, n, max_cortes=5)
    assert len(m) == 10 and set(m["particion"]) == set(ingesta.PARTICIONES)
    assert (m["inicio_muestra"] == m["indice_corte"] * 100_000).all()
    assert m.groupby("archivo").size().eq(5).all()


def test_extraer_cache_y_reanudacion(tmp_path):
    archivos = _archivos_sinteticos(tmp_path)
    m = ingesta.construir_manifiesto(archivos, {a: 1_000_000 for a in archivos["archivo"]}, max_cortes=5)
    rutas = dict(zip(archivos["archivo"], archivos["ruta"]))
    salida = tmp_path / "cache"
    ingesta.extraer_cache(m, rutas, salida, longitud=256, procesos=2)
    for a, g in m.groupby("archivo", sort=False):
        v = np.load(salida / f"{a[:-3]}.npy")
        assert v.shape == (5, 2, 256)
        assert np.array_equal(v, ingesta.leer_ventanas(rutas[a], g["inicio_muestra"].to_numpy(), 256))
    assert (salida / "manifiesto_cortes.csv").exists()
    tarea = (rutas[archivos["archivo"][0]], archivos["archivo"][0], m["inicio_muestra"].to_numpy()[:5], 256,
             str(salida / f"{archivos['archivo'][0][:-3]}.npy"))
    assert ingesta._procesar_archivo(tarea)[2] is True    # segunda corrida: omite lo ya hecho


def _h5_con_rafagas(ruta, desplazamientos, corte=100_000, longitud=16384):
    """Ruido débil con una ráfaga fuerte de `longitud` muestras en un desplazamiento conocido de cada corte."""
    rng = np.random.default_rng(1)
    n = len(desplazamientos) * corte
    i, q = 0.01 * rng.normal(size=n), 0.01 * rng.normal(size=n)
    for c, d in enumerate(desplazamientos):
        s = c * corte + d
        i[s:s + longitud] += 0.5
        q[s:s + longitud] -= 0.5
    with h5py.File(ruta, "w") as f:
        f.create_dataset("RF0_I", data=i[:, None].astype("f4"), chunks=(16383, 1), compression="gzip")
        f.create_dataset("RF0_Q", data=q[:, None].astype("f4"), chunks=(16383, 1), compression="gzip")
    return i.astype("f4"), q.astype("f4")


def test_detector_de_energia_encuentra_la_rafaga():
    rng = np.random.default_rng(2)
    i, q = 0.01 * rng.normal(size=100_000), 0.01 * rng.normal(size=100_000)
    i[40960:40960 + 16384] += 0.5
    d, pot, piso = ingesta.seleccionar_rafaga(i, q)
    assert d == 40960 and pot - piso > 20
    assert d + 16384 <= 100_000


def test_leer_ventanas_rafaga_y_metadatos(tmp_path):
    desp = [(c * 7 % 80) * 1024 for c in range(10)]
    i, q = _h5_con_rafagas(tmp_path / "r.h5", desp)
    inicios = [300_000, 0, 700_000]
    v, meta = ingesta.leer_ventanas_rafaga(tmp_path / "r.h5", inicios)
    for k, s in enumerate(inicios):
        d = desp[s // 100_000]
        assert meta[k, 0] == d
        assert np.array_equal(v[k, 0], i[s + d:s + d + 16384].astype(np.float16))
        assert np.array_equal(v[k, 1], q[s + d:s + d + 16384].astype(np.float16))


def test_extraer_cache_con_seleccion_agrega_metadatos(tmp_path):
    desp = [(c * 7 % 80) * 1024 for c in range(10)]
    _h5_con_rafagas(tmp_path / "mavic3_1_Cruise_c1_u1_d2.h5", desp)
    archivos = pd.DataFrame([{"archivo": "mavic3_1_Cruise_c1_u1_d2.h5", "ruta": str(tmp_path / "mavic3_1_Cruise_c1_u1_d2.h5"),
                              "modelo": "mavic3", "unidad": "mavic3_1", "fase": "Cruise", "estado": "c1"}])
    m = ingesta.construir_manifiesto(archivos, {"mavic3_1_Cruise_c1_u1_d2.h5": 1_000_000}, max_cortes=5)
    m2 = ingesta.extraer_cache(m, {"mavic3_1_Cruise_c1_u1_d2.h5": archivos["ruta"][0]}, tmp_path / "cache",
                               procesos=1, seleccion={"muestras_corte": 100_000, "tam_bin": 1024})
    assert list(m2["desplazamiento_muestras"]) == [desp[c] for c in m2["indice_corte"]]
    assert (m2["potencia_ventana_dB"] - m2["piso_corte_dB"]).min() > 20
    assert "desplazamiento_muestras" in pd.read_csv(tmp_path / "cache" / "manifiesto_cortes.csv")
    assert "Ventanas débiles" in ingesta.resumen_senal(m2)
