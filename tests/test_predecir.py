"""predecir: carga con huella, ráfagas, captura sin señal y archivo .mat."""
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from drffr2 import predecir as pr

DIR_MODELOS = Path(__file__).resolve().parents[1] / "models"


def _captura_con_rafagas(rng, n=32 * 2 ** 18):
    iq = ((rng.normal(size=n) + 1j * rng.normal(size=n)) * 0.01).astype(np.complex64)
    t = np.arange(16384 * 3) / 100e6
    for inicio in range(0, n - 16384 * 3, 16384 * 40):      # ráfagas de ~30 dB sobre el ruido
        iq[inicio:inicio + len(t)] += (0.3 * np.exp(2j * np.pi * 7e6 * t)).astype(np.complex64)
    return iq


def test_carga_con_huella_y_metadatos():
    modelo, meta = pr.cargar_n0()
    assert meta["clases"] == ["mavicAir2", "mavicAir2s", "mini4PRO"] and len(meta["rasgos"]) == modelo.n_features_in_ == 14


def test_huella_alterada_se_rechaza(tmp_path):
    for f in ("n0_boosting.joblib", "n0_boosting.json", "SHA256SUMS"):
        shutil.copy(DIR_MODELOS / f, tmp_path / f)
    with open(tmp_path / "n0_boosting.joblib", "ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError):
        pr.cargar_n0(tmp_path)


def test_captura_con_rafagas_da_respuesta_determinista():
    modelo, meta = pr.cargar_n0()
    iq = _captura_con_rafagas(np.random.default_rng(0))
    r1, r2 = pr.predecir(iq, modelo, meta), pr.predecir(iq, modelo, meta)
    assert r1["estado"] == "ok" and r1["modelo"] in meta["clases"] and 0 < r1["ventanas_usadas"] <= 200
    assert abs(sum(r1["probabilidades"].values()) - 1) < 1e-6 and r1["probabilidades"] == r2["probabilidades"]
    assert r1["snr_mediana_dB"] > 10


def test_ruido_sin_rafagas_no_adivina():
    rng = np.random.default_rng(1)
    n = 32 * 2 ** 18
    r = pr.predecir(((rng.normal(size=n) + 1j * rng.normal(size=n)) * 0.01).astype(np.complex64))
    assert r["estado"] == "sin_rafagas" and r["modelo"] is None


def test_leer_captura_de_un_mat(tmp_path):
    iq = _captura_con_rafagas(np.random.default_rng(2), n=40 * 2 ** 18)
    with h5py.File(tmp_path / "c.mat", "w") as f:
        f.create_dataset("RF0_I", data=iq.real[:, None].astype("f4"))
        f.create_dataset("RF0_Q", data=iq.imag[:, None].astype("f4"))
    leida = pr.leer_captura(tmp_path / "c.mat")
    assert leida.shape == (32 * 2 ** 18,) and leida.dtype == np.complex64
    assert np.array_equal(leida[:2 ** 18], iq[:2 ** 18])                  # el primer bloque empieza en la muestra 0
    assert pr.predecir_archivo(tmp_path / "c.mat", *pr.cargar_modelo("goat3_boosting"))["estado"] == "ok"


def test_modelo_de_3_rasgos_con_huella():
    modelo, meta = pr.cargar_modelo("goat3_boosting")
    assert pr.MODELO_RASGOS == "goat3_boosting" and meta["rasgos"] == ["papr_dB", "curtosis_amplitud", "C42"]
    assert modelo.n_features_in_ == 3 and meta["clases"] == ["mavicAir2", "mavicAir2s", "mini4PRO"]


def _red_disponible():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("matplotlib")
    meta = json.loads((DIR_MODELOS / "mobilenet_small_numpy_logistica.json").read_text(encoding="utf-8"))
    if not (Path(torch.hub.get_dir()) / "checkpoints" / meta["red"]["archivo_pesos"]).exists():
        pytest.skip("los pesos de MobileNetV3-Small no están descargados (requiere internet)")


def test_modelo_por_defecto_es_mobilenet_con_huellas():
    _red_disponible()
    modelo, meta = pr.cargar_modelo()
    assert pr.MODELO_POR_DEFECTO == "mobilenet_small_numpy_logistica" and meta["tipo"] == "red_preentrenada"
    assert meta["preprocesamiento"]["representacion"] == "espectrograma_numpy" and len(meta["preprocesamiento"]["colores"]) == 256
    assert modelo["clasificador"].n_features_in_ == 576 and meta["clases"] == ["mavicAir2", "mavicAir2s", "mini4PRO"]


def test_red_decide_con_un_segmento_de_80_ms(tmp_path):
    _red_disponible()
    modelo, meta = pr.cargar_modelo()
    rng = np.random.default_rng(4)
    n = 8_000_000 + 1000
    with h5py.File(tmp_path / "c.mat", "w") as f:
        f.create_dataset("RF0_I", data=(rng.normal(size=(n, 1)) * 0.01).astype("f4"))
        f.create_dataset("RF0_Q", data=(rng.normal(size=(n, 1)) * 0.01).astype("f4"))
    r = pr.predecir_archivo(tmp_path / "c.mat", modelo, meta)
    assert r["estado"] == "ok" and r["segmentos_usados"] == 1 and r["modelo"] in meta["clases"]
    assert abs(sum(r["probabilidades"].values()) - 1) < 1e-6


def test_rasgos_por_nombre_son_los_mismos_de_n0():
    from drffr2 import rasgos

    iq = _captura_con_rafagas(np.random.default_rng(3))
    _, meta_n0 = pr.cargar_n0()
    v, snr, _, _ = pr.ventanas_con_rafaga(iq, meta_n0["preprocesamiento"], 42)
    completo = np.column_stack([snr, rasgos.rasgos_escalares(np.stack([v.real, v.imag], axis=1).astype(np.float32))])
    assert np.array_equal(pr.rasgos_modelo(v, snr, meta_n0), completo.astype(np.float32))      # N0 sin cambios
    _, meta3 = pr.cargar_modelo("goat3_boosting")
    nombres = ["snr_dB"] + rasgos.NOMBRES_RASGOS
    columnas = [nombres.index(n) for n in meta3["rasgos"]]
    assert np.array_equal(pr.rasgos_modelo(v, snr, meta3), completo[:, columnas].astype(np.float32))
