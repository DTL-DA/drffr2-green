"""encapsular: el paquete autónomo reproduce el clasificador y el espectrograma del repositorio sin scikit-learn."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

from drffr2.encapsular import parametros_clasificador
from drffr2.espectrograma_rapido import imagen_espectrograma

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "paquete"))
from identificador_dron import IdentificadorDron  # noqa: E402

NOMBRE = "mobilenet_small_numpy_logistica"


@pytest.fixture
def dir_modelo(tmp_path):
    """Carpeta del paquete con el clasificador del repositorio, sin los pesos de la red (no hace falta torch)."""
    meta = json.loads((RAIZ / "models" / f"{NOMBRE}.json").read_text(encoding="utf-8"))
    clf = joblib.load(RAIZ / "models" / f"{NOMBRE}.joblib")
    (tmp_path / "metadatos.json").write_text(json.dumps(meta), encoding="utf-8")
    (tmp_path / "clasificador.json").write_text(json.dumps(parametros_clasificador(clf, meta["clases"])),
                                                encoding="utf-8")
    return tmp_path, clf, meta


def test_probabilidades_iguales_a_scikit_learn(dir_modelo):
    ruta, clf, meta = dir_modelo
    ident = IdentificadorDron(ruta, verificar_huella=False)
    X = (np.random.default_rng(0).normal(size=(50, 576)) * 3).astype(np.float32)
    assert ident.clases == meta["clases"]
    assert np.abs(ident.probabilidades(X) - clf.predict_proba(X)).max() < 1e-4


def test_espectrograma_igual_al_del_repositorio(dir_modelo):
    ruta, _, meta = dir_modelo
    ident = IdentificadorDron(ruta, verificar_huella=False)
    x = np.random.default_rng(1).normal(size=ident.muestras_segmento).astype(np.float32)
    assert np.array_equal(ident.espectrograma(x), imagen_espectrograma(x, colores=meta["preprocesamiento"]["colores"]))
    with pytest.raises(ValueError):
        ident.espectrograma(x[:1000])


def test_segmentar_suma_i_y_q(dir_modelo):
    ident = IdentificadorDron(dir_modelo[0], verificar_huella=False)
    m = ident.muestras_segmento
    iq = np.arange(2 * m + 7) + 2j * np.arange(2 * m + 7)
    segmentos = ident.segmentar(iq)
    assert len(segmentos) == 2 and np.array_equal(segmentos[1], 3 * np.arange(m, 2 * m))
    assert len(ident.segmentar(iq.real, iq.imag, n_segmentos=1)) == 1
    with pytest.raises(ValueError):
        ident.segmentar(iq[:m - 1])


def test_huella_alterada_se_rechaza(dir_modelo):
    ruta = dir_modelo[0]
    (ruta / "SHA256SUMS").write_text("0" * 64 + "  clasificador.json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="huella"):
        IdentificadorDron(ruta)
