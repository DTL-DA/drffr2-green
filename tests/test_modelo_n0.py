"""El modelo N0 guardado debe cargar y respetar el contrato de entrada y salida."""
from pathlib import Path

import joblib
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]


def test_contrato_del_modelo():
    modelo = joblib.load(RAIZ / "models" / "n0_boosting.joblib")
    assert modelo.n_features_in_ == 14
    assert list(modelo.classes_) == [0, 1, 2]    # mavicAir2, mavicAir2s, mini4PRO
    proba = modelo.predict_proba(np.zeros((2, 14), dtype=np.float32))
    assert proba.shape == (2, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
