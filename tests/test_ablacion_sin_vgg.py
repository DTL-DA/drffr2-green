"""Ablación sin VGG16: reducción de las imágenes a gris por promedio de bloques."""
import numpy as np
import pytest

from drffr2 import ablacion_sin_vgg as ab


def test_reducir_promedia_bloques_en_gris():
    img = np.zeros((1, 224, 224, 3), np.uint8)
    img[0, :112] = 255                                    # mitad superior blanca
    x = ab.reducir(img, 16)
    assert x.shape == (1, 256) and x.dtype == np.float32
    m = x.reshape(16, 16)
    assert np.allclose(m[:8], 1, atol=1e-5) and np.allclose(m[8:], 0)


def test_reducir_exige_lado_divisor():
    with pytest.raises(ValueError):
        ab.reducir(np.zeros((1, 224, 224, 3), np.uint8), 30)
