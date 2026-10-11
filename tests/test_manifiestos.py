"""Los modelos del repositorio deben coincidir con las huellas SHA-256 registradas."""
import hashlib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def test_huellas_de_modelos():
    lineas = [l for l in (RAIZ / "models" / "SHA256SUMS").read_text().splitlines() if l.strip()]
    assert lineas, "SHA256SUMS está vacío"
    for linea in lineas:
        huella, ruta = linea.split(maxsplit=1)
        ruta = ruta.lstrip("*").strip()
        real = hashlib.sha256((RAIZ / ruta).read_bytes()).hexdigest()
        assert real == huella, f"La huella de {ruta} no coincide"
