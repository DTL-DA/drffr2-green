"""Empaqueta el modelo por defecto (MobileNetV3-Small + regresión logística L2) para reusarlo fuera del repositorio.

Llena `paquete/identificador_dron/modelo/` con lo que necesita el paquete autónomo `identificador_dron`:
  - clasificador.json: StandardScaler (media y escala) y regresión logística (coeficientes e intercepto, 1 731
    parámetros) como números, sin pickle, así que no depende de la versión de scikit-learn;
  - los pesos de MobileNetV3-Small de ImageNet (los mismos de torchvision, verificados con su huella);
  - metadatos.json (preprocesamiento, tabla viridis, resultados, limitaciones) y SHA256SUMS.
La verificación repite las 42 capturas de prueba con el paquete y las compara con la del modelo del repositorio.

Uso:  python -m drffr2.encapsular                 # exporta
      python -m drffr2.encapsular --verificar     # exporta y repite las 42 capturas de prueba (DRFFR2_DATA)
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from drffr2.predecir import MODELO_POR_DEFECTO, cargar_modelo

RAIZ = Path(__file__).resolve().parents[2]
DIR_PAQUETE = RAIZ / "paquete"


def _huella(ruta) -> str:
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def parametros_clasificador(clf, clases) -> dict:
    """StandardScaler + LogisticRegression de scikit-learn -> diccionario de listas (exacto: JSON guarda float64)."""
    escalador, logistica = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
    return {"clases": list(clases), "media": escalador.mean_.tolist(), "escala": escalador.scale_.tolist(),
            "coef": logistica.coef_.tolist(), "intercepto": logistica.intercept_.tolist(),
            "C": float(logistica.C), "penalizacion": "l2", "solver": logistica.solver}


def exportar(nombre=MODELO_POR_DEFECTO, destino=DIR_PAQUETE / "identificador_dron" / "modelo") -> Path:
    import torch

    modelo, meta = cargar_modelo(nombre)          # comprueba las huellas del clasificador y de los pesos de la red
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    params = parametros_clasificador(modelo["clasificador"], meta["clases"])
    (destino / "clasificador.json").write_text(json.dumps(params) + "\n", encoding="utf-8")
    pesos = destino / meta["red"]["archivo_pesos"]
    shutil.copy(Path(torch.hub.get_dir()) / "checkpoints" / meta["red"]["archivo_pesos"], pesos)
    if _huella(pesos) != meta["red"]["sha256_pesos"]:
        raise ValueError(f"La huella de {pesos.name} no coincide con los metadatos del modelo")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ, capture_output=True, text=True).stdout
    meta = {**meta, "modelo": "clasificador.json",
            "dependencias": "numpy, scipy, torch y torchvision (h5py solo para leer .mat); sin scikit-learn ni matplotlib",
            "origen": {"repositorio": "drffr2-green", "commit": commit.strip(), "modelo": nombre,
                       "sha256_joblib": _huella(RAIZ / "models" / f"{nombre}.joblib")}}
    meta.pop("reporte_verificacion", None)
    (destino / "metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (destino / "SHA256SUMS").write_text("".join(f"{_huella(destino / f)}  {f}\n"
                                                for f in ("clasificador.json", pesos.name)), encoding="utf-8")
    print(f"{destino}: clasificador.json ({(destino / 'clasificador.json').stat().st_size / 1024:.0f} KB, "
          f"{len(meta['clases']) * (len(params['media']) + 1)} parámetros), {pesos.name} "
          f"({pesos.stat().st_size / 2 ** 20:.1f} MB)")
    return destino


def verificar(dir_datos, nombre=MODELO_POR_DEFECTO) -> dict:
    """Repite las 42 capturas de prueba con el paquete y las compara con la verificación versionada del modelo."""
    import pandas as pd

    sys.path.insert(0, str(DIR_PAQUETE))
    from identificador_dron import IdentificadorDron

    ident = IdentificadorDron()
    ref = pd.read_csv(RAIZ / cargar_modelo(nombre)[1]["reporte_verificacion"].replace(".json", ".csv"))
    filas = []
    for _, f in ref.iterrows():
        r = ident.predecir_mat(Path(dir_datos) / "dataset3-single_drone_hover" / f["archivo"])
        filas.append({"archivo": f["archivo"], "real": f["real"], "predicho": r["modelo"], "confianza": r["confianza"],
                      "predicho_repo": f["predicho"], "confianza_repo": f["confianza"], "segundos": r["segundos"]})
        print(f"{f['archivo']:<40} real {f['real']:<11} paquete {r['modelo']:<11} ({100 * r['confianza']:.1f} %) | "
              f"repositorio {f['predicho']} ({100 * f['confianza']:.1f} %)", flush=True)
    t = pd.DataFrame(filas)
    resumen = {"capturas": len(t), "accuracy": float((t["real"] == t["predicho"]).mean()),
               "misma_clase_que_repositorio": int((t["predicho"] == t["predicho_repo"]).sum()),
               "max_dif_confianza": float((t["confianza"] - t["confianza_repo"]).abs().max()),
               "segundos_medianos_por_captura": float(t["segundos"].median())}
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    return resumen


def main(argv=None):
    ap = argparse.ArgumentParser(description="Empaqueta el modelo por defecto para reusarlo fuera del repositorio")
    ap.add_argument("--verificar", action="store_true", help="repite las 42 capturas de prueba con el paquete")
    a = ap.parse_args(argv)
    exportar()
    if a.verificar:
        verificar(os.environ["DRFFR2_DATA"])


if __name__ == "__main__":
    main()
