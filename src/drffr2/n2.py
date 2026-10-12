"""N2: CNN 2D diminuta sobre el espectrograma por bloques del corte de 1 ms completo.

Misma información que usan los autores (tiempo y frecuencia de 1 ms) con una fracción del costo: cuatro bloques
Conv2D 3x3 con paso 2 (8, 16, 32 y 64 canales), promedio global y una capa densa. Para el estado de vuelo se conserva
el nivel absoluto (estandarización global); para el modelo de dron se puede restar la media de cada corte.
La época se elige con la validación y la prueba se mira una sola vez.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

from drffr2 import n0
from drffr2.config import cargar_config, dir_cache
from drffr2.n1 import PARTICIONES, _debe_parar, consolidar_ventanas, metricas


def _bloque(entrada, salida):
    return nn.Sequential(nn.Conv2d(entrada, salida, 3, 2, 1), nn.BatchNorm2d(salida), nn.ReLU(inplace=True))


class CNN2DDiminuta(nn.Module):
    def __init__(self, n_clases, ancho=8, dropout=0.2):
        super().__init__()
        c = [ancho, 2 * ancho, 4 * ancho, 8 * ancho]
        self.conv = nn.Sequential(_bloque(1, c[0]), _bloque(c[0], c[1]), _bloque(c[1], c[2]), _bloque(c[2], c[3]),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.cabeza = nn.Sequential(nn.Dropout(dropout), nn.Linear(c[3], n_clases))

    def forward(self, x):
        return self.cabeza(self.conv(x))


def _lote(X, idx, mu, sd, por_corte):
    idx = np.sort(idx)
    x = torch.from_numpy(X[idx].astype(np.float32))
    x = x - x.mean(dim=(1, 2), keepdim=True) if por_corte else x - mu
    return idx, (x / sd).unsqueeze(1)


@torch.no_grad()
def predecir(modelo, X, mu, sd, por_corte, lote=512):
    modelo.eval()
    return np.concatenate([modelo(_lote(X, np.arange(i, min(i + lote, len(X))), mu, sd, por_corte)[1]).numpy()
                           for i in range(0, len(X), lote)])


COLUMNA = {"estado": "estado", "modelo": "modelo", "deteccion": "clase"}


def correr(dir_espectro, tarea, dir_reportes, dir_rapida, epocas=30, lote=128, lr=1e-3, semilla=42, hilos=8,
           ancho=8, paciencia=4, por_corte=None, pesos_balanceados=None, permutar_grupos=None,
           permutar_cortes=None, ruta_manifiesto=None, etiqueta_salida=""):
    """Entrena N2. `ruta_manifiesto` permite usar otro manifiesto sobre los mismos .npy (pliegues) y
    `etiqueta_salida` se agrega al nombre del modelo, de las probabilidades y del reporte. Las filas del manifiesto
    deben estar agrupadas por archivo, porque las ventanas se consolidan en ese orden."""
    torch.set_num_threads(hilos)
    torch.manual_seed(semilla)
    dir_espectro, dir_reportes = Path(dir_espectro), Path(dir_reportes)
    manifiesto = pd.read_csv(ruta_manifiesto or dir_espectro / "manifiesto_cortes.csv")
    if not manifiesto["archivo"].ne(manifiesto["archivo"].shift()).cumsum().groupby(manifiesto["archivo"]).nunique().eq(1).all():
        raise ValueError("las filas del manifiesto deben estar agrupadas por archivo")
    etiqueta = manifiesto[COLUMNA[tarea]]
    clases = sorted(etiqueta.unique(), key=(lambda s: int(s[1:])) if tarea == "estado" else str)
    y = etiqueta.map({c: i for i, c in enumerate(clases)}).to_numpy()
    particion = manifiesto["particion"].to_numpy()
    por_corte = (tarea != "estado") if por_corte is None else por_corte    # el estado usa el nivel absoluto
    pesos_balanceados = (tarea == "deteccion") if pesos_balanceados is None else pesos_balanceados
    destinos = consolidar_ventanas(dir_espectro, manifiesto, dir_rapida)
    datos = {p: {"X": np.load(destinos[p], mmap_mode="r"), "y": y[particion == p]} for p in PARTICIONES}
    ent = datos["entrenamiento"]
    sufijo = etiqueta_salida
    if permutar_grupos is not None:    # prueba de atajos: etiquetas reasignadas por grabación solo en entrenamiento
        if tarea != "deteccion":
            raise ValueError("la permutación por grabación solo está definida para la detección")
        unidades = manifiesto.loc[particion == "entrenamiento", "unidad"].to_numpy()
        con_dron = sorted(set(unidades[ent["y"] == clases.index("dron")]))
        elegida = con_dron[np.random.default_rng(permutar_grupos).integers(len(con_dron))]
        ent["y"] = np.where(unidades == elegida, clases.index("no_dron"), clases.index("dron"))
        sufijo += f"_perm{permutar_grupos}"
        print(f"PERMUTACIÓN: la unidad {elegida} pasa a 'no_dron' y el ambiente real a 'dron'", flush=True)
    if permutar_cortes is not None:    # control de la evaluación: etiquetas barajadas corte por corte (AUC esperado 0,5)
        ent["y"] = np.random.default_rng(permutar_cortes).permutation(ent["y"])
        sufijo += f"_permcortes{permutar_cortes}"
        print("PERMUTACIÓN POR CORTE: etiquetas de entrenamiento barajadas", flush=True)
    n_muestra = min(2000, len(ent["y"]))
    muestra = ent["X"][np.sort(np.random.default_rng(semilla).choice(len(ent["y"]), n_muestra, replace=False))].astype(
        np.float32)
    if por_corte:
        muestra = muestra - muestra.mean(axis=(1, 2), keepdims=True)
    mu, sd = float(muestra.mean()), float(muestra.std())
    modelo = CNN2DDiminuta(len(clases), ancho)
    n_parametros = sum(p.numel() for p in modelo.parameters())
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-4)
    programador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=epocas)
    pesos = None
    if pesos_balanceados:    # clases desbalanceadas (en detección hay muchos más cortes con dron que sin dron)
        conteo = np.bincount(ent["y"], minlength=len(clases))
        pesos = torch.tensor(len(ent["y"]) / (len(clases) * np.maximum(conteo, 1)), dtype=torch.float32)
    perdida = nn.CrossEntropyLoss(weight=pesos)
    carpeta_modelos = dir_espectro / "modelos"
    carpeta_modelos.mkdir(exist_ok=True)
    mejor_pt = carpeta_modelos / f"n2_{tarea}_ancho{ancho}{sufijo}.pt"
    print(f"N2 {tarea}: {len(clases)} clases, {n_parametros} parámetros, entrada 1 x {ent['X'].shape[1]} x "
          f"{ent['X'].shape[2]}, normalización {'por corte' if por_corte else 'global'}", flush=True)
    historia, mejor_f1 = [], -1.0
    for epoca in range(epocas):
        if _debe_parar(historia, paciencia):
            print(f"Parada temprana: {paciencia} épocas sin mejorar la validación", flush=True)
            break
        t0 = time.perf_counter()
        modelo.train()
        orden = np.random.default_rng(semilla + epoca).permutation(len(ent["y"]))
        suma = 0.0
        for i in range(0, len(orden), lote):
            idx, x = _lote(ent["X"], orden[i:i + lote], mu, sd, por_corte)
            optimizador.zero_grad()
            l = perdida(modelo(x), torch.from_numpy(ent["y"][idx]))
            l.backward()
            optimizador.step()
            suma += float(l.detach()) * len(idx)
        programador.step()
        v = datos["validacion"]
        m_val = metricas(predecir(modelo, v["X"], mu, sd, por_corte), v["y"], clases)
        historia.append({"epoca": epoca + 1, "perdida": suma / len(orden), "val_accuracy": m_val["accuracy"],
                         "val_f1": m_val["f1_macro"], "segundos": time.perf_counter() - t0})
        if m_val["f1_macro"] > mejor_f1:
            mejor_f1 = m_val["f1_macro"]
            torch.save(modelo.state_dict(), mejor_pt)
        print(f"época {epoca + 1}/{epocas} | pérdida {historia[-1]['perdida']:.4f} | validación: accuracy "
              f"{m_val['accuracy']:.4f}, F1 {m_val['f1_macro']:.4f} | {historia[-1]['segundos']:.0f} s", flush=True)
    modelo.load_state_dict(torch.load(mejor_pt))
    v, pr = datos["validacion"], datos["prueba"]
    m_val = metricas(predecir(modelo, v["X"], mu, sd, por_corte), v["y"], clases)
    logits_val = predecir(modelo, v["X"], mu, sd, por_corte)
    logits = predecir(modelo, pr["X"], mu, sd, por_corte)
    m_pru = metricas(logits, pr["y"], clases)
    for nombre_p, lg in (("validacion", logits_val), ("prueba", logits)):    # para la evaluación de detección
        np.save(carpeta_modelos / f"n2_{tarea}_ancho{ancho}{sufijo}_proba_{nombre_p}.npy",
                torch.softmax(torch.from_numpy(lg), dim=1).numpy().astype(np.float32))
    print(f"Mejor época por validación (F1 {m_val['f1_macro']:.4f}).\nPRUEBA ({len(pr['y'])} cortes): accuracy "
          f"{m_pru['accuracy']:.4f}, F1 macro {m_pru['f1_macro']:.4f}, recall mínimo {m_pru['recall_minimo']:.4f}",
          flush=True)
    dir_reportes.mkdir(parents=True, exist_ok=True)
    nombre = f"n2_{tarea}_ancho{ancho}{sufijo}"
    (dir_reportes / f"{nombre}.json").write_text(json.dumps(
        {"tarea": tarea, "clases": clases, "parametros": n_parametros, "ancho": ancho, "normalizacion_por_corte":
         por_corte, "pesos_balanceados": bool(pesos_balanceados), "mu": mu, "sd": sd, "epocas_entrenadas": len(historia), "paciencia": paciencia, "lote": lote,
         "lr": lr, "semilla": semilla, "segundos_entrenamiento": sum(h["segundos"] for h in historia),
         "historia": historia, "validacion": m_val, "prueba": m_pru}, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(confusion_matrix(pr["y"], logits.argmax(1), normalize="true"), index=clases, columns=clases).round(
        4).to_csv(dir_reportes / f"{nombre}_matriz_confusion.csv")
    return m_val, m_pru


def main(argv=None):
    ap = argparse.ArgumentParser(description="Entrena y evalúa N2 (CNN 2D diminuta sobre el espectrograma de 1 ms)")
    ap.add_argument("--tarea", choices=["estado", "modelo", "deteccion"], default="estado")
    ap.add_argument("--config", default="configs/protocolo_A.yaml")
    ap.add_argument("--reportes", default=None)
    ap.add_argument("--dir-rapida", required=True, help="carpeta en un disco rápido para los espectrogramas consolidados")
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--ancho", type=int, default=8)
    ap.add_argument("--paciencia", type=int, default=4)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--permutar-grupos", type=int, default=None, help="semilla de la prueba de atajos (detección)")
    ap.add_argument("--permutar-cortes", type=int, default=None, help="semilla del control con etiquetas barajadas")
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    sub = cfg["espectrograma"]["subcarpeta"]
    correr(dir_cache() / sub, a.tarea, a.reportes or f"reports/{sub}", a.dir_rapida, epocas=a.epocas,
           semilla=cfg["semilla"], hilos=a.hilos, ancho=a.ancho, paciencia=a.paciencia,
           permutar_grupos=a.permutar_grupos, permutar_cortes=a.permutar_cortes)


if __name__ == "__main__":
    main()
