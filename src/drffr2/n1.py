"""N1: CNN 1D sobre I/Q crudo (sin STFT), para estado de vuelo (paridad con los autores) o modelo de dron.

Arquitectura de la propuesta Green AI: tres bloques Conv1D (stride 2) + BatchNorm + ReLU + MaxPool, y una capa densa.
Los datos se leen de archivos consolidados en un disco rápido con `np.load(mmap_mode="r")`, para no ocupar la RAM.
La época se elige con la validación y la prueba se mira una sola vez, con los pesos de esa época.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from drffr2 import n0
from drffr2.config import cargar_config, dir_cache

try:    # opcional: si está instalado, registra la energía estimada del entrenamiento
    from codecarbon import OfflineEmissionsTracker as EmissionsTracker
except ImportError:    # pragma: no cover
    EmissionsTracker = None

PARTICIONES = ("entrenamiento", "validacion", "prueba")


def _bloque(entrada, salida, nucleo):
    return nn.Sequential(nn.Conv1d(entrada, salida, nucleo, 2), nn.BatchNorm1d(salida), nn.ReLU(inplace=True),
                         nn.MaxPool1d(2))


class CNN1D(nn.Module):
    def __init__(self, n_clases, longitud=16384, con_potencia=False, dropout=0.2):
        super().__init__()
        self.conv = nn.Sequential(_bloque(2, 16, 11), _bloque(16, 32, 7), _bloque(32, 64, 5), nn.Flatten())
        self.eval()
        with torch.no_grad():
            dim = self.conv(torch.zeros(1, 2, longitud)).shape[1]
        self.train()
        self.con_potencia = con_potencia
        self.cabeza = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim + int(con_potencia), n_clases))

    def forward(self, x, potencia=None):
        h = self.conv(x)
        if self.con_potencia:
            h = torch.cat([h, potencia.unsqueeze(1)], dim=1)
        return self.cabeza(h)


def _debe_parar(historia, paciencia):
    """Parada temprana: la mejor época por F1 de validación quedó `paciencia` épocas atrás o más."""
    if not paciencia or not historia:
        return False
    mejor = max(range(len(historia)), key=lambda i: historia[i]["val_f1"])
    return len(historia) - 1 - mejor >= paciencia


def consolidar_ventanas(dir_protocolo, manifiesto, dir_rapida):
    """Une los .npy por captura en un archivo por partición (float16) dentro de `dir_rapida`; no repite si ya existe."""
    dir_rapida = Path(dir_rapida)
    dir_rapida.mkdir(parents=True, exist_ok=True)
    destinos = {p: dir_rapida / f"ventanas_{p}.npy" for p in PARTICIONES}
    if all(d.exists() for d in destinos.values()):
        return destinos
    archivos = list(manifiesto["archivo"].drop_duplicates())
    forma = np.load(Path(dir_protocolo) / f"{Path(archivos[0]).stem}.npy", mmap_mode="r").shape
    salida = {}
    for p in PARTICIONES:
        n = int((manifiesto["particion"] == p).sum())
        salida[p] = np.lib.format.open_memmap(dir_rapida / f"ventanas_{p}.tmp.npy", mode="w+", dtype=np.float16,
                                              shape=(n, forma[1], forma[2]))
    cursor = dict.fromkeys(PARTICIONES, 0)
    for archivo, g in manifiesto.groupby("archivo", sort=False):
        v = np.load(Path(dir_protocolo) / f"{Path(archivo).stem}.npy")
        part = g["particion"].to_numpy()
        for p in PARTICIONES:
            sel = part == p
            k = int(sel.sum())
            salida[p][cursor[p]:cursor[p] + k] = v[sel]
            cursor[p] += k
    for p in PARTICIONES:
        salida[p].flush()
        del salida[p]
        (dir_rapida / f"ventanas_{p}.tmp.npy").replace(destinos[p])
    return destinos


def _lote(X, idx, potencia, dispositivo="cpu"):
    idx = np.sort(idx)
    x = torch.from_numpy(X[idx].astype(np.float32))
    x = x / x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)    # potencia unitaria por ventana
    p = None if potencia is None else torch.from_numpy(potencia[idx].astype(np.float32))
    return idx, x, p


@torch.no_grad()
def predecir(modelo, X, potencia, lote=512):
    modelo.eval()
    salida = []
    for i in range(0, len(X), lote):
        _, x, p = _lote(X, np.arange(i, min(i + lote, len(X))), potencia)
        salida.append(modelo(x, p).numpy())
    return np.concatenate(salida)


def metricas(logits, y, clases):
    pred = logits.argmax(1)
    recall = recall_score(y, pred, average=None, labels=range(len(clases)), zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "f1_macro": float(f1_score(y, pred, average="macro")),
            "recall_medio": float(recall.mean()), "recall_minimo": float(recall.min()),
            "recall_por_clase": {c: float(r) for c, r in zip(clases, recall)}}


def correr(dir_protocolo, tarea, dir_reportes, dir_rapida, epocas=20, lote=128, lr=1e-3, semilla=42, hilos=8,
           max_ventanas=None, reanudar=True, paciencia=None):
    torch.set_num_threads(hilos)
    torch.manual_seed(semilla)
    dir_protocolo, dir_reportes = Path(dir_protocolo), Path(dir_reportes)
    X_r, y, particion, clases, columnas = n0.cargar_tarea(dir_protocolo, tarea)
    manifiesto = pd.read_csv(dir_protocolo / "manifiesto_cortes.csv")
    con_potencia = tarea == "estado"
    potencia = X_r[:, -1].astype(np.float32) if con_potencia else None
    destinos = consolidar_ventanas(dir_protocolo, manifiesto, dir_rapida)
    datos = {}
    for p in PARTICIONES:
        m = particion == p
        datos[p] = {"X": np.load(destinos[p], mmap_mode="r"), "y": y[m], "p": None if potencia is None else potencia[m]}
    if con_potencia:    # estandarización con la media y desviación del entrenamiento
        mu, sd = datos["entrenamiento"]["p"].mean(), datos["entrenamiento"]["p"].std()
        for p in PARTICIONES:
            datos[p]["p"] = (datos[p]["p"] - mu) / sd
    ent = datos["entrenamiento"]
    n_ent = len(ent["y"]) if max_ventanas is None else min(max_ventanas, len(ent["y"]))
    longitud = ent["X"].shape[2]
    modelo = CNN1D(len(clases), longitud, con_potencia)
    n_parametros = sum(p.numel() for p in modelo.parameters())
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-4)
    programador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=epocas)
    perdida = nn.CrossEntropyLoss()
    carpeta_modelos = dir_protocolo / "modelos"
    carpeta_modelos.mkdir(exist_ok=True)
    ultimo, mejor_pt = carpeta_modelos / f"n1_{tarea}_ultimo.pt", carpeta_modelos / f"n1_{tarea}.pt"
    historia, mejor_f1, epoca0 = [], -1.0, 0
    if reanudar and ultimo.exists():
        e = torch.load(ultimo, weights_only=False)
        modelo.load_state_dict(e["modelo"]); optimizador.load_state_dict(e["optimizador"])
        programador.load_state_dict(e["programador"]); historia, mejor_f1, epoca0 = e["historia"], e["mejor_f1"], e["epoca"]
        print(f"Reanudo desde la época {epoca0}", flush=True)
    print(f"Tarea {tarea}: {len(clases)} clases, {n_parametros} parámetros, entrada 2 x {longitud}, entrenamiento "
          f"{n_ent}, validación {len(datos['validacion']['y'])}, prueba {len(datos['prueba']['y'])}", flush=True)
    rastreador = None
    dir_reportes.mkdir(parents=True, exist_ok=True)
    if EmissionsTracker is not None and epoca0 == 0:    # si se reanuda, la energía previa no se conoce
        rastreador = EmissionsTracker(project_name=f"n1_{tarea}", output_dir=str(dir_reportes), log_level="error",
                                      save_to_file=False, country_iso_code="COL", measure_power_secs=30)
        rastreador.start()
    t_inicio = time.perf_counter()
    for epoca in range(epoca0, epocas):
        if _debe_parar(historia, paciencia):
            print(f"Parada temprana: la mejor época fue la {max(range(len(historia)), key=lambda i: historia[i]['val_f1']) + 1} "
                  f"y pasaron {paciencia} épocas sin mejorar", flush=True)
            break
        t0 = time.perf_counter()
        modelo.train()
        orden = np.random.default_rng(semilla + epoca).permutation(n_ent)
        suma = 0.0
        for i in range(0, n_ent, lote):
            idx, x, p = _lote(ent["X"], orden[i:i + lote], ent["p"])
            optimizador.zero_grad()
            l = perdida(modelo(x, p), torch.from_numpy(ent["y"][idx]))
            l.backward()
            optimizador.step()
            suma += float(l.detach()) * len(idx)
        programador.step()
        v = datos["validacion"]
        m_val = metricas(predecir(modelo, v["X"], v["p"]), v["y"], clases)
        historia.append({"epoca": epoca + 1, "perdida": suma / n_ent, "val_accuracy": m_val["accuracy"],
                         "val_f1": m_val["f1_macro"], "segundos": time.perf_counter() - t0})
        if m_val["f1_macro"] > mejor_f1:
            mejor_f1 = m_val["f1_macro"]
            torch.save(modelo.state_dict(), mejor_pt)
        torch.save({"modelo": modelo.state_dict(), "optimizador": optimizador.state_dict(),
                    "programador": programador.state_dict(), "historia": historia, "mejor_f1": mejor_f1,
                    "epoca": epoca + 1}, ultimo)
        print(f"época {epoca + 1}/{epocas} | pérdida {historia[-1]['perdida']:.4f} | validación: accuracy "
              f"{m_val['accuracy']:.4f}, F1 {m_val['f1_macro']:.4f} | {historia[-1]['segundos']:.0f} s", flush=True)
    energia_kwh = None
    if rastreador is not None:
        try:    # la energía es un dato extra: un fallo del rastreador no debe perder el entrenamiento
            rastreador.stop()
            energia_kwh = float(rastreador.final_emissions_data.energy_consumed)
        except Exception as error:    # pragma: no cover
            print(f"Aviso: no se pudo registrar la energía estimada ({error})", flush=True)
    modelo.load_state_dict(torch.load(mejor_pt))
    v, pr = datos["validacion"], datos["prueba"]
    m_val = metricas(predecir(modelo, v["X"], v["p"]), v["y"], clases)
    logits = predecir(modelo, pr["X"], pr["p"])
    m_pru = metricas(logits, pr["y"], clases)
    print(f"Mejor época por validación (F1 {m_val['f1_macro']:.4f}).\nPRUEBA ({len(pr['y'])} ventanas): accuracy "
          f"{m_pru['accuracy']:.4f}, F1 macro {m_pru['f1_macro']:.4f}, recall medio {m_pru['recall_medio']:.4f}, "
          f"recall mínimo {m_pru['recall_minimo']:.4f}", flush=True)
    dir_reportes.mkdir(parents=True, exist_ok=True)
    (dir_reportes / f"n1_{tarea}.json").write_text(json.dumps(
        {"tarea": tarea, "clases": clases, "parametros": n_parametros, "epocas": epocas, "lote": lote, "lr": lr,
         "semilla": semilla, "epocas_entrenadas": len(historia), "paciencia": paciencia,
         "segundos_entrenamiento": sum(h["segundos"] for h in historia),
         "energia_estimada_kwh": energia_kwh, "historia": historia, "validacion": m_val, "prueba": m_pru},
        indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(confusion_matrix(pr["y"], logits.argmax(1), normalize="true"), index=clases, columns=clases).round(
        4).to_csv(dir_reportes / f"n1_{tarea}_matriz_confusion.csv")
    return m_val, m_pru


def main(argv=None):
    ap = argparse.ArgumentParser(description="Entrena y evalúa la CNN 1D (N1) sobre la caché del protocolo A")
    ap.add_argument("--tarea", choices=["estado", "modelo"], default="estado")
    ap.add_argument("--config", default="configs/protocolo_A.yaml")
    ap.add_argument("--reportes", default=None, help="por defecto reports/<subcarpeta de la caché>")
    ap.add_argument("--dir-rapida", default=None, help="carpeta en un disco rápido para las ventanas consolidadas")
    ap.add_argument("--epocas", type=int, default=20)
    ap.add_argument("--lote", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--max-ventanas", type=int, default=None)
    ap.add_argument("--paciencia", type=int, default=3, help="épocas sin mejorar la validación antes de parar")
    ap.add_argument("--no-reanudar", action="store_true")
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    base = dir_cache() / cfg["cache"]["subcarpeta"]
    correr(base, a.tarea, a.reportes or f"reports/{cfg['cache']['subcarpeta']}", a.dir_rapida or base / "consolidado", epocas=a.epocas, lote=a.lote, lr=a.lr,
           semilla=cfg["semilla"], hilos=a.hilos, max_ventanas=a.max_ventanas, reanudar=not a.no_reanudar, paciencia=a.paciencia)


if __name__ == "__main__":
    main()
