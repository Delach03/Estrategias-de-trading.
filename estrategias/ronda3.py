"""Ronda 3 (2-nov): réplica en otras monedas con los parámetros CONGELADOS que eligió BTC.

    python -X utf8 -B -m estrategias.ronda3

No elige nada: si una ventaja de BTC es real y no suerte, tiene que aparecer en monedas que no
participaron de la elección. Monedas del top de enero-2020 que siguen en Binance USDT-M (elegidas
por su situación de ENTONCES, no por cómo les fue después). Reserva recortada igual que en F1.
Cada corrida se registra como `<estrategia>@<moneda>`, tramo `replica_<tramo>`.
"""
from __future__ import annotations

import io
import json
import math
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import catalogo as cat, datos, metricas, registro
from .f1 import RESERVA, SALIDA, WF
from .motor import simular

MONEDAS = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "LTCUSDT", "BCHUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT"]
MS = {"1h": 3_600_000, "4h": 14_400_000}


def _cortar(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.index < RESERVA].reset_index(drop=True)


def main() -> int:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    casos = {
        "S1": ("4h", lambda f: cat.s1_donchian, {"n": 55, "k": 3.5, "lado": "largo"}),
        "S1+S5": ("4h", lambda f: cat.con_filtro_funding(cat.s1_donchian, f, MS["4h"]), {"n": 55, "k": 3.5, "lado": "largo"}),
        "S6": ("1h", lambda f: cat.s6_compresion, {"rango": 24, "pct": 0.2, "k": 3.0, "lado": "largo"}),
    }
    filas = []
    for sym in MONEDAS:
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < int(RESERVA.timestamp() * 1000)].reset_index(drop=True)
        d1 = _cortar(datos.cargar("1d", sym))
        for nombre, (tf, hacer, params) in casos.items():
            fn = hacer(fund)
            df = _cortar(datos.cargar(tf, sym))
            t = pd.to_datetime(df["t"], unit="ms", utc=True)
            wf_i = int((t < WF).sum())
            for tramo, base, desde_i, filtro in (
                ("entrenamiento", df.iloc[:wf_i].reset_index(drop=True), 0, lambda s: True),
                ("walkforward", df, wf_i, lambda s: s.i >= wf_i),
            ):
                sen = [s for s in fn(base, **params) if filtro(s)]
                ops = simular(base, sen, fund)
                r = metricas.resumen(ops, d1)
                registro.registrar(f"{nombre}@{sym[:-4]}", params, f"replica_{tramo}", "", "", 0.0001, r, "ronda3")
                if r["n"] < 5:
                    continue
                nl = metricas.nulo_largo(base, ops, desde_i, repeticiones=500)
                filas.append({"moneda": sym[:-4], "estrategia": nombre, "tramo": tramo, "n": r["n"],
                              "real": nl["real"], "nulo": nl["nulo_media"], "exceso": nl["real"] - nl["nulo_media"],
                              "p": nl["p_valor"], "pf": r["pf"]})
                print(f"{sym[:-4]:>5} {nombre:<6} {tramo:<13} n={r['n']:>4} real={nl['real']:+.3%} "
                      f"azar={nl['nulo_media']:+.3%} exceso={nl['real'] - nl['nulo_media']:+.3%} p={nl['p_valor']:.2f}",
                      flush=True)

    res = pd.DataFrame(filas)
    print("\n=== Resumen por estrategia y tramo (8 monedas) ===")
    resumen = {}
    for (e, tr), g in res.groupby(["estrategia", "tramo"]):
        pos = int((g["exceso"] > 0).sum())
        # prueba de signo: ¿cuántas monedas le ganan al azar? Bajo H0, Binomial(m, 0.5)
        m = len(g)
        p_signo = sum(math.comb(m, j) for j in range(pos, m + 1)) / 2 ** m
        # combinación de Fisher de los p por moneda (independencia aproximada: las monedas co-mueven)
        chi = -2 * np.log(np.clip(g["p"].to_numpy(), 1e-3, 1)).sum()
        resumen[f"{e}|{tr}"] = {"monedas": m, "le_ganan_al_azar": pos, "p_signo": p_signo,
                                "exceso_medio": float(g["exceso"].mean()), "n_total": int(g["n"].sum()),
                                "fisher_chi2": float(chi), "fisher_gl": 2 * m}
        print(f"  {e:<6} {tr:<13} {pos}/{m} monedas sobre el azar  p_signo={p_signo:.3f}  "
              f"exceso medio={g['exceso'].mean():+.3%}  n total={int(g['n'].sum())}")
    SALIDA.mkdir(exist_ok=True)
    f = SALIDA / f"ronda3_{datetime.now():%Y-%m-%d_%H%M}.json"
    f.write_text(json.dumps({"generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "filas": filas, "resumen": resumen}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n→ {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
