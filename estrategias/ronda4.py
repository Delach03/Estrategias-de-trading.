"""Ronda 4 (2-nov): la estrategia propia del operador (`operador.py`) en BTC + 7 monedas.

    python -X utf8 -B -m estrategias.ronda4

Un solo juego de parámetros, fijado antes de correr: no hay elección, así que entrenamiento y
walk-forward son dos pruebas independientes y no "ajuste + prueba". Reserva recortada al cargar.
COMBINADO = los cuatro setups juntos con una posición a la vez, que es como opera él.
"""
from __future__ import annotations

import io
import json
import math
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import datos, metricas, operador, registro
from .f1 import RESERVA, SALIDA, WF
from .ronda3 import MONEDAS


def _cortar(df):
    return df[df.index < RESERVA].reset_index(drop=True)


def main() -> int:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    filas = []
    for sym in MONEDAS:
        h1 = _cortar(datos.cargar("1h", sym))
        d1 = _cortar(datos.cargar("1d", sym))
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < int(RESERVA.timestamp() * 1000)].reset_index(drop=True)
        t = pd.to_datetime(h1["t"], unit="ms", utc=True)
        wf_i = int((t < WF).sum())
        su = operador.spring_upthrust(h1)
        todas = {
            "SPRING": [s for s in su if s.tag.startswith("SPRING")],
            "UPTHRUST": [s for s in su if s.tag.startswith("UPTHRUST")],
            "RUPTURA": operador.ruptura(h1),
            "TECHO_MAYOR": operador.techo_mayor(h1, d1),
        }
        todas["COMBINADO"] = sorted(sum(todas.values(), []), key=lambda s: s.i)
        for setup, sen in todas.items():
            for tramo, lo, hi in (("entrenamiento", 0, wf_i), ("walkforward", wf_i, len(h1))):
                sub = [s for s in sen if lo <= s.i < hi]
                base = h1.iloc[:hi].reset_index(drop=True)          # en entrenamiento no se ve 2024
                ops = operador.simular_partida(base, sub, fund)
                if ops.empty or len(ops) < 5:
                    continue
                r = metricas.resumen(ops, d1)
                registro.registrar(f"OP_{setup}@{sym[:-4]}", {"n": operador.N}, f"operador_{tramo}", "", "", 0.0001, r, "ronda4")
                nl = metricas.nulo_partido(base, ops, lo)
                fila = {"moneda": sym[:-4], "setup": setup, "tramo": tramo, "n": r["n"], "real": nl["real"],
                        "nulo": nl["nulo_media"], "exceso": nl["real"] - nl["nulo_media"], "p": nl["p_valor"],
                        "pf": r["pf"], "aciertos": r["aciertos"], "largos": float((ops["dir"] > 0).mean()),
                        "r_medio": float(ops["r"].mean()) if "r" in ops else None,
                        "costos_sobre_bruto": r["costos_sobre_bruto"]}
                filas.append(fila)
                print(f"{sym[:-4]:>5} {setup:<11} {tramo:<13} n={r['n']:>4} E={nl['real']:+.3%} azar={nl['nulo_media']:+.3%} "
                      f"exceso={fila['exceso']:+.3%} p={nl['p_valor']:.2f} PF={r['pf']:.2f} acierto={r['aciertos']:.0%}",
                      flush=True)
    res = pd.DataFrame(filas)
    print("\n=== Resumen (8 monedas) ===")
    resumen = {}
    for (s, tr), g in res.groupby(["setup", "tramo"], sort=False):
        m, pos = len(g), int((g["exceso"] > 0).sum())
        p_signo = sum(math.comb(m, j) for j in range(pos, m + 1)) / 2 ** m
        ganan = int((g["real"] > 0).sum())
        resumen[f"{s}|{tr}"] = {"monedas": m, "sobre_azar": pos, "p_signo": p_signo, "rentables": ganan,
                                "E_medio": float(g["real"].mean()), "exceso_medio": float(g["exceso"].mean()),
                                "n_total": int(g["n"].sum()), "pf_mediano": float(g["pf"].median())}
        print(f"  {s:<11} {tr:<13} rentables {ganan}/{m} · sobre el azar {pos}/{m} (p_signo={p_signo:.3f}) · "
              f"E medio {g['real'].mean():+.3%} · exceso {g['exceso'].mean():+.3%} · n={int(g['n'].sum())}")
    SALIDA.mkdir(exist_ok=True)
    f = SALIDA / f"ronda4_operador_{datetime.now():%Y-%m-%d_%H%M}.json"
    f.write_text(json.dumps({"generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "filas": filas, "resumen": resumen}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n→ {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
