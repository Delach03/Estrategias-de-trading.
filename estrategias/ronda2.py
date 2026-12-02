"""Ronda 2 (2-nov): modelo nulo para lo que pasó F1 a medias, y dos estrategias nuevas (S6, S7).

    python -X utf8 -B -m estrategias.ronda2

Mismo protocolo que `f1.py` (elección en entrenamiento, juicio en walk-forward, reserva recortada).
El modelo nulo responde una sola pregunta: ¿S1 en largo gana por saber cuándo comprar, o porque BTC
subió de 7k a 107k entre 2020 y 2025?
"""
from __future__ import annotations

import io
import json
import sys
from datetime import datetime, timezone

import pandas as pd

from . import catalogo as cat, metricas
from .f1 import SALIDA, WF, cargar_sin_reserva, evaluar, funding_sin_reserva, grilla
from .motor import simular


def nulo(nombre: str, fn, tf: str, params: dict, funding, informe: dict) -> None:
    df = cargar_sin_reserva(tf)
    t = pd.to_datetime(df["t"], unit="ms", utc=True)
    wf_i = int((t < WF).sum())
    for tramo, base, sen_filtro in (
        ("entrenamiento", df.iloc[:wf_i].reset_index(drop=True), lambda s: True),
        ("walkforward", df, lambda s: s.i >= wf_i),
    ):
        sen = [s for s in fn(base, **params) if sen_filtro(s)]
        ops = simular(base, sen, funding)
        largos = ops[ops["dir"] > 0]
        if len(largos) < 10:
            continue
        r = metricas.nulo_largo(base, largos, 0 if tramo == "entrenamiento" else wf_i)
        r["n_largos"] = len(largos)
        r["exposicion"] = float((largos["i_salida"] - largos["i_entrada"] + 1).sum()
                                / (len(base) - (0 if tramo == "entrenamiento" else wf_i)))
        informe.setdefault("nulo", {}).setdefault(nombre, {})[tramo] = r
        print(f"  NULO {nombre} {tramo}: real {r['real']:+.3%} vs azar {r['nulo_media']:+.3%} "
              f"(p95 {r['nulo_p95']:+.3%})  p={r['p_valor']:.3f}  n={len(largos)}  "
              f"en mercado {r['exposicion']:.0%} del tiempo", flush=True)


def main() -> int:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    funding = funding_sin_reserva()
    d1 = cargar_sin_reserva("1d")
    informe: dict = {"generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    H4, H1 = 14_400_000, 3_600_000

    print("\n=== Modelo nulo sobre las elegidas de F1 ===")
    s1 = {"n": 55, "k": 3.5, "lado": "largo"}
    nulo("S1", cat.s1_donchian, "4h", s1, funding, informe)
    nulo("S1+S5", cat.con_filtro_funding(cat.s1_donchian, funding, H4), "4h", s1, funding, informe)

    evaluar("S6", cat.s6_compresion, "1h", grilla(rango=[24, 48], pct=[0.2], k=[3.0], lado=["ambos", "largo"]),
            ["rango", "k"], n_min=100, c7=False, funding=funding, d1=d1, informe=informe)
    evaluar("S7", cat.s7_tsmom, "1d", grilla(mirada=[7, 28], tenencia=[7], sl_atr=[4.0], lado=["largo", "ambos"]),
            ["mirada", "tenencia"], n_min=50, c7=False, funding=funding, d1=d1, informe=informe)

    for nombre, fn, tf in (("S6", cat.s6_compresion, "1h"), ("S7", cat.s7_tsmom, "1d")):
        el = informe.get(nombre, {}).get("elegida")
        if el and el.get("lado") == "largo":
            nulo(nombre, fn, tf, el, funding, informe)

    SALIDA.mkdir(exist_ok=True)
    f = SALIDA / f"ronda2_{datetime.now():%Y-%m-%d_%H%M}.json"
    f.write_text(json.dumps(informe, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    print(f"\n→ {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
