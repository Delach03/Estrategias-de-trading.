"""F1 — backtest del catálogo en entrenamiento y walk-forward (spec §6.3 y §9).

    python -X utf8 -B -m estrategias.f1              # corre todo y escribe resultados/f1_<fecha>.json

Protocolo:
1. Cada variante pasa primero por `verificar_sin_lookahead`; si falla, no se simula.
2. Se corre en ENTRENAMIENTO (2020-01 → 2023-12) y se elige UNA variante por estrategia, la de mayor
   Sharpe por operación en entrenamiento. El walk-forward no participa de la elección.
3. La elegida se juzga en WALK-FORWARD (2024-01 → 2025-06) con C1–C7. Sus vecinos a ±20% (C5) y el
   deslizamiento alto (C6) también se corren en walk-forward, y también se registran.
4. **La reserva (2025-07 en adelante) se recorta al cargar y no llega a ningún cálculo.**
"""
from __future__ import annotations

import io
import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import catalogo as cat, datos, metricas, registro
from .motor import simular, verificar_sin_lookahead

RESERVA = pd.Timestamp("2025-07-01", tz="UTC")
WF = pd.Timestamp("2024-01-01", tz="UTC")
SALIDA = Path(__file__).resolve().parent / "resultados"


def cargar_sin_reserva(tf: str) -> pd.DataFrame:
    df = datos.cargar(tf)
    df = df[df.index < RESERVA].reset_index(drop=True)
    assert pd.to_datetime(df["t"].iloc[-1], unit="ms", utc=True) < RESERVA
    return df


def funding_sin_reserva() -> pd.DataFrame:
    f = datos.cargar_funding()
    return f[f["t"] < int(RESERVA.timestamp() * 1000)].reset_index(drop=True)


def correr(nombre, fn, df, params, tramo, funding, d1, desliz=0.0001, nota=""):
    """Simula un tramo y lo registra. Devuelve (resumen, operaciones)."""
    t = pd.to_datetime(df["t"], unit="ms", utc=True)
    if tramo == "entrenamiento":
        sub = df[t < WF].reset_index(drop=True)
        sen = fn(sub, **params)
        base = sub
    else:
        sen = [s for s in fn(df, **params) if t.iloc[s.i] >= WF]   # calentamiento con datos previos
        base = df
    ops = simular(base, sen, funding, desliz=desliz)
    r = metricas.resumen(ops, d1)
    desde, hasta = ("2020-01", "2023-12") if tramo == "entrenamiento" else ("2024-01", "2025-06")
    registro.registrar(nombre, params, tramo, desde, hasta, desliz, r, nota)
    return r, ops


def vecinos(params: dict, perillas: list[str]) -> list[dict]:
    out = []
    for p in perillas:
        v = params[p]
        for f in (0.8, 1.2):
            nv = type(v)(round(v * f)) if isinstance(v, int) else round(v * f, 6)
            if nv != v and nv > 0:
                out.append({**params, p: nv})
    return out


def evaluar(nombre, fn, tf, grilla: list[dict], perillas: list[str], n_min: int, c7: bool,
            funding, d1, informe: dict):
    df = cargar_sin_reserva(tf)
    print(f"\n=== {nombre} ({tf}, {len(grilla)} variantes) ===", flush=True)
    filas = []
    for p in grilla:
        prob = verificar_sin_lookahead(lambda x: fn(x, **p), df.iloc[: len(df) // 2], cortes_al_azar=10)
        if prob:
            print(f"  LOOKAHEAD {p}: {prob[:2]}")
            registro.registrar(nombre, p, "lookahead", "-", "-", 0, {"n": 0}, "descartada por lookahead")
            continue
        r, _ = correr(nombre, fn, df, p, "entrenamiento", funding, d1)
        filas.append((p, r))
        print(f"  ent {json.dumps(p)}: n={r['n']} E={r.get('expectativa', 0):+.4%} "
              f"PF={r.get('pf', float('nan')):.2f} SR={r.get('sr', float('nan')):+.3f}", flush=True)
    validas = [x for x in filas if x[1]["n"] >= 30 and math.isfinite(x[1].get("sr", float("nan")))]
    if not validas:
        informe[nombre] = {"veredicto": "sin variantes con n>=30 en entrenamiento"}
        return
    elegida, r_ent = max(validas, key=lambda x: x[1]["sr"])
    r_wf, ops_wf = correr(nombre, fn, df, elegida, "walkforward", funding, d1, nota="elegida")
    vec = []
    for v in vecinos(elegida, perillas):
        rv, _ = correr(nombre, fn, df, v, "walkforward", funding, d1, nota="vecino C5")
        vec.append({"params": v, "n": rv["n"], "expectativa": rv.get("expectativa")})
    r_desl, _ = correr(nombre, fn, df, elegida, "walkforward", funding, d1, desliz=0.0003, nota="C6")
    dsr = registro.dsr_con_registro(nombre, r_wf, tramo="walkforward") if r_wf["n"] > 2 else float("nan")
    c = metricas.criterios(
        r_wf, n_min=n_min, dsr_valor=dsr,
        vecinos_ok=all((x["expectativa"] or -1) > 0 for x in vec) if vec else None,
        expectativa_desliz_alto=r_desl.get("expectativa"), c7_obligatorio=c7)
    print(f"  ELEGIDA {json.dumps(elegida)}")
    print(f"  wf  n={r_wf['n']} E={r_wf.get('expectativa', 0):+.4%} PF={r_wf.get('pf', 0):.2f} "
          f"SR={r_wf.get('sr', float('nan')):+.3f} DSR={dsr:.3f} costos/bruto={r_wf.get('costos_sobre_bruto', 0):.0%}")
    print(f"  criterios: {c}")
    informe[nombre] = {"tf": tf, "elegida": elegida, "entrenamiento": r_ent, "walkforward": r_wf,
                       "dsr_walkforward": dsr, "vecinos": vec, "desliz_alto": r_desl, "criterios": c,
                       "motivos_salida_wf": ops_wf["motivo"].value_counts().to_dict() if len(ops_wf) else {},
                       "variantes_entrenamiento": [{"params": p, **{k: r.get(k) for k in ("n", "expectativa", "pf", "sr")}}
                                                   for p, r in filas]}


def grilla(**ejes) -> list[dict]:
    ks = list(ejes)
    return [dict(zip(ks, v)) for v in itertools.product(*ejes.values())]


def main() -> int:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    funding = funding_sin_reserva()
    d1 = cargar_sin_reserva("1d")
    informe: dict = {"generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "reserva_desde": str(RESERVA.date()), "walkforward_desde": str(WF.date())}

    # umbral de régimen de S3: mediana del efficiency ratio H1 en ENTRENAMIENTO (spec §5.1), no optimizado
    h1 = cargar_sin_reserva("1h")
    ent = h1[pd.to_datetime(h1["t"], unit="ms", utc=True) < WF]
    er_med = round(float(cat.efficiency_ratio(ent["c"], 80).median()), 4)
    informe["er_mediana_entrenamiento"] = er_med

    s5 = lambda fn, ms: cat.con_filtro_funding(fn, funding, ms)
    H4, H1, M15 = 14_400_000, 3_600_000, 900_000

    evaluar("S1", cat.s1_donchian, "4h", grilla(n=[20, 55], k=[2.5, 3.5], lado=["ambos", "largo"]),
            ["n", "k"], n_min=50, c7=False, funding=funding, d1=d1, informe=informe)
    evaluar("S1+S5", s5(cat.s1_donchian, H4), "4h", grilla(n=[20, 55], k=[2.5, 3.5], lado=["ambos", "largo"]),
            ["n", "k"], n_min=50, c7=False, funding=funding, d1=d1, informe=informe)
    evaluar("S2", cat.s2_media_hora, "15m", grilla(umbral=[0.0, 0.003], confirma=[False, True], sl_atr=[3.0]),
            ["sl_atr"], n_min=100, c7=True, funding=funding, d1=d1, informe=informe)
    evaluar("S3", cat.s3_bollinger, "1h", grilla(n=[20], z=[2.0, 2.5], er_max=[None, er_med]),
            ["n", "z"], n_min=100, c7=True, funding=funding, d1=d1, informe=informe)
    evaluar("S3+S5", s5(cat.s3_bollinger, H1), "1h", grilla(n=[20], z=[2.0, 2.5], er_max=[None, er_med]),
            ["n", "z"], n_min=100, c7=True, funding=funding, d1=d1, informe=informe)

    SALIDA.mkdir(exist_ok=True)
    f = SALIDA / f"f1_{datetime.now():%Y-%m-%d_%H%M}.json"
    f.write_text(json.dumps(informe, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    print(f"\n→ {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
