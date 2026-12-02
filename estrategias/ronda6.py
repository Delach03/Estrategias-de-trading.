"""Ronda 6 (2-nov): ¿los setups del operador funcionan en los días en que la moneda "se va a mover"?

Une la ronda 4 (setups del operador, H1, 8 monedas, gestión partida) con la ronda 5 (la magnitud
relativa del día se predice). Hipótesis declarada ANTES de correr, sin perillas:

  H6. Clasificar cada operación por el día de su entrada según el puntaje A2_rango_7d_rel de la
      ronda 5 (rango medio de 7 días / rango medio de 60, hasta AYER), ordenado contra las 40 monedas.
      Tercio ALTO (percentil ≥ 2/3) vs tercio BAJO (≤ 1/3). Se espera que en el tercio alto:
        (a) el R medio sea mayor que en el bajo (prueba de permutación, todas las monedas juntas), y
        (b) el exceso sobre un nulo CONDICIONAL (entradas al azar en horas de días del mismo tercio,
            misma dirección y duraciones) sea positivo en ≥ 6 de 8 monedas (C9).

Las operaciones son exactamente las de la ronda 4 (cada setup simulado solo y COMBINADO); no se
filtran señales antes de simular, solo se etiquetan. Reserva recortada al cargar.

    python -X utf8 -B -m estrategias.ronda6
"""
from __future__ import annotations

import io
import json
import math
import sys

import numpy as np
import pandas as pd

from . import datos, operador, registro
from .f1 import RESERVA, SALIDA, WF
from .ronda3 import MONEDAS
from .ronda5 import panel, registrar_una_vez

TERCIO = 1 / 3


def puntaje_dia() -> pd.DataFrame:
    """Percentil (0–1) de cada moneda contra las 40, por día. Solo velas D1 cerradas hasta ayer."""
    p = panel()
    rng = (p["h"] - p["l"]) / p["o"]
    s = (rng.rolling(7).mean() / rng.rolling(60, min_periods=40).mean()).shift(1)
    s = s[s.notna().sum(axis=1) >= 20]
    return s.rank(axis=1, pct=True)


def nulo_condicional(df: pd.DataFrame, ops: pd.DataFrame, permitidas: np.ndarray, repeticiones: int = 500,
                     costo: float = 0.0012, semilla: int = 13) -> dict:
    """Como `metricas.nulo_partido`, pero las entradas al azar salen solo de `permitidas`
    (horas de días del mismo tercio): separa "el setup elige bien la hora" de "ese día se movió"."""
    rng = np.random.default_rng(semilla)
    o, c = df["o"].to_numpy(float), df["c"].to_numpy(float)
    d = ops["dir"].to_numpy(int)
    da = (ops["i_salida_a"] - ops["i_entrada"]).to_numpy(int)
    db = (ops["i_salida"] - ops["i_entrada"]).to_numpy(int)
    medias = np.empty(repeticiones)
    for k in range(repeticiones):
        e = rng.choice(permitidas, size=len(db))
        e = np.minimum(e, len(df) - 1 - db)
        medias[k] = np.mean(d * 0.5 * ((c[e + da] / o[e] - 1) + (c[e + db] / o[e] - 1))) - costo
    real = float(ops["neto"].mean())
    return {"real": real, "nulo_media": float(medias.mean()), "p_valor": float((medias >= real).mean())}


def permutacion(a: np.ndarray, b: np.ndarray, repeticiones: int = 5000, semilla: int = 3) -> float:
    """p de una cola de mean(a) - mean(b) > 0 barajando las etiquetas."""
    rng = np.random.default_rng(semilla)
    obs = a.mean() - b.mean()
    todo = np.concatenate([a, b])
    n = len(a)
    cuenta = 0
    for _ in range(repeticiones):
        rng.shuffle(todo)
        cuenta += todo[:n].mean() - todo[n:].mean() >= obs
    return (cuenta + 1) / (repeticiones + 1)


def main() -> int:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    pct = puntaje_dia()
    todas_ops, filas = [], []
    for sym in MONEDAS:
        mon = sym[:-4]
        h1 = datos.cargar("1h", sym)
        h1 = h1[h1.index < RESERVA].reset_index(drop=True)
        d1 = datos.cargar("1d", sym)
        d1 = d1[d1.index < RESERVA].reset_index(drop=True)
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < int(RESERVA.timestamp() * 1000)].reset_index(drop=True)
        t = pd.to_datetime(h1["t"], unit="ms", utc=True)
        dia = t.dt.floor("D")
        pct_h = dia.map(pct[mon]).to_numpy(float)             # percentil del día de cada hora H1
        tercio = np.where(pct_h >= 1 - TERCIO, "ALTO", np.where(pct_h <= TERCIO, "BAJO", "MEDIO"))
        tercio = np.where(np.isnan(pct_h), "", tercio)
        wf_i = int((t < WF).sum())
        su = operador.spring_upthrust(h1)
        sen = {"SPRING": [s for s in su if s.tag.startswith("SPRING")],
               "UPTHRUST": [s for s in su if s.tag.startswith("UPTHRUST")],
               "RUPTURA": operador.ruptura(h1), "TECHO_MAYOR": operador.techo_mayor(h1, d1)}
        sen["COMBINADO"] = sorted(sum(sen.values(), []), key=lambda s: s.i)
        for setup, ss in sen.items():
            for tramo, lo, hi in (("entrenamiento", 0, wf_i), ("walkforward", wf_i, len(h1))):
                base = h1.iloc[:hi].reset_index(drop=True)
                ops = operador.simular_partida(base, [s for s in ss if lo <= s.i < hi], fund)
                if ops.empty:
                    continue
                ops["tercio"] = tercio[ops["i_entrada"].to_numpy()]
                riesgo = (ops["entrada"] - ops["sl_inicial"]).abs() / ops["entrada"]
                ops["r_bruto"] = ops["bruto"] / riesgo
                ops["r_neto"] = ops["neto"] / riesgo
                ops["moneda"], ops["setup_sim"], ops["tramo"] = mon, setup, tramo
                todas_ops.append(ops[["moneda", "setup_sim", "tramo", "tercio", "dir", "r_bruto", "r_neto",
                                      "neto", "costos"]])
                for terc in ("ALTO", "BAJO"):
                    sub = ops[ops["tercio"] == terc]
                    if len(sub) < 10:
                        continue
                    permit = np.flatnonzero(tercio[:hi] == terc)
                    permit = permit[permit >= lo]
                    nl = nulo_condicional(base, sub, permit)
                    filas.append({"moneda": mon, "setup": setup, "tramo": tramo, "tercio": terc, "n": len(sub),
                                  "r_bruto": float(sub["r_bruto"].mean()), "r_neto": float(sub["r_neto"].mean()),
                                  "real": nl["real"], "nulo": nl["nulo_media"],
                                  "exceso": nl["real"] - nl["nulo_media"], "p": nl["p_valor"]})
        print(f"{mon}: listo", flush=True)

    ops = pd.concat(todas_ops, ignore_index=True)
    res = pd.DataFrame(filas)
    salida = {"hipotesis": "H6 tercio ALTO de A2_rango_7d_rel", "resumen": {}}
    print(f"\n{'setup':<12} {'tramo':<13} {'tercio':<6} {'n':>5} {'R_bruto':>8} {'R_neto':>8} "
          f"{'exceso>0':>9} {'p_signo':>7} | ALTO−BAJO R_bruto p_perm")
    for (setup, tramo), g in res.groupby(["setup", "tramo"], sort=False):
        o = ops[(ops["setup_sim"] == setup) & (ops["tramo"] == tramo)]
        a = o.loc[o["tercio"] == "ALTO", "r_bruto"].dropna().to_numpy()
        b = o.loc[o["tercio"] == "BAJO", "r_bruto"].dropna().to_numpy()
        p_perm = permutacion(a, b) if len(a) >= 20 and len(b) >= 20 else float("nan")
        for terc in ("ALTO", "BAJO"):
            gt = g[g["tercio"] == terc]
            if gt.empty:
                continue
            ot = o[o["tercio"] == terc]
            m, pos = len(gt), int((gt["exceso"] > 0).sum())
            p_signo = sum(math.comb(m, j) for j in range(pos, m + 1)) / 2 ** m
            fila = {"monedas": m, "exceso_pos": pos, "p_signo": p_signo, "n": int(len(ot)),
                    "r_bruto": float(ot["r_bruto"].mean()), "r_neto": float(ot["r_neto"].mean()),
                    "dif_alto_bajo_r_bruto": float(a.mean() - b.mean()) if len(a) and len(b) else None,
                    "p_perm": p_perm}
            salida["resumen"][f"{setup}|{tramo}|{terc}"] = fila
            extra = f"   {fila['dif_alto_bajo_r_bruto']:+.3f}  {p_perm:.3f}" if terc == "ALTO" else ""
            print(f"{setup:<12} {tramo:<13} {terc:<6} {fila['n']:>5} {fila['r_bruto']:>+8.3f} {fila['r_neto']:>+8.3f} "
                  f"{pos:>5}/{m:<3} {p_signo:>7.3f} |{extra}")
            x = ot["neto"].dropna()
            r = {"n": len(x), "expectativa": float(x.mean()), "pf": float(x[x > 0].sum() / -x[x < 0].sum()),
                 "sr": float(x.mean() / x.std(ddof=1)), "asimetria": float(x.skew()), "curtosis": float(x.kurt() + 3)}
            registrar_una_vez(f"R6_{setup}_{terc}", {"puntaje": "A2_rango_7d_rel", "tercio": terc}, f"r6_{tramo}",
                              "", "", 0.0001, r, nota="ronda6: setups operador condicionados a magnitud")
    SALIDA.mkdir(exist_ok=True)
    (SALIDA / "ronda6.json").write_text(json.dumps({**salida, "filas": filas}, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
