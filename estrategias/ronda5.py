"""Ronda 5: ¿qué activo de la muestra se va a mover hoy? (pedido del operador, 2-nov-2026).

Dos preguntas distintas que suelen mezclarse:

  A. MAGNITUD: ¿cuál va a tener el rango más grande hoy? (sin decir hacia dónde)
     A1 en bruto (rango del día / apertura) y A2 relativo a lo normal de cada moneda
     (rango de hoy / su media de 60 días). A1 lo gana casi solo "DOGE se mueve más que BTC";
     A2 es la pregunta de verdad: ¿hoy es un día especial para esa moneda?
  B. DIRECCIÓN: ¿cuál va a subir más que el resto? Retorno del día menos la media de las monedas,
     con tres hipótesis declaradas ANTES de mirar: reversión a 1 día, momentum a 7 y a 28 días.
     Se prueba también como cartera largo-corto (5 y 5) con costos.

Todo con velas D1 cerradas hasta ayer; la vela de hoy solo como objetivo. Universo: 40 perpetuos
USDT-M de Binance listados antes de nov-2020 (elegidos hoy: queda algo de sesgo de supervivencia,
EOS entra pero las que se deslistaron antes de 2024 no). Reserva 2025-07 en adelante recortada.

    python -X utf8 -B -m estrategias.ronda5
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import datos, registro
from .f1 import RESERVA, WF

UNIVERSO = ("BTC ETH XRP LTC BCH BNB ADA LINK EOS ETC XLM TRX DOT UNI SOL AVAX DOGE ATOM FIL ALGO "
            "XTZ VET THETA NEO ZEC DASH XMR COMP SUSHI AAVE MKR SNX YFI ZIL KSM IOTA ONT QTUM BAT ZRX").split()
MIN_MONEDAS = 20
K = 5                      # monedas por pata en la cartera
COSTO_LADO = 0.0006        # 0,05% comisión + 0,01% deslizamiento, igual que el motor
SALIDA = Path(__file__).resolve().parent / "resultados"


def panel() -> dict[str, pd.DataFrame]:
    cols = {k: {} for k in ("o", "h", "l", "c", "dv")}
    for s in UNIVERSO:
        df = datos.cargar("1d", s + "USDT")
        df = df[df.index < RESERVA].iloc[30:]          # sin reserva y sin el primer mes de listado
        for k in ("o", "h", "l", "c"):
            cols[k][s] = df[k]
        cols["dv"][s] = df["c"] * df["vol"]
    p = {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}
    assert p["c"].index.max() < RESERVA
    return p


def ic_diario(pred: pd.DataFrame, obj: pd.DataFrame) -> pd.Series:
    """Spearman por día entre predictor y objetivo, sobre las monedas con ambos datos."""
    m = pred.notna() & obj.notna()
    rp = pred.where(m).rank(axis=1)
    ro = obj.where(m).rank(axis=1)
    rp = rp.sub(rp.mean(axis=1), axis=0)
    ro = ro.sub(ro.mean(axis=1), axis=0)
    ic = (rp * ro).sum(axis=1) / np.sqrt((rp ** 2).sum(axis=1) * (ro ** 2).sum(axis=1))
    return ic[m.sum(axis=1) >= MIN_MONEDAS].dropna()


def t_nw(x: pd.Series, lags: int = 10) -> float:
    """t de la media con Newey-West: los IC de días seguidos no son independientes."""
    v = x.to_numpy() - x.mean()
    n = len(v)
    s = v @ v / n
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * (v[L:] @ v[:-L]) / n
    return float(x.mean() / np.sqrt(s / n))


def acierto_top(pred: pd.DataFrame, obj: pd.DataFrame) -> dict:
    """La moneda elegida (máximo predictor), ¿quedó entre las 5 que más se movieron?"""
    m = pred.notna() & obj.notna()
    ok = m.sum(axis=1) >= MIN_MONEDAS
    p, o = pred.where(m)[ok], obj.where(m)[ok]
    elegida = p.idxmax(axis=1)
    rango_o = o.rank(axis=1, ascending=False)
    pos = np.array([rango_o.at[t, s] for t, s in elegida.items()])
    n_mon = m[ok].sum(axis=1).to_numpy()
    mov_elegida = np.array([o.at[t, s] for t, s in elegida.items()])
    return {"top5": float((pos <= 5).mean()), "top5_azar": float((5 / n_mon).mean()),
            "mov_elegida_vs_mediana": float(np.nanmean(mov_elegida / o.median(axis=1).to_numpy()))}


def cartera(pred: pd.DataFrame, ret: pd.DataFrame, cada: int) -> tuple[pd.Series, pd.Series]:
    """Largo en las K de predictor más alto, corto en las K más bajas; rebalanceo cada `cada` días.

    Devuelve (bruto, neto) diarios.
    """
    rk = pred.rank(axis=1)
    n = pred.notna().sum(axis=1)
    w = (rk > n.sub(K).to_numpy()[:, None]).astype(float) / K - (rk <= K).astype(float) / K
    reb = (np.arange(len(w)) % cada == 0) & (n >= MIN_MONEDAS).to_numpy()
    w = w.where(pd.Series(reb, index=w.index), np.nan, axis=0).ffill().fillna(0.0)
    w = w.where(ret.notna(), 0.0)
    bruto = (w * ret.fillna(0)).sum(axis=1)
    costo = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1)) * COSTO_LADO
    vivo = w.abs().sum(axis=1) > 0
    return bruto[vivo], (bruto - costo)[vivo]


def nulo_cartera(pred: pd.DataFrame, ret: pd.DataFrame, cada: int, repeticiones: int = 200,
                 semilla: int = 7) -> np.ndarray:
    """Misma cartera eligiendo las monedas al azar entre las disponibles: SR anual neto de cada sorteo."""
    rng = np.random.default_rng(semilla)
    out = []
    for _ in range(repeticiones):
        azar = pd.DataFrame(rng.random(pred.shape), index=pred.index, columns=pred.columns).where(pred.notna())
        _, neto = cartera(azar, ret, cada)
        out.append(neto.mean() / neto.std(ddof=1) * np.sqrt(365))
    return np.array(out)


def registrar_una_vez(estrategia: str, params: dict, tramo: str, desde: str, hasta: str, desliz: float,
                      r: dict, nota: str) -> None:
    """Volver a correr la misma variante no es un intento nuevo: no se duplica en el registro."""
    previos = registro.intentos(estrategia)
    if len(previos) and ((previos["tramo"] == tramo) & (previos["params"] == json.dumps(params, sort_keys=True))).any():
        return
    registro.registrar(estrategia, params, tramo, desde, hasta, desliz, r, nota=nota)


def resumen_serie(x: pd.Series) -> dict:
    x = x.dropna()
    pos, neg = x[x > 0].sum(), -x[x < 0].sum()
    return {"n": int(len(x)), "expectativa": float(x.mean()), "pf": float(pos / neg) if neg else float("nan"),
            "sr": float(x.mean() / x.std(ddof=1)), "asimetria": float(x.skew()),
            "curtosis": float(x.kurt() + 3)}


def tramos(x: pd.Series):
    yield "entrenamiento", x[x.index < WF]
    yield "walkforward", x[(x.index >= WF) & (x.index < RESERVA)]


def main() -> int:
    p = panel()
    o, h, l, c, dv = p["o"], p["h"], p["l"], p["c"], p["dv"]
    rng = (h - l) / o
    ret = c / o - 1
    ayer = lambda df: df.shift(1)                       # todo predictor usa solo velas cerradas
    m60 = rng.rolling(60, min_periods=40).mean()

    predA = {
        "A1_rango_ayer": (ayer(rng), rng),
        "A1_rango_14d": (ayer(rng.rolling(14).mean()), rng),
        "A1_mezcla_1_7_28": (ayer(0.4 * rng + 0.4 * rng.rolling(7).mean() + 0.2 * rng.rolling(28).mean()), rng),
        "A2_rango_ayer_rel": (ayer(rng / m60), rng / ayer(m60)),
        "A2_rango_7d_rel": (ayer(rng.rolling(7).mean() / m60), rng / ayer(m60)),
        "A2_volumen_rel": (ayer(dv / dv.rolling(20).mean()), rng / ayer(m60)),
        "A2_compresion_inv": (-ayer(rng.rolling(5).mean() / m60), rng / ayer(m60)),
    }
    exceso = ret.sub(ret.mean(axis=1), axis=0)
    predB = {                                            # signo declarado antes de mirar
        "B_reversion_1d": (-ayer(ret), 1),
        "B_momentum_7d": (ayer(c / c.shift(7) - 1), 7),
        "B_momentum_28d": (ayer(c / c.shift(28) - 1), 7),
    }

    salida = {"universo": len(UNIVERSO), "desde": str(c.index[0].date()), "hasta": str(c.index[-1].date()),
              "A": {}, "B": {}}
    print(f"Universo {len(UNIVERSO)} monedas, {salida['desde']} → {salida['hasta']} (reserva fuera)\n")
    print(f"{'predictor':24s} {'tramo':14s} {'IC':>7s} {'t_NW':>6s} {'%IC>0':>6s} {'top5':>6s} {'azar':>6s} {'mov/med':>7s}")
    for nombre, (pred, obj) in predA.items():
        ic = ic_diario(pred, obj)
        for tramo, x in tramos(ic):
            idx = x.index
            top = acierto_top(pred.loc[idx], obj.loc[idx])
            fila = {"ic": float(x.mean()), "t_nw": t_nw(x), "pct_pos": float((x > 0).mean()), "dias": len(x), **top}
            salida["A"].setdefault(nombre, {})[tramo] = fila
            print(f"{nombre:24s} {tramo:14s} {fila['ic']:7.3f} {fila['t_nw']:6.1f} {fila['pct_pos']:6.0%} "
                  f"{fila['top5']:6.0%} {fila['top5_azar']:6.0%} {fila['mov_elegida_vs_mediana']:7.2f}")
            registrar_una_vez(f"R5_{nombre}", {"min_monedas": MIN_MONEDAS}, f"r5_{tramo}", str(idx[0].date()),
                               str(idx[-1].date()), 0.0, resumen_serie(x), nota="ronda5: IC diario, no es P&L")

    print(f"\n{'predictor':24s} {'tramo':14s} {'IC':>7s} {'t_NW':>6s} | cartera {K}+{K}: "
          f"{'bruto/a':>8s} {'neto/a':>8s} {'SR_neto':>7s} {'p_nulo':>6s}")
    for nombre, (pred, cada) in predB.items():
        ic = ic_diario(pred, exceso)
        bruto, neto = cartera(pred, ret, cada)
        for (tramo, x), (_, b), (_, y) in zip(tramos(ic), tramos(bruto), tramos(neto)):
            r = resumen_serie(y)
            sr_a = float(r["sr"] * np.sqrt(365))
            nulo = nulo_cartera(pred.loc[y.index], ret.loc[y.index], cada)
            fila = {"ic": float(x.mean()), "t_nw": t_nw(x), "bruto_anual": float(b.mean() * 365),
                    "neto_anual": float(y.mean() * 365), "sr_anual": sr_a, "pf": r["pf"], "dias": r["n"],
                    "p_nulo": float((nulo >= sr_a).mean()), "sr_nulo_p95": float(np.percentile(nulo, 95)),
                    "por_anio": {str(a): float(g.mean() * 365) for a, g in y.groupby(y.index.year)}}
            salida["B"].setdefault(nombre, {})[tramo] = fila
            print(f"{nombre:24s} {tramo:14s} {fila['ic']:7.3f} {fila['t_nw']:6.1f} | "
                  f"{fila['bruto_anual']:16.1%} {fila['neto_anual']:8.1%} {sr_a:7.2f} {fila['p_nulo']:6.2f}"
                  f"   por año: " + " ".join(f"{a}:{v:+.0%}" for a, v in fila["por_anio"].items()))
            registrar_una_vez(f"R5_{nombre}", {"k": K, "rebalanceo": cada}, f"r5_{tramo}", str(y.index[0].date()),
                              str(y.index[-1].date()), COSTO_LADO, r, nota="ronda5: cartera largo-corto diaria")

    SALIDA.mkdir(exist_ok=True)
    (SALIDA / "ronda5.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
