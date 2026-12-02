"""Motor de backtest barra a barra (spec §6.2 y §8).

Reglas de simulación, todas elegidas para que el error vaya contra la estrategia y no a favor:

- Una señal se genera con la barra `i` YA CERRADA y se ejecuta en la APERTURA de `i+1`.
- Si en una misma barra se tocan el SL y el TP, se asume que se tocó primero el SL: con OHLC no se
  sabe el orden, y suponer lo favorable es la forma más barata de fabricar una estrategia.
- Si la barra abre más allá del SL (hueco), la salida es la apertura, no el SL.
- Comisión taker en la entrada y en la salida, más deslizamiento en contra en ambas.
- Funding cobrado/pagado por cada liquidación (00/08/16 UTC) con la posición abierta.
- Una posición a la vez por estrategia: mientras hay una abierta, las señales nuevas se ignoran.

Las estrategias son funciones `senales(df) -> list[Senal]`. Pueden calcular en forma vectorial
sobre todo el DataFrame, siempre que lo que digan en la barra `i` dependa solo de barras `<= i`:
`verificar_sin_lookahead` lo comprueba cortando la serie (lección §20.9 de MIGRACION_BTC.md).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, asdict
from typing import Callable

import numpy as np
import pandas as pd

COMISION = 0.0005      # taker Binance USDT-M por lado (spec §6.2)
DESLIZ = 0.0001        # por lado; la sensibilidad (C6) corre con 0.0003


@dataclass(frozen=True)
class Senal:
    i: int                          # barra cerrada que la genera
    dir: int                        # +1 largo, -1 corto
    sl: float                       # stop inicial (precio)
    tp: float | None = None         # objetivo (precio) o None
    trail: float | None = None      # distancia de trailing en precio, desde el extremo a favor
    max_barras: int | None = None   # cierre por vigencia, contado desde la barra de entrada
    tag: str = ""


@dataclass
class Operacion:
    tag: str
    dir: int
    i_senal: int
    i_entrada: int
    i_salida: int
    t_entrada: int
    t_salida: int
    entrada: float
    salida: float
    sl_inicial: float
    motivo: str          # SL | TP | TRAIL | TIEMPO | FIN
    bruto: float         # retorno de precio en fracción del nocional
    costos: float        # comisiones + deslizamiento
    funding: float       # positivo = pagado
    neto: float
    r: float             # neto en múltiplos del riesgo inicial


def simular(df: pd.DataFrame, senales: list[Senal], funding: pd.DataFrame | None = None,
            comision: float = COMISION, desliz: float = DESLIZ) -> pd.DataFrame:
    o, h, l, c = (df[k].to_numpy(float) for k in ("o", "h", "l", "c"))
    t = df["t"].to_numpy(np.int64)
    ft = funding["t"].to_numpy(np.int64) if funding is not None else np.empty(0, np.int64)
    fr = funding["rate"].to_numpy(float) if funding is not None else np.empty(0)
    n = len(df)
    ops: list[Operacion] = []
    libre_desde = 0
    for s in sorted(senales, key=lambda x: x.i):
        e = s.i + 1
        if e >= n or s.i < libre_desde:
            continue
        if s.dir not in (1, -1):
            raise ValueError(f"dir inválida: {s}")
        pe = o[e]
        if (pe - s.sl) * s.dir <= 0:          # abre del otro lado del stop: no hay operación
            continue
        sl, extremo, motivo, j, ps = s.sl, pe, "FIN", e, c[-1]
        for j in range(e, n):
            if j > e:                          # el trailing usa la barra anterior, ya cerrada
                if s.trail is not None:
                    extremo = max(extremo, h[j - 1]) if s.dir > 0 else min(extremo, l[j - 1])
                    cand = extremo - s.dir * s.trail
                    sl = max(sl, cand) if s.dir > 0 else min(sl, cand)
                if (o[j] - sl) * s.dir <= 0:   # hueco a través del stop
                    ps, motivo = o[j], ("TRAIL" if sl != s.sl else "SL")
                    break
            toca_sl = (l[j] <= sl) if s.dir > 0 else (h[j] >= sl)
            toca_tp = s.tp is not None and ((h[j] >= s.tp) if s.dir > 0 else (l[j] <= s.tp))
            if toca_sl:                        # SL antes que TP si caen en la misma barra
                ps, motivo = sl, ("TRAIL" if sl != s.sl else "SL")
                break
            if toca_tp:
                ps, motivo = s.tp, "TP"
                break
            if s.max_barras is not None and j - e + 1 >= s.max_barras:
                ps, motivo = c[j], "TIEMPO"
                break
        else:
            ps, motivo, j = c[-1], "FIN", n - 1
        bruto = s.dir * (ps - pe) / pe
        costos = 2 * (comision + desliz)
        m = (ft > t[e]) & (ft <= t[j])
        fund = float(s.dir * fr[m].sum())
        neto = bruto - costos - fund
        riesgo = abs(pe - s.sl) / pe
        ops.append(Operacion(s.tag, s.dir, s.i, e, j, int(t[e]), int(t[j]), pe, ps, s.sl, motivo,
                             bruto, costos, fund, neto, neto / riesgo if riesgo > 0 else float("nan")))
        libre_desde = j                        # una señal en la barra de salida entra en la siguiente
    return pd.DataFrame([asdict(x) for x in ops])


def verificar_sin_lookahead(fn: Callable[[pd.DataFrame], list[Senal]], df: pd.DataFrame,
                            cortes_al_azar: int = 20, semilla: int = 7) -> list[str]:
    """Devuelve las discrepancias encontradas (lista vacía = sin lookahead detectado).

    Para cada corte `k`, lo que la estrategia dice en las barras `< k` con la serie completa tiene
    que ser idéntico a lo que dice viendo solo `df[:k]`. Se corta justo después de señales reales
    (atrapa a quien mira la barra siguiente) y en puntos al azar (atrapa normalizaciones globales).
    """
    completas = fn(df)
    rnd = random.Random(semilla)
    cortes = {s.i + 1 for s in rnd.sample(completas, min(30, len(completas)))}
    cortes |= {rnd.randrange(len(df) // 10, len(df)) for _ in range(cortes_al_azar)}
    problemas = []
    for k in sorted(cortes):
        a = [s for s in completas if s.i < k]
        b = fn(df.iloc[:k].copy())
        if len(a) != len(b) or not all(_iguales(x, y) for x, y in zip(a, b)):
            ka, kb = {(s.i, s.dir) for s in a}, {(s.i, s.dir) for s in b}
            problemas.append(f"corte {k}: {len(ka - kb)} señales solo con la serie completa, "
                             f"{len(kb - ka)} solo con la serie cortada, "
                             f"{sum(not _iguales(x, y) for x, y in zip(a, b))} con parámetros distintos")
    return problemas


def _iguales(a: Senal, b: Senal) -> bool:
    """Igualdad con tolerancia de redondeo: un rolling recalculado puede diferir en 1e-12."""
    def cerca(x, y):
        return (x is None and y is None) or (x is not None and y is not None
                                             and abs(x - y) <= 1e-9 * max(1.0, abs(x)))
    return (a.i == b.i and a.dir == b.dir and a.tag == b.tag and a.max_barras == b.max_barras
            and cerca(a.sl, b.sl) and cerca(a.tp, b.tp) and cerca(a.trail, b.trail))
