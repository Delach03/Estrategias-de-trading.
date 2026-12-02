"""Catálogo de estrategias (spec §4). Cada una: `fn(df, **params) -> list[Senal]`.

Los parámetros por defecto salen de la literatura citada en la spec, fijados ANTES de ver un solo
resultado. Toda variante que se corra pasa por `registro.registrar` (lo hace `f1.py`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .motor import Senal


# --------------------------------------------------------------------------- utilitarios

def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["c"].shift(1)
    tr = pd.concat([df["h"] - df["l"], (df["h"] - pc).abs(), (df["l"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def efficiency_ratio(c: pd.Series, n: int) -> pd.Series:
    """Kaufman: desplazamiento neto / camino recorrido. ~1 tendencia limpia, ~0 rango."""
    return (c - c.shift(n)).abs() / c.diff().abs().rolling(n).sum()


def _hora(df: pd.DataFrame) -> pd.Series:
    t = pd.to_datetime(df["t"], unit="ms", utc=True)
    return pd.Series(t.dt.hour * 60 + t.dt.minute, index=df.index), pd.Series(t.dt.floor("D"), index=df.index)


# --------------------------------------------------------------------------- S1 tendencia

def s1_donchian(df: pd.DataFrame, n: int = 20, k: float = 3.0, lado: str = "ambos") -> list[Senal]:
    """Ruptura del canal de n barras (H4) con stop y trailing de k·ATR (chandelier).

    Base: Zarattini, Pagani y Barbon; Gerritsen et al. (la ruptura de rango es la única regla con
    poder predictivo en BTC diario). Sin TP: la tendencia vive de pocas operaciones grandes.
    """
    c, a = df["c"], atr(df)
    techo = df["h"].rolling(n).max().shift(1)
    piso = df["l"].rolling(n).min().shift(1)
    largo = (c > techo) & (c.shift(1) <= techo.shift(1))
    corto = (c < piso) & (c.shift(1) >= piso.shift(1))
    out = []
    cv, av = c.to_numpy(), a.to_numpy()
    if lado in ("ambos", "largo"):
        out += [Senal(int(i), 1, sl=float(cv[i] - k * av[i]), trail=float(k * av[i]), tag="S1")
                for i in np.flatnonzero(largo.to_numpy())]
    if lado in ("ambos", "corto"):
        out += [Senal(int(i), -1, sl=float(cv[i] + k * av[i]), trail=float(k * av[i]), tag="S1")
                for i in np.flatnonzero(corto.to_numpy())]
    return sorted(out, key=lambda s: s.i)


# --------------------------------------------------------------------------- S2 momentum intradía

def s2_media_hora(df: pd.DataFrame, umbral: float = 0.0, confirma: bool = False,
                  sl_atr: float = 3.0) -> list[Senal]:
    """La primera media hora UTC predice la última (Shen, Urquhart y Wang, 2022). Sobre M15.

    Señal con la barra 23:15 cerrada; entrada 23:30; salida por tiempo al cierre de 23:45 (= 24:00).
    `confirma`: exige además que la penúltima media hora (23:00–23:30) vaya en el mismo sentido.
    """
    m, dia = _hora(df)
    o, c = df["o"], df["c"]
    # retorno 00:00→00:30: apertura de la barra 00:00 y cierre de la 00:15, del mismo día
    a0 = o.where(m == 0).groupby(dia).transform("first")
    c15 = c.where(m == 15).groupby(dia).transform("first")
    r1 = c15 / a0 - 1
    r_pen = c / o.shift(1) - 1                 # en la barra 23:15: cierre 23:30 / apertura 23:00
    a = atr(df)
    cond = (m == 23 * 60 + 15) & (r1.abs() > umbral) & r1.notna()
    if confirma:
        cond &= np.sign(r_pen) == np.sign(r1)
    out = []
    cv, av, rv = c.to_numpy(), a.to_numpy(), r1.to_numpy()
    for i in np.flatnonzero(cond.to_numpy()):
        d = 1 if rv[i] > 0 else -1
        out.append(Senal(int(i), d, sl=float(cv[i] - d * sl_atr * av[i]), max_barras=2, tag="S2"))
    return out


# --------------------------------------------------------------------------- S3 reversión en rango

def s3_bollinger(df: pd.DataFrame, n: int = 20, z: float = 2.0, er_max: float | None = None,
                 er_n: int = 80, sl_atr: float = 2.0, max_barras: int = 24) -> list[Senal]:
    """Desvío > z·σ de la media de n barras (H1) → vuelta a la media; TP = la media al momento de la señal.

    `er_max`: solo opera si el efficiency ratio de `er_n` barras (80 H1 = 20 H4, spec §5.1) está por
    debajo, es decir, en régimen de rango. None = sin filtro de régimen.
    """
    c = df["c"]
    m, s, a = c.rolling(n).mean(), c.rolling(n).std(), atr(df)
    ok = pd.Series(True, index=df.index) if er_max is None else efficiency_ratio(c, er_n) < er_max
    largo = (c < m - z * s) & (c.shift(1) >= m.shift(1) - z * s.shift(1)) & ok
    corto = (c > m + z * s) & (c.shift(1) <= m.shift(1) + z * s.shift(1)) & ok
    cv, mv, av = c.to_numpy(), m.to_numpy(), a.to_numpy()
    out = [Senal(int(i), 1, sl=float(cv[i] - sl_atr * av[i]), tp=float(mv[i]), max_barras=max_barras, tag="S3")
           for i in np.flatnonzero(largo.to_numpy())]
    out += [Senal(int(i), -1, sl=float(cv[i] + sl_atr * av[i]), tp=float(mv[i]), max_barras=max_barras, tag="S3")
            for i in np.flatnonzero(corto.to_numpy())]
    return sorted(out, key=lambda x: x.i)


# --------------------------------------------------------------------------- S5 filtro de posicionamiento

def percentil_funding(funding: pd.DataFrame, ventana: int = 270) -> pd.DataFrame:
    """Percentil de cada funding contra las `ventana` liquidaciones ANTERIORES (270 = 90 días)."""
    r = funding["rate"].to_numpy()
    pct = np.full(len(r), np.nan)
    for k in range(ventana, len(r)):
        prev = r[k - ventana:k]
        pct[k] = (prev < r[k]).mean()
    return pd.DataFrame({"t": funding["t"].to_numpy(), "pct": pct})


def con_filtro_funding(fn, funding: pd.DataFrame, ms_barra: int, alto: float = 0.95, bajo: float = 0.05):
    """S5: descarta largos con el funding en percentil ≥ alto y cortos con percentil ≤ bajo.

    Usa la última liquidación conocida al CIERRE de la barra de la señal.
    """
    pf = percentil_funding(funding)
    ft, fp = pf["t"].to_numpy(np.int64), pf["pct"].to_numpy()

    def filtrada(df: pd.DataFrame, **kw) -> list[Senal]:
        sen = fn(df, **kw)
        t = df["t"].to_numpy(np.int64)
        out = []
        for s in sen:
            k = np.searchsorted(ft, t[s.i] + ms_barra, side="right") - 1
            p = fp[k] if k >= 0 else np.nan
            if np.isfinite(p) and ((s.dir > 0 and p >= alto) or (s.dir < 0 and p <= bajo)):
                continue
            out.append(s)
        return out
    filtrada.__name__ = f"{fn.__name__}+S5"
    return filtrada


# --------------------------------------------------------------------------- ronda 2 (definidas el 2-nov
# después de ver F1 y ANTES de correrlas; quedan en el registro como intentos adicionales)

def s6_compresion(df: pd.DataFrame, rango: int = 24, pct: float = 0.2, ventana: int = 500,
                  k: float = 3.0, lado: str = "ambos") -> list[Senal]:
    """Ruptura del rango de `rango` barras (H1) solo si la volatilidad venía comprimida.

    Compresión = ATR(14) en el percentil <= `pct` de las `ventana` barras anteriores. Stop al otro lado
    del rango; trailing de k·ATR. Hipótesis: la volatilidad se agrupa, y tras una calma el movimiento
    que la rompe tiene recorrido.
    """
    c, a = df["c"], atr(df)
    rk = a.rolling(ventana).rank(pct=True)
    comp = rk.shift(1) <= pct
    techo = df["h"].rolling(rango).max().shift(1)
    piso = df["l"].rolling(rango).min().shift(1)
    largo = comp & (c > techo)
    corto = comp & (c < piso)
    cv, av, tv, pv = c.to_numpy(), a.to_numpy(), techo.to_numpy(), piso.to_numpy()
    out = []
    if lado in ("ambos", "largo"):
        out += [Senal(int(i), 1, sl=float(pv[i]), trail=float(k * av[i]), tag="S6")
                for i in np.flatnonzero(largo.to_numpy())]
    if lado in ("ambos", "corto"):
        out += [Senal(int(i), -1, sl=float(tv[i]), trail=float(k * av[i]), tag="S6")
                for i in np.flatnonzero(corto.to_numpy())]
    return sorted(out, key=lambda s: s.i)


def s7_tsmom(df: pd.DataFrame, mirada: int = 28, tenencia: int = 7, sl_atr: float = 4.0,
             lado: str = "largo") -> list[Senal]:
    """Momentum de serie temporal diario: signo del retorno de `mirada` días → posición por `tenencia` días.

    Base: Liu y Tsyvinski (2021), momentum de 1–4 semanas en cripto. D1. Stop amplio de catástrofe.
    """
    c, a = df["c"], atr(df)
    r = c / c.shift(mirada) - 1
    cv, av, rv = c.to_numpy(), a.to_numpy(), r.to_numpy()
    out = []
    for i in np.flatnonzero(r.notna().to_numpy()):
        d = 1 if rv[i] > 0 else -1
        if (d > 0 and lado == "corto") or (d < 0 and lado == "largo"):
            continue
        out.append(Senal(int(i), d, sl=float(cv[i] - d * sl_atr * av[i]), max_barras=tenencia, tag="S7"))
    return out
