"""La estrategia propia del operador, escrita como reglas (pedido del 2-nov).

Fuentes: su diario (`Analisis Humano Trade/`), las notas de los trades #40, #43, #53–#60 y sus
respuestas del 2-nov. Él confirmó los cuatro setups, cualquier horario, y la gestión partida:
**mitad a 1R y mitad al TP indicado** (el siguiente nivel de estructura; si ese nivel queda a menos
de 1R, las dos mitades salen al mismo precio).

Todo en H1. Los parámetros se fijaron ANTES de correr nada y hay UN solo juego: no se elige el mejor.

| Setup | Lectura del operador | Regla |
|---|---|---|
| SPRING | "caza de stop… latigazo", alta demanda | la barra perfora el piso de 48 h y CIERRA de vuelta adentro, volumen >= 1.0x MVol20 → largo |
| UPTHRUST | supera un techo sin volumen y vuelve | la barra supera el techo de 48 h y CIERRA de vuelta adentro, volumen < 1.0x MVol20 → corto |
| RUPTURA | "rompe con cuerpo de vela", tras retroceso del impulso | cierre fuera del techo/piso de 48 h con cuerpo >= 50% del rango, el extremo tiene >= 6 h y hubo retroceso >= 1 ATR → a favor |
| TECHO_MAYOR | techo del Diario + volumen menor que el impulso | la barra toca el techo/piso de 20 D1 cerradas y cierra sin aceptarlo, con volumen de las últimas 6 h < 0.8x el de las 18 anteriores → en contra |

Stops: SPRING/UPTHRUST al otro lado de la mecha (± 0.1 ATR); RUPTURA en el extremo del retroceso;
TECHO_MAYOR más allá del nivel D1 (± 0.5 ATR). Vigencia máxima 48 h (sus ganadores duran ~30 h).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .catalogo import atr
from .motor import Senal, simular

N = 48              # estructura: techo/piso de las 48 H1 anteriores (2 días)
MVOL = 20           # MVol20, la media de volumen del sistema
BUF = 0.1           # colchón del stop en ATR
VIGENCIA = 48


def _niveles(df: pd.DataFrame, n: int):
    techo = df["h"].rolling(n).max().shift(1)
    piso = df["l"].rolling(n).min().shift(1)
    vr = df["vol"] / df["vol"].rolling(MVOL).mean().shift(1)
    return techo, piso, vr, atr(df)


def _par(i, d, entrada_ref, sl, objetivo, tag):
    """Dos mitades: A sale a 1R, B al objetivo estructural (o a 1R si el objetivo queda más cerca)."""
    r = abs(entrada_ref - sl)
    tp1 = entrada_ref + d * r
    tp2 = objetivo if (objetivo - entrada_ref) * d > r else tp1
    return [Senal(i, d, sl=float(sl), tp=float(tp1), max_barras=VIGENCIA, tag=f"{tag}|A"),
            Senal(i, d, sl=float(sl), tp=float(tp2), max_barras=VIGENCIA, tag=f"{tag}|B")]


def spring_upthrust(df: pd.DataFrame, n: int = N) -> list[Senal]:
    techo, piso, vr, a = _niveles(df, n)
    h, l, c = df["h"], df["l"], df["c"]
    spring = (l < piso) & (c > piso) & (vr >= 1.0)
    upthr = (h > techo) & (c < techo) & (vr < 1.0)
    out = []
    for i in np.flatnonzero(spring.to_numpy()):
        out += _par(int(i), 1, c.iat[i], l.iat[i] - BUF * a.iat[i], techo.iat[i], "SPRING")
    for i in np.flatnonzero(upthr.to_numpy()):
        out += _par(int(i), -1, c.iat[i], h.iat[i] + BUF * a.iat[i], piso.iat[i], "UPTHRUST")
    return out


def ruptura(df: pd.DataFrame, n: int = N, edad_min: int = 6) -> list[Senal]:
    techo, piso, vr, a = _niveles(df, n)
    o, h, l, c = df["o"], df["h"], df["l"], df["c"]
    cuerpo = (c - o).abs() / (h - l).replace(0, np.nan)
    # barras desde el extremo y retroceso desde él, con las n barras ANTERIORES a i
    edad_t = (n - 1 - h.rolling(n).apply(np.argmax, raw=True)).shift(1) + 1
    edad_p = (n - 1 - l.rolling(n).apply(np.argmin, raw=True)).shift(1) + 1
    out = []
    hv, lv, cv, av = h.to_numpy(), l.to_numpy(), c.to_numpy(), a.to_numpy()
    tv, pv, et, ep, cu = techo.to_numpy(), piso.to_numpy(), edad_t.to_numpy(), edad_p.to_numpy(), cuerpo.to_numpy()
    for i in range(n + 1, len(df)):
        if not np.isfinite(cu[i]) or cu[i] < 0.5:
            continue
        if cv[i] > tv[i] and np.isfinite(et[i]) and et[i] >= edad_min:
            fondo = lv[i - int(et[i]):i].min()              # mínimo del retroceso desde el techo
            if tv[i] - fondo >= av[i]:
                out += _par(i, 1, cv[i], fondo - BUF * av[i], cv[i] + (tv[i] - pv[i]), "RUPTURA")
        elif cv[i] < pv[i] and np.isfinite(ep[i]) and ep[i] >= edad_min:
            cima = hv[i - int(ep[i]):i].max()
            if cima - pv[i] >= av[i]:
                out += _par(i, -1, cv[i], cima + BUF * av[i], cv[i] - (tv[i] - pv[i]), "RUPTURA")
    return out


def techo_mayor(df: pd.DataFrame, d1: pd.DataFrame, n_d1: int = 20, n: int = N) -> list[Senal]:
    """Nivel D1 = máx/mín de las `n_d1` velas diarias CERRADAS antes del cierre de la barra H1."""
    t_d = d1["t"].to_numpy(np.int64) + 86_400_000                    # cierre de cada D1
    tope = d1["h"].rolling(n_d1).max().to_numpy()
    fondo = d1["l"].rolling(n_d1).min().to_numpy()
    k = np.searchsorted(t_d, df["t"].to_numpy(np.int64) + 3_600_000, side="right") - 1
    ok = k >= 0
    T = np.where(ok, tope[np.clip(k, 0, None)], np.nan)
    P = np.where(ok, fondo[np.clip(k, 0, None)], np.nan)
    techo, piso, _, a = _niveles(df, n)
    v = df["vol"]
    seca = v.rolling(6).mean() < 0.8 * v.shift(6).rolling(18).mean()
    h, l, c, av = df["h"].to_numpy(), df["l"].to_numpy(), df["c"].to_numpy(), a.to_numpy()
    s = seca.to_numpy()
    out = []
    for i in range(len(df)):
        if not (np.isfinite(T[i]) and s[i]):
            continue
        if h[i] >= T[i] - 0.25 * av[i] and c[i] < T[i]:
            out += _par(i, -1, c[i], T[i] + 0.5 * av[i], piso.iat[i], "TECHO_MAYOR")
        elif l[i] <= P[i] + 0.25 * av[i] and c[i] > P[i]:
            out += _par(i, 1, c[i], P[i] - 0.5 * av[i], techo.iat[i], "TECHO_MAYOR")
    return out


def simular_partida(df: pd.DataFrame, senales: list[Senal], funding=None, desliz: float = 0.0001) -> pd.DataFrame:
    """Gestión en dos mitades. La mitad B (la que dura más) decide qué señales se toman; la A se
    simula sobre esas mismas. Cada fila del resultado es UNA operación: neto = (A + B) / 2."""
    A = [s for s in senales if s.tag.endswith("|A")]
    B = [s for s in senales if s.tag.endswith("|B")]
    ob = simular(df, B, funding, desliz=desliz)
    if ob.empty:
        return ob
    ob["setup"] = ob["tag"].str.split("|").str[0]
    tomadas = set(zip(ob["i_senal"], ob["setup"]))
    oa = simular(df, [s for s in A if (s.i, s.tag.split("|")[0]) in tomadas], funding, desliz=desliz)
    oa["setup"] = oa["tag"].str.split("|").str[0]
    m = ob.merge(oa[["i_senal", "setup", "neto", "bruto", "costos", "motivo", "i_salida"]],
                 on=["i_senal", "setup"], suffixes=("", "_a"))
    assert len(m) == len(ob), "una mitad A no se emparejó con su B"
    m["neto_b"], m["neto_a"] = m["neto"], m["neto_a"]
    m["neto"] = (m["neto_a"] + m["neto_b"]) / 2
    m["bruto"] = (m["bruto"] + m["bruto_a"]) / 2
    m["costos"] = (m["costos"] + m["costos_a"]) / 2
    return m
