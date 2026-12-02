"""El detector de lookahead tiene que atrapar trampas y dejar pasar estrategias honestas (compuerta de F0).

Si una trampa pasa, el detector no sirve, y ningún resultado de F1 vale nada. Por eso este test va
antes que cualquier estrategia real.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from estrategias.motor import Senal, verificar_sin_lookahead


def serie(n=3000, semilla=3):
    r = np.random.default_rng(semilla)
    c = 30_000 * np.exp(np.cumsum(r.normal(0, 0.004, n)))
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) * (1 + np.abs(r.normal(0, 0.002, n)))
    l = np.minimum(o, c) * (1 - np.abs(r.normal(0, 0.002, n)))
    return pd.DataFrame({"t": np.arange(n) * 900_000, "o": o, "h": h, "l": l, "c": c})


def _emitir(df, cond, dir_):
    c = df["c"].to_numpy()
    return [Senal(int(i), dir_, sl=float(c[i] * 0.98)) for i in np.flatnonzero(cond.to_numpy())]


def honesta_ruptura(df):
    techo = df["h"].rolling(20).max().shift(1)          # máximo de las 20 barras ANTERIORES
    return _emitir(df, df["c"] > techo, 1)


def honesta_media(df):
    m = df["c"].ewm(span=50, adjust=False).mean()
    return _emitir(df, (df["c"] > m) & (df["c"].shift(1) <= m.shift(1)), 1)


def trampa_barra_siguiente(df):
    return _emitir(df, df["c"].shift(-1) > df["c"] * 1.003, 1)   # mira el cierre de mañana


def trampa_normalizacion_global(df):
    z = (df["c"] - df["c"].mean()) / df["c"].std()      # media y desvío de TODA la serie
    return _emitir(df, z > 1.0, 1)


def trampa_rolling_centrado(df):
    m = df["c"].rolling(21, center=True).mean()          # ventana que incluye 10 barras futuras
    return _emitir(df, df["c"] < m * 0.995, 1)


def trampa_stop_futuro(df):
    # la señal es honesta pero el STOP usa el mínimo de las próximas 5 barras
    techo = df["h"].rolling(20).max().shift(1)
    piso_fut = df["l"][::-1].rolling(5).min()[::-1]
    cond = (df["c"] > techo).to_numpy()
    return [Senal(int(i), 1, sl=float(piso_fut.iloc[i]) if np.isfinite(piso_fut.iloc[i]) else 0.0)
            for i in np.flatnonzero(cond)]


def test_honestas_pasan():
    df = serie()
    for fn in (honesta_ruptura, honesta_media):
        p = verificar_sin_lookahead(fn, df)
        assert p == [], (fn.__name__, p[:3])


def test_trampas_caen():
    df = serie()
    for fn in (trampa_barra_siguiente, trampa_normalizacion_global, trampa_rolling_centrado, trampa_stop_futuro):
        assert verificar_sin_lookahead(fn, df), f"{fn.__name__} pasó el detector"


if __name__ == "__main__":
    fallas = 0
    for nombre, fn in list(globals().items()):
        if nombre.startswith("test_"):
            try:
                fn()
                print(f"ok    {nombre}")
            except Exception as e:
                fallas += 1
                print(f"FALLA {nombre}: {e!r}")
    sys.exit(1 if fallas else 0)
