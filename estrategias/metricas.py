"""Métricas de una corrida y criterios de supervivencia C1–C7 (spec §6.4 v2).

El Sharpe es POR OPERACIÓN (media/desvío del retorno neto de cada operación), que es la unidad que
usa el Deflated Sharpe: T = número de operaciones. No se anualiza: anualizar mezcla frecuencia con
calidad y hace incomparables una estrategia de 3 operaciones al mes con una de 3 al día.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

EULER = 0.5772156649015329
_N = NormalDist()


def sharpe(x: np.ndarray) -> float:
    return float(x.mean() / x.std(ddof=1)) if len(x) > 1 and x.std(ddof=1) > 0 else float("nan")


def psr(sr: float, n: int, asim: float, curt: float, sr_ref: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio (Bailey y López de Prado). `curt` es la curtosis de Pearson (normal = 3)."""
    den = 1 - asim * sr + (curt - 1) / 4 * sr ** 2
    if n < 2 or not math.isfinite(sr) or den <= 0:
        return float("nan")
    return _N.cdf((sr - sr_ref) * math.sqrt(n - 1) / math.sqrt(den))


def sr_umbral(n_intentos: int, var_sr: float) -> float:
    """El Sharpe que el MEJOR de `n_intentos` alcanzaría por pura suerte (umbral del Deflated Sharpe)."""
    if n_intentos <= 1 or not var_sr > 0:
        return 0.0
    return math.sqrt(var_sr) * ((1 - EULER) * _N.inv_cdf(1 - 1 / n_intentos)
                                + EULER * _N.inv_cdf(1 - 1 / (n_intentos * math.e)))


def dsr(sr: float, n: int, asim: float, curt: float, n_intentos: int, var_sr: float) -> float:
    return psr(sr, n, asim, curt, sr_umbral(n_intentos, var_sr))


def tramo_90d(t_entrada: pd.Series, d1: pd.DataFrame, umbral: float = 0.15) -> pd.Series:
    """Etiqueta ALCISTA/BAJISTA/LATERAL por el retorno de BTC en los 90 días previos (C4).

    Usa solo velas D1 cerradas antes de la entrada: la etiqueta no puede mirar el futuro.
    """
    cierre_t = d1["t"].to_numpy(np.int64) + 86_400_000
    c = d1["c"].to_numpy(float)
    out = []
    for te in t_entrada.to_numpy(np.int64):
        k = np.searchsorted(cierre_t, te, side="right") - 1     # última D1 cerrada <= entrada
        if k - 90 < 0:
            out.append("SIN_DATOS")
            continue
        r = c[k] / c[k - 90] - 1
        out.append("ALCISTA" if r > umbral else "BAJISTA" if r < -umbral else "LATERAL")
    return pd.Series(out, index=t_entrada.index)


def resumen(ops: pd.DataFrame, d1: pd.DataFrame | None = None) -> dict:
    if ops.empty:
        return {"n": 0}
    x = ops["neto"].to_numpy(float)
    gan, per = x[x > 0].sum(), -x[x < 0].sum()
    eq = np.cumsum(x)
    dd = float((np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:] - eq).max())
    racha = mx = 0
    for v in x:
        racha = racha + 1 if v <= 0 else 0
        mx = max(mx, racha)
    sin5 = np.sort(x)[:-5] if len(x) > 5 else np.empty(0)
    s = pd.Series(x)
    r = {
        "n": len(x),
        "expectativa": float(x.mean()),
        "pf": float(gan / per) if per > 0 else float("inf"),
        "aciertos": float((x > 0).mean()),
        "sr": sharpe(x),
        "asimetria": float(s.skew()) if len(x) > 2 else 0.0,
        "curtosis": float(s.kurt() + 3) if len(x) > 3 else 3.0,
        "max_dd": dd,
        "racha_perdedora": mx,
        "barras_medias": float((ops["i_salida"] - ops["i_entrada"] + 1).mean()),
        "pf_sin_top5": (float(sin5[sin5 > 0].sum() / -sin5[sin5 < 0].sum())
                        if len(sin5) and (sin5 < 0).any() else float("nan")),
        "costos_sobre_bruto": float(ops["costos"].sum() / abs(ops["bruto"]).sum())
                              if abs(ops["bruto"]).sum() > 0 else float("nan"),
    }
    if d1 is not None:
        tr = tramo_90d(ops["t_entrada"], d1)
        r["por_tramo"] = {k: {"n": int((tr == k).sum()), "expectativa": float(x[(tr == k).to_numpy()].mean())}
                          for k in ("ALCISTA", "BAJISTA", "LATERAL") if (tr == k).any()}
    return r


def criterios(r: dict, *, n_min: int, dsr_valor: float, vecinos_ok: bool | None,
              expectativa_desliz_alto: float | None, c7_obligatorio: bool) -> dict:
    """Evalúa C1–C7. `None` en una entrada = criterio todavía no medido (no aprueba)."""
    tramos = r.get("por_tramo", {})
    c = {
        "C1_muestra": r["n"] >= n_min,
        "C2_rentabilidad": r["expectativa"] > 0 and r["pf"] >= 1.15,
        "C3_deflated_sharpe": dsr_valor >= 0.95 if math.isfinite(dsr_valor) else False,
        "C4_regimen": sum(v["expectativa"] > 0 for v in tramos.values()) >= 2,
        "C5_meseta": vecinos_ok,
        "C6_costos": None if expectativa_desliz_alto is None else expectativa_desliz_alto > 0,
        "C7_sin_top5": (r["pf_sin_top5"] >= 1.0) if c7_obligatorio else "informativo",
    }
    c["sobrevive"] = all(v is True for k, v in c.items() if v != "informativo")
    return c


def nulo_largo(df: pd.DataFrame, ops: pd.DataFrame, desde_i: int, repeticiones: int = 1000,
               costo: float = 0.0012, semilla: int = 11) -> dict:
    """¿La estrategia gana más que comprar al azar el mismo número de veces y por el mismo tiempo?

    Para cada repetición, cada operación real se reemplaza por una compra en una barra al azar del
    mismo tramo, con la misma duración, sin stops, con el mismo costo. Descuenta la subida de BTC
    (beta): en 2020–2025 cualquier cosa que solo compre parece buena.
    Devuelve la media del nulo y la fracción de repeticiones que igualan o superan la expectativa real.
    """
    rng = np.random.default_rng(semilla)
    o, c = df["o"].to_numpy(float), df["c"].to_numpy(float)
    dur = (ops["i_salida"] - ops["i_entrada"]).to_numpy(int)
    real = float(ops["neto"].mean())
    medias = np.empty(repeticiones)
    for k in range(repeticiones):
        e = rng.integers(desde_i, len(df) - 1 - dur, size=len(dur))
        medias[k] = np.mean(c[e + dur] / o[e] - 1) - costo
    return {"real": real, "nulo_media": float(medias.mean()), "nulo_p95": float(np.quantile(medias, 0.95)),
            "p_valor": float((medias >= real).mean())}


def nulo_partido(df: pd.DataFrame, ops: pd.DataFrame, desde_i: int, repeticiones: int = 500,
                 costo: float = 0.0012, semilla: int = 13) -> dict:
    """Modelo nulo para la gestión en dos mitades y para ambos lados.

    Cada operación real se reemplaza por una entrada al azar en el mismo tramo, en la MISMA dirección,
    con la mitad A cerrando tras su duración real y la B tras la suya. Conserva el sesgo de dirección
    de la estrategia (si casi todo es largo, el nulo también lo es) y le quita solo el "cuándo".
    """
    rng = np.random.default_rng(semilla)
    o, c = df["o"].to_numpy(float), df["c"].to_numpy(float)
    d = ops["dir"].to_numpy(int)
    da = (ops["i_salida_a"] - ops["i_entrada"]).to_numpy(int)
    db = (ops["i_salida"] - ops["i_entrada"]).to_numpy(int)
    real = float(ops["neto"].mean())
    medias = np.empty(repeticiones)
    for k in range(repeticiones):
        e = rng.integers(desde_i, len(df) - 1 - db, size=len(db))
        medias[k] = np.mean(d * 0.5 * ((c[e + da] / o[e] - 1) + (c[e + db] / o[e] - 1))) - costo
    return {"real": real, "nulo_media": float(medias.mean()), "nulo_p95": float(np.quantile(medias, 0.95)),
            "p_valor": float((medias >= real).mean())}
