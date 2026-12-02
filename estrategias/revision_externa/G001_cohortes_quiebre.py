"""G001 (F046_cohortes_quiebre) — Brecha de cohortes (plata contra multitud) + quiebre de pivote con agresión líquida en 1h.

NOTA PARA EL OPERADOR / CLAUDE:
- Guardado en `estrategias/revision_externa/` como `G001_cohortes_quiebre.py` (según `PROMPT_GEMINI.md`).
- Validado con `banco.validar` y evaluado SOLO en entrenamiento (2020-01 -> 2023-12) con datos truncados en < 2024-01-01 (walk-forward y reserva 100% ciegos).
- Veredicto en entrenamiento: NO_PASA (n=210, E=-0,140%, PF=0,93, p_nulo=0,518, 4/8 monedas). Refutada en entrenamiento por su propio `refuta_si`: NO pasar al banco.

Rama de F008_cohortes siguiendo los 9 pasos del Manual de construcción del 5-nov.
"""
from estrategias.catalogo import atr, efficiency_ratio
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F046_cohortes_quiebre",
    "deriva_de": "F008_cohortes",
    "mecanismo": "En F008_cohortes las cuentas grandes (largos_top_posicion) acumulan a límite mientras "
                 "la multitud (largos_cuentas) se apalanca en contra, pero entrar en 4h sin gatillo de "
                 "precio expone la posición a la inercia final de la multitud y el trailing corto de "
                 "1,5 ATR corta las ganadoras a mitad del desarme (+0,78% sin trailing vs +0,39% con "
                 "trailing en entrenamiento 2020-23). Esta rama pasa a 1h y exige confluencia entre "
                 "dos familias causales: (b) brecha estandarizada plata menos multitud en su extremo "
                 "reciente, y (a) cierre de 1h que quiebra el último pivote confirmado con volumen "
                 "líquido y agresión taker (tbuy/vol) a favor de la plata, en mercado con eficiencia "
                 "direccional mínima. El stop se ancla en el pivote opuesto confirmado (AEL) más un "
                 "colchón de 1,0 o 1,5 ATR calculado según la calidad Q de cada señal y con piso de "
                 "riesgo 1R >= 1,0% para que el costo de 0,12% no supere el 12% de R. Pierde la cuenta "
                 "chica sub-colateralizada que queda atrapada tras el quiebre estructural.",
    "regla": "En 1h (régimen activo ER_48 >= 0,15 y ATR_24/ATR_240 >= 0,75): si la brecha estandarizada "
             "z_w(largos_top_posicion) - z_w(largos_cuentas) está en su percentil q de 480 h (familia b) "
             "y la vela cierra rompiendo el último pivote confirmado de k barras con vol >= 1,2x mediana_20 "
             "y tbuy/vol a favor (familia a) -> entrar a favor de la plata con SL en el AEL opuesto "
             "confirmado -/+ colchon_Q (1,0 o 1,5 ATR según calidad Q, exigiendo 1R en [1,5, 6,0] ATR y "
             ">= 1,0% del precio), TP en 2,5R estructural y trail = 1R (variante sin trail), emergencia 240 barras.",
    "prediccion": "E > +0,55% neto por operación en al menos 7 de 8 monedas en entrenamiento (2020-2023), "
                  "con ~18-25 operaciones por moneda y año (n total ~280-400), aciertos 42%-46%, payoff "
                  ">= 1,8 R, exceso sobre el nulo > +0,35%/op (p < 0,02) y racha perdedora esperada de "
                  "~10 por azar (14-16 en el pool correlacionado de 8 monedas).",
    "refuta_si": "Expectativa neta en entrenamiento <= +0,241% (no supera a la madre F008), exceso sobre "
                 "el nulo <= 0 en más de 2 monedas, o racha perdedora muy por encima de la declarada "
                 "(> 20 seguidas) con R medio negativo.",
    "tf": "1h",
    "calentamiento": 960,
    "variantes": [
        {"q": 0.88, "w": 240, "k": 4, "usar_trail": 1},
        {"q": 0.88, "w": 240, "k": 4, "usar_trail": 0},
        {"q": 0.92, "w": 240, "k": 4, "usar_trail": 1},
        {"q": 0.88, "w": 168, "k": 5, "usar_trail": 1},
    ],
}

VENTANA_PCT = 480
MIN_P = 2
ER_MIN = 0.15
VOL_REL_MIN = 1.20
R_MIN_ATR = 1.5
R_MAX_ATR = 6.0
PISO_R_PCT = 0.010
MULT_TP = 2.5
MAX_BARRAS = 240


def _tipificar(s: pd.Series, w: int) -> pd.Series:
    m = s.rolling(w, min_periods=w // MIN_P).mean()
    d = s.rolling(w, min_periods=w // MIN_P).std()
    return ((s - m) / d).where(d > 0)


def _pivotes_confirmados(h: np.ndarray, l: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(h)
    ult_max = np.full(n, np.nan)
    ult_min = np.full(n, np.nan)
    cur_h = np.nan
    cur_l = np.nan
    for i in range(2 * k, n):
        j = i - k
        es_max = True
        es_min = True
        hj, lj = h[j], l[j]
        for m in range(j - k, j + k + 1):
            if m == j:
                continue
            if h[m] > hj:
                es_max = False
            if l[m] < lj:
                es_min = False
            if not es_max and not es_min:
                break
        if es_max:
            cur_h = hj
        if es_min:
            cur_l = lj
        ult_max[i] = cur_h
        ult_min[i] = cur_l
    return ult_max, ult_min


def senales(df: pd.DataFrame, q: float, w: int, k: int, usar_trail: int) -> list[Senal]:
    o, h, l, c, vol, tbuy = (df[col].to_numpy(float) for col in ("o", "h", "l", "c", "vol", "tbuy"))
    a = atr(df, 14).to_numpy(float)
    a_lento = pd.Series(a, index=df.index).rolling(240, min_periods=120).mean().to_numpy(float)
    er = efficiency_ratio(df["c"], 48).to_numpy(float)
    vol_med = df["vol"].rolling(20, min_periods=10).median().to_numpy(float)

    plata, cabezas = df["largos_top_posicion"], df["largos_cuentas"]
    brecha = _tipificar(plata, w) - _tipificar(cabezas, w)
    alto = brecha.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1).to_numpy(float)
    bajo = brecha.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(1.0 - q).shift(1).to_numpy(float)
    bv = brecha.to_numpy(float)

    piv_max, piv_min = _pivotes_confirmados(h, l, int(k))

    out: list[Senal] = []
    for i in range(1, len(df)):
        ai, ci, vi, vmi, eri, ali = a[i], c[i], vol[i], vol_med[i], er[i], a_lento[i]
        if not (np.isfinite(ai) and ai > 0 and ci > 0 and np.isfinite(bv[i]) and np.isfinite(vmi) and vmi > 0):
            continue
        if not (np.isfinite(eri) and eri >= ER_MIN and np.isfinite(ali) and ali > 0 and (ai / ali) >= 0.75):
            continue
        if vi < VOL_REL_MIN * vmi:
            continue

        rango_i = max(h[i] - l[i], 1e-12)
        tb_ratio = tbuy[i] / vi if vi > 0 else 0.5
        exp_mod = (ai / ali) <= 1.35

        if np.isfinite(alto[i]) and bv[i] >= alto[i] and np.isfinite(piv_max[i - 1]) and np.isfinite(piv_min[i]):
            if c[i - 1] <= piv_max[i - 1] and ci > piv_max[i - 1] and tb_ratio >= 0.52:
                ael = piv_min[i]
                if ci - ael >= 1.2 * ai:
                    q_limpia = ((ci - o[i]) >= 0.6 * ai) and ((ci - l[i]) / rango_i >= 0.65) and (tb_ratio >= 0.55) and exp_mod
                    colchon = (1.0 if q_limpia else 1.5) * ai
                    sl = float(ael - colchon)
                    riesgo = ci - sl
                    if (R_MIN_ATR * ai <= riesgo <= R_MAX_ATR * ai) and (riesgo / ci >= PISO_R_PCT):
                        tp = float(ci + MULT_TP * riesgo)
                        tr = float(riesgo) if usar_trail else None
                        out.append(Senal(int(i), 1, sl=sl, tp=tp, trail=tr, max_barras=MAX_BARRAS, tag="G001"))
                        continue

        if np.isfinite(bajo[i]) and bv[i] <= bajo[i] and np.isfinite(piv_min[i - 1]) and np.isfinite(piv_max[i]):
            if c[i - 1] >= piv_min[i - 1] and ci < piv_min[i - 1] and tb_ratio <= 0.48:
                ael = piv_max[i]
                if ael - ci >= 1.2 * ai:
                    q_limpia = ((o[i] - ci) >= 0.6 * ai) and ((h[i] - ci) / rango_i >= 0.65) and (tb_ratio <= 0.45) and exp_mod
                    colchon = (1.0 if q_limpia else 1.5) * ai
                    sl = float(ael + colchon)
                    riesgo = sl - ci
                    if (R_MIN_ATR * ai <= riesgo <= R_MAX_ATR * ai) and (riesgo / ci >= PISO_R_PCT):
                        tp = float(ci - MULT_TP * riesgo)
                        tr = float(riesgo) if usar_trail else None
                        out.append(Senal(int(i), -1, sl=sl, tp=tp, trail=tr, max_barras=MAX_BARRAS, tag="G001"))

    return out
