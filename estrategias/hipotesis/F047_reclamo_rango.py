# -*- coding: utf-8 -*-
"""F047 (G010, Gemini; ID original F052) — Reclamo Simétrico en Rango: barrido absorbido en ambos bordes (1h, RANGO).

Rama hija de F004_reclamo adaptada al Manual del 5-nov (9 pasos + sección RANGO):
1. Sección: RANGO (BTC 90d en LATERAL [-15%, +15%], opera ambos lados).
2. Señal primaria: En un mercado sin tendencia de fondo (LATERAL), tanto las
   rupturas bajistas del soporte de n_r horas sin agresión vendedora taker como las
   rupturas alcistas del techo de n_r horas sin agresión compradora taker son trampas
   de liquidez absorbidas por creadores de mercado pasivos.
3. Gatillo en 1h: Primera vela que vuelve a cerrar dentro del rango previo de n_r
   horas dentro de las q_rec barras posteriores al barrido, acompañada de flujo taker
   a favor del regreso al rango.
4. Nivel AEL: Extremo absoluto del barrido (min(l) o max(h) de q_rec + 2 barras).
5. Colchón Q: 1.5 * ATR(14) si la vela del barrido superó 1.5 * ATR(14) o 1.0 * ATR(14)
   en caso normal, con piso de distancia 1R >= 0.6%.
6. Salida coherente: TP hacia el medio/borde opuesto del rango previo (acotado entre
   1.8R y 3.5R) y vigencia max_b barras.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F047_reclamo_rango",
    "seccion": "RANGO",
    "deriva_de": "F004_reclamo",
    "mecanismo": (
        "En régimen LATERAL (sección RANGO), ningún lado cuenta con flujo macro que "
        "sostenga rupturas de rango; cuando el precio perfora el piso o el techo de "
        "n_r horas sin aceleración del flujo taker respecto a su mediana de 240h y "
        "vuelve a cerrar dentro del rango en <= q_rec horas, los operadores de "
        "ruptura quedan atrapados en el borde y empujan el regreso al centro."
    ),
    "regla": (
        "En 1h (sección RANGO): piso y techo de n_r barras previas con ancho >= 2,2 ATR. "
        "Barrido inferior cuando l < piso con flujo taker de m barras >= mediana(240h) - 0,04 "
        "y reclamo posterior (c > piso, c > o, tbuy/vol >= 0,50) en <= q_rec barras -> largo; "
        "espejo superior cuando h > techo con flujo <= mediana(240h) + 0,04 y reclamo "
        "(c < techo, c < o, tbuy/vol <= 0,50) -> corto. Stop en extremo del barrido (AEL) "
        "+/- colchón Q (1,0 o 1,5 ATR), TP entre 1,8R y 3,5R, vigencia max_b barras."
    ),
    "prediccion": (
        "E > +0,25% neto por operación en entrenamiento dentro de LATERAL con n >= 100 "
        "sumando las 8 monedas, PF >= 1,15 y ambos lados aportando expectativa positiva."
    ),
    "refuta_si": (
        "El exceso sobre el nulo en LATERAL tiene p >= 0,05 o el lado corto vuelve a "
        "ser negativo aun restringido al régimen LATERAL."
    ),
    "tf": "1h",
    "calentamiento": 480,
    "variantes": [
        {"n_r": 36, "m": 6, "q_rec": 4, "max_b": 36},
        {"n_r": 48, "m": 6, "q_rec": 4, "max_b": 36},
        {"n_r": 36, "m": 4, "q_rec": 6, "max_b": 36},
        {"n_r": 48, "m": 6, "q_rec": 4, "max_b": 24},
    ],
}

VENT_BASE = 240
MIN_1R = 0.006
MAX_1R = 0.055


def senales(df, n_r=36, m=6, q_rec=4, max_b=36):
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    techo = h.rolling(n_r).max().shift(1)
    piso = l.rolling(n_r).min().shift(1)
    ancho = techo - piso

    neto = (2.0 * tbuy - vol).rolling(m).sum()
    tot = vol.rolling(m).sum()
    flujo = (neto / tot).where(tot > 0)
    base = flujo.rolling(VENT_BASE, min_periods=VENT_BASE // 2).median().shift(1)

    flush_l = (l < piso) & (flujo >= base - 0.04) & (ancho >= 2.2 * a)
    flush_s = (h > techo) & (flujo <= base + 0.04) & (ancho >= 2.2 * a)

    niv_l = piso.where(flush_l).ffill(limit=q_rec)
    obj_l = techo.where(flush_l).ffill(limit=q_rec)
    niv_s = techo.where(flush_s).ffill(limit=q_rec)
    obj_s = piso.where(flush_s).ffill(limit=q_rec)

    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    reclama_l = (c > niv_l) & ~(c.shift(1) > niv_l.shift(1)) & (c > o) & (ratio_tb >= 0.50)
    reclama_s = (c < niv_s) & ~(c.shift(1) < niv_s.shift(1)) & (c < o) & (ratio_tb <= 0.50)

    ael_l = l.rolling(q_rec + 2).min().to_numpy(float)
    ael_s = h.rolling(q_rec + 2).max().to_numpy(float)
    rmax = (h - l).rolling(q_rec + 2).max().to_numpy(float)
    cv = c.to_numpy(float)
    av = a.to_numpy(float)
    obl = obj_l.to_numpy(float)
    obs = obj_s.to_numpy(float)

    out = []
    for i in np.flatnonzero(reclama_l.to_numpy()):
        ci, ai, obi = cv[i], av[i], obl[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(obi) and ci > 0 and ai > 0):
            continue
        q_mult = 1.5 if rmax[i] > 1.5 * ai else 1.0
        sl = ael_l[i] - q_mult * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(1.8 * d1r, min(3.5 * d1r, (obi - ci) / ci))
        tp = ci * (1.0 + dtp)
        out.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), max_barras=int(max_b), tag="G010_L"))

    for i in np.flatnonzero(reclama_s.to_numpy()):
        ci, ai, obi = cv[i], av[i], obs[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(obi) and ci > 0 and ai > 0):
            continue
        q_mult = 1.5 if rmax[i] > 1.5 * ai else 1.0
        sl = ael_s[i] + q_mult * ai
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(1.8 * d1r, min(3.5 * d1r, (ci - obi) / ci))
        tp = ci * (1.0 - dtp)
        out.append(Senal(int(i), -1, sl=float(sl), tp=float(tp), max_barras=int(max_b), tag="G010_S"))

    return sorted(out, key=lambda s: s.i)
