# -*- coding: utf-8 -*-
"""F047 / G005 — Reclamo Confirmado en Compras: barrido absorbido en tendencia alcista (1h, COMPRAS).

Rama hija de F004_reclamo adaptada al Manual del 5-nov (9 pasos + sección COMPRAS):
1. Sección: COMPRAS (BTC 90d en ALCISTA > +15%, opera solo largos dir = 1).
2. Señal primaria: Ruptura intradía del piso de n_r horas sin que el flujo taker
   vendedor supere la línea base propia de la moneda (absorción límite), seguida en
   las próximas q_rec barras de 1h por la recuperación del piso roto.
3. Gatillo en 1h: Cierre horario que reclama el piso roto con vela alcista (c > o) y
   flujo taker comprador en la barra de reclamo (tbuy/vol >= 0.50).
4. Nivel AEL: Mínimo absoluto del flush recién cerrado (min(l) de q_rec + 2 barras).
5. Colchón Q: 1.0 * ATR(14) normal o 1.5 * ATR(14) si el rango del flush superó
   1.5 * ATR(14), con piso de distancia 1R >= 0.6% (5x costo).
6. Salida coherente: TP en el techo del rango previo de n_r horas (acotado entre
   1.8R y 4.0R), trailing opcional k_tr * 1R y vigencia de 48 barras (48h).
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F047_reclamo_compras",
    "seccion": "COMPRAS",
    "deriva_de": "F004_reclamo",
    "mecanismo": (
        "En régimen ALCISTA (sección COMPRAS), las perforaciones del soporte de n_r "
        "horas empujadas por stops de largos débiles sin aceleración vendedora taker "
        "respecto a la mediana de la moneda son absorbidas por órdenes límite. Cuando "
        "el precio reclama el soporte roto en las q_rec horas siguientes con mayoría "
        "compradora taker, quienes vendieron el quiebre falso quedan atrapados bajo "
        "el nivel y financian el impulso hacia el techo del rango previo."
    ),
    "regla": (
        "En 1h (sección COMPRAS): piso y techo de n_r barras previas; flush cuando "
        "l < piso con flujo taker neto de m barras >= mediana(240h) - tol y ancho del "
        "rango >= 2,5 ATR. Si en las q_rec barras siguientes el cierre reclama el piso "
        "roto con vela alcista (c > o y tbuy/vol >= 0,50) -> largo. Stop en mínimo del "
        "flush (AEL) menos colchón Q (1,0 o 1,5 ATR), TP en techo previo (1,8R a 4,0R), "
        "trailing k_tr * 1R, vigencia 48 barras."
    ),
    "prediccion": (
        "E > +0,30% neto por operación en entrenamiento dentro de ALCISTA con n >= 100 "
        "sumando las 8 monedas, PF >= 1,20 y exceso positivo sobre entradas largas al "
        "azar en el mismo régimen en al menos 6 de 8 monedas."
    ),
    "refuta_si": (
        "El exceso sobre el nulo alcista no es significativo (p >= 0,05) o las salidas "
        "por SL superan a las salidas por TP/trailing, indicando que el reclamo en 1h "
        "no basta para confirmar el agotamiento del flush."
    ),
    "tf": "1h",
    "calentamiento": 480,
    "variantes": [
        {"n_r": 48, "m": 6, "q_rec": 4, "k_tr": 1.2},
        {"n_r": 36, "m": 6, "q_rec": 4, "k_tr": 1.2},
        {"n_r": 72, "m": 6, "q_rec": 6, "k_tr": 1.2},
        {"n_r": 48, "m": 6, "q_rec": 4, "k_tr": 0.0},
    ],
}

VENT_BASE = 240
MAX_BARRAS = 48
MIN_1R = 0.006
MAX_1R = 0.060


def senales(df, n_r=48, m=6, q_rec=4, k_tr=1.2):
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    techo = h.rolling(n_r).max().shift(1)
    piso = l.rolling(n_r).min().shift(1)

    neto = (2.0 * tbuy - vol).rolling(m).sum()
    tot = vol.rolling(m).sum()
    flujo = (neto / tot).where(tot > 0)
    base = flujo.rolling(VENT_BASE, min_periods=VENT_BASE // 2).median().shift(1)

    flush = (l < piso) & (flujo >= base - 0.04) & ((techo - piso) >= 2.5 * a)
    nivel = piso.where(flush).ffill(limit=q_rec)
    obj_techo = techo.where(flush).ffill(limit=q_rec)

    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    reclama = (c > nivel) & ~(c.shift(1) > nivel.shift(1)) & (c > o) & (ratio_tb >= 0.50)

    ael_min = l.rolling(q_rec + 2).min().to_numpy(float)
    rango_max = (h - l).rolling(q_rec + 2).max().to_numpy(float)
    cv = c.to_numpy(float)
    av = a.to_numpy(float)
    obv = obj_techo.to_numpy(float)

    out = []
    for i in np.flatnonzero(reclama.to_numpy()):
        ci, ai, obi = cv[i], av[i], obv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(obi) and ci > 0 and ai > 0):
            continue
        q_mult = 1.5 if rango_max[i] > 1.5 * ai else 1.0
        sl = ael_min[i] - q_mult * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(1.8 * d1r, min(4.0 * d1r, (obi - ci) / ci))
        tp = ci * (1.0 + dtp)
        tr = float(k_tr * d1r * ci) if k_tr > 0 else None
        out.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), trail=tr, max_barras=MAX_BARRAS, tag="G005_L"))

    return out
