# -*- coding: utf-8 -*-
"""F050 / G008 — Quintil con Salto en Compras: momentum lento + ruptura de pausa (1h, COMPRAS).

Rama hija de F025_quintil adaptada al Manual del 5-nov (9 pasos + sección COMPRAS):
1. Sección: COMPRAS (BTC 90d en ALCISTA > +15%, opera solo largos dir = 1).
2. Señal primaria: Retorno logarítmico acumulado del tramo lento [i - form - salto, i - salto]
   (saltando las últimas `salto` horas de reversión de corto plazo) ubicado en el
   cuantil superior `1 - q` de las últimas 240h de la propia moneda, mientras las
   últimas `salto` horas consolidan sin euforia parabólica.
3. Gatillo en 1h: Ruptura alcista del máximo de las últimas 8 barras con cierre
   firme (c > o) y mayoría compradora taker (tbuy/vol >= 0.51).
4. Nivel AEL: Mínimo estructural de las últimas 12 barras de 1h.
5. Colchón Q: 1.5 * ATR(14) si la vela de ruptura supera 1.5 * ATR(14) o 1.0 * ATR(14)
   normal, con piso de distancia 1R >= 0.6%.
6. Salida coherente: TP proyectado hacia el máximo de las últimas `salto` barras
   más 1.5R (acotado entre 2.0R y 4.0R), trailing opcional k_tr * 1R y vigencia 48h.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F050_quintil_compras",
    "seccion": "COMPRAS",
    "deriva_de": "F025_quintil",
    "mecanismo": (
        "En régimen ALCISTA (sección COMPRAS), los activos cuyo tramo lento "
        "[T - form - salto, T - salto] se ubica en el cuantil superior de su propia "
        "historia tienen acumulación institucional de fondo. Saltar las últimas "
        "`salto` horas descarta la sobre-extensión inmediata; cuando tras esa pausa "
        "el precio rompe el máximo de 8h con flujo taker comprador, los cortos de "
        "reversión y sub-asignados deben comprar retomando la tendencia."
    ),
    "regla": (
        "En 1h (sección COMPRAS): r_lento = log(c[i-salto] / c[i-salto-form]). Si "
        "r_lento >= cuantil(1-q, 240h), el retorno reciente de `salto` barras no "
        "está sobre-extendido (< +8%) y el cierre rompe el máximo de 8h previas con "
        "c > o y tbuy/vol >= 0,51 -> largo. Stop en mínimo de 12h (AEL) menos colchón "
        "Q (1,0 o 1,5 ATR), TP entre 2,0R y 4,0R, trailing k_tr * 1R, vigencia 48 barras."
    ),
    "prediccion": (
        "E > +0,30% neto por operación en entrenamiento dentro de ALCISTA con n >= 100 "
        "sumando las 8 monedas, PF >= 1,20 y exceso sobre entradas largas al azar en "
        "ALCISTA con p < 0,05 en al menos 6 de 8 monedas."
    ),
    "refuta_si": (
        "El exceso sobre el nulo alcista no se distingue de cero (p >= 0,05) o la "
        "variante sin trailing pierde consistencia en más de 3 monedas."
    ),
    "tf": "1h",
    "calentamiento": 960,
    "variantes": [
        {"form": 480, "salto": 96, "q": 0.25, "k_tr": 1.2},
        {"form": 480, "salto": 96, "q": 0.20, "k_tr": 1.2},
        {"form": 360, "salto": 72, "q": 0.25, "k_tr": 1.2},
        {"form": 480, "salto": 96, "q": 0.25, "k_tr": 0.0},
    ],
}

VENT_PCT = 240
MAX_BARRAS = 48
MIN_1R = 0.006
MAX_1R = 0.060


def senales(df, form=480, salto=96, q=0.25, k_tr=1.2):
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    lc = pd.Series(np.log(c.to_numpy(float)), index=c.index)
    r_lento = lc.shift(salto) - lc.shift(salto + form)
    u_alto = r_lento.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(1.0 - q).shift(1)

    ret_rec = c / c.shift(salto) - 1.0
    max_8 = h.rolling(8).max().shift(1)
    techo_salto = h.rolling(salto).max().shift(1).to_numpy(float)

    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    pausa_sana = (ret_rec <= 0.08) & (ret_rec >= -0.10)
    cond_l = (r_lento >= u_alto) & pausa_sana & (c > max_8) & (c > o) & (ratio_tb >= 0.51)
    disparo_l = cond_l & ~cond_l.shift(1, fill_value=False)

    ael_l = l.rolling(12).min().to_numpy(float)
    cv = c.to_numpy(float)
    hv = h.to_numpy(float)
    lv = l.to_numpy(float)
    av = a.to_numpy(float)

    out = []
    for i in np.flatnonzero(disparo_l.to_numpy()):
        ci, ai, ts = cv[i], av[i], techo_salto[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(ts) and ci > 0 and ai > 0):
            continue
        q_mult = 1.5 if (hv[i] - lv[i]) > 1.5 * ai else 1.0
        sl = ael_l[i] - q_mult * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(2.0 * d1r, min(4.0 * d1r, (ts - ci) / ci + 1.5 * d1r))
        tp = ci * (1.0 + dtp)
        tr = float(k_tr * d1r * ci) if k_tr > 0 else None
        out.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), trail=tr, max_barras=MAX_BARRAS, tag="G008_L"))

    return out
