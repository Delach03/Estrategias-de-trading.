# -*- coding: utf-8 -*-
"""F053 / G011 — Quintil con Salto en Ventas: distribución lenta + quiebre de pausa (1h, VENTAS).

Rama hija de F025_quintil adaptada al Manual del 5-nov (9 pasos + sección VENTAS):
1. Sección: VENTAS (BTC 90d en BAJISTA < -15%, opera solo cortos dir = -1).
2. Señal primaria: Retorno logarítmico acumulado del tramo intermedio
   [i - form - salto, i - salto] (saltando las últimas `salto` horas de rebote
   técnico) ubicado en el cuantil inferior `q` de las últimas 240h de la propia
   moneda, mientras las últimas `salto` horas muestran pausa o rebote moderado sin
   capitulación vertical ya agotada.
3. Gatillo en 1h: Ruptura bajista del mínimo de las últimas 8 barras con vela
   bajista (c < o) y mayoría vendedora taker (tbuy/vol <= 0.49).
4. Nivel AEL: Máximo estructural de las últimas 12 barras de 1h.
5. Colchón Q: 1.5 * ATR(14) si la vela de quiebre supera 1.5 * ATR(14) o 1.0 * ATR(14)
   en caso normal, con piso de distancia 1R >= 0.6%.
6. Salida coherente: TP proyectado hacia el mínimo de las últimas `salto` barras
   menos 1.5R (acotado entre 2.0R y 4.0R), trailing opcional k_tr * 1R y vigencia 48h.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F053_quintil_ventas",
    "seccion": "VENTAS",
    "deriva_de": "F025_quintil",
    "mecanismo": (
        "En régimen BAJISTA (sección VENTAS), los activos cuyo retorno intermedio "
        "[T - form - salto, T - salto] cae en el cuantil inferior de su historia "
        "reciente sufren desarme institucional persistente. Saltar las últimas "
        "`salto` horas evita vender en medio de un rebote de corto plazo; cuando "
        "esa pausa pierde el mínimo de 8h con flujo taker vendedor, se reanuda la "
        "ejecución bajista."
    ),
    "regla": (
        "En 1h (sección VENTAS): r_lento = log(c[i-salto] / c[i-salto-form]). Si "
        "r_lento <= cuantil(q, 240h), el retorno reciente de `salto` barras no cayó "
        "ya en capitulación (> -8%) y el cierre rompe el mínimo de 8h previas con "
        "c < o y tbuy/vol <= 0,49 -> corto. Stop en máximo de 12h (AEL) + colchón Q "
        "(1,0 o 1,5 ATR), TP entre 2,0R y 4,0R, trailing k_tr * 1R, vigencia 48 barras."
    ),
    "prediccion": (
        "E > +0,25% neto por operación en entrenamiento dentro de BAJISTA con n >= 100 "
        "sumando las 8 monedas, PF >= 1,15 y exceso positivo sobre entradas cortas al "
        "azar en mercado bajista en al menos 6 de 8 monedas."
    ),
    "refuta_si": (
        "El exceso sobre el nulo bajista tiene p >= 0,05 o las salidas por SL "
        "superan el 55% de las operaciones."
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
    u_bajo = r_lento.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q).shift(1)

    ret_rec = c / c.shift(salto) - 1.0
    min_8 = l.rolling(8).min().shift(1)
    piso_salto = l.rolling(salto).min().shift(1).to_numpy(float)

    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    pausa_sana = (ret_rec >= -0.08) & (ret_rec <= 0.12)
    cond_s = (r_lento <= u_bajo) & pausa_sana & (c < min_8) & (c < o) & (ratio_tb <= 0.49)
    disparo_s = cond_s & ~cond_s.shift(1, fill_value=False)

    ael_s = h.rolling(12).max().to_numpy(float)
    cv = c.to_numpy(float)
    hv = h.to_numpy(float)
    lv = l.to_numpy(float)
    av = a.to_numpy(float)

    out = []
    for i in np.flatnonzero(disparo_s.to_numpy()):
        ci, ai, ps = cv[i], av[i], piso_salto[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(ps) and ci > 0 and ai > 0):
            continue
        q_mult = 1.5 if (hv[i] - lv[i]) > 1.5 * ai else 1.0
        sl = ael_s[i] + q_mult * ai
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(2.0 * d1r, min(4.0 * d1r, (ci - ps) / ci + 1.5 * d1r))
        tp = ci * (1.0 - dtp)
        tr = float(k_tr * d1r * ci) if k_tr > 0 else None
        out.append(Senal(int(i), -1, sl=float(sl), tp=float(tp), trail=tr, max_barras=MAX_BARRAS, tag="G011_S"))

    return out
