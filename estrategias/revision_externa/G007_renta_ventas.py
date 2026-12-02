# -*- coding: utf-8 -*-
"""F049 / G007 — Renta en Ventas: largos atrapados en rebotes de mercado BAJISTA (1h, VENTAS).

Rama hija de F010_renta adaptada al Manual del 5-nov (9 pasos + sección VENTAS):
1. Sección: VENTAS (BTC 90d en BAJISTA < -15%, opera solo cortos dir = -1).
2. Señal primaria: En un mercado bajista, cuando la sangría del largo (alquiler
   acumulado menos fracción del retorno de w_h horas) entra en el cuantil superior
   q de las últimas 336h, los compradores prematuros de pisos están pagando carry
   excesivo contra la tendencia primaria.
3. Gatillo en 1h: Quiebre bajista del mínimo de las últimas 4 barras con mayoría
   vendedora taker (tbuy/vol <= 0.49).
4. Nivel AEL: Máximo estructural del rebote reciente (max(h) de las últimas 10 barras).
5. Colchón Q: 1.5 * ATR(14) si el rango de la barra supera 1.4 * ATR(14) o 1.0 * ATR(14)
   en caso normal, con piso de distancia 1R >= 0.6%.
6. Salida coherente: TP hacia el mínimo de las últimas 72h (acotado entre 1.8R y 4.0R),
   trailing opcional k_tr * 1R y vigencia de 36 barras.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F049_renta_ventas",
    "seccion": "VENTAS",
    "deriva_de": "F010_renta",
    "mecanismo": (
        "En régimen BAJISTA (sección VENTAS), los rebotes intermedios atraen "
        "compradores de pisos en perpetuos que elevan el alquiler relativo pagado "
        "por el lado largo sin revertir la estructura mayor. Cuando la sangría de "
        "los largos cruza su cuantil q de 336h y el precio rompe el mínimo de 4h "
        "con agresión vendedora taker, los largos tardíos liquidan a favor de la "
        "tendencia bajista."
    ),
    "regla": (
        "En 1h (sección VENTAS): sangra = media(funding, w_h)*(w_h/8) - 0,25*retorno(w_h). "
        "Si sangra >= cuantil(q, 336h) y el cierre rompe el mínimo de las 4 barras "
        "previas con vela bajista (c < o y tbuy/vol <= 0,49) -> corto. Stop en máximo "
        "de 10h (AEL) + colchón Q (1,0 o 1,5 ATR), TP en mínimo de 72h (1,8R a 4,0R), "
        "trailing k_tr * 1R, vigencia 36 barras."
    ),
    "prediccion": (
        "E > +0,25% neto por operación en entrenamiento dentro de BAJISTA con n >= 100 "
        "sumando las 8 monedas, PF >= 1,15 y exceso positivo sobre entradas cortas al "
        "azar en mercado bajista en al menos 6 de 8 monedas."
    ),
    "refuta_si": (
        "El exceso sobre el nulo bajista tiene p >= 0,05 o las salidas por SL dominan "
        "por encima del 55% de las operaciones."
    ),
    "tf": "1h",
    "calentamiento": 720,
    "variantes": [
        {"w_h": 60, "q": 0.75, "k_tr": 1.2},
        {"w_h": 60, "q": 0.82, "k_tr": 1.2},
        {"w_h": 48, "q": 0.75, "k_tr": 1.2},
        {"w_h": 60, "q": 0.75, "k_tr": 0.0},
    ],
}

VENT_PCT = 336
MAX_BARRAS = 36
MIN_1R = 0.006
MAX_1R = 0.060


def senales(df, w_h=60, q=0.75, k_tr=1.2):
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    periodos = w_h / 8.0
    renta = df["funding"].rolling(w_h, min_periods=w_h // 2).mean() * periodos
    ret = c / c.shift(w_h) - 1.0
    sangra = renta - 0.25 * ret

    alto = sangra.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q).shift(1)
    min_4 = l.rolling(4).min().shift(1)
    piso_72 = l.rolling(72).min().shift(1).to_numpy(float)

    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    cond_s = (sangra >= alto) & (c < min_4) & (c < o) & (ratio_tb <= 0.49)
    disparo_s = cond_s & ~cond_s.shift(1, fill_value=False)

    ael_s = h.rolling(10).max().to_numpy(float)
    cv = c.to_numpy(float)
    hv = h.to_numpy(float)
    lv = l.to_numpy(float)
    av = a.to_numpy(float)

    out = []
    for i in np.flatnonzero(disparo_s.to_numpy()):
        ci, ai, p72 = cv[i], av[i], piso_72[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(p72) and ci > 0 and ai > 0):
            continue
        q_mult = 1.5 if (hv[i] - lv[i]) > 1.4 * ai else 1.0
        sl = ael_s[i] + q_mult * ai
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(1.8 * d1r, min(4.0 * d1r, (ci - p72) / ci))
        tp = ci * (1.0 - dtp)
        tr = float(k_tr * d1r * ci) if k_tr > 0 else None
        out.append(Senal(int(i), -1, sl=float(sl), tp=float(tp), trail=tr, max_barras=MAX_BARRAS, tag="G007_S"))

    return out
