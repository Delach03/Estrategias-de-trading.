# -*- coding: utf-8 -*-
"""F051 / G009 — Rebalanceo de Volatilidad en Rango: choque y reversión en LATERAL (1h, RANGO).

Rama hija de F035_rebalanceo adaptada al Manual del 5-nov (9 pasos + sección RANGO):
1. Sección: RANGO (BTC 90d en LATERAL [-15%, +15%], opera ambos lados).
2. Señal primaria: Razón entre volatilidad realizada corta (m_c horas) y larga
   (L_h horas). En el diagnóstico de entrenamiento de F035, el régimen LATERAL fue
   el de mayor expectativa (+1,96%). Cuando en LATERAL la razón RV_corta / RV_larga
   entra en el cuantil superior 1-q y supera 1 + banda tras un estiramiento hacia el
   borde del canal de 48h, los mandatos de vol-targeting deben recortar exposición,
   agotando el movimiento.
3. Gatillo en 1h: Vela de rechazo horario en el tercio extremo del canal de 48h con
   flujo taker opuesto al estiramiento.
4. Nivel AEL: Extremo de las últimas 8 barras de 1h detrás de la entrada.
5. Colchón Q: 1.5 * ATR(14) si razon_rv > 1.35 o 1.0 * ATR(14) en choque moderado,
   con piso de distancia 1R >= 0.6%.
6. Salida coherente: TP en el borde opuesto del canal de 48h (acotado entre 1.8R y
   3.5R) y vigencia max_b barras.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F051_rebalanceo_rango",
    "seccion": "RANGO",
    "deriva_de": "F035_rebalanceo",
    "mecanismo": (
        "En mercado LATERAL (sección RANGO), un salto de la volatilidad realizada "
        "corta frente a la de base (RV_corta / RV_larga >= 1 + banda y en el cuantil "
        "1-q de 240h) hacia el borde del canal de 48h obliga a los mandatos de "
        "volatilidad objetivo y motores de margen a reducir exposición. Al cerrarse "
        "una vela horaria de rechazo en el borde con flujo taker opuesto, el desarme "
        "devuelve el precio hacia el centro y borde opuesto del rango."
    ),
    "regla": (
        "En 1h (sección RANGO): razon = std(log_ret, m_c) / std(log_ret, L_h). Si "
        "razon >= cuantil(1-q, 240h) y >= 1,15: cuando el mínimo de 4h tocó el 35% "
        "inferior del canal de 48h y la vela cierra alcista con tbuy/vol >= 0,50 -> "
        "largo; cuando el máximo de 4h tocó el 35% superior y la vela cierra bajista "
        "con tbuy/vol <= 0,50 -> corto. Stop en extremo de 8h (AEL) +/- colchón Q "
        "(1,0 o 1,5 ATR), TP en borde opuesto de 48h (1,8R a 3,5R), vigencia max_b."
    ),
    "prediccion": (
        "E > +0,25% neto por operación en entrenamiento dentro de LATERAL con n >= 100 "
        "sumando las 8 monedas, PF >= 1,15 y exceso positivo sobre el nulo lateral en "
        "al menos 6 de 8 monedas."
    ),
    "refuta_si": (
        "El exceso sobre el nulo en LATERAL tiene p >= 0,05 o el pico de volatilidad "
        "continúa rompiendo el rango en más del 55% de las señales."
    ),
    "tf": "1h",
    "calentamiento": 720,
    "variantes": [
        {"m_c": 36, "L_h": 240, "q": 0.25, "max_b": 36},
        {"m_c": 48, "L_h": 240, "q": 0.25, "max_b": 36},
        {"m_c": 36, "L_h": 240, "q": 0.20, "max_b": 24},
        {"m_c": 48, "L_h": 360, "q": 0.25, "max_b": 48},
    ],
}

VENT_PCT = 240
BANDA = 0.12
MIN_1R = 0.006
MAX_1R = 0.055


def senales(df, m_c=36, L_h=240, q=0.25, max_b=36):
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    lr = np.log(c / c.shift(1))
    vol_c = lr.rolling(m_c).std()
    vol_l = lr.rolling(L_h).std()
    razon = (vol_c / vol_l).where(vol_l > 1e-12)

    alto = razon.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(1.0 - q).shift(1)
    expande = (razon >= alto) & (razon >= 1.0 + BANDA)

    techo_48 = h.rolling(48).max().shift(1)
    piso_48 = l.rolling(48).min().shift(1)
    ancho_48 = (techo_48 - piso_48).where((techo_48 - piso_48) > 0)

    pos_min = (l.rolling(4).min() - piso_48) / ancho_48
    pos_max = (h.rolling(4).max() - piso_48) / ancho_48
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    cond_l = expande & (pos_min <= 0.35) & (c > o) & (c > c.shift(1)) & (ratio_tb >= 0.50)
    cond_s = expande & (pos_max >= 0.65) & (c < o) & (c < c.shift(1)) & (ratio_tb <= 0.50)

    disparo_l = cond_l & ~cond_l.shift(1, fill_value=False)
    disparo_s = cond_s & ~cond_s.shift(1, fill_value=False)

    ael_l = l.rolling(8).min().to_numpy(float)
    ael_s = h.rolling(8).max().to_numpy(float)
    cv = c.to_numpy(float)
    av = a.to_numpy(float)
    rv = razon.to_numpy(float)
    tv = techo_48.to_numpy(float)
    pv = piso_48.to_numpy(float)

    out = []
    for i in np.flatnonzero(disparo_l.to_numpy()):
        ci, ai, t48 = cv[i], av[i], tv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(t48) and ci > 0 and ai > 0):
            continue
        q_mult = 1.5 if rv[i] > 1.35 else 1.0
        sl = ael_l[i] - q_mult * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(1.8 * d1r, min(3.5 * d1r, (t48 - ci) / ci))
        tp = ci * (1.0 + dtp)
        out.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), max_barras=int(max_b), tag="G009_L"))

    for i in np.flatnonzero(disparo_s.to_numpy()):
        ci, ai, p48 = cv[i], av[i], pv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(p48) and ci > 0 and ai > 0):
            continue
        q_mult = 1.5 if rv[i] > 1.35 else 1.0
        sl = ael_s[i] + q_mult * ai
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(1.8 * d1r, min(3.5 * d1r, (ci - p48) / ci))
        tp = ci * (1.0 - dtp)
        out.append(Senal(int(i), -1, sl=float(sl), tp=float(tp), max_barras=int(max_b), tag="G009_S"))

    return sorted(out, key=lambda s: s.i)
