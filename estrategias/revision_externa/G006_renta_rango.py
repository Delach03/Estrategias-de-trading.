# -*- coding: utf-8 -*-
"""F048 / G006 — Renta Sangrante en Rango: agotamiento de carry con gatillo horario (1h, RANGO).

Rama hija de F010_renta adaptada al Manual del 5-nov (9 pasos + sección RANGO):
1. Sección: RANGO (BTC 90d en LATERAL [-15%, +15%], opera ambos lados).
2. Señal primaria: Integral del funding pagado en w_h horas menos el retorno del
   mismo tramo (sangria = renta - ret). Cuando en un mercado LATERAL la sangría
   supera su cuantil q de 336h, el lado cargado pagó alquiler sin recibir avance.
3. Gatillo en 1h: Pérdida del soporte/resistencia de corto plazo o rechazo horario
   en contra del lado que sangra con confirmación de flujo taker (tbuy/vol).
4. Nivel AEL: Extremo de las últimas 8 barras de 1h detrás de la entrada.
5. Colchón Q: 1.5 * ATR(14) cuando la barra cae en ventana de cobro de funding
   (horas 00, 01, 08, 09, 16, 17 UTC) o 1.0 * ATR(14) fuera de ella, con 1R >= 0.6%.
6. Salida coherente: TP en el extremo opuesto de 36h (acotado entre 1.8R y 3.5R),
   trailing opcional y vigencia max_b en 1h.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F048_renta_rango",
    "seccion": "RANGO",
    "deriva_de": "F010_renta",
    "mecanismo": (
        "En mercado LATERAL (sección RANGO), el apalancado que paga funding durante "
        "w_h horas sin que el precio avance a su favor sufre una sangría contable "
        "que drena su margen cada 8 horas. Cuando esa sangría cruza su cuantil q de "
        "336h y el precio gira en 1h con flujo taker en contra del lado cargado, el "
        "cierre por agotamiento de carry empuja el precio hacia el otro extremo del rango."
    ),
    "regla": (
        "En 1h (sección RANGO): sangra = media(funding, w_h)*(w_h/8) - retorno(w_h). "
        "Si sangra >= cuantil(q, 336h) con sangría material y vela de 1h bajista con "
        "tbuy/vol <= 0,50 -> corto; espejo cuando sangra <= cuantil(1-q, 336h) y vela "
        "alcista con tbuy/vol >= 0,50 -> largo. Stop en extremo de 8h (AEL) +/- colchón "
        "Q (1,5 ATR en horas de corte de funding 00/08/16 UTC, 1,0 ATR resto), TP en "
        "extremo opuesto de 36h (1,8R a 3,5R), vigencia max_b barras."
    ),
    "prediccion": (
        "E > +0,25% neto por operación en entrenamiento dentro de LATERAL con n >= 100 "
        "sumando las 8 monedas, PF >= 1,15 y exceso positivo sobre el nulo lateral en "
        "al menos 6 de 8 monedas."
    ),
    "refuta_si": (
        "El exceso sobre el nulo en LATERAL tiene p >= 0,05 o el lado que sangra por "
        "carry continúa ganando en dirección de su posición en lugar de capitular."
    ),
    "tf": "1h",
    "calentamiento": 720,
    "variantes": [
        {"w_h": 72, "q": 0.82, "max_b": 36},
        {"w_h": 72, "q": 0.88, "max_b": 36},
        {"w_h": 48, "q": 0.82, "max_b": 24},
        {"w_h": 96, "q": 0.82, "max_b": 48},
    ],
}

VENT_PCT = 336
MIN_1R = 0.006
MAX_1R = 0.055


def senales(df, w_h=72, q=0.82, max_b=36):
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    periodos = w_h / 8.0
    renta = df["funding"].rolling(w_h, min_periods=w_h // 2).mean() * periodos
    ret = c / c.shift(w_h) - 1.0
    sangra = renta - 0.5 * ret

    alto = sangra.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q).shift(1)
    bajo = sangra.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(1.0 - q).shift(1)

    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    vela_baj = (c < o) & (c < c.shift(1)) & (ratio_tb <= 0.50)
    vela_alc = (c > o) & (c > c.shift(1)) & (ratio_tb >= 0.50)

    cond_s = (sangra >= alto) & (renta > 0) & vela_baj
    cond_l = (sangra <= bajo) & (renta < 0) & vela_alc

    disparo_s = cond_s & ~cond_s.shift(1, fill_value=False)
    disparo_l = cond_l & ~cond_l.shift(1, fill_value=False)

    ael_s = h.rolling(8).max().to_numpy(float)
    ael_l = l.rolling(8).min().to_numpy(float)
    piso_36 = l.rolling(36).min().shift(1).to_numpy(float)
    techo_36 = h.rolling(36).max().shift(1).to_numpy(float)
    hora_utc = pd.to_datetime(df["t"], unit="ms", utc=True).dt.hour.to_numpy(int)

    cv = c.to_numpy(float)
    av = a.to_numpy(float)

    out = []
    for i in np.flatnonzero(disparo_s.to_numpy()):
        ci, ai, p36 = cv[i], av[i], piso_36[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(p36) and ci > 0 and ai > 0):
            continue
        q_mult = 1.5 if hora_utc[i] in (0, 1, 8, 9, 16, 17) else 1.0
        sl = ael_s[i] + q_mult * ai
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(1.8 * d1r, min(3.5 * d1r, (ci - p36) / ci))
        tp = ci * (1.0 - dtp)
        out.append(Senal(int(i), -1, sl=float(sl), tp=float(tp), max_barras=int(max_b), tag="G006_S"))

    for i in np.flatnonzero(disparo_l.to_numpy()):
        ci, ai, t36 = cv[i], av[i], techo_36[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(t36) and ci > 0 and ai > 0):
            continue
        q_mult = 1.5 if hora_utc[i] in (0, 1, 8, 9, 16, 17) else 1.0
        sl = ael_l[i] - q_mult * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(1.8 * d1r, min(3.5 * d1r, (t36 - ci) / ci))
        tp = ci * (1.0 + dtp)
        out.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), max_barras=int(max_b), tag="G006_L"))

    return sorted(out, key=lambda s: s.i)
