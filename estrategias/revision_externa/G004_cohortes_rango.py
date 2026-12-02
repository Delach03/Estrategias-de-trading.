# -*- coding: utf-8 -*-
"""F046 / G004 — Cohortes en Rango: rechazo de extremo con brecha ballenas vs retail (1h, RANGO).

Rama hija de F008_cohortes adaptada al Manual del 5-nov (9 pasos + sección RANGO):
1. Sección: RANGO (BTC 90d en LATERAL [-15%, +15%], opera ambos lados).
2. Señal primaria: Brecha estandarizada z(largos_top_posicion, w) - z(largos_cuentas, w)
   por encima de su cuantil q (o debajo de 1-q) en ventana móvil de 240h.
3. Gatillo en 1h: El precio testea el tercio inferior/superior del canal de n_c horas y
   cierra revirtiendo en dirección de la plata grande (c > o y c > c[i-1] para largos;
   c < o y c < c[i-1] para cortos) con flujo taker acompañando.
4. Nivel AEL: Extremo de las últimas 8 barras (mínimo para largos, máximo para cortos).
5. Colchón Q: 1.0 * ATR(14) normal o 1.5 * ATR(14) cuando el rango de la vela supera
   1.4 * ATR(14), con piso de distancia 1R >= 0.6% (5x costo ida y vuelta).
6. Salida coherente: TP en el borde opuesto del canal de n_c horas (acotado entre
   1.8R y 3.5R), trailing de k_tr * 1R y vigencia de 36 barras (36h).
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F046_cohortes_rango",
    "seccion": "RANGO",
    "deriva_de": "F008_cohortes",
    "mecanismo": (
        "En mercado LATERAL (sección RANGO), las visitas a los bordes del canal de "
        "n_c horas inducen persecución tardía o capitulación de cuentas minoristas "
        "(largos_cuentas) mientras las cuentas grandes ponderadas por tamaño "
        "(largos_top_posicion) absorben en sentido contrario. Cuando una vela de 1h "
        "rechaza el borde del canal cerrando a favor de la cohorte grande, la "
        "multitud atrapada en el extremo debe cerrar a mercado empujando el precio "
        "de regreso hacia el borde opuesto del rango."
    ),
    "regla": (
        "En 1h (sección RANGO): brecha = z(largos_top_posicion, w) - z(largos_cuentas, w). "
        "Si brecha >= cuantil(q, 240h), el mínimo de 4h tocó el 35% inferior del canal "
        "de n_c horas y la vela cierra alcista (c > o, c > c[-1], tbuy/vol >= 0,50) -> "
        "largo; espejo en el 35% superior con brecha <= cuantil(1-q, 240h) -> corto. "
        "Stop en extremo de 8h (AEL) +/- colchón Q (1,0 o 1,5 ATR), TP en el borde "
        "opuesto del canal (1,8R a 3,5R), trailing k_tr * 1R, vigencia 36 barras."
    ),
    "prediccion": (
        "E > +0,25% neto por operación en entrenamiento dentro de LATERAL con n >= 100 "
        "sumando las 8 monedas, PF >= 1,15, exceso positivo sobre el nulo de igual "
        "régimen y dirección en al menos 6 de 8 monedas, y ambos lados aportando."
    ),
    "refuta_si": (
        "La expectativa en LATERAL es <= 0, el exceso sobre el nulo no supera p < 0,05 "
        "o las salidas por SL superan el 60% de las operaciones mostrando que el borde "
        "del canal de n_c horas no frena el recorrido."
    ),
    "tf": "1h",
    "calentamiento": 720,
    "variantes": [
        {"w": 168, "q": 0.80, "n_c": 36, "k_tr": 1.2},
        {"w": 168, "q": 0.85, "n_c": 36, "k_tr": 1.2},
        {"w": 120, "q": 0.80, "n_c": 48, "k_tr": 1.2},
        {"w": 168, "q": 0.80, "n_c": 36, "k_tr": 0.0},
    ],
}

VENT_Q = 240
MAX_BARRAS = 36
MIN_1R = 0.006
MAX_1R = 0.055


def _z(s, w):
    m = s.rolling(w, min_periods=w // 2).mean()
    d = s.rolling(w, min_periods=w // 2).std()
    return ((s - m) / d).where(d > 1e-12)


def senales(df, w=168, q=0.80, n_c=36, k_tr=1.2):
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    brecha = _z(df["largos_top_posicion"], w) - _z(df["largos_cuentas"], w)
    u_alto = brecha.rolling(VENT_Q, min_periods=VENT_Q // 2).quantile(q).shift(1)
    u_bajo = brecha.rolling(VENT_Q, min_periods=VENT_Q // 2).quantile(1.0 - q).shift(1)

    techo_c = h.rolling(n_c).max().shift(1)
    piso_c = l.rolling(n_c).min().shift(1)
    ancho_c = (techo_c - piso_c).where((techo_c - piso_c) > 0)

    min_4 = l.rolling(4).min()
    max_4 = h.rolling(4).max()
    pos_min = (min_4 - piso_c) / ancho_c
    pos_max = (max_4 - piso_c) / ancho_c
    pos_c = (c - piso_c) / ancho_c

    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    vela_alc = (c > o) & (c > c.shift(1)) & (ratio_tb >= 0.50)
    vela_baj = (c < o) & (c < c.shift(1)) & (ratio_tb <= 0.50)

    cond_l = (brecha >= u_alto) & (pos_min <= 0.35) & (pos_c <= 0.65) & vela_alc
    cond_s = (brecha <= u_bajo) & (pos_max >= 0.65) & (pos_c >= 0.35) & vela_baj

    disparo_l = cond_l & ~cond_l.shift(1, fill_value=False)
    disparo_s = cond_s & ~cond_s.shift(1, fill_value=False)

    ael_l = l.rolling(8).min().to_numpy(float)
    ael_s = h.rolling(8).max().to_numpy(float)
    cv = c.to_numpy(float)
    hv = h.to_numpy(float)
    lv = l.to_numpy(float)
    av = a.to_numpy(float)
    tv = techo_c.to_numpy(float)
    pv = piso_c.to_numpy(float)

    out = []
    for i in np.flatnonzero(disparo_l.to_numpy()):
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0 and np.isfinite(tv[i])):
            continue
        q_mult = 1.5 if (hv[i] - lv[i]) > 1.4 * ai else 1.0
        sl = ael_l[i] - q_mult * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(1.8 * d1r, min(3.5 * d1r, (tv[i] - ci) / ci))
        tp = ci * (1.0 + dtp)
        tr = float(k_tr * d1r * ci) if k_tr > 0 else None
        out.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), trail=tr, max_barras=MAX_BARRAS, tag="G004_L"))

    for i in np.flatnonzero(disparo_s.to_numpy()):
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0 and np.isfinite(pv[i])):
            continue
        q_mult = 1.5 if (hv[i] - lv[i]) > 1.4 * ai else 1.0
        sl = ael_s[i] + q_mult * ai
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(1.8 * d1r, min(3.5 * d1r, (ci - pv[i]) / ci))
        tp = ci * (1.0 - dtp)
        tr = float(k_tr * d1r * ci) if k_tr > 0 else None
        out.append(Senal(int(i), -1, sl=float(sl), tp=float(tp), trail=tr, max_barras=MAX_BARRAS, tag="G004_S"))

    return sorted(out, key=lambda s: s.i)
