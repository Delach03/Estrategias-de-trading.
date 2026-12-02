# -*- coding: utf-8 -*-
"""F054 / G012 — Cohortes en Compras: brecha institucional + ruptura de retroceso (1h, COMPRAS).

Rama hija de F008_cohortes adaptada al Manual del 5-nov (9 pasos + sección COMPRAS):
1. Sección: COMPRAS (BTC 90d en ALCISTA > +15%, opera solo largos dir = 1).
2. Señal primaria: Brecha estandarizada z(largos_top_posicion, w) - z(largos_cuentas, w)
   ubicada por encima de su cuantil q en ventana móvil de 240h, indicando que las
   cuentas grandes acumulan largos mientras el retail duda o toma ganancias.
3. Gatillo en 1h: Tras un retroceso o consolidación intradía, el precio rompe al
   alza el máximo de las últimas n_g barras con vela alcista (c > o) y flujo taker
   comprador (tbuy/vol >= 0.51).
4. Nivel AEL: Mínimo estructural de las últimas 10 barras de 1h.
5. Colchón Q: 1.5 * ATR(14) si la barra de ruptura supera 1.4 * ATR(14) o 1.0 * ATR(14)
   en caso normal, con piso de distancia 1R >= 0.6%.
6. Salida coherente: TP hacia el máximo de 72h proyectado (entre 2.0R y 4.0R),
   trailing opcional k_tr * 1R y vigencia de 48 barras.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F054_cohortes_compras",
    "seccion": "COMPRAS",
    "deriva_de": "F008_cohortes",
    "mecanismo": (
        "En régimen ALCISTA (sección COMPRAS), cuando las cuentas grandes ponderadas "
        "por tamaño (largos_top_posicion) amplían su ventaja sobre las cuentas "
        "minoristas (largos_cuentas) durante una pausa del precio, el inventario "
        "queda concentrado en manos fuertes. Al romper el máximo de n_g horas con "
        "flujo comprador taker, los minoristas sub-expuestos y cortos intradía "
        "deben correr detrás del precio."
    ),
    "regla": (
        "En 1h (sección COMPRAS): brecha = z(largos_top_posicion, w) - z(largos_cuentas, w). "
        "Si brecha >= cuantil(q, 240h) y el cierre supera el máximo de las n_g "
        "barras previas con vela alcista (c > o y tbuy/vol >= 0,51) -> largo. Stop "
        "en mínimo de 10h (AEL) menos colchón Q (1,0 o 1,5 ATR), TP entre 2,0R y "
        "4,0R, trailing k_tr * 1R, vigencia 48 barras."
    ),
    "prediccion": (
        "E > +0,30% neto por operación en entrenamiento dentro de ALCISTA con n >= 100 "
        "sumando las 8 monedas, PF >= 1,20 y exceso positivo sobre el nulo alcista en "
        "al menos 6 de 8 monedas."
    ),
    "refuta_si": (
        "El exceso sobre el nulo alcista tiene p >= 0,05 o la expectativa cae por "
        "debajo de +0,15% al descontar costos."
    ),
    "tf": "1h",
    "calentamiento": 720,
    "variantes": [
        {"w": 168, "q": 0.75, "n_g": 6, "k_tr": 1.2},
        {"w": 168, "q": 0.80, "n_g": 6, "k_tr": 1.2},
        {"w": 120, "q": 0.75, "n_g": 8, "k_tr": 1.2},
        {"w": 168, "q": 0.75, "n_g": 6, "k_tr": 0.0},
    ],
}

VENT_Q = 240
MAX_BARRAS = 48
MIN_1R = 0.006
MAX_1R = 0.060


def _z(s, w):
    m = s.rolling(w, min_periods=w // 2).mean()
    d = s.rolling(w, min_periods=w // 2).std()
    return ((s - m) / d).where(d > 1e-12)


def senales(df, w=168, q=0.75, n_g=6, k_tr=1.2):
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    brecha = _z(df["largos_top_posicion"], w) - _z(df["largos_cuentas"], w)
    u_alto = brecha.rolling(VENT_Q, min_periods=VENT_Q // 2).quantile(q).shift(1)

    max_g = h.rolling(n_g).max().shift(1)
    techo_72 = h.rolling(72).max().shift(1).to_numpy(float)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    cond_l = (brecha >= u_alto) & (c > max_g) & (c > o) & (ratio_tb >= 0.51)
    disparo_l = cond_l & ~cond_l.shift(1, fill_value=False)

    ael_l = l.rolling(10).min().to_numpy(float)
    cv = c.to_numpy(float)
    hv = h.to_numpy(float)
    lv = l.to_numpy(float)
    av = a.to_numpy(float)

    out = []
    for i in np.flatnonzero(disparo_l.to_numpy()):
        ci, ai, t72 = cv[i], av[i], techo_72[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(t72) and ci > 0 and ai > 0):
            continue
        q_mult = 1.5 if (hv[i] - lv[i]) > 1.4 * ai else 1.0
        sl = ael_l[i] - q_mult * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue
        dtp = max(2.0 * d1r, min(4.0 * d1r, (t72 - ci) / ci + 1.5 * d1r))
        tp = ci * (1.0 + dtp)
        tr = float(k_tr * d1r * ci) if k_tr > 0 else None
        out.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), trail=tr, max_barras=MAX_BARRAS, tag="G012_L"))

    return out
