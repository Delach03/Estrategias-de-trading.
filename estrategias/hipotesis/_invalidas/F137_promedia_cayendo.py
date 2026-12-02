# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F137_promedia_cayendo",
    "seccion": "RANGO",
    "fuente": "_fuentes/liquidations - Stylized Model of the Squeeze and Retail Averaging Down Cascade.txt",
    "mecanismo": (
        "Con BTC lateral, el que compra una moneda que se desliza no rompe nada: esta PROMEDIANDO A "
        "LA BAJA. La ficha de liquidations marca como ingrediente nunca aislado la VELOCIDAD de "
        "acumulacion de la cohorte (no su nivel, que es F017 y murio con bruto ~ 0 y n > 10.000) y "
        "sostiene que el flujo resultante es CONTINUACION, no reversion: las liquidaciones se agrupan "
        "en una banda angosta delante del precio. Firma del retail: suma sin cruzar el spread "
        "(tbuy/vol bajo, compra pasiva en el bid). Pierde la cuenta apalancada que promedia: su "
        "liquidacion es una orden taker obligada e insensible al precio. No se arbitra porque quien "
        "toma el otro lado carga el mismo inventario y cobra por ello. Se entra ANTES del flush, con "
        "la cohorte abierta: entrar despues tumbo a F001 y F009. "
        "Macro: no mira el calendario; el posicionamiento es un estado de dias, no un evento."
    ),
    "regla": (
        "RANGO 1h, solo cortos. Barras cerradas <= i, entrada en apertura i+1. "
        "C1 (precio y flujo agresor): c[i-M] - c[i] >= u*ATR y tbuy[i]/vol[i] <= ag (compra pasiva). "
        "C2 (apalancamiento): d = largos_cuentas[i] - largos_cuentas[i-M]; d > 0, "
        "d >= rolling(480).quantile(q) de d, oi[i] >= oi[i-M] (posicion nueva, no cortos recomprando). "
        "Gatillo: c[i] < min(c[i-6..i-1]) y h[i]-l[i] <= 1.2*ATR (barra no explosiva). "
        "Descarte: vol_rel = vol[i]/mediana(vol[i-19..i]) < 0.7 -> sin senal. "
        "Stop: AEL = max(h[i-M..i]); colchon 1*ATR si vol_rel>=1.0 y ATR<=atr_q70, si no 1.5*ATR. "
        "sl = AEL + colchon*ATR. R = sl - c[i] en [0.8,3.5]*ATR y R/c >= 0.008. "
        "tp = min(l[i-Z+1..i]) (piso del lateral). c[i]-tp >= R (piso 1R). "
        "trail = trail_k*ATR si trail_k>0, si no None. max_barras = mb."
    ),
    "prediccion": (
        "120-220 operaciones en entrenamiento LATERAL, 8 monedas (largos_cuentas desde 2021-12; "
        "BTC desde 2020-09). Aciertos 38-42%, payoff 2.0-2.5 R, E >= +0.40% neto, PF >= 1.20, "
        "SR/op >= 0.22. Racha esperada ~ ln(170)/ln(1/0.60) ~ 10, hasta 18 por correlacion."
    ),
    "refuta_si": (
        "(1) n >= 120 con E <= 0 o PF < 1.15. "
        "(2) El subconjunto con d en el tercio BAJO rinde igual o mejor: la velocidad no era el discriminante. "
        "(3) La operacion pierde en promedio a las 12 barras: entramos despues del flush, no antes. "
        "(4) Mas del 60% de salidas por SL. "
        "(5) <= 5 de 7 monedas con dato sobre el nulo. "
        "(6) Racha muy por encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 700,
    "variantes": [
        {"M": 12, "u": 1.5, "q": 0.85, "ag": 0.45, "Z": 480, "trail_k": 0.0, "mb": 168},
        {"M": 24, "u": 2.0, "q": 0.85, "ag": 0.45, "Z": 480, "trail_k": 0.0, "mb": 168},
        {"M": 12, "u": 1.5, "q": 0.85, "ag": 0.45, "Z": 480, "trail_k": 2.0, "mb": 168},
    ],
}

_VENT_D = 480      # rolling quantile window for d (velocity of largos_cuentas)
_VENT_ATR_Q = 500  # rolling ATR quantile window
_VENT_VOL = 20
_TRIG_BARS = 6     # min(c[i-6..i-1])


def senales(df, M=12, u=1.5, q=0.85, ag=0.45, Z=480, trail_k=0.0, mb=168):
    c, o, h, l = df["c"], df["o"], df["h"], df["l"]
    vol, tbuy = df["vol"], df["tbuy"]
    lc = df["largos_cuentas"]
    oi = df["oi"]
    a = atr(df, 14)
    M, Z = int(M), int(Z)

    # C1: price drop of at least u*ATR over M bars, and passive buying (tbuy ratio low)
    c1_price = (c.shift(M) - c) >= float(u) * a
    tbuy_r = tbuy / vol.where(vol > 0, np.nan)
    c1_flow = tbuy_r <= float(ag)
    c1 = c1_price & c1_flow

    # C2: velocity of retail accumulation in top (1-q) of its own distribution, OI rising
    d = lc.diff(M)
    d_thresh = d.rolling(_VENT_D, min_periods=_VENT_D).quantile(q)
    c2 = (d > 0) & (d >= d_thresh) & (oi >= oi.shift(M))

    # Trigger: break below last 6 bars minimum AND non-explosive bar
    c_min6 = c.shift(1).rolling(_TRIG_BARS, min_periods=_TRIG_BARS).min()
    trig = (c < c_min6) & ((h - l) <= 1.2 * a)

    # Volume filter: anchor is not reliable without sufficient activity
    vol_med = vol.rolling(_VENT_VOL, min_periods=_VENT_VOL).median()
    vol_rel_s = vol / vol_med.where(vol_med > 0)
    vol_ok = vol_rel_s >= 0.7

    cond = (c1 & c2 & trig & vol_ok).to_numpy()

    # Precomputed arrays
    cv = c.to_numpy(float)
    av = a.to_numpy(float)
    vol_relv = vol_rel_s.to_numpy(float)

    # AEL: highest high from i-M to i (ceiling where retail averaged from)
    aelv = h.rolling(M + 1, min_periods=M + 1).max().to_numpy(float)

    atr_q70v = a.rolling(_VENT_ATR_Q, min_periods=_VENT_ATR_Q).quantile(0.70).to_numpy(float)

    # Target: floor of lateral range (where liquidations cluster)
    tpv = l.rolling(Z, min_periods=Z).min().to_numpy(float)

    out = []
    for i in np.flatnonzero(cond):
        i = int(i)
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and ci > 0 and np.isfinite(ai) and ai > 0):
            continue

        ael_i = aelv[i]
        if not np.isfinite(ael_i):
            continue

        vr_i = vol_relv[i]
        atr_q_i = atr_q70v[i]
        if np.isfinite(vr_i) and np.isfinite(atr_q_i) and vr_i >= 1.0 and ai <= atr_q_i:
            colchon = 1.0
        else:
            colchon = 1.5

        sl = ael_i + colchon * ai
        R = sl - ci
        if not (np.isfinite(R) and R > 0):
            continue
        if R < 0.8 * ai or R > 3.5 * ai:
            continue
        if R / ci < 0.008:
            continue

        tp_i = tpv[i]
        if not (np.isfinite(tp_i) and tp_i < ci):
            continue
        if ci - tp_i < R:
            continue

        trail_v = float(trail_k) * ai if trail_k > 0 else None
        out.append(Senal(i, -1, sl=float(sl), tp=float(tp_i),
                         trail=trail_v, max_barras=int(mb), tag="F137"))
    return out
