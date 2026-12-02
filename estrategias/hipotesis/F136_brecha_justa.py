# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F136_brecha_justa",
    "seccion": "RANGO",
    "mecanismo": (
        "BTC explica ~74% del movimiento de las 8 monedas. Lo que una moneda avanza en W barras "
        "POR ENCIMA de beta*BTC no es factor comun: con BTC lateral es demanda local de rotacion, "
        "apalancada. Dos marcas lo confirman: el oi no bajo desde el inicio del tramo (si hubieran "
        "tomado ganancia, caeria: la cohorte sigue abierta) y el funding es positivo (el largo paga "
        "cada 8 h; el corto cobra). Ese comprador no tiene ancla: su precio lo justificaba el propio "
        "movimiento, y cuando se corta su salida lo devuelve al unico ancla observable, el implicito "
        "en BTC. No se arbitra: el carry delta-neutral cobra el funding pero NO empuja el precio al "
        "ancla; el flujo que cierra la brecha es la salida de la cohorte. "
        "Macro: no mira el calendario; un dato programado es repricing de factor comun y aparece en "
        "beta*BTC, no en el residuo: el filtro seria redundante."
    ),
    "regla": (
        "RANGO 1h, solo cortos. Barras cerradas <= i, entrada en apertura i+1. "
        "Beta: cov(Dlc,Dlb)/var(Dlb) rolling(240) sobre diferencias, .shift(W+1), recortada [0.3,3]. "
        "g = (log c[i] - log c[i-W]) - beta * (log btc_c[i] - log btc_c[i-W]). "
        "C1 (precio relativo): g >= rolling(480).quantile(q) y g >= g_min. "
        "C2 (apalancamiento): oi[i] >= oi[i-W] y funding[i] > 0. "
        "Gatillo: c[i] < min(c[i-m..i-1]) y c[i] < o[i]. "
        "Descarte Q: tbuy/vol >= 0.55 -> sin senal. "
        "Stop: AEL = max(h[i-24..i]); colchon 1*ATR si vol_rel>=1.0 y ATR<=atr_q70, si no 1.5*ATR. "
        "sl = AEL + colchon*ATR. R = sl - c[i] en [0.8,3.5]*ATR y R/c >= 0.008. "
        "tp = c[i]*exp(-g) (precio implicito en BTC). c[i]-tp >= R (piso 1R). "
        "trail = trail_k*ATR si trail_k>0, si no None. max_barras = mb."
    ),
    "prediccion": (
        "110-200 operaciones en entrenamiento LATERAL, 7 monedas (BTC no opera: brecha=0 por "
        "construccion). Aciertos 35-40%, payoff 1.8-2.5 R, E >= +0.35% neto, PF >= 1.20, "
        "SR/op >= 0.22. R tipico 1.5-3% del precio. "
        "Racha esperada ~ ln(150)/ln(1/0.63) ~ 11, hasta 18 por correlacion entre monedas."
    ),
    "refuta_si": (
        "(1) n >= 120 con E <= 0 o PF < 1.15. "
        "(2) El subconjunto con oi[i] < oi[i-W] rinde igual o mejor: la retencion de OI no era el discriminante. "
        "(3) Menos del 20% de salidas por TP: la brecha no se cierra contra el ancla de BTC. "
        "(4) Mas del 55% de salidas por SL con colchon 1.5 ATR: el sobrepaso era repricing real. "
        "(5) <= 5 de 7 monedas sobre el nulo. "
        "(6) Racha muy por encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 900,
    "variantes": [
        {"W": 72, "q": 0.85, "g_min": 0.03, "m": 8, "trail_k": 0.0, "mb": 240},
        {"W": 48, "q": 0.85, "g_min": 0.03, "m": 8, "trail_k": 0.0, "mb": 240},
        {"W": 72, "q": 0.85, "g_min": 0.03, "m": 8, "trail_k": 2.0, "mb": 240},
    ],
}

_NOMBRES_BTC = ("btc_c", "btc_close", "btc_cierre", "btc_precio", "c_btc")
_VENT_B = 240      # rolling beta window
_VENT_G = 480      # rolling quantile window for g
_VENT_ATR_Q = 500  # rolling ATR quantile window
_AEL_BARS = 25     # max(h[i-24..i]) = 25 bars
_VENT_VOL = 20
_B_MIN, _B_MAX = 0.3, 3.0


def _btc_col(df):
    for nom in _NOMBRES_BTC:
        if nom in df.columns:
            s = pd.to_numeric(df[nom], errors="coerce")
            if s.notna().sum() > _VENT_B:
                return s
    return None


def senales(df, W=72, q=0.85, g_min=0.03, m=8, trail_k=0.0, mb=240):
    cb = _btc_col(df)
    if cb is None:
        return []

    c, o, h = df["c"], df["o"], df["h"]
    vol, tbuy = df["vol"], df["tbuy"]
    oi, funding = df["oi"], df["funding"]
    a = atr(df, 14)
    W, m = int(W), int(m)

    lb = np.log(cb.where(cb > 0))
    lc = np.log(c.where(c > 0))
    rb = lb.diff()
    rc = lc.diff()

    # Beta: cov(rc,rb)/var(rb) on rolling 240 bars, shifted W+1 to exclude the measured tramo
    _rb2 = (rb * rb).rolling(_VENT_B, min_periods=_VENT_B).mean()
    _rb_m = rb.rolling(_VENT_B, min_periods=_VENT_B).mean()
    _rc_m = rc.rolling(_VENT_B, min_periods=_VENT_B).mean()
    _rc_rb = (rc * rb).rolling(_VENT_B, min_periods=_VENT_B).mean()
    _vx = _rb2 - _rb_m ** 2
    beta_s = ((_rc_rb - _rb_m * _rc_m) / _vx.where(_vx > 0)).shift(W + 1).clip(_B_MIN, _B_MAX)

    m_c = lc.diff(W)
    m_b = lb.diff(W)
    g = m_c - beta_s * m_b

    # C1: g in top (1-q) of its own rolling distribution AND above g_min
    g_thresh = g.rolling(_VENT_G, min_periods=_VENT_G).quantile(q)
    c1 = (g >= g_thresh) & (g >= float(g_min))

    # C2: retained OI (cohorte still open) and positive funding (long pays)
    c2 = (oi >= oi.shift(W)) & (funding > 0)

    # Trigger: price breaks below last m bars minimum AND bearish close
    c_min_prev = c.shift(1).rolling(m, min_periods=m).min()
    trig = (c < c_min_prev) & (c < o)

    # Discard: aggressive buyer still dominant -> no short
    tbuy_r = tbuy / vol.where(vol > 0, np.nan)
    q_ok = tbuy_r < 0.55

    cond = (c1 & c2 & trig & q_ok).to_numpy()

    # Precomputed arrays
    cv = c.to_numpy(float)
    av = a.to_numpy(float)
    gv = g.to_numpy(float)

    ael_s = h.rolling(_AEL_BARS, min_periods=_AEL_BARS).max()
    aelv = ael_s.to_numpy(float)

    vol_med = vol.rolling(_VENT_VOL, min_periods=_VENT_VOL).median()
    vol_relv = (vol / vol_med.where(vol_med > 0)).to_numpy(float)

    atr_q70v = a.rolling(_VENT_ATR_Q, min_periods=_VENT_ATR_Q).quantile(0.70).to_numpy(float)

    out = []
    for i in np.flatnonzero(cond):
        i = int(i)
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and ci > 0 and np.isfinite(ai) and ai > 0):
            continue
        gi = gv[i]
        if not np.isfinite(gi):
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

        tp = ci * np.exp(-gi)
        if not (np.isfinite(tp) and tp < ci):
            continue
        if ci - tp < R:
            continue

        trail_v = float(trail_k) * ai if trail_k > 0 else None
        out.append(Senal(i, -1, sl=float(sl), tp=float(tp),
                         trail=trail_v, max_barras=int(mb), tag="F136"))
    return out
