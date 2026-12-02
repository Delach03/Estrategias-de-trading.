# -*- coding: utf-8 -*-
"""G015 — Distribución en Zona Cara con Secado y Giro (1h, VENTAS).

Propuesta para revisión externa (6-nov-2026) siguiendo LEEME_GEMINI (R1-R11) y el Manual de 9 pasos:
- Sección: VENTAS (BTC 90d en BAJISTA < -15%, opera únicamente cortos dir = -1).
- Mecanismo ortogonal a F049_renta_ventas (no requiere funding positivo alto; en mercados bajistas
  profundos el funding suele ser neutro/negativo tras las primeras liquidaciones y F049 queda inactiva).
- Confluencia REAL de 3 filas distintas de la hoja Confluencias (2 VERDES poco exploradas):
  1. Zona barata vs cara (VERDE, 3 usos): rebote intermedio lleva el precio a la mitad cara (Premium
     >= 0,52) del rango de n_d horas, manteniéndose debajo del techo estructural de 240h.
  2. Secado / pausa (amarillo, 10 usos): agotamiento del flujo comprador en zona cara (el volumen
     comprador taker de las últimas 3 barras cae por debajo del 92% de su media de 24h).
  3. Primer aviso de giro / CHoCH (VERDE, 0 usos): primer máximo más bajo confirmado con
     efficiency_ratio(c, 16) <= 0,55 y cierre de 1h que perfora el mínimo de m_q barras con
     mayoría vendedora taker (tbuy/vol <= 0,49).
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr, efficiency_ratio
from estrategias.motor import Senal

FICHA = {
    "nombre": "G015_distribucion_retest",
    "seccion": "VENTAS",
    "deriva_de": None,
    "mecanismo": (
        "En régimen BAJISTA (sección VENTAS), los rebotes que alcanzan la mitad superior (Premium >= 0,52) "
        "del rango de n_d horas sin romper la estructura mayor de 10 días son impulsados por cierres de "
        "cortos tácticos y cazadores de pisos. A diferencia de F049_renta_ventas (que exige sangría de "
        "funding y queda apagada cuando en pleno mercado bajista el funding es neutro o negativo), esta "
        "hipótesis identifica el agotamiento directo de la demanda cuando en zona cara el flujo comprador "
        "taker se seca (media de 3h < 0,92x su media de 24h) y el precio marca su primer aviso de giro "
        "(máximo más bajo con caída del Efficiency Ratio y ruptura del soporte de m_q horas con agresión "
        "vendedora). Quienes compraron el rebote arriba quedan atrapados sin demanda spot detrás y sus "
        "stops financian la vuelta al mínimo del rango. No se arbitra vendiendo el extremo en límite "
        "porque un short squeeze en mercado bajista puede barrer varios ATR antes de secarse; esperar "
        "el secado del flujo comprador y el primer giro cerrado protege contra el squeeze."
    ),
    "regla": (
        "En 1h (sección VENTAS, solo cortos): (1) Zona cara en tendencia bajista: cierre < máximo de "
        "240h y en las últimas w_p barras el máximo alcanzó la mitad superior (>= 0,52) del canal de "
        "n_d horas (con ancho >= 2,5 ATR). (2) Secado comprador: media(tbuy, 3h) < 0,92 * media(tbuy, 24h). "
        "(3) Primer aviso de giro (CHoCH): máximo de las últimas 2 barras menor que el máximo de w_p "
        "barras (máximo más bajo confirmado), efficiency_ratio(c, 16) <= 0,55 y cierre < mínimo de m_q "
        "barras previas con c < o y tbuy/vol <= 0,49 -> corto en la apertura siguiente. Stop en máximo "
        "confirmado del rebote (AEL) + colchón Q (1,0 o 1,5 ATR según calidad Q), 1R en [0,6%, 6,0%], "
        "TP hacia el mínimo de n_d horas acotado a [1,8R, 3,5R], vigencia max_b barras."
    ),
    "confluencia": [
        {
            "evento": "Zona barata vs cara",
            "medida": "Máximo de w_p horas en la zona Premium (>= 0,52) del rango de n_d horas, bajo el techo mayor de 240h",
        },
        {
            "evento": "Secado / pausa",
            "medida": "Contracción del flujo comprador en el techo del rebote: media(tbuy, 3) < 0,92 * media(tbuy, 24)",
        },
        {
            "evento": "Primer aviso de giro",
            "medida": "Primer máximo más bajo (max(h, 2) < max(h, w_p)) con efficiency_ratio(c, 16) <= 0,55 y ruptura del mínimo de m_q horas con tbuy/vol <= 0,49",
        },
    ],
    "prediccion": (
        "En entrenamiento 2020-2023 (8 monedas, 334 días BAJISTA con datos completos desde 2020-01): "
        "n esperada entre 480 y 580 operaciones (~18-22 ops por moneda y año; cumple la vara del DSR "
        "n >= (4,52 / 0,21)^2 = 463 y no depende de oi, por lo que aprovecha todo 2020-2023 y los "
        "42 días bajistas del walk-forward), E neta >= +0,36% por operación, SR_op esperado >= 0,21 "
        "(t >= 4,60), PF >= 1,22, aciertos 43-48% con payoff ~1,9R, duración media ~19h y exceso "
        "positivo sobre el nulo bajista en >= 6 de 8 monedas. Racha perdedora esperada ~10 por azar "
        "(~16 en el pool de 8 monedas)."
    ),
    "refuta_si": (
        "Muestra en entrenamiento n < 200, expectativa neta E <= +0,18%, p_nulo >= 0,05 contra entradas "
        "cortas al azar en régimen BAJISTA, correlación mensual con F049_renta_ventas > 0,60 (indicando "
        "que no diversifica la pata bajista), o racha perdedora > 17 seguidas con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 480,
    "variantes": [
        {"n_d": 96, "w_p": 8, "m_q": 4, "max_b": 48},
        {"n_d": 120, "w_p": 8, "m_q": 5, "max_b": 48},
    ],
}

VENT_TECHO_MAYOR = 240
VENT_VOL = 48
MIN_1R = 0.006
MAX_1R = 0.060
TP_MIN = 1.8
TP_MAX = 3.5


def senales(df: pd.DataFrame, n_d: int = 96, w_p: int = 8, m_q: int = 4, max_b: int = 48) -> list[Senal]:
    """Genera señales cortas en 1h (VENTAS) tras subida a zona cara, secado comprador y giro CHoCH."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    er = efficiency_ratio(c, 16)

    techo_mayor = h.rolling(VENT_TECHO_MAYOR).max().shift(1)
    techo_d = h.rolling(n_d).max().shift(1)
    piso_d = l.rolling(n_d).min().shift(1)
    ancho_d = techo_d - piso_d

    # 1. Zona cara (Premium >= 0,52 del rango de n_d horas) bajo el techo mayor de 240h
    max_wp = h.rolling(w_p).max()
    pos_max = ((max_wp - piso_d) / ancho_d).where(ancho_d > 0, 0.5)
    en_premium = (c < techo_mayor) & (ancho_d >= 2.5 * a) & (pos_max >= 0.52)

    # 2. Secado del flujo comprador en las últimas 3 barras respecto de las últimas 24h
    tb_3 = tbuy.rolling(3).mean()
    tb_24 = tbuy.rolling(24, min_periods=12).mean().shift(1)
    secado = tb_3 < 0.92 * tb_24

    # 3. Primer aviso de giro (CHoCH): máximo más bajo confirmado + ER <= 0,55 + ruptura de m_q horas
    max_rec2 = h.rolling(2).max()
    lh_confirmado = max_rec2 < max_wp
    piso_mq = l.rolling(m_q).min().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    cond_s = (
        en_premium
        & secado
        & lh_confirmado
        & (er <= 0.55)
        & (c < piso_mq)
        & (c < o)
        & (ratio_tb <= 0.49)
    )
    disp_s = cond_s & ~cond_s.shift(1, fill_value=False)

    v_med = vol.rolling(VENT_VOL, min_periods=VENT_VOL // 2).median().shift(1)
    ov, hv, lv, cv = o.to_numpy(float), h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, vv, vmv = a.to_numpy(float), vol.to_numpy(float), v_med.to_numpy(float)
    pdv, xwv, tbv = piso_d.to_numpy(float), max_wp.to_numpy(float), ratio_tb.to_numpy(float)

    out: list[Senal] = []
    for i in np.flatnonzero(disp_s.to_numpy()):
        i = int(i)
        ci, ai, p_obj, ael = cv[i], av[i], pdv[i], xwv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(p_obj) and np.isfinite(ael)):
            continue
        if ci <= 0 or ai <= 0:
            continue

        rng_i = hv[i] - lv[i]
        pos_bajo = (hv[i] - ci) / rng_i if rng_i > 0 else 0.5
        v_rel = vv[i] / vmv[i] if (np.isfinite(vmv[i]) and vmv[i] > 0) else 1.0

        q = 0
        q += 1 if (ov[i] - ci) >= 0.40 * ai else 0
        q += 1 if v_rel >= 0.85 else 0
        q += 1 if pos_bajo >= 0.58 else 0
        q += 1 if tbv[i] <= 0.47 else 0
        if q <= 1:
            continue
        colchon = 1.0 if q >= 3 else 1.5

        sl = ael + colchon * ai
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue

        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, (ci - p_obj) / ci))
        out.append(
            Senal(
                i,
                -1,
                sl=float(sl),
                tp=float(ci * (1.0 - dtp)),
                trail=None,
                max_barras=int(max_b),
                tag="G015_S",
            )
        )

    return out
