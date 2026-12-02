# -*- coding: utf-8 -*-
"""G014 — Giro en Descuento/Premium (CHoCH): extremo de valor + esfuerzo sin resultado + primer giro (1h, RANGO).

Propuesta para revisión externa (6-nov-2026) siguiendo LEEME_GEMINI (R1-R11) y el Manual de 9 pasos:
- Sección: RANGO (BTC 90d en LATERAL [-15%, +15%], opera ambos lados según qué extremo se agote).
- Mecanismo distinto de F008, F025, F049 y F053 (no usa posicionamiento de cuentas ni funding).
- Confluencia REAL de 3 filas distintas de la hoja Confluencias (2 de ellas VERDES poco exploradas):
  1. Zona barata vs cara (VERDE, 3 usos): excursión a los extremos del rango de n_d horas
     (descuento <= 0,22 para largos; premium >= 0,78 para cortos) con ancho >= 3,0 ATR.
  2. Esfuerzo sin resultado (amarillo, 11 usos): en la visita al extremo hubo volumen elevado
     (>= 1,10x mediana de 48h) sin desplazamiento proporcional o con mecha de rechazo, probando
     que la oferta/demanda pasiva frenó el intento de fuga.
  3. Primer aviso de giro / CHoCH (VERDE, 0 usos): con el Efficiency Ratio de 24h cayendo (<= 0,42),
     el mercado forma su primer mínimo más alto (o máximo más bajo) respecto al extremo del swing y
     cierra rompiendo el extremo de m_choch barras hacia el centro del rango con flujo taker a favor.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr, efficiency_ratio
from estrategias.motor import Senal

FICHA = {
    "nombre": "G014_giro_descuento",
    "seccion": "RANGO",
    "deriva_de": None,
    "mecanismo": (
        "En régimen LATERAL (sección RANGO), las excursiones que llevan el precio al cuartil extremo "
        "de descuento (< 0,22) o premium (> 0,78) del rango de n_d horas atraen a operadores de ruptura "
        "tardíos justo donde los creadores de mercado reponen inventario pasivo. Sin embargo, entrar "
        "en el primer toque (como Bollinger S3) sufre barridos cuando el flujo aún tiene inercia. "
        "Cuando en el extremo aparece esfuerzo sin resultado (volumen sobre su mediana sin avance neto) "
        "seguido del primer aviso de giro (CHoCH: caída del Efficiency Ratio de 24h y formación de un "
        "primer mínimo más alto en descuento —o máximo más bajo en premium— que rompe el nivel corto "
        "con agresión taker), quienes persiguieron la ruptura en el borde quedan atrapados y su cierre "
        "empuja el regreso hacia el equilibrio del rango. No se arbitra fácil porque exige esperar la "
        "confirmación estructural del segundo mínimo/máximo en lugar de proveer liquidez ciega en el pico."
    ),
    "regla": (
        "En 1h (sección RANGO, ambos lados): canal de n_d horas con ancho >= 3,0 ATR(14). "
        "(1) Zona barata/cara: en las últimas w_ext horas el mínimo visitó el 22% inferior del canal "
        "(descuento, largo) o el máximo visitó el 22% superior (premium, corto). "
        "(2) Esfuerzo sin resultado en esa ventana: barra con vol >= 1,10 * mediana(vol, 48h) cuyo "
        "cuerpo neto en dirección del borde fue < 0,55 ATR. "
        "(3) Primer aviso de giro (CHoCH): efficiency_ratio(c, 24) <= 0,42, el mínimo de las últimas "
        "2 barras es mayor que el mínimo de w_ext barras (mínimo más alto ya confirmado en largo; espejo "
        "en corto) y el cierre rompe el extremo de m_choch barras hacia el centro con c > o y "
        "tbuy/vol >= 0,51 (largo) o c < o y tbuy/vol <= 0,49 (corto). Stop detrás del extremo del giro "
        "(AEL) +/- colchón Q (1,0 o 1,5 ATR), 1R en [0,6%, 5,5%], TP en el 60% del rango (acotado a "
        "[1,6R, 3,2R]), vigencia max_b barras."
    ),
    "confluencia": [
        {
            "evento": "Zona barata vs cara",
            "medida": "Posición dentro del rango de n_d horas <= 0,22 (Descuento) o >= 0,78 (Premium) con ancho >= 3,0 * atr(df, 14)",
        },
        {
            "evento": "Esfuerzo sin resultado",
            "medida": "En las últimas w_ext barras, vol >= 1,10 * mediana(vol, 48h) con avance neto < 0,55 * atr(df, 14)",
        },
        {
            "evento": "Primer aviso de giro",
            "medida": "CHoCH con efficiency_ratio(c, 24) <= 0,42 + primer mínimo más alto / máximo más bajo + cierre rompiendo m_choch barras con tbuy/vol",
        },
    ],
    "prediccion": (
        "En entrenamiento 2020-2023 (8 monedas, 420 días LATERAL con datos desde 2020-01): "
        "n esperada entre 540 y 680 operaciones sumando ambos lados (~17-21 ops por moneda y año; "
        "supera la vara del DSR n >= (4,52 / 0,20)^2 = 511), E neta >= +0,34% por operación, "
        "SR_op esperado >= 0,20 (t >= 4,60), PF >= 1,20, aciertos 45-50% con payoff ~1,8R, "
        "duración media ~18h y exceso positivo sobre el nulo lateral en >= 6 de 8 monedas. "
        "Racha perdedora esperada ~9 por azar (~15 en el pool de 8 monedas)."
    ),
    "refuta_si": (
        "Expectativa neta en entrenamiento E <= +0,15%, p_nulo >= 0,05 en régimen LATERAL, uno de los "
        "dos lados resulta negativo restando más de la mitad de la ganancia del otro, menos de 6 de 8 "
        "monedas sobre el nulo, o racha perdedora > 17 seguidas con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 480,
    "variantes": [
        {"n_d": 120, "w_ext": 8, "m_choch": 4, "max_b": 48},
        {"n_d": 96, "w_ext": 8, "m_choch": 3, "max_b": 48},
    ],
}

VENT_VOL = 48
ER_VENT = 24
ER_MAX = 0.42
MIN_1R = 0.006
MAX_1R = 0.055
TP_MIN = 1.6
TP_MAX = 3.2


def senales(df: pd.DataFrame, n_d: int = 120, w_ext: int = 8, m_choch: int = 4, max_b: int = 48) -> list[Senal]:
    """Genera señales en 1h (RANGO) por giro CHoCH tras esfuerzo sin resultado en descuento/premium."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    er = efficiency_ratio(c, ER_VENT)

    techo_d = h.rolling(n_d).max().shift(1)
    piso_d = l.rolling(n_d).min().shift(1)
    ancho_d = techo_d - piso_d
    rango_ok = ancho_d >= 3.0 * a

    # 1. Zona barata (descuento) vs cara (premium) en la ventana reciente w_ext
    min_w = l.rolling(w_ext).min()
    max_w = h.rolling(w_ext).max()
    pos_min = ((min_w - piso_d) / ancho_d).where(ancho_d > 0, 0.5)
    pos_max = ((max_w - piso_d) / ancho_d).where(ancho_d > 0, 0.5)
    pos_c = ((c - piso_d) / ancho_d).where(ancho_d > 0, 0.5)

    en_descuento = rango_ok & (pos_min <= 0.22) & (pos_c <= 0.50)
    en_premium = rango_ok & (pos_max >= 0.78) & (pos_c >= 0.50)

    # 2. Esfuerzo sin resultado durante las últimas w_ext barras
    v_med = vol.rolling(VENT_VOL, min_periods=VENT_VOL // 2).median().shift(1)
    esf_baj_frenado = ((vol >= 1.10 * v_med) & ((o - c) < 0.55 * a)).rolling(w_ext).max() > 0
    esf_alc_frenado = ((vol >= 1.10 * v_med) & ((c - o) < 0.55 * a)).rolling(w_ext).max() > 0

    # 3. Primer aviso de giro (CHoCH): ER cayendo + primer mínimo más alto / máximo más bajo + ruptura corta
    min_rec2 = l.rolling(2).min()
    max_rec2 = h.rolling(2).max()
    hl_confirmado = min_rec2 > min_w
    lh_confirmado = max_rec2 < max_w

    techo_ch = h.rolling(m_choch).max().shift(1)
    piso_ch = l.rolling(m_choch).min().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    giro_l = (
        en_descuento
        & esf_baj_frenado
        & (er <= ER_MAX)
        & hl_confirmado
        & (c > techo_ch)
        & (c > o)
        & (ratio_tb >= 0.51)
    )
    giro_s = (
        en_premium
        & esf_alc_frenado
        & (er <= ER_MAX)
        & lh_confirmado
        & (c < piso_ch)
        & (c < o)
        & (ratio_tb <= 0.49)
    )

    disp_l = giro_l & ~giro_l.shift(1, fill_value=False)
    disp_s = giro_s & ~giro_s.shift(1, fill_value=False)

    ov, hv, lv, cv = o.to_numpy(float), h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, vv, vmv = a.to_numpy(float), vol.to_numpy(float), v_med.to_numpy(float)
    tdv, pdv = techo_d.to_numpy(float), piso_d.to_numpy(float)
    mwv, xwv = min_w.to_numpy(float), max_w.to_numpy(float)
    tbv = ratio_tb.to_numpy(float)

    out: list[Senal] = []

    for i in np.flatnonzero(disp_l.to_numpy()):
        i = int(i)
        ci, ai, pd_i, td_i, ael = cv[i], av[i], pdv[i], tdv[i], mwv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(pd_i) and np.isfinite(td_i) and np.isfinite(ael)):
            continue
        if ci <= 0 or ai <= 0:
            continue
        rng_i = hv[i] - lv[i]
        pos_i = (ci - lv[i]) / rng_i if rng_i > 0 else 0.5
        v_rel = vv[i] / vmv[i] if (np.isfinite(vmv[i]) and vmv[i] > 0) else 1.0
        q = (1 if (ci - ov[i]) >= 0.45 * ai else 0) + (1 if v_rel >= 0.90 else 0) + (1 if pos_i >= 0.60 else 0) + (1 if tbv[i] >= 0.53 else 0)
        if q <= 1:
            continue
        colchon = 1.0 if q >= 3 else 1.5
        sl = ael - colchon * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue
        obj = pd_i + 0.60 * (td_i - pd_i)
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, (obj - ci) / ci))
        out.append(Senal(i, 1, sl=float(sl), tp=float(ci * (1.0 + dtp)), trail=None, max_barras=int(max_b), tag="G014_L"))

    for i in np.flatnonzero(disp_s.to_numpy()):
        i = int(i)
        ci, ai, pd_i, td_i, ael = cv[i], av[i], pdv[i], tdv[i], xwv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(pd_i) and np.isfinite(td_i) and np.isfinite(ael)):
            continue
        if ci <= 0 or ai <= 0:
            continue
        rng_i = hv[i] - lv[i]
        pos_i = (hv[i] - ci) / rng_i if rng_i > 0 else 0.5
        v_rel = vv[i] / vmv[i] if (np.isfinite(vmv[i]) and vmv[i] > 0) else 1.0
        q = (1 if (ov[i] - ci) >= 0.45 * ai else 0) + (1 if v_rel >= 0.90 else 0) + (1 if pos_i >= 0.60 else 0) + (1 if tbv[i] <= 0.47 else 0)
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
        obj = pd_i + 0.40 * (td_i - pd_i)
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, (ci - obj) / ci))
        out.append(Senal(i, -1, sl=float(sl), tp=float(ci * (1.0 - dtp)), trail=None, max_barras=int(max_b), tag="G014_S"))

    return sorted(out, key=lambda s: s.i)
