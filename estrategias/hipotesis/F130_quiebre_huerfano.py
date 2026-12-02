from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F130_quiebre_huerfano",
    "mecanismo": (
        "Barrido del extremo de un rango de N barras sin acompañamiento de BTC: el empuje es "
        "flujo local (stops en reposo sobre el nivel + comprador/vendedor de ruptura con orden "
        "a mercado). Esa cohorte compró/vendió el peor precio de N barras hace menos de w horas, "
        "su stop queda del otro lado del nivel y no tiene bid/ask de BTC que la rescate; cuando "
        "la barra cierra de vuelta adentro queda bajo el agua y su única salida es vender/comprar. "
        "El carry delta-neutral cobra pero no empuja el precio al centro del rango, así que el "
        "flujo inelástico de la cohorte no se arbitra. Si el quiebre viene acompañado por BTC "
        "(btc_pos > pos para el corto, btc_pos < pos para el largo), hay factor común detrás y "
        "la regla NO entra. Calendario macro: la regla EVITA la ventana del evento (±m_h h de "
        "FOMC/IPC/empleo) porque un barrido que coincide con una publicación programada es "
        "repricing de información nueva —factor común por otra vía— y no posicionamiento atrapado. "
        "La variante 4 apaga el filtro (m_h=0) para medir si el filtro aporta."
    ),
    "regla": (
        "RANGO 1h, ambos lados: si el extremo del rango de n barras fue perforado en las últimas "
        "w barras y la barra actual cierra de vuelta adentro con rechazo (mitad baja para corto, "
        "alta para largo), BTC no recorrió su rango tanto como la moneda, y el evento macro más "
        "cercano está a más de m_h horas; entrar en la apertura siguiente. Stop más allá del AEL "
        "(extremo del barrido + colchón ATR según calidad Q). TP en la base de la pierna que armó "
        "el quiebre (mínimo/máximo de los p barras previos al barrido). Trail opcional. Vigencia mb barras."
    ),
    "prediccion": (
        "150–280 ops en entrenamiento LATERAL sumando las 8 monedas (~0.4 barridos huérfanos por "
        "moneda y mes lateral, el corto más poblado). E ≥ +0.30% neto, PF ≥ 1.20, aciertos 40–46%, "
        "payoff 1.5–2.0 R, SR/op ≥ 0.20. R típico 1.2–2.5% del precio. Racha perdedora esperada "
        "≈ ln(200)/ln(1/0.58) ≈ 10, hasta 15–17 por correlación entre las 8 monedas en lateral."
    ),
    "refuta_si": (
        "(1) El subconjunto excluido (BTC acompañando: btc_pos > pos para corto) rinde igual o "
        "mejor: el factor común no era el discriminante y esto es F122 otra vez. "
        "(2) E ≤ 0 con n ≥ 150, o PF < 1.15. "
        "(3) Más del 55% de salidas por SL con colchón 1.5 ATR: era ruptura real, no barrido. "
        "(4) Un lado positivo y el otro ≤ −0.3%: el mecanismo no es simétrico. "
        "(5) Variante sin filtro macro (m_h=0) rinde igual o mejor: el filtro no aporta. "
        "(6) Racha perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "RANGO",
    "calentamiento": 1000,
    "variantes": [
        {"n": 480, "w": 12, "u": 0.25, "p": 48, "m_h": 6,  "trail_k": 0.0, "mb": 120},
        {"n": 720, "w": 12, "u": 0.25, "p": 48, "m_h": 6,  "trail_k": 0.0, "mb": 120},
        {"n": 480, "w": 12, "u": 0.25, "p": 48, "m_h": 6,  "trail_k": 2.0, "mb": 120},
        {"n": 480, "w": 12, "u": 0.25, "p": 48, "m_h": 0,  "trail_k": 0.0, "mb": 120},
    ],
    "deriva_de": "F122_quiebre_desinflado",
}


def senales(df, n, w, u, p, m_h, trail_k, mb):
    """
    df: t (ms), o, h, l, c, vol, tbuy, btc_c (y btc_h/btc_l si existen),
    macro_hasta_h, macro_desde_h (NaN donde no hay dato del calendario).
    Todo con barras cerradas <= i; entrada en la apertura de i+1.
    """
    h_ = df["h"]
    l_ = df["l"]
    c_ = df["c"]
    vol_ = df["vol"]
    tbuy_ = df["tbuy"]
    a_ = atr(df, 14)

    # Rango de referencia, fijado ANTES de la ventana del barrido
    techo = h_.rolling(n).max().shift(w)
    piso  = l_.rolling(n).min().shift(w)
    rango = techo - piso
    rango_safe = rango.where(rango > 0, np.nan)
    pos = (c_ - piso) / rango_safe

    # Posición de BTC en su propio rango (mismas n, w)
    btc_c_ = df["btc_c"]
    if "btc_h" in df.columns and "btc_l" in df.columns:
        btc_techo = df["btc_h"].rolling(n).max().shift(w)
        btc_piso  = df["btc_l"].rolling(n).min().shift(w)
    else:
        btc_techo = btc_c_.rolling(n).max().shift(w)
        btc_piso  = btc_c_.rolling(n).min().shift(w)
    btc_rango = btc_techo - btc_piso
    btc_rango_safe = btc_rango.where(btc_rango > 0, np.nan)
    btc_pos = (btc_c_ - btc_piso) / btc_rango_safe

    # Filtro macro: NaN se trata como condición cumplida
    has_macro = "macro_hasta_h" in df.columns and "macro_desde_h" in df.columns
    if has_macro:
        mac_hasta = df["macro_hasta_h"]
        mac_desde = df["macro_desde_h"]
        macro_ok = (
            (mac_hasta.isna() | (mac_hasta >= m_h)) &
            (mac_desde.isna() | (mac_desde >= m_h))
        )
        macro_ok_arr = macro_ok.to_numpy()
    else:
        macro_ok_arr = None

    # Máximo de h y mínimo de l en la ventana de barrido (para condición 1)
    roll_h_max = h_.rolling(w).max()
    roll_l_min = l_.rolling(w).min()

    # Pasar todo a numpy para el bucle
    h_arr         = h_.to_numpy()
    l_arr         = l_.to_numpy()
    c_arr         = c_.to_numpy()
    vol_arr       = vol_.to_numpy()
    tbuy_arr      = tbuy_.to_numpy()
    a_arr         = a_.to_numpy()
    techo_arr     = techo.to_numpy()
    piso_arr      = piso.to_numpy()
    pos_arr       = pos.to_numpy()
    btc_pos_arr   = btc_pos.to_numpy()
    roll_h_max_arr = roll_h_max.to_numpy()
    roll_l_min_arr = roll_l_min.to_numpy()

    N = len(df)
    signals   = []
    last_short = -w - 1
    last_long  = -w - 1

    for i in range(N):
        # Checks comunes a ambos lados
        if (np.isnan(techo_arr[i]) or np.isnan(piso_arr[i]) or
                np.isnan(a_arr[i]) or np.isnan(pos_arr[i]) or np.isnan(btc_pos_arr[i])):
            continue

        ci = c_arr[i]
        ai = a_arr[i]
        hi = h_arr[i]
        li = l_arr[i]
        techo_i   = techo_arr[i]
        piso_i    = piso_arr[i]
        pos_i     = pos_arr[i]
        btc_pos_i = btc_pos_arr[i]

        # Filtro macro (NaN → True; m_h=0 → siempre True porque todo >= 0)
        if macro_ok_arr is not None and not bool(macro_ok_arr[i]):
            continue

        # Cuantiles de ATR en las 500 barras previas a i
        q_start  = max(0, i - 500)
        aw       = a_arr[q_start:i]
        aw_valid = aw[~np.isnan(aw)]
        if len(aw_valid) < 50:
            continue
        q90 = float(np.percentile(aw_valid, 90))
        q70 = float(np.percentile(aw_valid, 70))

        # Descartar si volatilidad en expansión (ambos lados)
        if ai > q90:
            continue

        sw_start  = max(0, i - w + 1)
        bar_range = hi - li

        # ------------------------------------------------------------------ #
        # CORTO                                                                #
        # ------------------------------------------------------------------ #
        if i - last_short > w:
            if (roll_h_max_arr[i] > techo_i and           # 1. techo perforado
                    ci < techo_i - u * ai and              # 2. cierra adentro
                    bar_range > 0 and
                    (ci - li) / bar_range <= 0.5 and       # 3. rechazo al cierre
                    btc_pos_i <= pos_i + 1e-9):            # 4. empuje local

                j  = sw_start + int(np.argmax(h_arr[sw_start:i + 1]))
                vj = vol_arr[j]
                tj = tbuy_arr[j]

                if not (np.isnan(vj) or vj <= 0 or np.isnan(tj)):
                    med_start = max(0, j - 50)
                    vol_win   = vol_arr[med_start:j]
                    vol_win   = vol_win[~np.isnan(vol_win)]
                    if len(vol_win) >= 10:
                        vrel = vj / float(np.median(vol_win))
                        if vrel >= 1.2:
                            agr     = tj / vj
                            q_clean = (vrel >= 1.5) and (agr >= 0.55) and (ai <= q70)
                            cushion = 1.0 * ai if q_clean else 1.5 * ai
                            ael     = float(np.max(h_arr[sw_start:i + 1]))
                            sl_s    = ael + cushion
                            risk    = abs(ci - sl_s)
                            tp_s    = float(np.min(l_arr[max(0, j - p):j + 1]))
                            if (risk / ci >= 0.009 and
                                    risk <= 3.5 * ai and
                                    abs(tp_s - ci) >= risk):
                                trail_v = float(trail_k * ai) if trail_k > 0 else None
                                signals.append(Senal(
                                    int(i), -1,
                                    sl=sl_s, tp=tp_s,
                                    trail=trail_v, max_barras=mb,
                                    tag="F130s",
                                ))
                                last_short = i

        # ------------------------------------------------------------------ #
        # LARGO                                                                #
        # ------------------------------------------------------------------ #
        if i - last_long > w:
            if (roll_l_min_arr[i] < piso_i and            # 1. piso perforado
                    ci > piso_i + u * ai and               # 2. cierra adentro
                    bar_range > 0 and
                    (ci - li) / bar_range >= 0.5 and       # 3. rechazo al cierre
                    btc_pos_i >= pos_i - 1e-9):            # 4. empuje local

                j  = sw_start + int(np.argmin(l_arr[sw_start:i + 1]))
                vj = vol_arr[j]
                tj = tbuy_arr[j]

                if not (np.isnan(vj) or vj <= 0 or np.isnan(tj)):
                    med_start = max(0, j - 50)
                    vol_win   = vol_arr[med_start:j]
                    vol_win   = vol_win[~np.isnan(vol_win)]
                    if len(vol_win) >= 10:
                        vrel = vj / float(np.median(vol_win))
                        if vrel >= 1.2:
                            agr     = tj / vj
                            q_clean = (vrel >= 1.5) and (agr <= 0.45) and (ai <= q70)
                            cushion = 1.0 * ai if q_clean else 1.5 * ai
                            ael     = float(np.min(l_arr[sw_start:i + 1]))
                            sl_l    = ael - cushion
                            risk    = abs(ci - sl_l)
                            tp_l    = float(np.max(h_arr[max(0, j - p):j + 1]))
                            if (risk / ci >= 0.009 and
                                    risk <= 3.5 * ai and
                                    abs(tp_l - ci) >= risk):
                                trail_v = float(trail_k * ai) if trail_k > 0 else None
                                signals.append(Senal(
                                    int(i), 1,
                                    sl=sl_l, tp=tp_l,
                                    trail=trail_v, max_barras=mb,
                                    tag="F130l",
                                ))
                                last_long = i

    return signals
