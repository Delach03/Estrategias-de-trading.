from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd
import math

FICHA = {
    "nombre": "F133_exceso_sin_btc",
    "mecanismo": (
        "BTC explica ~74% del movimiento de las 8 monedas. Lo que una moneda se mueve POR ENCIMA de su beta a BTC "
        "es impacto de un desequilibrio taker en un libro fino: el creador de mercado queda con inventario no querido "
        "y lo descarga en las horas siguientes. Pierden el que persigue el movimiento idiosincrático creyendo que es "
        "información y el que tiene el stop del otro lado. No se arbitra porque exige dos patas (alt/BTC): dos spreads, "
        "dos funding, margen en dos libros. Se cobra la prima de inventario con una sola pata, asumiendo riesgo de "
        "factor común. Calendario macro: la regla NO lo mira. FOMC/IPC/empleo mueven las 8 monedas juntas; el residuo "
        "cancela ese factor por construcción. F132 midió E −0.72% operando la ventana del evento: filtrar por hora "
        "sería un parámetro sin mecanismo."
    ),
    "regla": (
        "Estima beta a BTC con rolling(480).shift(M=24). Residuo M barras: z=res/(sigma_e*sqrt(M)). "
        "z>=Z → corto si gatillo bajista (c<c-1, cierre<=40% del rango, h no extiende el máximo de w=12 barras). "
        "z<=-Z → largo (espejo exacto). AEL = extremo de swing en [i-11,i]; colchón ATR según Q (4 chequeos). "
        "TP = 60% del cierre de la brecha a P* (precio que BTC justifica). max_barras=96."
    ),
    "prediccion": (
        "n ≈ 150-300 en entrenamiento LATERAL sumando 7 altcoins (BTC no genera señal: sigma_e ≈ 0). "
        "E >= +0.30% neto, PF >= 1.20, aciertos 42-50%, payoff 1.3-1.8R, SR/op >= 0.25. "
        "Duración mediana 10-30h. Racha perdedora esperada ≈ 9. Con Z=2.5 el exceso por operación "
        "debe subir respecto a Z=2.0 aunque baje la n: si no, el residuo no informa."
    ),
    "refuta_si": (
        "(1) Exceso por operación con Z=2.5 <= Z=2.0. "
        "(2) Seguir el exceso (momentum) rinde igual o mejor que fadearlo. "
        "(3) E <= 0 con n >= 150, o PF < 1.15. "
        "(4) Más del 55% de salidas por SL con colchón 1.5 ATR. "
        "(5) Un lado positivo y el otro <= -0.3%. "
        "(6) El tp ligado a la brecha no se alcanza más seguido que un objetivo del mismo tamaño al azar. "
        "(7) Racha perdedora muy por encima de 15 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "RANGO",
    "calentamiento": 700,
    "variantes": [
        {"M": 24, "Z": 2.0, "g": 0.6, "trail_k": 0.0},
        {"M": 24, "Z": 2.5, "g": 0.6, "trail_k": 0.0},
        {"M": 24, "Z": 2.0, "g": 0.6, "trail_k": 1.5},
    ],
}


def senales(df, M, Z, g, trail_k):
    """
    df: t (ms), o, h, l, c, vol, tbuy, btc_c y derivados.
    Lo que se diga en la barra i solo puede depender de barras <= i.
    Se ejecuta en la apertura de i+1.
    """
    c_arr = df["c"].to_numpy(dtype=float)
    h_arr = df["h"].to_numpy(dtype=float)
    l_arr = df["l"].to_numpy(dtype=float)
    vol_arr = df["vol"].to_numpy(dtype=float)
    tbuy_arr = df["tbuy"].to_numpy(dtype=float)
    btc_c_arr = df["btc_c"].to_numpy(dtype=float)
    a_arr = atr(df).to_numpy(dtype=float)

    n = len(c_arr)
    VB = 480
    w = 12

    with np.errstate(invalid="ignore", divide="ignore"):
        log_c = np.log(c_arr)
        log_btc = np.log(btc_c_arr)

    # 1-bar log returns; NaN at index 0
    r_s = pd.Series(np.concatenate([[np.nan], np.diff(log_c)]))
    rb_s = pd.Series(np.concatenate([[np.nan], np.diff(log_btc)]))

    # Rolling statistics over VB bars ending at i-M (shift moves window M steps into the past)
    Vr = r_s.rolling(VB).var().shift(M).to_numpy()
    Vrb = rb_s.rolling(VB).var().shift(M).to_numpy()
    Cov = r_s.rolling(VB).cov(rb_s).shift(M).to_numpy()

    with np.errstate(invalid="ignore", divide="ignore"):
        beta_arr = np.where(Vrb > 0.0, Cov / Vrb, np.nan)
        sigma_e_arr = np.sqrt(np.maximum(Vr - beta_arr ** 2 * Vrb, 0.0))

    # M-bar cumulative log returns
    ret_c_m = np.full(n, np.nan)
    ret_btc_m = np.full(n, np.nan)
    if n > M:
        ret_c_m[M:] = log_c[M:] - log_c[:n - M]
        ret_btc_m[M:] = log_btc[M:] - log_btc[:n - M]

    sqrtM = math.sqrt(M)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_arr = np.where(
            sigma_e_arr >= 1e-6,
            (ret_c_m - beta_arr * ret_btc_m) / (sigma_e_arr * sqrtM),
            np.nan,
        )

    result = []
    last_signal_bar = -(w + 1)
    start_i = VB + M + 1  # first index where rolling(VB).shift(M) can be valid

    for i in range(start_i, n):
        zi = z_arr[i]
        if not np.isfinite(zi):
            continue

        ai = a_arr[i]
        if not np.isfinite(ai) or ai <= 0.0:
            continue

        # Cooldown: no signal from this hypothesis in the previous w bars
        if i - last_signal_bar <= w:
            continue

        is_short = zi >= Z
        is_long = zi <= -Z
        if not is_short and not is_long:
            continue

        ci = c_arr[i]
        hi = h_arr[i]
        li = l_arr[i]
        if not (np.isfinite(ci) and ci > 0.0):
            continue

        # === Trigger (second move, not the first) ===
        rng_i = hi - li
        if rng_i <= 0.0:
            continue
        close_pos = (ci - li) / rng_i

        if is_short:
            # Closes weak after a push: bearish bar, close in lower 40%, high did not extend
            if ci >= c_arr[i - 1]:
                continue
            if close_pos > 0.40:
                continue
            if hi >= np.max(h_arr[i - w:i]):
                continue
        else:
            # Mirror: bullish bar, close in upper 60%, low did not extend
            if ci <= c_arr[i - 1]:
                continue
            if close_pos < 0.60:
                continue
            if li <= np.min(l_arr[i - w:i]):
                continue

        # === AEL: swing extreme in [i-w+1, i] ===
        ws = i - w + 1  # i - 11

        if is_short:
            rel_j = int(np.argmax(h_arr[ws:i + 1]))
            j = ws + rel_j
            AEL = h_arr[j]
        else:
            rel_j = int(np.argmin(l_arr[ws:i + 1]))
            j = ws + rel_j
            AEL = l_arr[j]

        # === Quality Q (4 checks per signal) ===
        q = 0

        # (a) Volume at swing bar >= 1.3x median of prior 50 bars
        j_hist_start = max(0, j - 50)
        if j > j_hist_start:
            med_vol = float(np.median(vol_arr[j_hist_start:j]))
            if med_vol > 0.0 and vol_arr[j] >= 1.3 * med_vol:
                q += 1

        # (b) Taker aggression at swing bar confirms direction
        if vol_arr[j] > 0.0:
            tbuy_ratio = tbuy_arr[j] / vol_arr[j]
            if is_short and tbuy_ratio >= 0.60:
                q += 1
            elif is_long and tbuy_ratio <= 0.40:
                q += 1

        # (c) Rejection has body: distance AEL to entry >= 0.5 ATR
        if is_short:
            if AEL - ci >= 0.5 * ai:
                q += 1
        else:
            if ci - AEL >= 0.5 * ai:
                q += 1

        # (d) Volatility not in expansion: ATR_i <= 70th percentile of ATR[i-500:i]
        atr_hist = a_arr[max(0, i - 500):i]
        atr_hist = atr_hist[~np.isnan(atr_hist)]
        if len(atr_hist) >= 20:
            if ai <= np.percentile(atr_hist, 70):
                q += 1

        # Cushion by quality
        if q >= 3:
            cushion = 1.0 * ai
        elif q == 2:
            cushion = 1.25 * ai
        else:
            cushion = 1.5 * ai

        if is_short:
            sl = AEL + cushion
        else:
            sl = AEL - cushion

        # === TP: 60% of the gap to P* (price BTC justifies) ===
        beta_i = beta_arr[i]
        ret_btc_i = ret_btc_m[i]
        if not (np.isfinite(beta_i) and np.isfinite(ret_btc_i)):
            continue

        log_p_star = log_c[i - M] + beta_i * ret_btc_i
        if not np.isfinite(log_p_star):
            continue

        log_tp = log_c[i] + g * (log_p_star - log_c[i])
        if not np.isfinite(log_tp):
            continue
        tp = math.exp(log_tp)

        # === Rejections ===
        R = abs(sl - ci)

        if R < 0.008 * ci or R > 0.045 * ci:
            continue
        if R > 4.0 * ai:
            continue
        # Minimum 1R to target (Manual step 6)
        if abs(tp - ci) < R:
            continue

        # Direction sanity
        if is_short and (tp >= ci or sl <= ci):
            continue
        if is_long and (tp <= ci or sl >= ci):
            continue

        trail = float(trail_k * ai) if trail_k > 0.0 else None

        last_signal_bar = i
        result.append(Senal(
            int(i),
            -1 if is_short else 1,
            sl=float(sl),
            tp=float(tp),
            trail=trail,
            max_barras=96,
            tag="F133",
        ))

    return result
