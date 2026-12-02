from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F134_captura_torcida",
    "mecanismo": (
        "Con BTC lateral, la moneda que captura poco de las subidas de BTC pero cae entera en sus "
        "bajadas tiene un vendedor pasivo trabajando tamaño: entrega oferta en cada rebote traído "
        "por BTC (el precio no sube) y no pone bid cuando BTC cae. Pierde el comprador de beta que "
        "compra la alt esperando que siga a BTC y recibe ese inventario. No se arbitra: la pata "
        "correcta (corto alt / largo BTC) paga dos spreads, dos funding y margen en dos libros. "
        "Se mide partiendo los retornos por el SIGNO de la barra de BTC: lo que el residuo NETO "
        "cancela queda visible en la asimetría cap_dn − cap_up. "
        "Calendario macro: la regla NO lo mira. FOMC/IPC/empleo mueven las 8 monedas juntas y "
        "caen en ambos cubos; no fabrican la asimetría. F132 midió E −0.72% operando la ventana "
        "del evento: filtrar por hora sería un parámetro sin mecanismo."
    ),
    "regla": (
        "Estado (W barras): cap_up=Σ_U r_j/Σ_U rb_j, cap_dn=Σ_D r_j/Σ_D rb_j (U/D=barras con "
        "BTC subiendo/bajando), A=cap_dn−cap_up. Señal si A≥A_min, cap_up≤u_cap, cap_dn≥0.80, "
        "Sub≥0.02, |Sdn|≥0.02. Gatillo: j_low=argmin(l)[i−11,i], j_high=argmax(h)[j_low,i]; "
        "j_high>j_low, swing≥ATR, i−j_high≤3; bar i: c<c-1, cierre en 40% inferior, "
        "tbuy/vol≤0.50. AEL=h[j_high], SL=AEL+colchón(Q), "
        "TP=max(mín_l[i−LB,i], c−3.5R). Solo cortos."
    ),
    "prediccion": (
        "n 150–400 en LATERAL sumando 7 monedas (BTC no dispara: A=0 siempre). "
        "OHLCV+tbuy+btc_c desde 2020-01, 4 años. "
        "E ≥ +0.35% neto, PF ≥ 1.25, aciertos 38–45%, payoff ~2.0 R, SR/op ≥ 0.25, "
        "duración 20–50 h, racha perdedora ≈ 11 y hasta ~18 (7 monedas comparten BTC)."
    ),
    "refuta_si": (
        "(1) E ≤ 0 con n ≥ 150. "
        "(2) Variante 2 (A_min 0.90) no sube el exceso por operación: no se cobra asimetría "
        "sino reversión genérica. "
        "(3) >55% de salidas por SL. "
        "(4) ≤3 de 7 monedas sobre el nulo. "
        "(5) Racha perdedora muy por encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "RANGO",
    "calentamiento": 700,
    "variantes": [
        {"W": 240, "A_min": 0.60, "u_cap": 0.50, "LB": 120, "trail_k": 0.0},
        {"W": 240, "A_min": 0.90, "u_cap": 0.35, "LB": 120, "trail_k": 0.0},
        {"W": 360, "A_min": 0.60, "u_cap": 0.50, "LB": 120, "trail_k": 0.0},
        {"W": 240, "A_min": 0.60, "u_cap": 0.50, "LB": 120, "trail_k": 1.5},
    ],
}


def senales(df, W, A_min, u_cap, LB, trail_k):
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

    with np.errstate(invalid="ignore", divide="ignore"):
        log_c = np.log(c_arr)
        log_btc = np.log(btc_c_arr)

    # 1-bar log returns; NaN at index 0
    r_full = np.concatenate([[np.nan], np.diff(log_c)])
    rb_full = np.concatenate([[np.nan], np.diff(log_btc)])

    # Only count bars where both series are valid
    valid = np.isfinite(r_full) & np.isfinite(rb_full)
    mask_up = valid & (rb_full > 0.0)
    mask_dn = valid & (rb_full < 0.0)

    # Coin and BTC returns split by BTC direction; 0 on excluded bars
    r_pos = np.where(mask_up, r_full, 0.0)   # coin return on BTC-up bars
    r_neg = np.where(mask_dn, r_full, 0.0)   # coin return on BTC-down bars
    rb_pos = np.where(mask_up, rb_full, 0.0) # BTC return on BTC-up bars
    rb_neg = np.where(mask_dn, rb_full, 0.0) # BTC return on BTC-down bars

    # Cumulative sums for O(1) sliding-window state computation
    cs_r_pos = np.cumsum(r_pos)
    cs_r_neg = np.cumsum(r_neg)
    cs_rb_pos = np.cumsum(rb_pos)
    cs_rb_neg = np.cumsum(rb_neg)

    # Minimum start: W bars for state window; 500 for ATR percentile
    start_i = max(W + 1, 502)

    result = []
    cooldown_until = -1

    for i in range(start_i, n):
        if i <= cooldown_until:
            continue

        ai = a_arr[i]
        if not np.isfinite(ai) or ai <= 0.0:
            continue

        ci = c_arr[i]
        hi = h_arr[i]
        li = l_arr[i]
        vi = vol_arr[i]
        tbi = tbuy_arr[i]

        if not (np.isfinite(ci) and ci > 0.0):
            continue
        if not (np.isfinite(vi) and vi > 0.0):
            continue
        if not np.isfinite(tbi):
            continue

        # === Estado: sliding window [i-W+1, i] via cumsum ===
        # sum([i-W+1, i]) = cs[i] - cs[i-W]
        sub = cs_rb_pos[i] - cs_rb_pos[i - W]   # Σ_U rb_j (positive)
        sdn = cs_rb_neg[i] - cs_rb_neg[i - W]   # Σ_D rb_j (negative)

        if sub < 0.02 or abs(sdn) < 0.02:
            continue

        num_up = cs_r_pos[i] - cs_r_pos[i - W]  # Σ_U r_j
        num_dn = cs_r_neg[i] - cs_r_neg[i - W]  # Σ_D r_j

        with np.errstate(invalid="ignore", divide="ignore"):
            cap_up = num_up / sub
            cap_dn = num_dn / sdn  # (negative)/(negative) → positive

        if not (np.isfinite(cap_up) and np.isfinite(cap_dn)):
            continue

        A = cap_dn - cap_up
        if A < A_min or cap_up > u_cap or cap_dn < 0.80:
            continue

        # === Trigger ===
        rng_i = hi - li
        if rng_i <= 0.0:
            continue
        close_pos = (ci - li) / rng_i

        if ci >= c_arr[i - 1]:
            continue
        if close_pos > 0.40:
            continue
        if tbi / vi > 0.50:
            continue

        # Swing pattern in [i-11, i]
        ws = i - 11
        rel_jl = int(np.argmin(l_arr[ws:i + 1]))
        j_low = ws + rel_jl

        rel_jh = int(np.argmax(h_arr[j_low:i + 1]))
        j_high = j_low + rel_jh

        if j_high <= j_low:
            continue
        if h_arr[j_high] - l_arr[j_low] < ai:
            continue
        if i - j_high > 3:
            continue

        ael = float(h_arr[j_high])

        # === Quality Q (4 checks on bar i) ===
        q = 0

        if tbi / vi <= 0.42:
            q += 1

        vol_hist = vol_arr[max(0, i - 50):i]
        vol_valid = vol_hist[np.isfinite(vol_hist)]
        if len(vol_valid) > 0:
            med_vol = float(np.median(vol_valid))
            if med_vol > 0.0 and vi >= 1.2 * med_vol:
                q += 1

        if close_pos <= 0.25:
            q += 1

        atr_hist = a_arr[max(0, i - 500):i]
        atr_valid = atr_hist[np.isfinite(atr_hist)]
        if len(atr_valid) >= 20 and ai <= np.percentile(atr_valid, 70):
            q += 1

        if q >= 3:
            cushion = 1.0 * ai
        elif q == 2:
            cushion = 1.25 * ai
        else:
            cushion = 1.5 * ai

        sl = ael + cushion

        R = sl - ci
        if R <= 0.0:
            continue
        if R / ci < 0.007 or R / ci > 0.045:
            continue

        # === TP ===
        lb_start = max(0, i - LB)
        min_l_lb = float(np.min(l_arr[lb_start:i + 1]))
        tp = max(min_l_lb, ci - 3.5 * R)

        if ci - tp < R:
            continue

        trail = float(trail_k * ai) if trail_k > 0.0 else None

        cooldown_until = i + 12
        result.append(Senal(
            int(i), -1,
            sl=float(sl),
            tp=float(tp),
            trail=trail,
            max_barras=120,
            tag="F134",
        ))

    return result
