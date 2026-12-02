from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F135_zona_cargada",
    "mecanismo": (
        "OI que sube mientras el precio no avanza con agresión taker compradora = largos nuevos "
        "ejecutados contra oferta pasiva; el comprador está siendo absorbido en una banda estrecha "
        "y toda la cohorte tiene su precio medio metido en pocos puntos. Pierde cuando el precio "
        "cierra debajo de ese precio medio con el agresor dado vuelta: quedan bajo el agua todos "
        "a la vez en el mismo lugar, y sus stops son ventas a mercado en un libro fino. "
        "No se arbitra: el otro lado natural es el carry delta-neutral, que no empuja el precio "
        "y exige vender algo que lleva un día negándose a caer. No es S6 (compresión→explosión): "
        "no se predice ruptura, el gatillo ES el cruce ya ocurrido. "
        "Calendario macro: la variante 4 (mac=1) evita la ventana para medir si sirve (idea B2); "
        "la variante base no lo mira porque el cruce con agresión vendedora es el mismo hecho "
        "lo haya causado un dato o no."
    ),
    "regla": (
        "Zona=[i−Z, i−1]: doi=open_i/oi_{i−Z}−1 ≥ cuantil q_oi sobre 720 barras previas, doi>0. "
        "Sin avance: |c_i−c_{i−Z}|≤u·ATR_i. Agresor: Σtbuy/Σvol en zona≥tb. "
        "P=media(c en zona). Gatillo: c_i<P−0.5·ATR_i y c_{i−1}≥P−0.5·ATR_i (primer cruce), "
        "c_i<o_i, cierre en 40% inferior, tbuy_i/vol_i≤0.50. "
        "AEL=max(h)[i−12,i], SL=AEL+colchón(Q), TP=max(mín_l[i−240,i], c−3.5R). Solo cortos."
    ),
    "prediccion": (
        "n 110–260 en LATERAL sumando 8 monedas, con oi desde 2021-12 (BTC 2020-09): ~2 años. "
        "E ≥ +0.35% neto, PF ≥ 1.25, aciertos 40–46%, payoff ~1.8 R (R típico 1.2–2.5%), "
        "SR/op ≥ 0.25, duración 15–45 h, racha perdedora ≈ 11 y hasta ~17 (8 monedas juntas)."
    ),
    "refuta_si": (
        "(1) n < 100 en entrenamiento LATERAL. "
        "(2) E ≤ 0 con n ≥ 110, o PF < 1.15. "
        "(3) Variante 2 (q_oi 0.80 / tb 0.55) no mejora el exceso por operación. "
        "(4) >55% de salidas por SL. "
        "(5) ≤3 de 8 monedas sobre el nulo. "
        "(6) Racha perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "RANGO",
    "calentamiento": 900,
    "fuente": "_fuentes/Interes Abierto Open Interest Absorption And Divergences.txt",
    "variantes": [
        {"Z": 24, "u": 1.25, "q_oi": 0.60, "tb": 0.50, "trail_k": 0.0, "mac": 0},
        {"Z": 24, "u": 1.00, "q_oi": 0.80, "tb": 0.55, "trail_k": 0.0, "mac": 0},
        {"Z": 48, "u": 1.25, "q_oi": 0.60, "tb": 0.50, "trail_k": 0.0, "mac": 0},
        {"Z": 24, "u": 1.25, "q_oi": 0.60, "tb": 0.50, "trail_k": 0.0, "mac": 1},
    ],
}


def senales(df, Z, u, q_oi, tb, trail_k, mac):
    """
    df: t (ms), o, h, l, c, vol, tbuy, oi y derivados.
    Lo que se diga en la barra i solo puede depender de barras <= i.
    Se ejecuta en la apertura de i+1.
    """
    c_arr = df["c"].to_numpy(dtype=float)
    h_arr = df["h"].to_numpy(dtype=float)
    l_arr = df["l"].to_numpy(dtype=float)
    o_arr = df["o"].to_numpy(dtype=float)
    vol_arr = df["vol"].to_numpy(dtype=float)
    tbuy_arr = df["tbuy"].to_numpy(dtype=float)
    oi_arr = df["oi"].to_numpy(dtype=float) if "oi" in df.columns else np.full(len(df), np.nan)
    a_arr = atr(df).to_numpy(dtype=float)

    n = len(c_arr)

    # Precompute OI Z-bar change: doi[i] = oi[i]/oi[i-Z] - 1
    oi_s = pd.Series(oi_arr)
    doi_arr = (oi_s / oi_s.shift(Z) - 1).to_numpy(dtype=float)

    # Precompute zone aggregates over [i-Z, i-1] via rolling(Z).shift(1)
    c_s = pd.Series(c_arr)
    tbuy_s = pd.Series(tbuy_arr)
    vol_s = pd.Series(vol_arr)

    c_mean_zone = c_s.rolling(Z).mean().shift(1).to_numpy(dtype=float)
    tbuy_sum_zone = tbuy_s.rolling(Z).sum().shift(1).to_numpy(dtype=float)
    vol_sum_zone = vol_s.rolling(Z).sum().shift(1).to_numpy(dtype=float)

    # Macro filter arrays (only needed if mac=1)
    if mac == 1 and "macro_hasta_h" in df.columns:
        mh_arr = df["macro_hasta_h"].to_numpy(dtype=float)
    else:
        mh_arr = None
    if mac == 1 and "macro_desde_h" in df.columns:
        md_arr = df["macro_desde_h"].to_numpy(dtype=float)
    else:
        md_arr = None

    start_i = max(Z + 721, 503)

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
        open_i = o_arr[i]
        vi = vol_arr[i]
        tbi = tbuy_arr[i]

        if not (np.isfinite(ci) and ci > 0.0):
            continue
        if not (np.isfinite(vi) and vi > 0.0):
            continue
        if not np.isfinite(tbi):
            continue

        # === OI data check and doi ===
        dopen_i = doi_arr[i]
        if not np.isfinite(dopen_i) or dopen_i <= 0.0:
            continue

        # Quantile of doi over 720 prior bars
        hist_start = max(0, i - 720)
        doi_hist = doi_arr[hist_start:i]
        doi_valid = doi_hist[np.isfinite(doi_hist)]
        if len(doi_valid) < 20:
            continue
        threshold_doi = float(np.percentile(doi_valid, q_oi * 100.0))
        if dopen_i < threshold_doi:
            continue

        # === Sin avance ===
        if i < Z:
            continue
        price_move = abs(ci - c_arr[i - Z])
        if price_move > u * ai:
            continue

        # === Agresor comprador en zona [i-Z, i-1] ===
        tbuy_z = tbuy_sum_zone[i]
        vol_z = vol_sum_zone[i]
        if not (np.isfinite(tbuy_z) and np.isfinite(vol_z) and vol_z > 0.0):
            continue
        if tbuy_z / vol_z < tb:
            continue

        # === Precio medio de la cohorte P ===
        P = c_mean_zone[i]
        if not np.isfinite(P):
            continue

        # === Trigger: primer cruce de c_i por debajo de P - 0.5*ATR_i ===
        threshold_p = P - 0.5 * ai
        if ci >= threshold_p:
            continue
        if c_arr[i - 1] < threshold_p:
            continue

        # Bearish bar, close in bottom 40%, weak buying
        rng_i = hi - li
        if rng_i <= 0.0:
            continue
        close_pos = (ci - li) / rng_i

        if ci >= open_i:
            continue
        if close_pos > 0.40:
            continue
        if tbi / vi > 0.50:
            continue

        # === AEL = max(h) in [i-12, i] ===
        if i < 12:
            continue
        ael = float(np.max(h_arr[i - 12:i + 1]))

        # === Quality Q (4 checks on bar i) ===
        q = 0

        vol_hist = vol_arr[max(0, i - 50):i]
        vol_hist_v = vol_hist[np.isfinite(vol_hist)]
        if len(vol_hist_v) > 0:
            med_vol = float(np.median(vol_hist_v))
            if med_vol > 0.0 and vi >= 1.3 * med_vol:
                q += 1

        if tbi / vi <= 0.45:
            q += 1

        body = abs(ci - open_i)
        if body >= 0.6 * ai:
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
        lb_start = max(0, i - 240)
        min_l_lb = float(np.min(l_arr[lb_start:i + 1]))
        tp = max(min_l_lb, ci - 3.5 * R)

        if ci - tp < R:
            continue

        # === Macro filter ===
        if mac == 1:
            if mh_arr is not None and np.isfinite(mh_arr[i]) and mh_arr[i] <= 2:
                continue
            if md_arr is not None and np.isfinite(md_arr[i]) and md_arr[i] <= 6:
                continue

        trail = float(trail_k * ai) if trail_k > 0.0 else None

        cooldown_until = i + 24
        result.append(Senal(
            int(i), -1,
            sl=float(sl),
            tp=float(tp),
            trail=trail,
            max_barras=96,
            tag="F135",
        ))

    return result
