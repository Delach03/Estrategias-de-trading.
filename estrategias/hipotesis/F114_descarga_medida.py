from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F114_descarga_medida",
    "deriva_de": "F110_flush_limpio",
    "fuente": "_fuentes/open_interest - Open Interest Divergence Flushes and Regime Filtered Backtest.txt",
    "mecanismo": (
        "Desapalancamiento forzado: en caída dentro de régimen alcista, un OI que cae son contratos "
        "cerrados o liquidados. Cada largo liquidado es una venta a mercado que no se repite y no puede "
        "volver a vender: el inventario de vendedores forzados es finito. Pierden el corto que vendió "
        "esa ruptura contra un libro cuya oferta forzada ya salió, y el liquidado que debe reentrar más "
        "arriba. F110 murió por C5 (percentil frágil), no por el mecanismo; F112 exigía caída de OI "
        "relativa al precio (cociente absoluto) → n=5. Arreglo: la caída del OI en unidades de su "
        "propia variabilidad (z-score rodante) con umbral suave y gatillo de recuperación."
    ),
    "regla": (
        "(B) d_oi = oi/oi[i-24]-1; z = (d_oi - mu_720) / sd_720 <= -z0 y d_oi < 0 (flush propio). "
        "(A) c < c[i-24] y max(h[i-N..i]) - c >= 1 ATR (precio en caída con techo arriba). "
        "(C) gatillo: c > h[i-1] y c > o. "
        "AEL = argmin(l[i-48..i-3]); Q: cuerpo reemplazado por oi < oi[i-1]; SL = l_j - colchón. "
        "TP = max(h[i-N..i-1]) acotado a [1.5R, 3.0R]. max_barras=120."
    ),
    "prediccion": (
        "n 150–300; aciertos 42%; payoff ~1.8R; E >= +0.35%; exceso > +0.30% y >=5/8; racha ~10–16."
    ),
    "refuta_si": (
        "Quitar (B) deja el mismo exceso → es comprar caídas sin señal de OI. "
        "O z0=1.25 no da más exceso que 0.75 (el z no mide liquidación). "
        "O <4/8 monedas sobre el nulo. O racha ≫16 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 950,
    "variantes": [
        {"z0": 0.75, "N": 48, "k_tr": 0.0},
        {"z0": 1.25, "N": 48, "k_tr": 0.0},
        {"z0": 0.75, "N": 72, "k_tr": 0.0},
        {"z0": 0.75, "N": 48, "k_tr": 1.5},
    ],
}


def senales(df, z0, N, k_tr):
    """OI flush en z-score propio + caída de precio + gatillo de recuperación. Entra apertura i+1."""
    c_s = df["c"]
    o_s = df["o"]
    h_s = df["h"]
    l_s = df["l"]
    vol_s = df["vol"]
    tbuy_s = df["tbuy"]
    oi_s = df["oi"]
    a_s = atr(df)

    # d_oi = oi_i / oi[i-24] - 1  (NaN si oi[i-24] <= 0)
    oi_24 = oi_s.shift(24)
    d_oi_s = (oi_s / oi_24.where(oi_24 > 0, np.nan)) - 1

    mu_s = d_oi_s.rolling(720, min_periods=360).mean().shift(1)
    sd_s = d_oi_s.rolling(720, min_periods=360).std().shift(1)
    z_s = (d_oi_s - mu_s) / sd_s.where(sd_s > 0, np.nan)

    # (B) flush: d_oi < 0 y z <= -z0
    cond_B = (d_oi_s < 0) & (z_s <= -z0)

    # (A) precio en caída con techo arriba: c < c[i-24] y max(h[i-N..i]) - c >= a
    # max(h[i-N..i]) = rolling(N+1).max() (incluye barra i)
    techo_N_s = h_s.rolling(N + 1).max()
    cond_A = (c_s < c_s.shift(24)) & ((techo_N_s - c_s) >= a_s)

    # (C) gatillo: c > h[i-1] y c > o
    cond_C = (c_s > h_s.shift(1)) & (c_s > o_s)

    cond = (cond_A & cond_B & cond_C).fillna(False)

    # TP bruto: max(h[i-N..i-1]) = rolling(N).max().shift(1)
    tp_raw_s = h_s.rolling(N).max().shift(1)

    # Vol mediana para Q
    vol_med_s = vol_s.rolling(240, min_periods=120).median()

    c = c_s.to_numpy(dtype=float)
    o = o_s.to_numpy(dtype=float)
    h = h_s.to_numpy(dtype=float)
    l = l_s.to_numpy(dtype=float)
    vol = vol_s.to_numpy(dtype=float)
    tbuy = tbuy_s.to_numpy(dtype=float)
    oi = oi_s.to_numpy(dtype=float)
    a = a_s.to_numpy(dtype=float)
    tp_raw = tp_raw_s.to_numpy(dtype=float)
    vol_med = vol_med_s.to_numpy(dtype=float)
    cond_arr = cond.to_numpy()

    N_ael = 48
    result = []
    ultimo = -999

    for i in np.flatnonzero(cond_arr):
        if i - ultimo <= 6:
            continue
        ai = a[i]
        if not (np.isfinite(ai) and ai > 0):
            continue

        # AEL: j = argmin(l[i-48..i-3]), i-j >= 3
        if i < N_ael:
            continue
        win_l = l[i - N_ael : i - 2]   # i-48..i-3 inclusive
        if len(win_l) < 1:
            continue
        j = i - N_ael + int(np.argmin(win_l))
        if i - j < 3:
            continue

        sl_ael = l[j]

        # Q: cuerpo reemplazado por oi_i < oi[i-1]; otros tres iguales
        q1 = (i > 0 and np.isfinite(oi[i]) and np.isfinite(oi[i - 1])
              and oi[i] < oi[i - 1])
        vm = vol_med[i]
        q2 = np.isfinite(vm) and vol[i] >= 1.2 * vm
        rng_i = h[i] - l[i]
        q3 = (c[i] - l[i]) / rng_i >= 0.6 if rng_i > 0 else False
        q4 = vol[i] > 0 and tbuy[i] / vol[i] >= 0.55

        q_sum = int(q1) + int(q2) + int(q3) + int(q4)
        if q_sum <= 1:
            continue

        cushion = 1.0 * ai if q_sum >= 3 else 1.5 * ai
        sl = sl_ael - cushion
        ci = c[i]

        d1R = (ci - sl) / ci
        if d1R < 0.006:
            sl = ci * (1.0 - 0.006)
            d1R = 0.006
        if d1R > 0.050:
            continue

        tp_r = tp_raw[i]
        if not np.isfinite(tp_r):
            continue
        dtp = max(1.5 * d1R, min(3.0 * d1R, (tp_r - ci) / ci))
        tp = ci * (1.0 + dtp)

        trail = float(k_tr * d1R * ci) if k_tr > 0.0 else None
        result.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), trail=trail, max_barras=120, tag="F114"))
        ultimo = i

    return result
