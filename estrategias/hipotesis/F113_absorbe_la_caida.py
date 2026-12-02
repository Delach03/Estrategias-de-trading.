from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F113_absorbe_la_caida",
    "mecanismo": (
        "Esfuerzo contra resultado en el flujo agresor: el precio retrocede a la zona baja del rango "
        "de 72h mientras los takers son compradores netos POR ENCIMA de su norma propia (mediana móvil "
        "de 480 barras). La baja no la empuja agresión vendedora sino oferta pasiva (MM corto de "
        "inventario, venta programada, spot distribuyendo contra el bid del perpetuo): finita y no "
        "informada. Cuando se agota el precio salta porque el comprador agresor ya está demostrado "
        "presente. Pierden ese proveedor pasivo y el corto que vendió el retroceso contra flujo "
        "comprador. Sin derivados: 4 años y ~90.000 barras alcistas de muestra. "
        "Respaldo: tbuy+largos+reclamo = F004_reclamo (+3.052% exceso) y F098_no_cede (+1.445%)."
    ),
    "regla": (
        "(A) c en el tercio inferior del rango propio de 72h (pos <= 0.35) y techo72 - c >= 1 ATR. "
        "(B) media(d[i-W+1..i]) - mediana_propia_480 >= u (takers compradores netos sobre la norma). "
        "(C) gatillo: c > h[i-1] y c > o. "
        "AEL = argmin(l[i-24..i-3]); SL = l_j - colchón Q. "
        "TP = max(h[i-71..i-1]) acotado a [1.5R, 3.5R]. max_barras=120."
    ),
    "prediccion": (
        "n 250–500; aciertos 40%; payoff ~1.9R; E >= +0.25% neto; exceso > +0.25%; racha ~11–18."
    ),
    "refuta_si": (
        "Con A_i <= -0.02 (takers vendedores) el exceso es igual → es comprar retrocesos (≈0R, n=10.231). "
        "O u=0.02 no da más exceso que u=0.00. O exceso <0 en ≥5/8. O racha ≫18 con R negativo."
    ),
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 600,
    "variantes": [
        {"W": 24, "u": 0.00, "pos": 0.35, "k_tr": 0.0},
        {"W": 24, "u": 0.02, "pos": 0.35, "k_tr": 0.0},
        {"W": 12, "u": 0.00, "pos": 0.35, "k_tr": 0.0},
        {"W": 24, "u": 0.00, "pos": 0.50, "k_tr": 1.5},
    ],
}


def senales(df, W, u, pos, k_tr):
    """Absorción: retroceso en rango propio con takers compradores sobre su norma. Entra apertura i+1."""
    c_s = df["c"]
    o_s = df["o"]
    h_s = df["h"]
    l_s = df["l"]
    vol_s = df["vol"]
    tbuy_s = df["tbuy"]
    a_s = atr(df)

    # d_k = (2*tbuy_k - vol_k) / vol_k  si vol>0, si no 0
    vol_safe = vol_s.where(vol_s > 0, np.nan)
    d_s = ((2.0 * tbuy_s - vol_s) / vol_safe).fillna(0.0)

    # Norma propia: mediana móvil de 480 barras (20 días), desplazada 1
    m_s = d_s.rolling(480, min_periods=240).median().shift(1)

    # (B) absorción: mean(d[i-W+1..i]) - m_i >= u
    A_s = d_s.rolling(W, min_periods=W).mean() - m_s

    # (A) retroceso en rango de 72 barras
    techo72_s = h_s.rolling(72).max()
    piso72_s = l_s.rolling(72).min()
    rng72_s = techo72_s - piso72_s
    pos_s = (c_s - piso72_s) / rng72_s.where(rng72_s > 0, np.nan)
    cond_A = (pos_s <= pos) & ((techo72_s - c_s) >= a_s)

    # (B) absorción
    cond_B = A_s >= u

    # (C) gatillo: c[i] > h[i-1] y c[i] > o[i]
    cond_C = (c_s > h_s.shift(1)) & (c_s > o_s)

    cond = (cond_A & cond_B & cond_C).fillna(False)

    # TP bruto: max(h[i-71..i-1])
    tp_raw_s = h_s.rolling(71).max().shift(1)

    # Vol mediana para Q: median(vol[i-239..i])
    vol_med_s = vol_s.rolling(240, min_periods=120).median()

    c = c_s.to_numpy(dtype=float)
    o = o_s.to_numpy(dtype=float)
    h = h_s.to_numpy(dtype=float)
    l = l_s.to_numpy(dtype=float)
    vol = vol_s.to_numpy(dtype=float)
    tbuy = tbuy_s.to_numpy(dtype=float)
    a = a_s.to_numpy(dtype=float)
    tp_raw = tp_raw_s.to_numpy(dtype=float)
    vol_med = vol_med_s.to_numpy(dtype=float)
    cond_arr = cond.to_numpy()

    N_ael = 24
    result = []
    ultimo = -999

    for i in np.flatnonzero(cond_arr):
        if i - ultimo <= 6:
            continue
        ai = a[i]
        if not (np.isfinite(ai) and ai > 0):
            continue

        # AEL: j = argmin(l[i-24..i-3]), i-j >= 3
        if i < N_ael:
            continue
        win_l = l[i - N_ael : i - 2]   # i-24..i-3 inclusive
        if len(win_l) < 1:
            continue
        j = i - N_ael + int(np.argmin(win_l))
        if i - j < 3:
            continue

        sl_ael = l[j]

        # Q: 4 chequeos en barra i
        q1 = (c[i] - o[i]) / ai >= 0.6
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
        dtp = max(1.5 * d1R, min(3.5 * d1R, (tp_r - ci) / ci))
        tp = ci * (1.0 + dtp)

        trail = float(k_tr * d1R * ci) if k_tr > 0.0 else None
        result.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), trail=trail, max_barras=120, tag="F113"))
        ultimo = i

    return result
