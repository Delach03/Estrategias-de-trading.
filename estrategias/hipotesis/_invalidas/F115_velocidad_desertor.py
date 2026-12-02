from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F115_velocidad_desertor",
    "deriva_de": "F063_desertor",
    "fuente": "_fuentes/liquidations - Stylized Model of the Squeeze and Retail Averaging Down Cascade.txt",
    "mecanismo": (
        "F063 midió el NIVEL de largos_cuentas en su cuantil bajo de 30 días: n=136, E +0.482% "
        "pero p_nulo 0.75 y 2/8 → el nivel solo dice que esa moneda tiene al minorista "
        "estructuralmente prudente, no FECHA nada. Lo informativo es la VELOCIDAD de la cohorte: "
        "con la tendencia propia viva, un largos_cuentas que CAE rápido (en unidades de su propia "
        "variabilidad) es capitulación en curso — cuentas cerrando o liquidadas fuera del largo, "
        "ventas a mercado que terminan — y deja a esa cohorte plana o corta contra una tendencia "
        "viva: tiene que recomprar más arriba. La derivada de 24h en su cola suave es mucho más "
        "frecuente que el nivel en q30, y queda UNA sola condición de posicionamiento. "
        "Respaldo: ingrediente largos_cuentas 6/11 sobre el azar, mediana +0.052%."
    ),
    "regla": (
        "(B) g = lc - lc[i-24] <= -b0 × std_propio_720 (caída rápida en desvíos propios). "
        "(A) c > sma(c,240) (fase propia viva) y max(h[i-47..i]) - c >= 1 ATR (retroceso). "
        "(C) gatillo distinto: c > max(h[i-r..i-1]) y c > o (el que salió empieza a estar equivocado). "
        "AEL = argmin(l[i-48..i-3]); SL = l_j - colchón Q. "
        "TP = max(h[i-119..i-1]) acotado a [1.5R, 3.0R]. max_barras=96."
    ),
    "prediccion": (
        "n 150–280; aciertos 40%; payoff ~1.9R; E >= +0.40%; exceso > +0.30% y >=5/8; racha ~11–18. "
        "Si n < 150 con b0=0.75 y r=6: contingencia b0=0.50, r=4 (declarado aquí, no juzgado)."
    ),
    "refuta_si": (
        "Usar el NIVEL (lc <= cuantil 0.30 de 720) da el mismo exceso → es F063 otra vez. "
        "O b0=1.25 no da más exceso que 0.75 (el z no mide capitulación). "
        "O exceso <0 en >=5/8. O la mayoría de las salidas son por SL con colchón 1.5 ATR."
    ),
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 950,
    "variantes": [
        {"b0": 0.75, "r": 6, "k_tr": 0.0},
        {"b0": 1.25, "r": 6, "k_tr": 0.0},
        {"b0": 0.75, "r": 4, "k_tr": 0.0},
        {"b0": 0.75, "r": 6, "k_tr": 1.5},
    ],
}


def senales(df, b0, r, k_tr):
    """Capitulación por velocidad de largos_cuentas + tendencia propia + gatillo de ruptura. Entra i+1."""
    c_s = df["c"]
    o_s = df["o"]
    h_s = df["h"]
    l_s = df["l"]
    vol_s = df["vol"]
    tbuy_s = df["tbuy"]
    a_s = atr(df)
    lc_s = df["largos_cuentas"]

    # g_i = lc_i - lc[i-24]  (NaN donde lc es NaN o sin historia)
    g_s = lc_s - lc_s.shift(24)

    # s_i = std rodante de g sobre 720 barras, desplazado 1
    s_s = g_s.rolling(720, min_periods=360).std().shift(1)

    # (B) caída rápida: g <= -b0 * s
    cond_B = g_s <= (-b0 * s_s)

    # (A) tendencia propia viva y retroceso con techo
    sma240_s = c_s.rolling(240, min_periods=120).mean()
    techo48_s = h_s.rolling(48).max()   # max(h[i-47..i])
    cond_A = (c_s > sma240_s) & ((techo48_s - c_s) >= a_s)

    # (C) gatillo: c > max(h[i-r..i-1]) y c > o
    techo_r_s = h_s.rolling(r).max().shift(1)   # max(h[i-r..i-1])
    cond_C = (c_s > techo_r_s) & (c_s > o_s)

    cond = (cond_A & cond_B & cond_C).fillna(False)

    # TP bruto: max(h[i-119..i-1]) (5 días del retroceso)
    tp_raw_s = h_s.rolling(119).max().shift(1)

    # Vol mediana para Q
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

        # Q: 4 chequeos estándar en barra i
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
        dtp = max(1.5 * d1R, min(3.0 * d1R, (tp_r - ci) / ci))
        tp = ci * (1.0 + dtp)

        trail = float(k_tr * d1R * ci) if k_tr > 0.0 else None
        result.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), trail=trail, max_barras=96, tag="F115"))
        ultimo = i

    return result
