from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F107_alquiler_girado",
    "mecanismo": (
        "Cuando la tasa de funding cae respecto de su propia semana mientras la tendencia mayor sube, "
        "alguien abre cortos con tamaño contra la tendencia y empieza a pagar por hacerlo. Pierde en "
        "precio y en cupón a la vez; su stop está en un solo lugar: arriba del máximo reciente. Al "
        "lado, el que vendió el retroceso esperando continuación queda atrapado en el mismo nivel. "
        "No se arbitra porque la respuesta natural al funding barato (comprar perpetuo, vender contado) "
        "es delta cero y no mueve el precio; el flujo que lo mueve es la cobertura del corto apretado."
    ),
    "regla": (
        "COMPRAS 1h: funding cae >0.75σ respecto de su semana previa (o f_c≤0); retroceso ≥1 ATR "
        "desde H24; cierre rompe los 2 máximos anteriores sin superar H24; mínimo más alto; "
        "stop bajo el mínimo del retroceso; TP=H24 acotado a [1.2R; 3.5R], max 120 barras."
    ),
    "prediccion": (
        "~1.600 días-moneda alcistas con dato (~38.000 barras); condición 1 califica ~20–25% y "
        "gatillo ~5%: n 180–400 en entrenamiento. E > +0.45%, PF ≥ 1.30, aciertos 44–50%, "
        "SR/op ≥ 0.25, exceso positivo en ≥6/8. Racha esperada ≈9, hasta ~17."
    ),
    "refuta_si": (
        "Con signo invertido (+u_f) rinde lo mismo; exceso no cambia al quitar condición de funding; "
        ">50% salidas por SL; n < 150 en entrenamiento; racha muy sobre 17 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 760,
    "variantes": [
        {"u_f": 0.75, "max_b": 120},
        {"u_f": 0.35, "max_b": 120},
    ],
    "deriva_de": "F057_cortos_rentados",
}


def senales(df, u_f, max_b):
    """
    df: barras 1h con t (ms), o, h, l, c, vol, tbuy, funding (NaN donde no hay dato).
    Decisión en barra i cerrada; entrada en apertura de i+1.
    """
    if "funding" not in df.columns:
        return []

    a = atr(df)
    c, h, l = df["c"], df["h"], df["l"]
    vol, tbuy = df["vol"], df["tbuy"]
    funding = df["funding"]

    # Estadísticas de funding rodantes (con min_periods completos)
    f_c = funding.rolling(24, min_periods=24).mean()
    f_b = funding.shift(24).rolling(144, min_periods=144).mean()
    s_f = funding.rolling(504, min_periods=504).std()

    # Condición 1: alquiler gira hacia el corto
    safe_sf = s_f.where(s_f > 0)
    z = (f_c - f_b) / safe_sf
    cond1 = ((z <= -u_f) | (f_c <= 0)) & f_c.notna() & f_b.notna() & safe_sf.notna()

    # H24 = máx(h en i−24..i−1)
    H24 = h.shift(1).rolling(24, min_periods=24).max()

    # mín(l en i−7..i) — 8 barras incluyendo i; también es el AEL
    min_l_8 = l.rolling(8, min_periods=8).min()

    # mín(l en i−7..i−1) — 7 barras excluyendo i
    min_l_7p = l.shift(1).rolling(7, min_periods=7).min()

    # Condición 2: retroceso y recuperación
    cond2a = min_l_8 <= H24 - 1.0 * a            # retroceso ≥ 1 ATR desde H24
    cond2b = (c > h.shift(1)) & (c > h.shift(2))  # cierre rompe los 2 máximos anteriores
    cond2c = c < H24                               # NO es ruptura del máximo
    cond2d = l > min_l_7p                          # mínimo más alto
    cond2 = (
        cond2a & cond2b & cond2c & cond2d
        & H24.notna() & min_l_8.notna() & min_l_7p.notna()
    )

    # Calidad Q (3 chequeos)
    vol_med = vol.rolling(20, min_periods=20).median().shift(1)
    rng = h - l
    q1 = ((c - l) / rng.where(rng > 0) >= 0.60).fillna(False)
    q2 = (vol >= vol_med).fillna(False)
    q3 = (tbuy / vol.where(vol > 0) >= 0.52).fillna(False)
    q_sum = q1.astype(int) + q2.astype(int) + q3.astype(int)

    # Máscara combinada
    sig_mask = (cond1 & cond2 & (q_sum > 0)).to_numpy()

    # Arrays para el bucle de señales
    c_arr = c.to_numpy(dtype=float)
    a_arr = a.to_numpy(dtype=float)
    H24_arr = H24.to_numpy(dtype=float)
    min_l_8_arr = min_l_8.to_numpy(dtype=float)
    q_arr = q_sum.to_numpy(dtype=int)

    result = []
    last_sig = -999

    for i in np.flatnonzero(sig_mask):
        i = int(i)

        # Enfriamiento 12 barras
        if i - last_sig < 12:
            continue

        q = q_arr[i]
        ci = c_arr[i]
        ai = a_arr[i]
        h24i = H24_arr[i]
        aeli = min_l_8_arr[i]  # mín del retroceso = AEL

        if np.isnan(ai) or ai <= 0 or np.isnan(h24i) or np.isnan(aeli):
            continue

        cushion = 1.0 if q >= 3 else (1.25 if q == 2 else 1.5)
        sl = aeli - cushion * ai

        # 1R en rango [0.006; 0.050]
        one_r = (ci - sl) / ci
        if one_r > 0.050:
            continue
        if one_r < 0.006:
            sl = ci * (1.0 - 0.006)
            one_r = 0.006

        r_dist = ci * one_r  # = ci - sl

        # TP = H24, acotado a [1.2R; 3.5R]
        tp_ratio = (h24i - ci) / r_dist
        if tp_ratio < 1.2:
            continue
        tp = ci + min(tp_ratio, 3.5) * r_dist

        result.append(Senal(i, 1, sl=float(sl), tp=float(tp), max_barras=max_b, tag="F107"))
        last_sig = i

    return result
