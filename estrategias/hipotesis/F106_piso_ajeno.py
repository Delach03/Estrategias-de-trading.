from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F106_piso_ajeno",
    "mecanismo": (
        "BTC pierde el mínimo del día anterior y lo recupera en J horas; la alt no pierde el suyo. "
        "Dos cohortes compran: quien vendió la alt como proxy de BTC tiene que recomprarla sin "
        "referencia de precio, y el corto que apostó 'cae todo con BTC' queda atrapado porque la "
        "alt no cedió. No se arbitra porque en dólares la alt también cae (se lee debilidad) y el "
        "par alt/BTC delta-neutral no empuja el precio en dólares."
    ),
    "regla": (
        "COMPRAS 1h: BTC perfora y recupera su mínimo D-1 en ventana J=3 barras; la alt no cierra "
        "bajo su mínimo D-1 ni supera u_pen=0.25 ATR de mecha; stop bajo el mínimo que la alt "
        "defendió; TP=2R, max 96 barras."
    ),
    "prediccion": (
        "~0.4 señales/día × 8 monedas, −35% por Q=0 y rango 1R → n 150–450 en entrenamiento. "
        "E > +0.35%, PF ≥ 1.25, aciertos 40–46%, SR/op ≥ 0.25, exceso positivo en ≥6/8. "
        "Racha esperada ≈10, hasta ~18."
    ),
    "refuta_si": (
        "Con u_pen=10 (cualquier alt, perfore o no) el exceso es igual o mejor; exceso no cambia "
        "al quitar la condición de recuperación de BTC; >55% salidas por SL; exceso ≤0 en ≥3 "
        "monedas; n < 150; racha muy por encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 240,
    "variantes": [
        {"J": 3, "u_pen": 0.25, "tp_r": 2.0},
        {"J": 4, "u_pen": 0.35, "tp_r": 2.0},
    ],
}


def senales(df, J, u_pen, tp_r):
    """
    df: barras 1h con t (ms), o, h, l, c, vol, tbuy y columnas btc_*.
    Decisión en barra i cerrada; entrada en apertura de i+1.
    """
    t_ms = df["t"].to_numpy(dtype=np.int64)
    h_arr = df["h"].to_numpy(dtype=float)
    l_arr = df["l"].to_numpy(dtype=float)
    c_arr = df["c"].to_numpy(dtype=float)
    vol_arr = df["vol"].to_numpy(dtype=float)
    tbuy_arr = df["tbuy"].to_numpy(dtype=float)
    a_arr = atr(df).to_numpy(dtype=float)

    # Resolver columnas BTC
    cols = set(df.columns)
    btc_l_col = next((x for x in ("btc_l", "btc_low", "btc_min", "l_btc") if x in cols), None)
    btc_c_col = next((x for x in ("btc_c", "btc_close", "c_btc") if x in cols), None)
    if btc_l_col is None and btc_c_col is None:
        return []

    btc_l_arr = (
        df[btc_l_col].to_numpy(dtype=float) if btc_l_col
        else df[btc_c_col].to_numpy(dtype=float)
    )
    btc_c_arr = (
        df[btc_c_col].to_numpy(dtype=float) if btc_c_col
        else btc_l_arr.copy()
    )

    # Día UTC por barra (apertura en ms)
    day_arr = t_ms // 86_400_000

    # Estadísticas por día: mín de l, mín de btc_l, conteo de barras
    unique_days, inv = np.unique(day_arr, return_inverse=True)
    n_days = len(unique_days)

    day_min_l = np.full(n_days, np.nan)
    day_min_btcl = np.full(n_days, np.nan)
    day_count = np.zeros(n_days, dtype=np.int32)

    for k in range(n_days):
        mask = inv == k
        day_min_l[k] = np.min(l_arr[mask])
        vals = btc_l_arr[mask]
        valid = vals[~np.isnan(vals)]
        if valid.size > 0:
            day_min_btcl[k] = np.min(valid)
        day_count[k] = int(np.sum(mask))

    day_to_k = {int(d): k for k, d in enumerate(unique_days)}

    # Mediana de volumen rodante (20 barras, desplazada 1 para no incluir barra i)
    vol_med_arr = (
        df["vol"].rolling(20, min_periods=20).median().shift(1).to_numpy(dtype=float)
    )

    n = len(df)
    result = []
    last_sig = -999

    for i in range(J + 1, n):
        # Enfriamiento 12 barras
        if i - last_sig < 12:
            continue

        d = int(day_arr[i])
        d_prev = d - 1
        k_prev = day_to_k.get(d_prev)
        if k_prev is None:
            continue
        if day_count[k_prev] < 20:
            continue

        L = float(day_min_l[k_prev])
        Lb = float(day_min_btcl[k_prev])
        if np.isnan(Lb):
            continue

        a_i = a_arr[i]
        if np.isnan(a_i) or a_i <= 0:
            continue

        # Ventana i−J+1..i (J barras)
        ws = i - J + 1
        btc_l_win = btc_l_arr[ws:i + 1]
        btc_c_win = btc_c_arr[ws:i + 1]

        if np.any(np.isnan(btc_l_win)) or np.any(np.isnan(btc_c_win)):
            continue

        # Condición 1: BTC perdió el piso y lo recuperó
        if np.min(btc_l_win) >= Lb:
            continue
        if btc_c_arr[i] <= Lb:
            continue
        if btc_c_arr[i] <= btc_c_arr[i - 1]:
            continue

        # Condición 2: la alt no perdió su piso
        c_win = c_arr[ws:i + 1]
        l_win = l_arr[ws:i + 1]

        if np.any(c_win < L):
            continue

        pen = (L - np.min(l_win)) / a_i
        if pen > u_pen:
            continue
        if c_arr[i] <= L:
            continue

        # Calidad Q (4 chequeos)
        q = 0
        h_i, l_i, c_i = h_arr[i], l_arr[i], c_arr[i]
        rng = h_i - l_i
        if rng > 0 and (c_i - l_i) / rng >= 0.66:
            q += 1
        if not np.isnan(vol_med_arr[i]) and vol_arr[i] >= vol_med_arr[i]:
            q += 1
        if vol_arr[i] > 0 and tbuy_arr[i] / vol_arr[i] >= 0.55:
            q += 1
        if pen <= 0.5 * u_pen:
            q += 1

        if q == 0:
            continue

        cushion = 1.0 if q >= 3 else (1.25 if q == 2 else 1.5)

        # AEL = mín(l en i−J..i) — el piso que la alt defendió
        ael = float(np.min(l_arr[i - J:i + 1]))
        sl = ael - cushion * a_i

        # 1R en rango [0.006; 0.050]
        one_r = (c_i - sl) / c_i
        if one_r > 0.050:
            continue
        if one_r < 0.006:
            sl = c_i * (1.0 - 0.006)
            one_r = 0.006

        tp = c_i * (1.0 + tp_r * one_r)

        result.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), max_barras=96, tag="F106"))
        last_sig = i

    return result
