from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F111_barrido_descargado",
    "deriva_de": "F106_piso_ajeno",
    "mecanismo": (
        "BTC perfora el mínimo del día anterior (cascada de liquidaciones comunes a las 8 monedas). "
        "F106 midió la versión cruda —la alt no pierde su propio mínimo— con E −0.139% y 0/8 sobre el azar: "
        "aguantar no distingue absorción real de cortos nuevos apilándose. El discriminante: en la misma jornada "
        "el OI de la alt CAE. Aguantar con contratos netos cerrados = el que vendía fue sacado y el bid se lo comió; "
        "si el OI sube, son cortos nuevos que todavía pueden empujar. "
        "Pierden: el largo liquidado en la cascada de BTC (venta irrepetible) y quien vendió la alt como proxy y "
        "debe recomprarla sin referencia de precio."
    ),
    "regla": (
        "Hora >= h_min; BTC barrió el mínimo del día anterior (mín jornada < pdl_btc) y lo reclamó "
        "(btc_c > pdl_btc); alt no rompió el suyo (mín jornada > pdl); OI cayó >= u_oi desde el arranque del día. "
        "Stop: AEL = mín jornada - colchón Q. TP = c + rr*(c-sl). max_barras=72."
    ),
    "prediccion": (
        "n 150-250 en entrenamiento (OI desde 2021-12 en 7 monedas, ~2 años útiles); "
        "aciertos 40%; payoff 2R; E >= +0.15R (~+0.3%/op neto); racha perdedora esperada ~10."
    ),
    "refuta_si": (
        "E <= 0 o aciertos < 34%; o el subgrupo con OI cayendo no le gana al subgrupo con OI subiendo "
        "(el discriminante no existe y F106 ya cerró el tema); "
        "o racha perdedora muy por encima de 10 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 240,
    "variantes": [
        {"h_min": 3, "u_oi": 0.0, "rr": 2.0},
        {"h_min": 6, "u_oi": 0.005, "rr": 2.0},
    ],
}


def senales(df, h_min, u_oi, rr):
    t_arr = df["t"].to_numpy().astype(np.int64)
    l_arr = df["l"].to_numpy(dtype=float)
    c_arr = df["c"].to_numpy(dtype=float)
    h_arr = df["h"].to_numpy(dtype=float)
    vol_arr = df["vol"].to_numpy(dtype=float)
    tbuy_arr = df["tbuy"].to_numpy(dtype=float)
    btc_l_arr = df["btc_l"].to_numpy(dtype=float)
    btc_c_arr = df["btc_c"].to_numpy(dtype=float)
    oi_arr = df["oi"].to_numpy(dtype=float)
    a_arr = atr(df).to_numpy(dtype=float)

    n = len(t_arr)
    dia_arr = t_arr // 86400000
    hora_arr = (t_arr % 86400000) // 3600000

    # j0[i] = first bar index of the calendar day containing bar i
    j0_arr = np.empty(n, dtype=np.int64)
    j0_arr[0] = 0
    for i in range(1, n):
        j0_arr[i] = i if dia_arr[i] != dia_arr[i - 1] else j0_arr[i - 1]

    # Daily min for l and btc_l (all bars of each day, computed once)
    day_min_l = {}
    day_min_btc_l = {}
    for d in np.unique(dia_arr):
        idx = dia_arr == d
        day_min_l[int(d)] = float(np.min(l_arr[idx]))
        bv = btc_l_arr[idx]
        day_min_btc_l[int(d)] = float(np.min(bv)) if np.all(np.isfinite(bv)) else np.nan

    # Detect if btc_c == c (instrument is BTC itself)
    fin = np.isfinite(btc_c_arr) & np.isfinite(c_arr)
    is_btc = bool(fin.sum() > 10 and np.allclose(btc_c_arr[fin], c_arr[fin], rtol=1e-5))

    result = []
    for i in range(20, n):
        if hora_arr[i] < h_min:
            continue

        ai = a_arr[i]
        if not (np.isfinite(ai) and ai > 0):
            continue

        cur_dia = int(dia_arr[i])
        prev_dia = cur_dia - 1

        pdl = day_min_l.get(prev_dia, np.nan)
        pdl_btc = day_min_btc_l.get(prev_dia, np.nan)
        if not (np.isfinite(pdl) and np.isfinite(pdl_btc)):
            continue

        j0 = int(j0_arr[i])

        # BTC current-day slice (needs finite values)
        btc_today = btc_l_arr[j0:i + 1]
        if np.any(~np.isfinite(btc_today)):
            continue
        min_btc_l_today = float(np.min(btc_today))
        min_l_today = float(np.min(l_arr[j0:i + 1]))

        # Condition 2: BTC swept and reclaimed
        if not (min_btc_l_today < pdl_btc and btc_c_arr[i] > pdl_btc):
            continue

        # Condition 3 or 5 (special case when instrument == BTC)
        if is_btc:
            # Impossible to use cond 3 (would conflict with cond 2); replace with claim check
            if not (c_arr[i] > pdl and min_l_today < pdl):
                continue
        else:
            # Condition 3: alt did not break its own previous-day low
            if not (min_l_today > pdl):
                continue

        # Condition 4: OI discharge since day open
        oi_j0 = oi_arr[j0]
        oi_i = oi_arr[i]
        if not (np.isfinite(oi_j0) and np.isfinite(oi_i) and oi_j0 > 0):
            continue
        if not (oi_i / oi_j0 - 1 <= -u_oi):
            continue

        ci = c_arr[i]
        li = l_arr[i]
        hi_i = h_arr[i]

        # Q quality (per-signal cushion)
        vol_med = float(np.median(vol_arr[i - 19:i + 1]))
        vrel = vol_arr[i] / vol_med if vol_med > 0 else 0.0
        agr = tbuy_arr[i] / vol_arr[i] if vol_arr[i] > 0 else 0.0
        rng = hi_i - li
        cierre_alto = (ci - li) / rng if rng > 0 else 0.0
        q_limpia = (vrel >= 1.0) and (agr >= 0.55) and (cierre_alto >= 0.6)
        colchon = 1.0 * ai if q_limpia else 1.5 * ai

        sl = min_l_today - colchon
        dist = (ci - sl) / ai
        if not (0.8 <= dist <= 4.0):
            continue

        tp = ci + rr * (ci - sl)
        result.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), max_barras=72, tag="F111"))

    return result
