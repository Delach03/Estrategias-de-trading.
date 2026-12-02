from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F108_resiste_el_barrido",
    "deriva_de": "F103_reclamo_btc",
    "mecanismo": (
        "BTC perfora su mínimo de N barras (cascada de liquidaciones comunes a 8 monedas) "
        "y lo reclama. La alt que NO perforó su propio mínimo en esa ventana es donde esa "
        "venta forzada fue absorbida. Pierden: (a) quien vendió la alt como proxy de BTC y "
        "debe recomprarla sin referencia de precio, y (b) quien vendió la ruptura de la alt "
        "esperando que siguiera a BTC, cuyo stop es el máximo que el reclamo recupera. "
        "No se arbitra porque el otro lado es comprar una alt mientras BTC marca mínimos."
    ),
    "regla": (
        "Cascada en BTC (breach >= g*rango_medio, BTC recupera) + alt no perfora su mínimo "
        "de N barras en la misma ventana J + cierre de la alt por encima del máximo de las "
        "últimas r barras previas. SL bajo el mínimo reciente confirmado (AEL = min l[i-12..i-3]). "
        "TP 2R fijo."
    ),
    "prediccion": (
        "E > 0.5% por operación, n ~180–400 en entrenamiento (7 monedas; BTC no dispara "
        "porque su barrido y su resistencia se contradicen). PF > 1.4. Exceso > 0 en ≥5/7."
    ),
    "refuta_si": (
        "Quitar la condición de resistencia da el mismo exceso: no hay fuerza relativa, es "
        "rebote de cascada pura. N=120 rinde menos que N=72: la profundidad no mide cascada. "
        "Exceso ≤0 en ≥3 de 7 monedas. Racha perdedora muy por encima de ~14 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 300,
    "variantes": [
        {"N": 72,  "J": 6,  "g": 0.5, "r": 6},
        {"N": 120, "J": 6,  "g": 0.5, "r": 6},
        {"N": 72,  "J": 12, "g": 0.3, "r": 6},
    ],
}


def senales(df, N, J, g, r):
    """Cascada BTC + resistencia de la alt + gatillo de reclamo propio. Entrada apertura i+1."""
    c    = df["c"]
    o    = df["o"]
    h    = df["h"]
    l    = df["l"]
    vol  = df["vol"]
    tbuy = df["tbuy"]
    a    = atr(df)

    btc_l = df["btc_l"] if "btc_l" in df.columns else df["btc_c"]
    btc_h = df["btc_h"] if "btc_h" in df.columns else df["btc_c"]
    btc_c = df["btc_c"]

    niv_btc     = btc_l.rolling(N).min().shift(1)
    rmed        = (btc_h - btc_l).rolling(24).mean().shift(1)
    btc_l_min_J = btc_l.rolling(J).min()
    rmed_safe   = rmed.where(rmed > 0)

    cascada = (
        (btc_l_min_J < niv_btc)
        & ((niv_btc - btc_l_min_J) / rmed_safe >= g)
        & (btc_c > niv_btc)
    )

    niv_alt  = l.rolling(N).min().shift(1)
    l_min_J  = l.rolling(J).min()
    resistencia = l_min_J > niv_alt

    h_max_r = h.rolling(r).max().shift(1)
    gatillo = c > h_max_r

    cond = (cascada & resistencia & gatillo).fillna(False).to_numpy()

    ael_arr     = l.rolling(10).min().shift(3).to_numpy()
    vol_med_arr = vol.rolling(120).median().to_numpy()

    cv    = c.to_numpy()
    ov    = o.to_numpy()
    av    = a.to_numpy()
    volv  = vol.to_numpy()
    tbuyv = tbuy.to_numpy()

    out    = []
    ultimo = -999
    for i in np.flatnonzero(cond):
        if i - ultimo <= 6:
            continue
        if np.isnan(av[i]) or np.isnan(ael_arr[i]):
            continue

        q1 = (volv[i] > 0) and (tbuyv[i] / volv[i] >= 0.55)
        q2 = (cv[i] - ov[i]) >= 0.5 * av[i]
        q3 = (not np.isnan(vol_med_arr[i])) and (volv[i] >= vol_med_arr[i])
        q_sum = int(q1) + int(q2) + int(q3)

        if q_sum == 0:
            continue

        cushion = 1.0 * av[i] if q_sum >= 2 else 1.5 * av[i]
        sl      = ael_arr[i] - cushion
        entry   = cv[i]

        if sl >= entry:
            continue

        d1R = (entry - sl) / entry
        if d1R < 0.006:
            sl  = entry * (1.0 - 0.006)
            d1R = 0.006
        if d1R > 0.060:
            continue

        tp = entry * (1.0 + 2.0 * d1R)
        out.append(Senal(int(i), +1, sl=float(sl), tp=float(tp), max_barras=120, tag="F108"))
        ultimo = i

    return out
