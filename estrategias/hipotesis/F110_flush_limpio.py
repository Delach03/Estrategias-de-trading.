from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F110_flush_limpio",
    "fuente": "_fuentes/open_interest - Open Interest Divergence Flushes and Regime Filtered Backtest.txt",
    "mecanismo": (
        "En caída dentro de tendencia alcista, OI que cae en el percentil q_oi inferior de "
        "su propia historia (washout de largos apalancados): cada contrato liquidado es una "
        "venta a mercado que no se repite y el inventario de vendedores forzados es finito. "
        "Si el precio perfora el mínimo de n_min barras y lo reclama, pierde el que vendió "
        "esa ruptura contra un libro que ya no tiene oferta forzada detrás. Su stop es el "
        "nivel reclamado. No es F066 (que medía OI creciente = cortos nuevos)."
    ),
    "regla": (
        "d_oi = oi/oi.shift(24)-1 cae por debajo de su propio percentil q_oi rodante de "
        "720 barras + barrido fallido del mínimo propio de n_min barras (l_min_j < niv, "
        "c > niv). SL bajo el extremo del barrido (AEL = l_min_j sin confirmación adicional). "
        "TP 2R fijo."
    ),
    "prediccion": (
        "E > 0.4% por operación, n ~150–300 en entrenamiento (7 monedas, OI desde 2021-12). "
        "PF > 1.3. Exceso > 0 en ≥5/7 monedas."
    ),
    "refuta_si": (
        "Quitar la condición de OI flush da el mismo exceso: es un barrido fallido cualquiera, "
        "ya medido ≈0R. El exceso no depende de q_oi (si 0.40 rinde igual que 0.25, el cuantil "
        "no mide liquidación). Exceso sobre el nulo negativo en ≥6 monedas. "
        "Racha perdedora muy por encima de ~16 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 950,
    "variantes": [
        {"q_oi": 0.25, "n_min": 72, "j": 6},
        {"q_oi": 0.40, "n_min": 48, "j": 6},
    ],
}


def senales(df, q_oi, n_min, j):
    """OI flush (desapalancamiento en cuantil bajo) + barrido fallido propio. Entrada apertura i+1."""
    c    = df["c"]
    l    = df["l"]
    vol  = df["vol"]
    tbuy = df["tbuy"]
    oi   = df["oi"]
    a    = atr(df)

    d_oi  = oi / oi.shift(24).replace(0, np.nan) - 1
    u     = d_oi.rolling(720, min_periods=360).quantile(q_oi).shift(1)
    flush = (d_oi < 0) & (d_oi <= u)

    niv     = l.rolling(n_min).min().shift(1)
    l_min_j = l.rolling(j).min()
    barrido = (l_min_j < niv) & (c > niv)

    cond = (flush & barrido).fillna(False).to_numpy()

    ael_arr     = l_min_j.to_numpy()
    vol_med_arr = vol.rolling(120).median().to_numpy()

    cv    = c.to_numpy()
    av    = a.to_numpy()
    volv  = vol.to_numpy()
    tbuyv = tbuy.to_numpy()
    oiv   = oi.to_numpy()

    out    = []
    ultimo = -999
    for i in np.flatnonzero(cond):
        if i - ultimo <= 6:
            continue
        if np.isnan(av[i]) or np.isnan(ael_arr[i]):
            continue

        q1    = (i > 0) and (not np.isnan(oiv[i - 1])) and (oiv[i] < oiv[i - 1])
        q2    = (volv[i] > 0) and (tbuyv[i] / volv[i] >= 0.55)
        q3    = (not np.isnan(vol_med_arr[i])) and (volv[i] >= 1.2 * vol_med_arr[i])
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
        out.append(Senal(int(i), +1, sl=float(sl), tp=float(tp), max_barras=120, tag="F110"))
        ultimo = i

    return out
