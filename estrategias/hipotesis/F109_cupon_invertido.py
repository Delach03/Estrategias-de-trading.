from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F109_cupon_invertido",
    "deriva_de": "F057_cortos_rentados",
    "mecanismo": (
        "Funding medio ≤ 0 durante w_f barras: en neto pagaron los CORTOS. Hay una cohorte "
        "vendida contra una tendencia alcista declarada que pierde en precio y en cupón a la "
        "vez (el cupón corre cada 8h pase lo que pase). Su empate está en el promedio al que "
        "vendió; cuando el precio recupera la media de 1 día tras varias horas debajo, esa "
        "posición queda bajo el agua con la factura corriendo. No se arbitra porque la respuesta "
        "natural al funding negativo es la base invertida (delta cero, no mueve el precio)."
    ),
    "regla": (
        "funding.rolling(w_f).mean() ≤ 0 + c cruza por encima de MA24 después de d_b barras "
        "consecutivas con c < MA24. SL bajo el mínimo confirmado de las últimas 24 barras "
        "(AEL = min l[i-24..i-3]). TP 2R fijo. max_barras configurable por variante."
    ),
    "prediccion": (
        "E > 0.3% por operación, n ~150–350 en entrenamiento (7 monedas, datos funding "
        "desde 2021-12 → ~2.700 días-moneda alcistas útiles). PF > 1.2. Exceso > 0 en ≥5/7."
    ),
    "refuta_si": (
        "La misma regla con media(funding) > 0 rinde igual o mejor: se cobra recuperación de "
        "media en tendencia y la cohorte rentada no existe. n < 120 en entrenamiento. SL se "
        "lleva más del 50% de las salidas. Racha perdedora muy por encima de ~15 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 300,
    "variantes": [
        {"w_f": 72, "d_b": 8, "max_b": 168},
        {"w_f": 48, "d_b": 6, "max_b": 168},
    ],
}


def senales(df, w_f, d_b, max_b):
    """Cohorte de cortos rentados + gatillo de cruce alcista de MA24. Entrada apertura i+1."""
    c       = df["c"]
    o       = df["o"]
    h       = df["h"]
    l       = df["l"]
    vol     = df["vol"]
    tbuy    = df["tbuy"]
    funding = df["funding"]
    a       = atr(df)

    cohorte = funding.rolling(w_f, min_periods=w_f // 2).mean() <= 0

    m          = c.rolling(24).mean()
    c_below    = (c < m).astype(float)
    all_below  = c_below.rolling(d_b).min().shift(1) == 1.0
    gatillo    = (c > m) & all_below

    cond = (cohorte & gatillo).fillna(False).to_numpy()

    ael_arr     = l.rolling(22).min().shift(3).to_numpy()
    vol_med_arr = vol.rolling(120).median().to_numpy()

    cv    = c.to_numpy()
    ov    = o.to_numpy()
    hv    = h.to_numpy()
    lv    = l.to_numpy()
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

        q1    = (volv[i] > 0) and (tbuyv[i] / volv[i] >= 0.55)
        q2    = (cv[i] - ov[i]) >= 0.4 * av[i]
        rango = hv[i] - lv[i]
        q3    = (rango > 0) and ((cv[i] - lv[i]) / rango >= 2.0 / 3.0)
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
        out.append(Senal(int(i), +1, sl=float(sl), tp=float(tp), max_barras=int(max_b), tag="F109"))
        ultimo = i

    return out
