from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F121_rebote_atrapado",
    "mecanismo": (
        "En un rebote dentro de mercado bajista, el OI que sube entre el piso de la pierna (p) "
        "y la barra actual son contratos nuevos: si fueran cortos recomprando, el OI caería. "
        "Un funding positivo >= percentil q_f de su propia historia dice que esos contratos son "
        "largos que pagan cupón cada 8 h. Cuando el rebote falla (devolvió >= 1-u de la pierna, "
        "aún por encima de la base), esa cohorte pierde en precio y en alquiler a la vez; "
        "sus stops están debajo del mínimo p: la salida forzada atraviesa la base. "
        "No se arbitra: el carry delta-neutral cobra el mismo cupón pero no empuja el precio. "
        "Diagnóstico de origen: F119 con funding saturado a dos colas dio cortos n=341 E=+0.199% "
        "vs largos n=96 E=-0.700%."
    ),
    "regla": (
        "Corto en 1h: pierna (mínimo p + pico jh confirmado con i-jh>=2) >= b*ATR; "
        "precio devolvió >=(1-u) de la pierna y sigue sobre la base; "
        "funding_rolling_24 > 0 y >= percentil q_f de los últimos 480 períodos; "
        "OI actual > OI en p. Stop = h[jh] + colchón (1.0 o 1.5 ATR por calidad Q). "
        "TP = l[p] - e*rebote (extensión bajo la base). Trail = tr*riesgo. max_barras=96."
    ),
    "prediccion": (
        "n 60-140 en entrenamiento sumando 8 monedas (bajista útil 2022-2023, derivados desde 2021-12). "
        "Aciertos 38-45%, payoff 2.0-2.6 R, E > +0.35% neto por operación, PF >= 1.20, "
        "SR/op >= 0.25 entrenamiento y >= 0.35 walk-forward. "
        "Exceso > +0.30% sobre cortos al azar, p < 0.05 en >= 6 de 8 monedas. "
        "Riesgo principal: walk-forward tiene solo 42 días bajistas; si C1 falla, es por calendario."
    ),
    "refuta_si": (
        "1. Factura invertida (tasa<0 u oi[i]<=oi[p]) rinde igual o mejor. "
        "2. Exceso sobre cortos al azar con p>=0.05 o <6/8 monedas. "
        "3. SL en >55% de salidas con colchón 1.5 ATR: h[jh] no era AEL confirmado. "
        "4. TP alcanzado en <15% de ops: la venta forzada más allá de la base no existe. "
        "5. Racha perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "VENTAS",
    "calentamiento": 720,
    "variantes": [
        {"lb": 72,  "b": 2.5, "u": 0.75, "q_f": 0.60, "e": 0.5, "tr": 1.0},
        {"lb": 72,  "b": 2.0, "u": 0.75, "q_f": 0.60, "e": 0.5, "tr": 1.0},
        {"lb": 120, "b": 2.5, "u": 0.60, "q_f": 0.75, "e": 0.5, "tr": 1.0},
        {"lb": 72,  "b": 2.5, "u": 0.75, "q_f": 0.60, "e": 0.5, "tr": 0.0},
    ],
    "deriva_de": "F119_saturado_rechazado",
    "fuente": "_fuentes/funding - Crowded Longs Funding Tax Extremes and Open Interest Regimes.txt",
}


def senales(df, lb, b, u, q_f, e, tr):
    """df: t, o, h, l, c, vol, tbuy, oi, funding (NaN where absent).
    Señales cortas (dir=-1); el motor aplica el filtro de régimen BAJISTA."""
    c_arr    = df["c"].to_numpy()
    h_arr    = df["h"].to_numpy()
    l_arr    = df["l"].to_numpy()
    vol_arr  = df["vol"].to_numpy()
    tbuy_arr = df["tbuy"].to_numpy()
    oi_arr   = df["oi"].to_numpy()

    a_s      = atr(df)
    a_arr    = a_s.to_numpy()

    tasa_s   = df["funding"].rolling(24).mean()
    tasa     = tasa_s.to_numpy()
    qf_arr   = tasa_s.rolling(480, min_periods=360).quantile(q_f).to_numpy()
    qf85_arr = tasa_s.rolling(480, min_periods=360).quantile(0.85).to_numpy()
    medv_arr = df["vol"].rolling(120).median().to_numpy()
    atrm_arr = a_s.rolling(120).mean().to_numpy()

    n = len(c_arr)
    result = []

    for i in range(1, n):
        # Verificar cantidades calculadas (NaN = sin señal)
        if not np.isfinite(a_arr[i]):
            continue
        if not np.isfinite(tasa[i]) or not np.isfinite(qf_arr[i]):
            continue
        if not np.isfinite(oi_arr[i]):
            continue
        if not np.isfinite(medv_arr[i]) or not np.isfinite(atrm_arr[i]):
            continue

        # Familia b (salida temprana): funding positivo y sobre percentil q_f
        if not (tasa[i] > 0 and tasa[i] >= qf_arr[i]):
            continue

        # Encontrar p: índice del mínimo de l en las últimas lb barras (i incluida)
        win_start = max(0, i - lb + 1)
        p = win_start + int(np.argmin(l_arr[win_start: i + 1]))

        if i - p < 4:
            continue

        # OI en p debe ser finito
        if not np.isfinite(oi_arr[p]):
            continue

        # Familia b: OI subió desde p
        if not (oi_arr[i] > oi_arr[p]):
            continue

        # Encontrar jh: índice del máximo de h en [p+1, i]
        jh = p + 1 + int(np.argmax(h_arr[p + 1: i + 1]))

        # AEL confirmado: jh-p>=2 y i-jh>=2 (dos barras cerradas sin superar h[jh])
        if jh - p < 2:
            continue
        if i - jh < 2:
            continue

        rebote = h_arr[jh] - l_arr[p]
        if rebote < b * a_arr[i]:
            continue

        # Estado de fracaso: devolvió >=(1-u) de la pierna, aún sobre la base
        base = l_arr[p]
        if not (base < c_arr[i] <= base + u * rebote):
            continue

        # Calidad Q (1 punto por ítem)
        q1 = q2 = q3 = q4 = 0

        dv = vol_arr[i] + vol_arr[i - 1]
        if (np.isfinite(tbuy_arr[i]) and np.isfinite(tbuy_arr[i - 1]) and
                np.isfinite(vol_arr[i]) and np.isfinite(vol_arr[i - 1]) and dv > 0):
            q1 = int((tbuy_arr[i] + tbuy_arr[i - 1]) / dv <= 0.47)

        if np.isfinite(vol_arr[i]) and np.isfinite(medv_arr[i]):
            q2 = int(vol_arr[i] >= medv_arr[i])

        q3 = int(rebote >= 3.5 * a_arr[i])

        if np.isfinite(qf85_arr[i]):
            q4 = int(tasa[i] >= qf85_arr[i])

        Q = q1 + q2 + q3 + q4

        if Q == 0:
            continue

        # Colchón según Q y estado de volatilidad
        expanding = bool(a_arr[i] > 1.5 * atrm_arr[i])
        colchon = 1.5 * a_arr[i] if (Q == 1 or expanding) else 1.0 * a_arr[i]

        sl     = h_arr[jh] + colchon
        riesgo = sl - c_arr[i]

        if riesgo < 0.8 * a_arr[i]:
            continue
        if riesgo > 4.0 * a_arr[i]:
            continue
        if riesgo < 0.008 * c_arr[i]:  # piso de costo: 0.12% <= 15% de R
            continue

        tp = base - e * rebote
        if c_arr[i] - tp < 1.2 * riesgo:
            continue

        trail = float(tr * riesgo) if tr > 0 else None

        result.append(Senal(int(i), -1,
                            sl=float(sl),
                            tp=float(tp),
                            trail=trail,
                            max_barras=96,
                            tag="F121"))

    return result
