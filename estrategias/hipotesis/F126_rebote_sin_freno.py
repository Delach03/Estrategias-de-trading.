from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F126_rebote_sin_freno",
    "deriva_de": "F121_rebote_atrapado",
    "mecanismo": (
        "Rebote dentro de una pierna bajista con OI que sube entre el piso y la barra actual: "
        "son contratos NUEVOS (si fueran cortos recomprando, el OI caería). Con funding positivo "
        "en percentil >= q_f de su propia historia, esos contratos son largos que además pagan "
        "carry cada 8 h. Cuando el rebote se quiebra con la vela cerrada, esa cohorte queda "
        "comprada arriba, en pérdida y pagando: su salida es venta a mercado que empuja hacia el "
        "piso. F121 midió TRAIL n=221 E=-1.448% vs TP n=28 E=+5.885% y TIEMPO n=20 E=+8.434%: "
        "el trailing cortaba la operación antes de que la fatiga de carry (mecanismo lento) obrara. "
        "Se saca el trailing, se sube el percentil de funding a >= 0.75 (cohorte más cargada) y "
        "se alarga la pierna para que el objetivo estructural pague el costo. "
        "Fuente: '_fuentes/Funding Crowded Longs Funding Tax And Backtest.txt'."
    ),
    "regla": (
        "Corto 1h solo régimen bajista. Pierna bajista >= 6% hasta el piso j; rebote >= 2% desde j; "
        "primer quiebre del rebote (cierre bajo los 3 mínimos previos, barra todavía sobre el piso); "
        "OI[i] >= OI[j]*1.03 y funding[i] positivo en percentil >= q_f de las últimas w_f barras. "
        "Q de la vela de quiebre elige colchón: Q>=3 → k*ATR, Q==2 → 1.5*k*ATR, Q<=1 → no entrar. "
        "Stop sobre el techo del rebote + colchón; objetivo en piso - 0.5*ATR; sin trailing."
    ),
    "prediccion": (
        "n esperada 150-260 ops en entrenamiento sumando 8 monedas (solo régimen bajista). "
        "F121 llegó a 271 con percentil menor y pierna más corta; acá se relaja el gatillo "
        "a primer quiebre (sin confluencia extra). E > +0.35% por operación (variante sin "
        "trailing midió +0.38% en entrenamiento F121). PF >= 1.3, aciertos 38-45%, payoff ~1.6R, "
        "~4-8 ops por moneda y año bajista. Racha perdedora esperada ~10, hasta 14-16 reales "
        "porque las 8 monedas caen juntas."
    ),
    "refuta_si": (
        "E <= 0 con n >= 150; o el SL se come el resultado igual que con trailing (problema en la "
        "entrada, no en la gestión, y el refinamiento queda refutado); o exceso sobre el nulo <= 0 "
        "en más de 3 de las 8 monedas; o racha perdedora muy por encima de 16 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "VENTAS",
    "calentamiento": 960,
    "variantes": [
        {"lb": 120, "q_f": 0.75, "w_f": 720, "k": 1.0, "rr": 1.2, "mb": 120},
        {"lb": 120, "q_f": 0.80, "w_f": 720, "k": 1.0, "rr": 1.2, "mb": 120},
        {"lb": 168, "q_f": 0.75, "w_f": 720, "k": 1.0, "rr": 1.2, "mb": 168},
        {"lb": 96,  "q_f": 0.75, "w_f": 480, "k": 1.5, "rr": 1.2, "mb": 120},
    ],
    "fuente": "_fuentes/Funding Crowded Longs Funding Tax And Backtest.txt",
}


def senales(df, lb, q_f, w_f, k, rr, mb):
    """
    df: t (ms), o, h, l, c, vol, tbuy, oi, funding (NaN donde no hay dato).
    Todo con velas cerradas <= i; el motor entra en la apertura de i+1.
    dir = -1 siempre (sección VENTAS, el banco filtra el régimen bajista).
    """
    o_arr = df["o"].to_numpy()
    h_arr = df["h"].to_numpy()
    l_arr = df["l"].to_numpy()
    c_arr = df["c"].to_numpy()
    vol_arr = df["vol"].to_numpy()
    tbuy_arr = df["tbuy"].to_numpy()
    oi_arr = df["oi"].to_numpy()
    funding_arr = df["funding"].to_numpy()
    a_arr = atr(df).to_numpy()

    n = len(c_arr)

    # Precomputa condición de quiebre de precio puro (c[i] < min(l[i-3], l[i-2], l[i-1])).
    # Se usa para detectar si alguna barra en [i-5, i-1] ya quebró (tomar solo el primero).
    price_break = np.zeros(n, dtype=bool)
    for idx in range(3, n):
        price_break[idx] = c_arr[idx] < min(l_arr[idx-3], l_arr[idx-2], l_arr[idx-1])

    result = []
    start = max(lb, w_f, 20, 3)

    for i in range(start, n):
        # -- Datos derivados disponibles --
        ai = a_arr[i]
        if np.isnan(ai) or ai <= 0:
            continue

        # -- Paso 5 adelantado: sin dato de OI/funding no hay señal (evita trabajo innecesario) --
        if np.isnan(oi_arr[i]) or np.isnan(funding_arr[i]):
            continue

        # -- Paso 1: piso de la pierna j = argmin de l en [i-lb+1, i] --
        win_start = i - lb + 1
        if win_start < 0:
            continue
        j_rel = int(np.argmin(l_arr[win_start:i+1]))
        j = win_start + j_rel

        # j <= i-6: hay al menos 6 barras de rebote
        if j > i - 6:
            continue
        # j >= i-lb+13 → j_rel >= 12: hay al menos 12 barras de pierna bajista antes del piso
        if j_rel < 12:
            continue

        # -- Paso 2: pierna bajista >= 6% --
        max_h_pierna = float(np.max(h_arr[win_start:j+1]))
        if max_h_pierna < l_arr[j] * 1.06:
            continue

        # -- Paso 3: rebote >= 2% --
        top = float(np.max(h_arr[j+1:i+1]))
        if top < l_arr[j] * 1.02:
            continue

        # -- Paso 4: gatillo de quiebre --
        min_prev3 = min(l_arr[i-3], l_arr[i-2], l_arr[i-1])
        if c_arr[i] >= min_prev3:
            continue
        # Todavía por encima del piso
        if c_arr[i] <= l_arr[j]:
            continue
        # Primer quiebre: ninguna barra en [i-5, i-1] cumplió la condición de precio
        check_start = max(0, i - 5)
        if np.any(price_break[check_start:i]):
            continue

        # -- Paso 5: apalancamiento nuevo y cupón alto --
        if np.isnan(oi_arr[j]):
            continue
        if oi_arr[i] < oi_arr[j] * 1.03:
            continue
        if funding_arr[i] <= 0:
            continue
        fw_start = i - w_f + 1
        if fw_start < 0:
            continue
        funding_window = funding_arr[fw_start:i+1]
        funding_valid = funding_window[~np.isnan(funding_window)]
        if len(funding_valid) < 10:
            continue
        if funding_arr[i] < np.quantile(funding_valid, q_f):
            continue

        # -- Paso 6: Q de la vela de quiebre --
        q_score = 0
        # (a) cuerpo bajista >= 0.6 * ATR
        if o_arr[i] - c_arr[i] >= 0.6 * ai:
            q_score += 1
        # (b) volumen >= 1.2 × mediana de los 20 anteriores
        vol_med = float(np.median(vol_arr[i-20:i]))
        if vol_arr[i] >= 1.2 * vol_med:
            q_score += 1
        # (c) taker fue vendedor neto (tbuy/vol <= 0.45)
        if vol_arr[i] > 0 and tbuy_arr[i] / vol_arr[i] <= 0.45:
            q_score += 1
        # (d) cierre en el tercio bajo del rango de la vela
        rng_i = h_arr[i] - l_arr[i]
        if rng_i > 0 and (c_arr[i] - l_arr[i]) / rng_i <= 0.35:
            q_score += 1

        if q_score <= 1:
            continue

        colchon = k * ai if q_score >= 3 else 1.5 * k * ai

        # -- Paso 7: stop (por encima del techo del rebote) --
        sl = top + colchon
        R = sl - c_arr[i]
        if R <= 0:
            continue

        # -- Paso 8: objetivo (piso de la pierna - 0.5 ATR) --
        tp = l_arr[j] - 0.5 * ai

        # -- Paso 9: portero --
        ratio_r_atr = R / ai
        if ratio_r_atr < 1.0 or ratio_r_atr > 4.0:
            continue
        if R < 0.010 * c_arr[i]:
            continue
        if (c_arr[i] - tp) < rr * R:
            continue

        result.append(Senal(int(i), -1, sl=float(sl), tp=float(tp),
                            trail=None, max_barras=mb, tag="F126"))

    return result
