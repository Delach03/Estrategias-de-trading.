from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F138_borde_pagado",
    "deriva_de": "F026_acarreo",
    "mecanismo": (
        "El largo apalancado que compro el techo de un lateral de 20 dias paga funding en su decil "
        "alto y no tiene movimiento que lo compense: en lateral el precio no le devuelve lo que paga. "
        "El borde es su punto de maxima tension (tesis de ruptura o muerte). Tomamos el lado que COBRA: "
        "el cupon paga la espera y la salida forzosa del cargado devuelve el precio al centro. No se "
        "arbitra: la pata delta-neutral (spot+perp) es delta-neutral y no devuelve el precio; lo hace "
        "la salida del que paga. La regla NO mira macro_*: el cupon se acumula en 3 liquidaciones "
        "diarias sobre una tenencia de dias y una ventana de 2h no lo crea ni lo destruye. "
        "Eventos macro: la regla no los evita ni los busca; el horizonte de tenencia (~dias) los diluye."
    ),
    "regla": (
        "4h, dos lados. CORTO si: cierre en el 15% superior del rango de N barras previas, "
        "funding positivo en percentil >= q_f de su historia de 540 barras, barra de rechazo bajista "
        "con extremo testeado en las ultimas 3 barras. LARGO espejo. Stop en AEL +/- colchon ATR "
        "(1x o 1.5x segun Q). TP en el centro del rango. Antiavalancha de 6 barras."
    ),
    "prediccion": (
        "E > 0 y PF >= 1.15 en entrenamiento. n esperada 110-180 en las 8 monedas. "
        "Aciertos ~40-45%, payoff ~2R. Racha perdedora esperada ~10-13 ops."
    ),
    "refuta_si": (
        "(a) E <= 0 con funding contado en el resultado. "
        "(b) E no depende de q_f (misma E con 0.60 y con 0.85). "
        "(c) Solo vive el lado largo. "
        "(d) SL se lleva >45% de las salidas con el colchon ancho. "
        "(e) Racha perdedora muy por encima de 14 con R medio negativo."
    ),
    "tf": "4h",
    "seccion": "RANGO",
    "calentamiento": 700,
    "variantes": [
        {"N": 120, "z": 0.15, "q_f": 0.75, "trail_k": 0.0, "max_b": 90},
        {"N": 120, "z": 0.15, "q_f": 0.85, "trail_k": 0.0, "max_b": 90},
        {"N": 90,  "z": 0.15, "q_f": 0.75, "trail_k": 0.0, "max_b": 90},
        {"N": 120, "z": 0.12, "q_f": 0.75, "trail_k": 1.0, "max_b": 60},
    ],
}


def senales(df, N, z, q_f, trail_k, max_b):
    """
    df: t (ms), o, h, l, c, vol, tbuy y derivados. Barra i ya cerrada; entrada en apertura de i+1.
    RANGO dos lados: CORTO en techo del rango con funding alto, LARGO espejo en el piso.
    """
    c_arr = df["c"].to_numpy()
    o_arr = df["o"].to_numpy()
    h_arr = df["h"].to_numpy()
    l_arr = df["l"].to_numpy()
    vol_arr = df["vol"].to_numpy()
    tbuy_arr = df["tbuy"].to_numpy()
    fund_arr = df["funding"].to_numpy()

    a14 = atr(df, 14).to_numpy()
    a50 = atr(df, 50).to_numpy()

    result = []
    last_emitted = -999

    for i in range(len(df)):
        # La ventana de funding (540 barras) es la restriccion dominante; N <= 120 < 540
        if i < max(N, 540):
            continue

        # Antiavalancha: 1 dia en 4h = 6 barras
        if i <= last_emitted + 6:
            continue

        # Sin dato de funding no hay senal
        f_val = fund_arr[i]
        if np.isnan(f_val):
            continue

        # Percentil movil de funding: fraccion de valores validos en [i-540..i-1] < f_val
        fund_window = fund_arr[i - 540:i]
        valid_mask = ~np.isnan(fund_window)
        n_valid = int(valid_mask.sum())
        if n_valid < 540 * 0.6:
            continue
        fp = float(np.sum(fund_window[valid_mask] < f_val)) / n_valid

        # Rango sobre las N barras anteriores (excluye la barra i)
        techo = float(np.max(h_arr[i - N:i]))
        piso = float(np.min(l_arr[i - N:i]))
        ancho = techo - piso
        if ancho <= 0:
            continue
        centro = (techo + piso) / 2.0
        pos = (c_arr[i] - piso) / ancho

        # ATR(14) y ATR(50) en la barra i
        a = a14[i]
        a_l = a50[i]
        if np.isnan(a) or np.isnan(a_l) or a <= 0:
            continue
        exp = bool(a > 1.2 * a_l)

        # Agresion taker y ubicacion del cierre en la vela
        v = vol_arr[i]
        agr = float(tbuy_arr[i] / v) if v > 0 else 0.5
        hl = h_arr[i] - l_arr[i]
        cl = float((c_arr[i] - l_arr[i]) / hl) if hl > 0 else 0.5

        # Extremos de las 3 ultimas barras: i-2, i-1, i (barras ya cerradas)
        h3_max = float(max(h_arr[i - 2], h_arr[i - 1], h_arr[i]))
        l3_min = float(min(l_arr[i - 2], l_arr[i - 1], l_arr[i]))

        direction = 0

        # Condiciones CORTO
        if (pos >= 1.0 - z
                and f_val > 0 and fp >= q_f
                and c_arr[i] < o_arr[i] and cl <= 0.50
                and h3_max >= techo - 0.10 * ancho):
            direction = -1

        # Condiciones LARGO (espejo)
        elif (pos <= z
              and f_val < 0 and fp <= 1.0 - q_f
              and c_arr[i] > o_arr[i] and cl >= 0.50
              and l3_min <= piso + 0.10 * ancho):
            direction = 1

        if direction == 0:
            continue

        # Calidad Q: agresion taker en contra
        if direction == -1:
            contra = bool(agr > 0.55)
        else:
            contra = bool(agr < 0.45)

        if exp and contra:
            continue  # senial descartada: expansion de volatilidad + agresion en contra

        cushion = 1.5 * a if (exp or contra) else 1.0 * a

        # AEL y stop
        if direction == -1:
            sl = h3_max + cushion
            R = (sl - c_arr[i]) / c_arr[i]
        else:
            sl = l3_min - cushion
            R = (c_arr[i] - sl) / c_arr[i]

        # Piso de R: si R < 0.008, alejar el SL (nunca achicarlo)
        if R < 0.008:
            if direction == -1:
                sl = c_arr[i] * (1.0 + 0.008)
            else:
                sl = c_arr[i] * (1.0 - 0.008)
            R = 0.008
        elif R > 0.070:
            continue

        # TP en el centro del rango; piso de 1 R
        tp = centro
        dist_tp = abs(tp - c_arr[i]) / c_arr[i]
        if dist_tp < R:
            continue

        # Trailing (en precio)
        trail = float(trail_k * R * c_arr[i]) if trail_k > 0 else None

        result.append(Senal(
            int(i),
            direction,
            sl=float(sl),
            tp=float(tp),
            trail=trail,
            max_barras=int(max_b),
            tag="F138",
        ))
        last_emitted = i

    return result
