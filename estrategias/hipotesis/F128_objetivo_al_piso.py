from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F128_objetivo_al_piso",
    "mecanismo": (
        "En una pierna bajista larga, el rebote lo compra posición NUEVA: si fueran cortos recomprando, "
        "el OI caería respecto del piso de la pierna, y sube. Esa cohorte larga paga funding en el "
        "cuartil alto de su propia historia: pierde en precio y en cupón a la vez, cada 8 h, sin que "
        "el rebote le devuelva nada. Cuando el rebote se da vuelta, su salida es venta a mercado "
        "dentro de una pierna que ya demostró oferta. No se arbitra porque el cupón no es opcional: "
        "el que quiere evitarlo tiene que cerrar, y cerrar es vender. "
        "F121 (n=271, E +0.026%, 6/7 monedas sobre el nulo) tiene señal pero la gasta en costos "
        "(falla C6) y en stops; sus variantes midieron +0.38% por operación sin stop móvil contra "
        "+0.03% con él. F123 (misma familia, sin trailing, n=64, E +1.677%) confirma la dirección "
        "pero murió por muestra: acá se recupera muestra aflojando el gatillo y el filtro de OI, "
        "no sumando filtros."
    ),
    "regla": (
        "Corto en 1h: pierna bajista larga (techo−piso ≥ b×ATR, piso hace 6–72 h), rebote adentro "
        "(0.15≤retr≤0.85), pivote confirmado (m≤i−2, cierre pierde mínimo de 4 cierres previos, "
        "max_reb−c≥0.75×ATR), OI[i]≥OI[j]×(1+u), funding[i]>0 y ≥ percentil q_f de las 720 h "
        "previas. SL=max_reb+colchón×ATR (1.0 si señal limpia, 1.5 si no). "
        "TP=piso de la pierna. Sin trailing. Vigencia mb barras."
    ),
    "prediccion": (
        "n ≈ 180–280 en entrenamiento sumando 8 monedas (régimen BAJISTA). "
        "Aciertos 40–45%, payoff ≈ 1.6 R, E > +0.35% por operación después de costos. "
        "≈ 25–35 ops/moneda en 334 días bajistas de entrenamiento. "
        "Racha perdedora esperada ≈ 10, hasta ~14 por correlación entre monedas."
    ),
    "refuta_si": (
        "n < 150 en entrenamiento; E ≤ 0 con q_f=0.75 o PF < 1.15; "
        "SL ≥ 55% de salidas con R medio negativo; "
        "TP con E ≤ 0 (el piso no es el imán); "
        "E con q_f=0.80 materialmente peor que con 0.75 (percentil frágil, no carry); "
        "racha perdedora muy por encima de ~14 con R medio negativo; "
        "sigue perdiendo con deslizamiento triple."
    ),
    "tf": "1h",
    "seccion": "VENTAS",
    "calentamiento": 1000,
    "variantes": [
        {"L": 240, "b": 10.0, "q_f": 0.75, "u": 0.01, "g": 1.2, "mb": 168},
        {"L": 240, "b": 10.0, "q_f": 0.80, "u": 0.01, "g": 1.2, "mb": 168},
        {"L": 168, "b":  8.0, "q_f": 0.75, "u": 0.01, "g": 1.2, "mb": 168},
        {"L": 336, "b": 12.0, "q_f": 0.75, "u": 0.02, "g": 1.5, "mb": 240},
    ],
    "deriva_de": "F121_rebote_atrapado",
    "fuente": "_fuentes/Funding Crowded Longs Funding Tax And Backtest.txt",
}


def senales(df, L, b, q_f, u, g, mb):
    """df: t, o, h, l, c, vol, tbuy, oi, funding (NaN donde no hay dato).
    Señales cortas (dir=-1); el motor aplica el filtro de régimen BAJISTA."""
    c_arr    = df["c"].to_numpy()
    h_arr    = df["h"].to_numpy()
    l_arr    = df["l"].to_numpy()
    vol_arr  = df["vol"].to_numpy()
    tbuy_arr = df["tbuy"].to_numpy()
    oi_arr   = df["oi"].to_numpy()
    fund_arr = df["funding"].to_numpy()

    a_arr = atr(df).to_numpy()

    n = len(c_arr)
    result = []

    for i in range(950, n):
        atr_i = a_arr[i]
        if not np.isfinite(atr_i) or atr_i <= 0:
            continue

        # --- 1. Piso de la pierna ---
        win_start = i - L + 1
        j = win_start + int(np.argmin(l_arr[win_start:i + 1]))

        if j - win_start < 24:
            continue
        rebote_dur = i - j
        if not (6 <= rebote_dur <= 72):
            continue

        piso = l_arr[j]

        # --- 2. Pierna bajista larga ---
        techo_pierna = float(np.max(h_arr[win_start:j + 1]))
        if techo_pierna - piso < b * atr_i:
            continue

        # --- 3. Rebote adentro de la pierna ---
        rango = techo_pierna - piso
        if rango <= 0:
            continue
        retr = (c_arr[i] - piso) / rango
        if not (0.15 <= retr <= 0.85):
            continue

        # --- 4. Rebote ya se dio vuelta (pivote confirmado con barras cerradas) ---
        seg_reb = h_arr[j + 1:i + 1]
        m_rel   = int(np.argmax(seg_reb))
        m       = j + 1 + m_rel
        max_reb = float(seg_reb[m_rel])

        if m > i - 2:                                      # pivote no confirmado
            continue
        if c_arr[i] >= float(np.min(c_arr[i - 4:i])):     # no pierde mínimo de 4 cierres
            continue
        if max_reb - c_arr[i] < 0.75 * atr_i:             # vuelta insuficiente
            continue

        # --- 5. Apalancamiento nuevo pagando carry ---
        oi_i   = oi_arr[i]
        oi_j   = oi_arr[j]
        fund_i = fund_arr[i]

        if not (np.isfinite(oi_i) and np.isfinite(oi_j) and np.isfinite(fund_i)):
            continue
        if oi_i < oi_j * (1.0 + u):
            continue
        if fund_i <= 0:
            continue

        f_win   = fund_arr[i - 720:i]
        f_valid = f_win[np.isfinite(f_win)]
        if len(f_valid) < 100:
            continue
        if fund_i < float(np.quantile(f_valid, q_f)):
            continue

        # --- 6. Stop estructural con Q por señal ---
        vol_i  = vol_arr[i]
        tbuy_i = tbuy_arr[i]
        if not (np.isfinite(vol_i) and vol_i > 0 and np.isfinite(tbuy_i)):
            continue

        vol_med = float(np.median(vol_arr[i - 19:i + 1]))
        if vol_med <= 0:
            continue
        vol_rel = vol_i / vol_med
        vend    = 1.0 - tbuy_i / vol_i

        atr_win   = a_arr[i - 99:i + 1]
        atr_valid = atr_win[np.isfinite(atr_win)]
        if len(atr_valid) == 0:
            continue
        atr_mean = float(np.mean(atr_valid))
        if atr_mean <= 0:
            continue
        exp_atr = atr_i / atr_mean
        d_atr   = (max_reb - c_arr[i]) / atr_i

        if d_atr >= 1.5 and vol_rel >= 1.0 and vend >= 0.55 and exp_atr <= 1.6:
            colchon = 1.0
        else:
            colchon = 1.5

        sl = max_reb + colchon * atr_i

        # --- 7. Rechazos ---
        R = sl - c_arr[i]
        if R <= 0:
            continue
        if not (1.2 <= R / atr_i <= 7.0):
            continue
        if R < 0.008 * c_arr[i]:
            continue
        if (c_arr[i] - piso) < g * R:
            continue

        result.append(Senal(int(i), -1,
                            sl=float(sl),
                            tp=float(piso),
                            trail=None,
                            max_barras=int(mb),
                            tag="F128"))

    return result
