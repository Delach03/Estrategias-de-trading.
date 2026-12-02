from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F112_descarga_por_caida",
    "deriva_de": "F110_flush_limpio",
    "mecanismo": (
        "F110 (único positivo reciente: n=116, E +0.389%, PF 1.27) exigía que la caída del OI estuviera "
        "en el decil inferior de su historia: percentil frágil con muestra chica que falló C5. "
        "El mecanismo no necesita un extremo histórico sino saber si la caída la hicieron posiciones "
        "cerrándose o posiciones nuevas vendiéndose. Intensidad de desapalancamiento = fracción de contratos "
        "que se fueron por cada 1% de caída: alta = salida forzada (venta a mercado irrepetible, el que la hizo "
        "ya no está); baja o negativa = apalancamiento nuevo vendiendo, que todavía puede empujar. "
        "El gatillo de recuperación confirma el segundo movimiento. Pierde el largo liquidado durante la caída."
    ),
    "regla": (
        "Caída >= 1 ATR en W barras (ret <= -ATR/c); intensidad (-delta_OI)/(-ret) >= g con OI cayendo; "
        "c[i] > máx(h[i-3..i-1]) (gatillo de recuperación). "
        "Stop: AEL = mín del flush (l[i-W..i]) - colchón Q. TP = c[i-W] (precio donde arrancó la caída). "
        "Rechazar si TP < c + 1.2*(c-sl). max_barras=96."
    ),
    "prediccion": (
        "n 200-350 en entrenamiento; aciertos 42%; payoff ~1.8R; E >= +0.15R; "
        "racha perdedora esperada ~10."
    ),
    "refuta_si": (
        "E <= 0; o las señales con intensidad alta no rinden más que las de intensidad baja "
        "(el discriminante no existe); o las salidas por SL se comen todo con aciertos < 36%."
    ),
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 240,
    "variantes": [
        {"W": 12, "g": 1.0, "k_tr": 0.0},
        {"W": 8,  "g": 0.7, "k_tr": 1.5},
    ],
    "fuente": "_fuentes/open_interest - Open Interest Divergence Flushes and Regime Filtered Backtest.txt",
}


def senales(df, W, g, k_tr):
    l_arr = df["l"].to_numpy(dtype=float)
    c_arr = df["c"].to_numpy(dtype=float)
    h_arr = df["h"].to_numpy(dtype=float)
    vol_arr = df["vol"].to_numpy(dtype=float)
    tbuy_arr = df["tbuy"].to_numpy(dtype=float)
    oi_arr = df["oi"].to_numpy(dtype=float)
    a_arr = atr(df).to_numpy(dtype=float)

    n = len(c_arr)
    result = []

    for i in range(max(W + 3, 20), n):
        ai = a_arr[i]
        if not (np.isfinite(ai) and ai > 0):
            continue

        ci = c_arr[i]
        ci_w = c_arr[i - W]
        oi_i = oi_arr[i]
        oi_w = oi_arr[i - W]

        if not (np.isfinite(ci_w) and ci_w > 0 and np.isfinite(oi_i) and np.isfinite(oi_w) and oi_w > 0):
            continue

        ret = ci / ci_w - 1

        # Condition 1: fall of at least 1 ATR over W bars
        if not (ret <= -ai / ci):
            continue

        doi = oi_i / oi_w - 1

        # Condition 2: OI fell and deleveraging intensity >= g
        # (-doi)/(-ret) = (fraction OI lost) / (fraction price lost)
        if not (doi < 0 and (-doi) / (-ret) >= g):
            continue

        # Condition 3: recovery trigger — close above the prior 3 bars' highs
        if not (ci > max(h_arr[i - 3], h_arr[i - 2], h_arr[i - 1])):
            continue

        # AEL = floor of the flush window (closed bars i-W to i inclusive)
        ael = float(np.min(l_arr[i - W:i + 1]))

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

        sl = ael - colchon
        dist = (ci - sl) / ai
        if not (1.0 <= dist <= 4.5):
            continue

        # TP = price where the fall started (empate de la cohorte descargada)
        tp = float(ci_w)
        if tp < ci + 1.2 * (ci - sl):
            continue

        trail = float(k_tr * (ci - sl)) if k_tr > 0.0 else None
        result.append(Senal(int(i), 1, sl=float(sl), tp=tp, trail=trail, max_barras=96, tag="F112"))

    return result
