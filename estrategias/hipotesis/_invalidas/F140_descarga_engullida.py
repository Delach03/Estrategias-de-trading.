from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F140_descarga_engullida",
    "mecanismo": (
        "En régimen bajista (RECLAMO), una barra de 4h que imprime mínimo de N barras con volumen "
        "alto Y agresión VENDEDORA (tbuy/vol bajo) deja cortos discrecionales atrapados: entraron "
        "en esa barra (venta de ruptura, momentum), su stop está en el máximo de la barra y el "
        "liquidado ya salió (87,8 % del flujo forzado en los primeros 30 min; fuente: Liquidaciones "
        "Liquidation Cascades). Cuando el precio reclama ese máximo, toda la cohorte queda bajo el "
        "agua a la vez: compra obligada y localizada. El motor es compra FORZADA, no ausencia de "
        "venta. El calendario macro NO se mira: las capitulaciones bajistas se apilan en IPC y FOMC; "
        "excluirlos sacaría los eventos que crean la cohorte (F132 midió negativo la ventana misma)."
    ),
    "regla": (
        "Barra de descarga j (4h): l[j] <= min de las N barras previas, vol >= u×mediana(120), "
        "tbuy/vol <= g. Vigente w barras; anulada si barra posterior baja del mínimo de j sin ser "
        "ella misma descarga. Señal: primera barra i con c[i] > h[j]. Q de 4 marcas (cuerpo, vol, "
        "posición del cierre, tbuy): colchón 0,5×ATR (Q>=3) o 1×ATR (Q=2); Q<=1 no entra. "
        "SL = l[j] - colchón; TP = min(máx N barras, entrada + k_tp×R). "
        "Rechazo si R < 1,2 % o > 9 %; piso TP >= 1R. max_barras=30."
    ),
    "prediccion": (
        "n ≈ 95 (rango 60–160) en 8 monedas en entrenamiento; aciertos 38–45 %; payoff ≈ 1,8 R; "
        "E > +0,50 % neto; PF >= 1,25; exceso > +0,40 % sobre el nulo largo del mismo régimen; "
        "SR/op >= 0,25; duración mediana 20–60 h; racha perdedora hasta ~15 "
        "(las 8 monedas capitulan juntas)."
    ),
    "refuta_si": (
        "Con g=1,0 (sin filtro de agresión) el exceso es igual a la variante principal; "
        "variante 2 rinde MENOS que la juzgada; > 55 % de salidas por SL debajo de l[j]; "
        "E <= 0 o PF < 1,15; exceso sale de 1-2 monedas; "
        "racha perdedora muy por encima de 15 con R medio negativo."
    ),
    "tf": "4h",
    "seccion": "RECLAMO",
    "calentamiento": 250,
    "variantes": [
        {"N": 30, "u": 1.0, "g": 0.45, "w": 6, "k_tp": 3.0, "k_trail": 0},
        {"N": 30, "u": 1.5, "g": 0.40, "w": 6, "k_tp": 3.0, "k_trail": 0},
        {"N": 45, "u": 1.0, "g": 0.45, "w": 4, "k_tp": 3.0, "k_trail": 0},
        {"N": 30, "u": 1.0, "g": 0.45, "w": 6, "k_tp": 3.0, "k_trail": 1.5},
    ],
    "fuente": "_fuentes/Liquidaciones Liquidation Cascades Branching And Timing.txt",
}


def senales(df, N, u, g, w, k_tp, k_trail):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados. Solo barras <= i; entrada en apertura de i+1."""
    l_arr = df["l"].to_numpy()
    h_arr = df["h"].to_numpy()
    c_arr = df["c"].to_numpy()
    o_arr = df["o"].to_numpy()
    vol_arr = df["vol"].to_numpy()
    tbuy_arr = df["tbuy"].to_numpy()
    a_arr = atr(df).to_numpy()

    n_bars = len(df)
    result = []
    cand_j = -1  # índice de la barra de descarga vigente (-1 = sin candidata)

    for i in range(1, n_bars):
        # --- ¿Bar i es una nueva barra de descarga? ---
        win_start = max(0, i - N + 1)
        low_ok = l_arr[i] <= np.min(l_arr[win_start:i]) if i > 0 else False

        vol_i = vol_arr[i]
        tbuy_i = tbuy_arr[i]
        is_discharge = False
        if low_ok and vol_i > 0 and not np.isnan(tbuy_i):
            med_start = max(0, i - 120)
            med_vol = np.median(vol_arr[med_start:i])
            if med_vol > 0:
                is_discharge = vol_i >= u * med_vol and tbuy_i / vol_i <= g

        if is_discharge:
            cand_j = i
            continue  # no puede dispararse contra sí misma

        if cand_j < 0:
            continue

        # Ventana de vigencia
        if i > cand_j + w:
            cand_j = -1
            continue

        # Anulación: alguna barra en [cand_j+1 .. i] bajó del mínimo de cand_j
        # sin ser ella misma descarga (si lo fuera, ya habría reemplazado cand_j)
        if np.min(l_arr[cand_j + 1: i + 1]) < l_arr[cand_j]:
            cand_j = -1
            continue

        # Gatillo: cierre supera el máximo de la barra de descarga (stop de la cohorte)
        if c_arr[i] <= h_arr[cand_j]:
            continue

        ai = a_arr[i]
        if np.isnan(ai) or ai <= 0:
            cand_j = -1
            continue

        # Calidad Q: 4 marcas de la barra gatillo
        q = 0
        if c_arr[i] - o_arr[i] >= 0.5 * ai:
            q += 1
        med_start_i = max(0, i - 120)
        med_vol_i = np.median(vol_arr[med_start_i:i])
        if vol_i >= med_vol_i:
            q += 1
        span = h_arr[i] - l_arr[i]
        if span > 0 and (c_arr[i] - l_arr[i]) / span >= 0.66:
            q += 1
        if vol_i > 0 and not np.isnan(tbuy_i) and tbuy_i / vol_i >= 0.55:
            q += 1

        if q <= 1:
            cand_j = -1  # una sola oportunidad por candidata
            continue

        cushion = 0.5 * ai if q >= 3 else 1.0 * ai
        sl = float(l_arr[cand_j] - cushion)
        entry = float(c_arr[i])

        R = (entry - sl) / entry
        if R < 0.012 or R > 0.090:
            cand_j = -1
            continue

        tp_swing = float(np.max(h_arr[max(0, i - N + 1): i + 1]))
        tp_ext = entry + k_tp * (entry - sl)
        tp = min(tp_swing, tp_ext)

        # Piso de 1R: el objetivo tiene que pagar al menos el riesgo
        if tp - entry < (entry - sl):
            cand_j = -1
            continue

        trail_val = float(k_trail * ai) if k_trail > 0 else None
        tp_val = float(tp) if k_trail == 0 else None

        result.append(Senal(
            int(i), 1,
            sl=sl,
            tp=tp_val,
            trail=trail_val,
            max_barras=30,
            tag="F140",
        ))
        cand_j = -1  # una sola señal por candidata

    return result
