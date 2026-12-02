from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F124_rebote_sin_demanda",
    "mecanismo": (
        "Un rebote que sube SIN compra agresiva neta (participación taker compradora de toda la "
        "pierna por debajo de la norma propia de la moneda) no es demanda nueva: es recompra de "
        "cortos y retiro de oferta. Debajo no quedó inventario comprado con convicción. Los que sí "
        "compraron el rebote tienen stop bajo el origen y por efecto disposición venden al empate; "
        "esa oferta está arriba del precio, no abajo. Al perder el mínimo del rebote en un cierre, "
        "nada lo sostiene y los dos grupos venden a la vez. No se arbitra: la ausencia de agresión "
        "solo se ve en el dato taker; el comprador de beta no la distingue."
    ),
    "regla": (
        "VENTAS bajista: rebote desde mínimo (p) hasta h[jh] sin compra agresiva neta "
        "(r_pierna <= mediana_propia - d); gatillo al primer cierre bajo l[p]. "
        "Corto al cierre; SL sobre el máximo reciente h[jr]+colchón; "
        "TP bajo l[p] extendido; trail opcional según variante; cierre en mb barras."
    ),
    "prediccion": (
        "n 160–320 (bajista 2022-2023, sin derivados: entrena con los 334 días bajistas completos); "
        "aciertos 33–40%; payoff 2,0–2,8 R; E > +0,30%/op; PF >= 1,20; racha ~13–15."
    ),
    "refuta_si": (
        "Quitar filtro de agresión (d <= 0) rinde igual; o E <= 0 con n >= 150; "
        "o SL >60% de las salidas; o p_nulo >= 0,05; o <6/8 monedas sobre el nulo; o racha >> 15."
    ),
    "tf": "1h",
    "seccion": "VENTAS",
    "calentamiento": 720,
    "variantes": [
        {"lb": 96, "b": 2.0, "d": 0.02, "m": 12, "w_max": 48, "e": 1.0, "mb": 120, "tr": 0},
        {"lb": 96, "b": 2.0, "d": 0.01, "m": 12, "w_max": 48, "e": 1.0, "mb": 120, "tr": 0},
        {"lb": 72, "b": 2.5, "d": 0.02, "m": 12, "w_max": 36, "e": 1.0, "mb": 120, "tr": 0},
        {"lb": 96, "b": 2.0, "d": 0.02, "m": 12, "w_max": 48, "e": 1.0, "mb": 120, "tr": 1.5},
    ],
    "fuente": "_fuentes/behavioral - Prospect Theory Disposition Effect Odean 1998 and Fast vs Slow Flows.txt",
}


def senales(df, lb, b, d, m, w_max, e, mb, tr):
    c    = df["c"].to_numpy()
    h    = df["h"].to_numpy()
    l    = df["l"].to_numpy()
    vol  = df["vol"].to_numpy()
    tbuy = df["tbuy"].to_numpy()

    a_s   = atr(df)
    a     = a_s.to_numpy()
    medv  = df["vol"].rolling(120).median().to_numpy()
    atrm  = a_s.rolling(120).mean().to_numpy()

    # Ratio taker comprador por barra; mediana propia rodante de 480 h
    ratio_s = df["tbuy"] / df["vol"].replace(0, np.nan)
    med_r   = ratio_s.rolling(480, min_periods=360).median().to_numpy()

    N = len(c)
    result = []

    for i in range(max(lb + 1, 480), N):
        if not (np.isfinite(a[i]) and np.isfinite(medv[i]) and np.isfinite(atrm[i])):
            continue
        if not np.isfinite(med_r[i]):
            continue

        # 1. p = argmin de l en [i-lb+1, i-1]
        win_start = max(0, i - lb + 1)
        seg_l = l[win_start:i]          # excluye barra i
        if len(seg_l) == 0:
            continue
        p = win_start + int(np.argmin(seg_l))
        if i - p < 6:
            continue

        # 2. jh = argmax de h en [p+1, i-1]; AEL confirmado y dentro de w_max
        if p + 1 > i - 1:
            continue
        jh = (p + 1) + int(np.argmax(h[p + 1:i]))   # excluye barra i
        if jh - p < 3 or i - jh < 2 or i - jh > w_max:
            continue

        # 3. Rebote suficiente
        rebote = h[jh] - l[p]
        if rebote < b * a[i]:
            continue

        # 4. Sin demanda: ratio taker de la pierna por debajo de la norma propia
        v_sum = np.sum(vol[p + 1:jh + 1])
        if v_sum <= 0:
            continue
        r_pierna = np.sum(tbuy[p + 1:jh + 1]) / v_sum
        if r_pierna > med_r[i] - d:
            continue

        # 5. Gatillo: primer cierre bajo el origen del rebote
        if not (c[i] < l[p] and c[i - 1] >= l[p]):
            continue

        # 6. jr = argmax de h en [max(p+1, i-m+1), i-1]; AEL para el SL
        jr_start = max(p + 1, i - m + 1)
        if jr_start > i - 1:
            continue
        jr = jr_start + int(np.argmax(h[jr_start:i]))   # excluye barra i
        if i - jr < 2:
            continue

        # 7. Calidad Q (>= 1 para entrar)
        denom_q = vol[i] + vol[i - 1]
        q1 = int(denom_q > 0 and (tbuy[i] + tbuy[i - 1]) / denom_q <= 0.47)
        q2 = int(vol[i] >= medv[i])
        q3 = int(c[i] <= l[i] + 0.35 * (h[i] - l[i]))
        q4 = int(rebote >= 3.0 * a[i])
        Q  = q1 + q2 + q3 + q4

        if Q < 1:
            continue

        expande = a[i] > 1.5 * atrm[i]
        colchon = a[i] if (Q >= 2 and not expande) else 1.5 * a[i]

        # 8. SL y banda de riesgo
        sl     = h[jr] + colchon
        riesgo = sl - c[i]
        if riesgo <= 0:
            continue
        if riesgo < 0.8 * a[i] or riesgo > 3.5 * a[i]:
            continue
        if riesgo < 0.008 * c[i]:
            continue

        # 9. TP estructural; trail opcional
        tp = l[p] - e * rebote
        if c[i] - tp < 1.1 * riesgo:
            continue

        trail = float(tr * riesgo) if tr > 0 else None

        result.append(Senal(int(i), -1, sl=float(sl), tp=float(tp),
                            trail=trail, max_barras=int(mb), tag="F124"))

    return result
