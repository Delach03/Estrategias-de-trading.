from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F122_quiebre_desinflado",
    "mecanismo": (
        "La ruptura de un extremo de rango convoca posición nueva: stops en reposo sobre el nivel "
        "más el comprador/vendedor de ruptura. Si el precio vuelve adentro, F047 midió que eso solo "
        "no alcanza (corto E=−0.021%, largo E=+0.310%). Lo que distingue el caso en que la cohorte "
        "ESTÁ SIENDO SACADA es el interés abierto: un OI que cae son contratos cerrados o liquidados, "
        "y el cierre forzado es flujo a mercado inelástico al precio, agrupado en el tiempo. "
        "Entrar en la barra del desagote es comprar la continuación de ese flujo mecánico ya en curso, "
        "con la cohorte identificada por construcción: entró en el peor precio del rango hace menos de "
        "8 horas y su stop está del otro lado del nivel. Si el OI se sostiene, la cohorte aguanta y "
        "defiende: no hay operación. No se arbitra porque el carry delta-neutral cobra pero no empuja "
        "el precio de vuelta al centro; el flujo que lo devuelve es el cierre del atrapado. "
        "Respaldo: fichas _conocimiento/open_interest - Open Interest Divergence Flushes and Regime "
        "Filtered Backtest.md (flush) y _conocimiento/Liquidaciones Liquidation Cascades Branching "
        "And Timing.md (agrupamiento del flujo forzado). Diagnóstico: F110 único positivo reciente "
        "con desagote de OI (n=116, E+0.389%, PF 1.27) murió por C5 porque el decil era frágil y era "
        "la señal entera; acá el desagote es un cuantil ancho anclado a estructura de precio. "
        "F119 dio 6/8 monedas sobre el nulo con E=0: la estructura sirve, faltaba la medida de la cohorte."
    ),
    "regla": (
        "RANGO 1h, ambos lados. Rango válido en i (2–14 ATR de ancho). Quiebre más reciente en "
        "q_rec barras fue fallido (precio volvió adentro del nivel de quiebre). OI[i] < OI[j] "
        "(cohorte no recuperada). GATILLO: doi = OI[i]/OI[i-6]−1 <= cuantil q_oi de los últimos "
        "480 doi. Stop detrás del máximo/mínimo de barras j..i más colchón ATR por calidad Q. "
        "TP a f_tp × ancho del rango hacia el interior, clamped entre 1.3R y 3.0R."
    ),
    "prediccion": (
        "n 160–380 en entrenamiento LATERAL (~2400 días-moneda laterales con derivados × ~0.4 "
        "quiebres, la mitad vuelve adentro en 8h, ~55% toca cuantil 0.35, Q y filtros R se comen "
        "~25%): 8–14 ops/moneda/año lateral. E > +0.30% neto, PF >= 1.20, aciertos 42–47% con "
        "payoff ~1.6R (R típico 1.2–2.5%, donde 0.12% pesa 5–10% de R), SR/op >= 0.22. Salidas "
        "por SL por debajo del 45%. Racha perdedora esperada ≈10, hasta ~17 porque las 8 monedas "
        "comparten el mismo lateral y se desapalancan juntas. Ambos lados positivos."
    ),
    "refuta_si": (
        "1. E no depende de q_oi: con q_oi=1.0 rinde igual que F047 (reversión genérica de rango). "
        "2. Condición invertida (oi[i]>=oi[j]) rinde igual o mejor: el desagote no marca flujo forzado. "
        "3. Solo el lado largo queda positivo al nivel de F047 (+0.310%): barrido del piso de siempre. "
        "4. Más del 55% de salidas por SL con colchón 1.5 ATR: era ruptura real, no barrido. "
        "5. Racha perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "RANGO",
    "calentamiento": 700,
    "variantes": [
        {"n_r": 36, "q_rec": 8, "q_oi": 0.35, "f_tp": 0.5, "k_tr": 0.0, "max_b": 72},
        {"n_r": 48, "q_rec": 8, "q_oi": 0.35, "f_tp": 0.5, "k_tr": 0.0, "max_b": 72},
        {"n_r": 36, "q_rec": 6, "q_oi": 0.20, "f_tp": 0.5, "k_tr": 0.0, "max_b": 72},
        {"n_r": 36, "q_rec": 8, "q_oi": 0.35, "f_tp": 0.8, "k_tr": 1.0, "max_b": 96},
    ],
    "fuente": "_fuentes/open_interest - Open Interest Divergence Flushes and Regime Filtered Backtest.txt",
}


def senales(df, n_r, q_rec, q_oi, f_tp, k_tr, max_b):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados: oi, funding (NaN donde no hay dato).
    Todo con barras cerradas <= i; se ejecuta en la apertura de i+1."""
    h_s = df["h"]
    l_s = df["l"]
    c_s = df["c"]
    o_s = df["o"]
    vol_s = df["vol"]
    tbuy_s = df["tbuy"]
    oi_s = pd.Series(df["oi"].to_numpy(), index=df.index)

    a_s = atr(df, 14)
    a_arr = a_s.to_numpy()

    # Rango: máximo/mínimo de las n_r barras ANTERIORES
    techo_s = h_s.rolling(n_r).max().shift(1)
    piso_s = l_s.rolling(n_r).min().shift(1)
    ancho_s = techo_s - piso_s

    techo_arr = techo_s.to_numpy()
    piso_arr = piso_s.to_numpy()
    ancho_arr = ancho_s.to_numpy()

    h_arr = h_s.to_numpy()
    l_arr = l_s.to_numpy()
    c_arr = c_s.to_numpy()
    o_arr = o_s.to_numpy()
    vol_arr = vol_s.to_numpy()
    tbuy_arr = tbuy_s.to_numpy()
    oi_arr = oi_s.to_numpy()

    # Detección de barra de quiebre: en j, h[j] > techo[j] (up) o l[j] < piso[j] (down)
    is_up_arr = ((h_s > techo_s) & techo_s.notna()).to_numpy()
    is_down_arr = ((l_s < piso_s) & piso_s.notna()).to_numpy()

    # doi[i] = oi[i]/oi[i-6] - 1
    doi_s = oi_s / oi_s.shift(6) - 1
    # umbral[i] = cuantil q_oi de doi sobre las 480 barras que terminan en i-1
    umbral_arr = doi_s.shift(1).rolling(480, min_periods=480).quantile(q_oi).to_numpy()
    doi_arr = doi_s.to_numpy()

    # oi[j-6] para Q4
    oi_lag6_arr = oi_s.shift(6).to_numpy()

    # Mediana de vol sobre las 20 barras anteriores (Q3)
    vol_med_arr = vol_s.rolling(20).median().shift(1).to_numpy()

    # Media de ATR sobre las 120 barras anteriores (expansión de volatilidad)
    a_mean120_arr = a_s.rolling(120).mean().shift(1).to_numpy()

    n = len(c_arr)
    result = []
    last_signal_bar = -100

    for i in range(n):
        # Datos básicos válidos
        if not np.isfinite(a_arr[i]) or a_arr[i] <= 0:
            continue
        if not np.isfinite(c_arr[i]):
            continue
        if not np.isfinite(ancho_arr[i]):
            continue

        # 1. Validez del rango en i
        if not (2.0 * a_arr[i] <= ancho_arr[i] <= 14.0 * a_arr[i]):
            continue

        # 7. Enfriamiento
        if i - last_signal_bar < 8:
            continue

        # 2. Buscar j más reciente en [i-q_rec, i-1]: quiebre arriba o abajo
        start = max(0, i - q_rec)
        j_up = -1
        j_down = -1
        for jj in range(i - 1, start - 1, -1):
            if j_up == -1 and is_up_arr[jj]:
                j_up = jj
            if j_down == -1 and is_down_arr[jj]:
                j_down = jj
            if j_up != -1 and j_down != -1:
                break

        has_up = j_up != -1
        has_down = j_down != -1

        # Ambos tipos en la ventana: el rango está roto de los dos lados
        if has_up and has_down:
            continue
        if not has_up and not has_down:
            continue

        # Determinar j, techo_j/piso_j/ancho_j y dirección
        if has_up:
            j = j_up
            techo_j = techo_arr[j]
            piso_j = piso_arr[j]
            ancho_j = ancho_arr[j]
            direction = -1  # corto: quiebre arriba fallido
        else:
            j = j_down
            techo_j = techo_arr[j]
            piso_j = piso_arr[j]
            ancho_j = ancho_arr[j]
            direction = 1  # largo: quiebre abajo fallido

        if not (np.isfinite(techo_j) and np.isfinite(piso_j) and np.isfinite(ancho_j)):
            continue
        if ancho_j <= 0:
            continue

        # 3. Estado "quiebre fallido vigente" en i
        if direction == -1 and not (c_arr[i] < techo_j):
            continue
        if direction == 1 and not (c_arr[i] > piso_j):
            continue

        # 4. Cohorte todavía no recuperada
        if not np.isfinite(oi_arr[i]) or not np.isfinite(oi_arr[j]):
            continue
        if not (oi_arr[i] < oi_arr[j]):
            continue

        # 5. Gatillo: desagote
        if not np.isfinite(doi_arr[i]) or not np.isfinite(umbral_arr[i]):
            continue
        if not (doi_arr[i] <= umbral_arr[i]):
            continue

        # 8. AEL: extremo de h/l en barras j..i (cerradas)
        if direction == -1:
            ael = float(np.max(h_arr[j: i + 1]))
        else:
            ael = float(np.min(l_arr[j: i + 1]))

        if not np.isfinite(ael):
            continue

        # 9. Calidad Q
        Q = 0

        # Q1: vela cerró contra el barrido
        if h_arr[i] != l_arr[i]:
            pos = (c_arr[i] - l_arr[i]) / (h_arr[i] - l_arr[i])
            if direction == -1 and c_arr[i] < o_arr[i] and pos <= 0.40:
                Q += 1
            elif direction == 1 and c_arr[i] > o_arr[i] and pos >= 0.60:
                Q += 1

        # Q2: flujo agresor a favor
        if np.isfinite(vol_arr[i]) and vol_arr[i] > 0 and np.isfinite(tbuy_arr[i]):
            ratio_tbuy = tbuy_arr[i] / vol_arr[i]
            if np.isfinite(ratio_tbuy):
                if direction == -1 and ratio_tbuy <= 0.47:
                    Q += 1
                elif direction == 1 and ratio_tbuy >= 0.53:
                    Q += 1

        # Q3: participación
        if np.isfinite(vol_med_arr[i]) and np.isfinite(vol_arr[i]):
            if vol_arr[i] >= vol_med_arr[i]:
                Q += 1

        # Q4: la cohorte existió — oi[j] >= oi[j-6]
        if j >= 6 and np.isfinite(oi_arr[j]) and np.isfinite(oi_lag6_arr[j]):
            if oi_arr[j] >= oi_lag6_arr[j]:
                Q += 1

        if Q == 0:
            continue

        # Colchón según Q y expansión de volatilidad
        expanding = (np.isfinite(a_mean120_arr[i]) and
                     a_mean120_arr[i] > 0 and
                     a_arr[i] > 1.5 * a_mean120_arr[i])

        if expanding or Q == 1:
            cushion = 1.5 * a_arr[i]
        elif Q == 2:
            cushion = 1.25 * a_arr[i]
        else:  # Q >= 3
            cushion = 1.0 * a_arr[i]

        # 10. Stop y R
        if direction == -1:
            sl = ael + cushion
        else:
            sl = ael - cushion

        R = abs(sl - c_arr[i]) / c_arr[i]

        if R < 0.006:
            R = 0.006
            if direction == -1:
                sl = c_arr[i] * (1.0 + 0.006)
            else:
                sl = c_arr[i] * (1.0 - 0.006)

        if R > 0.060:
            continue

        # 11. Objetivo
        d = f_tp * ancho_j / c_arr[i]
        dtp = max(1.3 * R, min(3.0 * R, d))
        if direction == -1:
            tp = c_arr[i] * (1.0 - dtp)
        else:
            tp = c_arr[i] * (1.0 + dtp)

        # 12. Trail y max_barras
        trail = float(k_tr * R * c_arr[i]) if k_tr > 0 else None

        last_signal_bar = i
        result.append(Senal(
            int(i),
            direction,
            sl=float(sl),
            tp=float(tp),
            trail=trail,
            max_barras=int(max_b),
            tag="F122",
        ))

    return result
