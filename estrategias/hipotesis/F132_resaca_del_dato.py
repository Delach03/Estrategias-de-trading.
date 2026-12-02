from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F132_resaca_del_dato",
    "mecanismo": (
        "FOMC, IPC y empleo son los únicos momentos en que el creador de mercado retira cotizaciones "
        "(riesgo de inventario máximo) mientras llega el mayor flujo del día: algos macro, arbitraje "
        "de índice y stops/liquidaciones de apalancados. Impacto grande contra libro fino empuja el "
        "precio MÁS lejos de lo que justifica la información. El perdedor es quien persigue el primer "
        "impulso a mercado y el apalancado liquidado; ninguno elige el precio. Cuando el libro se "
        "repuebla (horas, no días) el exceso se devuelve hacia el valor previo al dato. No se arbitra "
        "porque tomar el otro lado del impulso exige stop ancho justo donde más se teme el repricing "
        "verdadero. Con BTC lateral a 90 días no hay tendencia que convierta el salto en repricing "
        "sostenido; el filtro de régimen es parte del mecanismo. "
        "Calendario macro: la regla ENTRA dentro de la ventana del evento a propósito — el evento "
        "es el disparador, no un filtro a evitar."
    ),
    "regla": (
        "En RANGO (1h): barra de evento e = última barra con macro_desde_h < 1; valor previo V = "
        "mediana de c en [e-12, e-1]; en la primera barra i de la ventana [e+1, e+W] donde la "
        "sobrerreacción >= g*ATR y la vela muestra giro confirmado, entrar en contra con stop más "
        "allá del extremo de la sobrerreacción + colchón ATR (1x ó 1.5x según calidad Q); TP = V; "
        "max_barras = mb."
    ),
    "prediccion": (
        "~128 eventos/año × 8 monedas × 28,8% días LATERAL ≈ 295 oportunidades; con sobrerreacción "
        "y piso de 1R esperamos n ≈ 110–160 en LATERAL (entrenamiento 2020-01→2023-12), 3–5 "
        "operaciones por moneda y año, aciertos 42–48%, payoff ≈ 1.4R, E > +0.30% neto. "
        "Racha perdedora esperada ≈ 8 puro azar, hasta ~16 por las 8 monedas reaccionando al mismo evento."
    ),
    "refuta_si": (
        "(1) n < 80 en entrenamiento (ventana demasiado estrecha; arreglo: W, nunca más condiciones). "
        "(2) E <= 0 o PF < 1.15 con n >= 100. "
        "(3) >60% de salidas por SL (era repricing real, no exceso). "
        "(4) Un lado positivo y el otro <= -0.3% (se cobra el sesgo bajista de LATERAL, no la resaca). "
        "(5) Exceso concentrado en un solo macro_ult (8-12 ocurrencias/año no son mecanismo). "
        "(6) Variante W=8 con signo contrario a la juzgada. "
        "(7) Racha perdedora muy por encima de 16 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "RANGO",
    "calentamiento": 400,
    "variantes": [
        {"W": 12, "g": 1.5, "mb": 72, "trail_k": 0.0},
        {"W": 8,  "g": 1.5, "mb": 72, "trail_k": 0.0},
        {"W": 12, "g": 1.5, "mb": 72, "trail_k": 1.5},
    ],
}


def senales(df, W, g, mb, trail_k):
    """
    df: barras 1h con columnas estándar + macro_desde_h.
    Ejecuta en la apertura de i+1; todo depende de barras <= i.
    """
    c_arr     = df["c"].to_numpy()
    o_arr     = df["o"].to_numpy()
    h_arr     = df["h"].to_numpy()
    l_arr     = df["l"].to_numpy()
    vol_arr   = df["vol"].to_numpy()
    tbuy_arr  = df["tbuy"].to_numpy()
    macro_arr = df["macro_desde_h"].to_numpy()
    a_arr     = atr(df).to_numpy()

    n = len(c_arr)
    result = []
    # Tracks which event bars (index e) have already produced a signal
    emitted: set = set()

    for i in range(200, n):
        # Necesitamos macro y ATR válidos
        if np.isnan(macro_arr[i]) or np.isnan(a_arr[i]):
            continue

        # Condición 1 (familia c): barra dentro de la ventana del evento
        if not (1.0 <= macro_arr[i] <= float(W)):
            continue

        k = int(np.floor(macro_arr[i]))
        e = i - k

        # e mínimo para tener [e-12, e-1] y para que e sea válido
        if e < 13:
            continue

        # Verificar que e sea efectivamente una barra de evento
        if np.isnan(macro_arr[e]) or macro_arr[e] >= 1.0:
            continue

        # Solo la primera barra de la ventana que cumpla todo
        if e in emitted:
            continue

        ai = float(a_arr[i])
        if ai <= 0.0:
            continue

        ci = float(c_arr[i])
        oi = float(o_arr[i])
        hi = float(h_arr[i])
        li = float(l_arr[i])
        rango_vela = hi - li

        # Valor previo al dato: mediana de c en [e-12, e-1]
        V = float(np.median(c_arr[e - 12:e]))

        # Excursión máxima/mínima desde la barra de evento hasta i (inclusive)
        Mx = float(np.max(h_arr[e:i + 1]))
        Mn = float(np.min(l_arr[e:i + 1]))

        # Lado: qué lado sobrerreaccionó
        if Mx - V >= V - Mn:
            dir_ = -1  # Sobrerreacción alcista → CORTO
            # Condición 2 SHORT: magnitud + vela de giro bajista
            if Mx - V < g * ai:
                continue
            if not (ci < oi and ci < float(c_arr[i - 1])):
                continue
            if rango_vela > 0.0 and (ci - li) > 0.5 * rango_vela:
                continue
        else:
            dir_ = 1   # Sobrerreacción bajista → LARGO
            # Condición 2 LONG: magnitud + vela de giro alcista
            if V - Mn < g * ai:
                continue
            if not (ci > oi and ci > float(c_arr[i - 1])):
                continue
            if rango_vela > 0.0 and (hi - ci) > 0.5 * rango_vela:
                continue

        # Guardia de volumen cero antes de calcular ratios
        vi = float(vol_arr[i])
        if vi <= 0.0:
            continue

        tbuy_ratio = float(tbuy_arr[i]) / vi

        # Descarte por Q: agresor sigue del lado equivocado
        if dir_ == -1 and tbuy_ratio >= 0.70:
            continue
        if dir_ == 1  and tbuy_ratio <= 0.30:
            continue

        # Calidad Q → colchón por señal
        vol_med = float(np.median(vol_arr[i - 19:i + 1]))
        atr_med = float(np.median(a_arr[i - 99:i + 1]))

        vol_ok  = vi >= vol_med
        aggr_ok = (tbuy_ratio <= 0.50) if dir_ == -1 else (tbuy_ratio >= 0.50)
        atr_ok  = ai <= 1.3 * atr_med

        col = 1.0 * ai if (vol_ok and aggr_ok and atr_ok) else 1.5 * ai

        # Stop: más allá del extremo de la sobrerreacción + colchón
        sl = (Mx + col) if dir_ == -1 else (Mn - col)

        # TP = valor previo al dato
        tp = V

        # Piso de 1R: el objetivo tiene que pagar el riesgo
        if abs(V - ci) < abs(ci - sl):
            continue

        # Distancia al stop dentro de rango razonable
        dist = abs(ci - sl)
        if dist < 0.5 * ai or dist > 4.0 * ai:
            continue

        trail = float(trail_k * ai) if trail_k > 0.0 else None

        result.append(
            Senal(int(i), dir_, sl=float(sl), tp=float(tp),
                  trail=trail, max_barras=mb, tag="F132")
        )
        emitted.add(e)

    return result
