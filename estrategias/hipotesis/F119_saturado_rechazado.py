from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F119_saturado_rechazado",
    "mecanismo": (
        "F053/F049 miden la sangria (funding acumulado menos parte del retorno) en cuantil alto y SOLO venden. "
        "Aca la cantidad es el NIVEL del funding contra su propio percentil rodante, a DOS colas, y el SIGNO del "
        "funding elige el lado — con funding negativo extremo la regla COMPRA el piso, caso que F053/F049 nunca generan. "
        "No se usa el retorno dentro de la cantidad. "
        "El funding es una transferencia obligatoria cada 8h del lado cargado al otro: en su percentil extremo dice "
        "que una cohorte apalancada esta saturada y paga por seguir ahi. Dentro de un lateral no avanza: el cupon "
        "le drena margen sin que el precio se mueva (trampa lateral). Su unico escenario es la salida del rango "
        "por su lado; cuando el precio llega al extremo que les favorece y es RECHAZADO en la misma hora (mecha "
        "afuera, cierre de vuelta adentro con volumen real), pago el cupon, fallo su tesis y quedo con el peor precio. "
        "El carry delta-neutral cobra el cupon pero no empuja el precio: el flujo que devuelve al centro es la "
        "salida del saturado, y cobrar esa salida exige saber DE QUE LADO esta — eso lo da el signo del funding, no el precio."
    ),
    "regla": (
        "Corto: rechazo del techo del rango (mecha arriba, cierre abajo, volumen >= mediana) con funding suavizado "
        "en su percentil 85 superior (largos saturados). Largo: rechazo del piso con funding en su percentil 15 "
        "inferior (cortos saturados). Stop AEL 6 barras + colchon ATR por calidad. TP en la mitad del rango. 1h."
    ),
    "prediccion": (
        "n 250-600 en entrenamiento LATERAL sumando 8 monedas, con al menos 30% del lado largo (si no, el filtro de "
        "signo no hace nada). ~0.25 senales por dia lateral y moneda, funding disponible ~2 anios en 7 de 8. "
        "E > +0.30% neto por operacion, PF >= 1.20, aciertos 42-47% con payoff ~1.6 R (R tipico 1.2-2.5%; "
        "0.12% de costo pesa 5-10% de R). SR/op >= 0.20, SL por debajo del 45% de las salidas. "
        "Racha perdedora esperada ~10, hasta ~17 porque las 8 monedas comparten rango y signo de funding."
    ),
    "refuta_si": (
        "1. El lado largo (funding negativo + rechazo del piso) sale ~0 o negativo y solo gana el corto: "
        "no hay saturacion simetrica, lo cobrado es el techo de F053 y la idea muere como idea nueva. "
        "2. E no depende de q_sat: si 0.75 rinde igual que 0.85 e igual que sin exigir percentil, "
        "lo cobrado es reversion generica de rango (ya medida en F047_reclamo_rango, E -0.021%). "
        "3. SL por encima del 50% de las salidas con colchon de 1.5 ATR: el extremo no era rechazo. "
        "4. Racha perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "RANGO",
    "calentamiento": 900,
    "variantes": [
        {"n_r": 36, "q_sat": 0.85, "w_f": 24, "z": 0.15, "max_b": 72, "k_tr": 0.0},
        {"n_r": 48, "q_sat": 0.85, "w_f": 24, "z": 0.15, "max_b": 72, "k_tr": 0.0},
        {"n_r": 36, "q_sat": 0.75, "w_f": 24, "z": 0.20, "max_b": 72, "k_tr": 0.0},
        {"n_r": 36, "q_sat": 0.85, "w_f":  8, "z": 0.15, "max_b": 48, "k_tr": 1.5},
    ],
    "fuente": "_fuentes/Funding Crowded Longs Funding Tax And Backtest.txt",
}

V = 672
MED_VOL = 20
S_AEL = 6
MIN_1R = 0.006
MAX_1R = 0.050
TP_MIN = 1.2
TP_MAX = 3.0
EXP_Q = 1.3
EXP_MAX = 2.5
CD = 6


def senales(df, n_r, q_sat, w_f, z, max_b, k_tr):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados: oi, funding (NaN donde no hay dato).
    Todo con barras cerradas <= i; se ejecuta en la apertura de i+1."""
    h, l, c = df["h"], df["l"], df["c"]
    vol = df["vol"]
    tbuy = df["tbuy"]
    funding = df["funding"]

    a = atr(df, 14)

    # Rango vigente sin la barra actual
    techo = h.rolling(n_r).max().shift(1)
    piso = l.rolling(n_r).min().shift(1)
    ancho = techo - piso
    valido = (ancho >= 3.0 * a) & (ancho <= 10.0 * a)

    # Funding suavizado (min_periods estricto: NaN en huecos → sin señal)
    fs = funding.rolling(w_f, min_periods=w_f).mean()

    # Saturacion a dos colas contra historia propia (shift evita lookahead en el quantil)
    hi = fs.rolling(V, min_periods=V // 2).quantile(q_sat).shift(1)
    lo = fs.rolling(V, min_periods=V // 2).quantile(1 - q_sat).shift(1)
    sat_largos = (fs >= hi) & (fs > 0)
    sat_cortos = (fs <= lo) & (fs < 0)

    # Posicion del cierre dentro de la vela (0.5 cuando h==l)
    rng = h - l
    cl = ((c - l) / rng).where(rng > 0, 0.5)

    # Rechazo del extremo del rango
    rechazo_techo = (h >= techo - z * ancho) & (c < techo - z * ancho) & (cl <= 0.35)
    rechazo_piso = (l <= piso + z * ancho) & (c > piso + z * ancho) & (cl >= 0.65)

    # Volumen relativo (movimiento liquido; sin el no hay AEL)
    vrel = vol / vol.rolling(MED_VOL).median().shift(1)

    sig_corto = (rechazo_techo & sat_largos & valido & (vrel >= 1.0)).fillna(False).to_numpy()
    sig_largo = (rechazo_piso & sat_cortos & valido & (vrel >= 1.0)).fillna(False).to_numpy()

    hv = h.to_numpy()
    lv = l.to_numpy()
    cv = c.to_numpy()
    av = a.to_numpy()
    techos = techo.to_numpy()
    pisos = piso.to_numpy()
    anchos = ancho.to_numpy()
    tbuyv = tbuy.to_numpy()
    volv = vol.to_numpy()

    result = []
    last_bar = -CD - 1

    for i in range(S_AEL - 1, len(cv)):
        is_corto = bool(sig_corto[i])
        is_largo = bool(sig_largo[i])
        if not (is_corto or is_largo):
            continue
        if i - last_bar < CD:
            continue

        ai = av[i]
        if not np.isfinite(ai) or ai <= 0:
            continue
        if not np.isfinite(cv[i]):
            continue
        if not np.isfinite(pisos[i]) or not np.isfinite(anchos[i]):
            continue

        # AEL: extremo del movimiento de señal en las ultimas S_AEL barras cerradas
        if is_corto:
            ael = float(np.max(hv[i - S_AEL + 1: i + 1]))
        else:
            ael = float(np.min(lv[i - S_AEL + 1: i + 1]))

        if not np.isfinite(ael):
            continue

        exp = (hv[i] - lv[i]) / ai
        # Expansion extrema: no es rechazo sino ruptura
        if exp > EXP_MAX:
            continue

        raw_agr = tbuyv[i] / volv[i] if (np.isfinite(volv[i]) and volv[i] > 0) else 0.5
        agr = float(raw_agr) if np.isfinite(raw_agr) else 0.5

        # Calidad Q: colchon por señal segun expansion y agresion
        if exp <= EXP_Q and (is_corto and agr <= 0.55 or is_largo and agr >= 0.45):
            colchon = 1.0 * ai
        else:
            colchon = 1.5 * ai

        if is_corto:
            sl = ael + colchon
        else:
            sl = ael - colchon

        d1r = abs(sl - cv[i]) / cv[i]

        # Piso de riesgo: nunca achicar el stop
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = cv[i] * (1 + MIN_1R) if is_corto else cv[i] * (1 - MIN_1R)

        if d1r > MAX_1R:
            continue

        # TP en la mitad del rango, clamped entre TP_MIN y TP_MAX veces 1R
        medio = pisos[i] + 0.5 * anchos[i]
        if is_corto:
            dtp = float(np.clip((cv[i] - medio) / cv[i], TP_MIN * d1r, TP_MAX * d1r))
            tp = cv[i] * (1 - dtp)
            dir_ = -1
        else:
            dtp = float(np.clip((medio - cv[i]) / cv[i], TP_MIN * d1r, TP_MAX * d1r))
            tp = cv[i] * (1 + dtp)
            dir_ = 1

        trail = float(k_tr * d1r * cv[i]) if k_tr > 0 else None

        last_bar = i
        result.append(Senal(
            int(i), dir_,
            sl=float(sl),
            tp=float(tp),
            trail=trail,
            max_barras=int(max_b),
            tag="F119",
        ))

    return result
