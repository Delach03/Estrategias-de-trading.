# -*- coding: utf-8 -*-
"""F055 — Comprar el retroceso del impulso ANCHO cuando la multitud larga no está adentro.

(1h, COMPRAS, solo largos. Dos condiciones: precio/flujo + apalancamiento.)

LO ÚNICO QUE ESTE LABORATORIO MIDIÓ COMO REAL, Y CON EL SIGNO QUE SALIÓ

Medido: la MAGNITUD del movimiento se predice (rango de ayer y de la semana relativos a lo normal de
la moneda, IC 0,25-0,58). La DIRECCIÓN no. Y quedó medido el signo: la compresión NO anticipa
explosión, lo quieto sigue quieto (ahí murió S6).

F046 usó ese hallazgo al revés: compraba el retroceso QUIETO esperando que la deriva pagara más R
con el ATR contraído. Su propio entrenamiento lo desmiente: n=20, E=-0,295%, PF 0,74, TRAIL n=16
E=-1,230%. Y el n=20 no es mala suerte: eran SEIS condiciones apiladas (fase, pierna líquida,
retroceso, sequía, hora, gatillo). Esta hipótesis apuesta al signo medido, no contra él, y con DOS
condiciones.

POR QUÉ EL IMPULSO ANCHO Y NO EL QUIETO

El rango persiste. Después de una hora de rango ancho vienen horas de rango ancho, y eso es lo que
hace PAGABLE una operación de 1h: el 0,12% es el 16% del rango mediano de una vela de 1h de BTC, o
sea que en estado normal el costo se come casi todo R antes de que el movimiento empiece. Sobre el
ancla que deja una barra de expansión, R vale 2-4% y el costo pesa 3-6%. El pronóstico de magnitud
no da dirección —no hace falta: la fija la sección— da GEOMETRÍA: una pierna con recorrido suficiente
para llegar a una extensión antes de que el stop estructural sea tocado. Es exactamente el dato que
el método pide para que exista un AEL: "sin movimiento líquido no hay AEL, y sin AEL no hay entrada".

QUIÉN PIERDE DEL OTRO LADO

1. El que vende el retroceso. El efecto disposición (Odean 1998) dice que vende temprano lo que
   gana, sin urgencia y en pedazos: por eso el retroceso de una tendencia es corto y lo compran. Se
   entra en el SEGUNDO movimiento, no en el impulso: la barra que mete la nariz en la mitad baja del
   impulso y cierra de vuelta arriba de ese medio es la que muestra que esa oferta ya se absorbió.
2. El que se puso corto contra la expansión, apoyándose en la fuerza, en un mercado cuya tendencia
   primaria es alcista. Cada barra que recupera el medio del impulso lo obliga a cubrir.

Y LA CONDICIÓN (b) DICE QUIÉN NO ESTÁ: `largos_cuentas` en la parte baja de su propio mes. Lo que
tapa los rebotes es el overhang de largos bajo el agua esperando salir a la par (Grinblatt y Han;
F032 intentó convertirlo en SEÑAL y no pudo, E=-0,073%). Como señal de entrada no sirve; como censo
de quién ya está cargado, sí: cuando la multitud minorista larga está en lo más fino de su mes, el
impulso no tiene arriba una fila de gente esperando el punto de equilibrio, y el flujo marginal que
tiene que perseguir es el del que está corto. Es el mismo estado visto de los dos lados: poca
multitud larga adentro = poca oferta de alivio y mucho combustible de cobertura. Se mide SIEMPRE
contra la propia historia reciente de la moneda (cuantil móvil de 28 días), nunca con un umbral
absoluto: cada perpetuo tiene su nivel y su sesgo de largos.

POR QUÉ NO SE ARBITRA: exige comprar 1 a 10 horas después de una expansión al alza, que en pantalla
se ve como perseguir, y aguantar un régimen de rango ancho donde la curva es ruidosa y la mayor
parte del resultado la ponen pocas operaciones que siguen corriendo. El discrecional que "no compra
arriba" y el que espera que se calme la volatilidad son los que ceden el otro lado.

SALIDA: objetivo en la extensión 1,272 de la pierna medida desde el AEL (el método pide 1,272 o
1,618 y no un múltiplo de ATR), acotado a [1,5R, 4,0R]; trailing de 2R, que es lo más cerca que
permite la API de un trailing por swings, porque en una tendencia diaria la operación tiene que
durar lo que dure el movimiento; y max_barras=96 como interruptor: el pronóstico de magnitud que
justifica la geometría se calcula con 24 h y 168 h y no tiene vigencia más allá de unos días.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F055_ancla_liviana",
    "seccion": "COMPRAS",
    "mecanismo": (
        "Lo único medido como real acá es que la MAGNITUD se predice (rango de ayer y de la semana "
        "contra lo normal de la moneda, IC 0,25-0,58) y que la compresión no anticipa explosión: lo "
        "quieto sigue quieto. F046 usó ese hallazgo al revés (comprar el retroceso QUIETO) y su "
        "entrenamiento lo desmiente: n=20, E=-0,295%, con seis condiciones apiladas. Acá se apuesta "
        "al signo medido: después de una barra de expansión vienen horas de rango ancho, y eso es lo "
        "que hace pagable una operación de 1h (el 0,12% es el 16% del rango mediano de una vela de "
        "1h de BTC; sobre el ancla de una expansión R vale 2-4% y el costo pesa 3-6%). El pronóstico "
        "de magnitud no da dirección —la fija la sección— da geometría: una pierna con recorrido "
        "para llegar a la extensión antes de que el stop estructural sea tocado. Pierde del otro "
        "lado (1) el que vende el retroceso, que por efecto disposición (Odean 1998) toma ganancia "
        "temprano, sin urgencia y en pedazos, razón por la cual el retroceso es corto y se compra, y "
        "(2) el que se puso corto contra la expansión apoyándose en la fuerza, en un mercado de "
        "tendencia primaria alcista. La condición de apalancamiento dice quién NO está: lo que tapa "
        "los rebotes es el overhang de largos bajo el agua esperando salir a la par (Grinblatt y "
        "Han; F032 quiso hacerlo señal y no pudo, E=-0,073%), así que con largos_cuentas en la parte "
        "baja de su propio mes no hay fila esperando el punto de equilibrio y el flujo marginal que "
        "tiene que perseguir es el del corto. No se arbitra porque exige comprar horas después de "
        "una expansión al alza —en pantalla se ve como perseguir— y aguantar rango ancho donde pocas "
        "operaciones ponen el resultado."
    ),
    "regla": (
        "En 1h (COMPRAS, solo largos). (a) Barra de impulso: rango >= cuantil p de sus propios 168 "
        "rangos previos, cierre en el tercio alto de la barra, alcista y con tbuy/vol >= u (el "
        "agresor es el comprador: el ancla es confiable). Gatillo, dentro de las q_ret barras "
        "siguientes: la primera que mete el mínimo en la mitad BAJA del impulso y cierra por encima "
        "de ese medio; si antes pierde el mínimo del impulso, el ancla se cayó y no hay entrada. "
        "(b) largos_cuentas <= su cuantil ql de 672 h (28 días). Las dos -> largo. Stop: mínimo del "
        "tramo impulso-retroceso (AEL, barras cerradas) - 1,0 ATR, o 1,5 ATR si el retroceso vino en "
        "expansión (> 1,2 ATR). Rechazo si 1R sale de [0,6%, 6,0%]. TP en la extensión 1,272 de la "
        "pierna medida desde el AEL, acotado a [1,5R, 4,0R]; trailing k_tr * 1R; max_barras 96."
    ),
    "prediccion": (
        "n entre 120 y 300 en entrenamiento ALCISTA sumando las 8 monedas (~10 operaciones por "
        "moneda y año; largos_cuentas existe desde 2021-12 en 7 de las 8, así que buena parte del "
        "alcista 2020-21 no cuenta y es el riesgo de muestra declarado). E > +0,60% neto por "
        "operación por encima de compras al azar del mismo régimen, PF >= 1,30, acierto 38-44% con "
        "payoff ~2,2 R (TP entre 1,5R y 4,0R, cola larga por el trailing), SR/op >= 0,20. SL por "
        "debajo del 45% de las salidas. Racha perdedora esperada ~ ln(200)/ln(1/0,60) ~ 10, y hasta "
        "~17 porque las 8 monedas expanden juntas."
    ),
    "refuta_si": (
        "La mata que la expectativa no dependa de p: si comprar el retroceso de una barra cualquiera "
        "rinde lo mismo que el de una barra del cuartil ancho, el pronóstico de magnitud no está "
        "aportando geometría y lo que queda es continuación genérica en alcista, que ya la cobra el "
        "nulo. La mata que no dependa de ql: si da lo mismo con la multitud larga apiñada, el censo "
        "de overhang no mide nada (y entonces F032 no falló por implementación). La mata que el "
        "costo / |bruto| supere el 15%, porque el argumento central es que la expansión hace pagable "
        "la operación. Y racha perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 960,
    "variantes": [
        {"p": 0.75, "u": 0.50, "q_ret": 10, "ql": 0.35, "k_tr": 2.0},
        {"p": 0.90, "u": 0.50, "q_ret": 10, "ql": 0.35, "k_tr": 2.0},
        {"p": 0.75, "u": 0.55, "q_ret": 6, "ql": 0.25, "k_tr": 2.0},
        {"p": 0.75, "u": 0.50, "q_ret": 10, "ql": 0.35, "k_tr": 0.0},
    ],
}

VENT_RNG = 168      # su propia semana: cuánto es ANCHA una hora en esta moneda
VENT_POS = 672      # su propio mes: dónde está la multitud larga respecto de sí misma
TERCIO = 0.66       # cierre en el tercio alto de la barra de impulso
EXT = 1.272         # extensión de la pierna, medida desde el AEL
MAX_B = 96          # 4 días: hasta donde alcanza un pronóstico de magnitud de 24 h / 168 h
MIN_1R = 0.006
MAX_1R = 0.060
TP_MIN = 1.5
TP_MAX = 4.0
COLCHON_EXP = 1.2   # retroceso por encima de 1,2 ATR: expansión -> colchón ancho


def senales(df, p=0.75, u=0.50, q_ret=10, ql=0.35, k_tr=2.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # (a) la barra ANCHA para esta moneda, con el agresor comprador: la que deja un ancla confiable
    rango = h - l
    ancho = rango.rolling(VENT_RNG).quantile(p).shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    impulso = ((rango >= ancho) & (rango > 0) & (c > o)
               & ((c - l) >= TERCIO * rango) & (ratio_tb >= u)).to_numpy()

    # (b) la multitud minorista larga, en lo más fino de su propio mes: sin fila esperando la par
    lg = df["largos_cuentas"]
    bajo = lg.rolling(VENT_POS, min_periods=VENT_POS // 2).quantile(ql).shift(1)
    liviano = (lg <= bajo).to_numpy()

    hv, lv, cv, av = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), a.to_numpy(float)
    ultimo_i = -1
    out = []

    for j in np.flatnonzero(impulso):
        j = int(j)
        if j <= ultimo_i:
            continue
        medio, pico, origen = 0.5 * (hv[j] + lv[j]), hv[j], lv[j]
        for i in range(j + 1, min(j + q_ret, len(cv) - 1) + 1):
            if lv[i] < origen:
                break                         # el retroceso perdió el origen: el ancla se cayó
            if not (lv[i] <= medio and cv[i] > medio):
                continue                      # todavía no hubo retroceso comprado
            if not liviano[i]:
                break                         # la multitud larga ya está adentro: no es esta
            ci, ai = cv[i], av[i]
            if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
                break
            ael = lv[j:i + 1].min()           # origen del impulso o mínimo del retroceso, cerrados
            exp_ret = (hv[j + 1:i + 1] - lv[j + 1:i + 1]).max()
            sl = ael - (1.5 if exp_ret > COLCHON_EXP * ai else 1.0) * ai
            d1r = (ci - sl) / ci
            if d1r < MIN_1R:                  # el colchón nunca se achica: se ensancha
                d1r = MIN_1R
                sl = ci * (1.0 - d1r)
            if d1r > MAX_1R:
                break
            objetivo = (ael + EXT * (pico - ael) - ci) / ci
            dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, objetivo))
            out.append(Senal(i, 1, sl=float(sl), tp=float(ci * (1.0 + dtp)),
                             trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                             max_barras=MAX_B, tag="F055"))
            ultimo_i = i
            break
    return out
