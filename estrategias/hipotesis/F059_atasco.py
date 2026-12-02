# -*- coding: utf-8 -*-
"""F059 — Inventario atascado: cuánto apalancamiento hay por unidad de volumen que lo rota
(1h, RANGO, los dos lados, continuación de la ruptura).

LA CANTIDAD NUEVA: `oi / volumen de 24 h`

Las 11 hipótesis que usaron interés abierto lo usaron de dos maneras: como FLUJO (el delta contra
un percentil: F007, F009, F011, F018) o como STOCK valuado a precios (F044_censo, el precio medio
al que se abrieron los contratos). Ninguna lo midió contra la PROFUNDIDAD QUE TIENE QUE ABSORBERLO.
`oi` es el inventario abierto; el volumen de 24 h es la única medida disponible de cuánta mercadería
se puede mover por día sin romper el precio. El cociente es adimensional (las dos series están en
monedas), así que se compara contra su propia historia sin inventar un umbral absoluto.

Cuando ese cociente está alto, el mercado tiene mucho apalancamiento parado y poca rotación: todos
apostados, nadie operando. La fuente de cascadas (`_fuentes/Liquidaciones Liquidation Cascades
Branching And Timing.txt`) formaliza la cascada como un proceso de ramificación: cada venta forzada
deprime el precio y dispara la cohorte siguiente. El número que decide si una cascada se extingue o
se propaga es exactamente la razón entre el flujo obligado y la profundidad que lo absorbe, y
`oi / volumen` es el proxy honesto de esa razón con los datos de este laboratorio.

QUIÉN PIERDE

En un rango, los dos lados se apoyan en los bordes: ahí están los stops y ahí está el precio de
liquidación de los que entraron en el medio con apalancamiento. Cuando el precio cierra FUERA del
rango con desplazamiento, la tesis del lado perdedor queda ejecutada y falsada en la misma hora: su
salida no es una decisión, es una orden a mercado (del propio trader, de su stop o del motor de
liquidación, que es taker puro y no mira precio). Lo que decide si eso dura horas o se apaga en una
vela no es el patrón de la ruptura —todas se parecen— sino cuánto inventario hay que cerrar contra
la poca profundidad que quedó. Ese es el único ingrediente nuevo acá.

POR QUÉ NO SE ARBITRA: ponerse del otro lado es proveer liquidez en el borde del rango contra un
flujo de tamaño desconocido y mecánico. El creador de mercado tiene límites de inventario, y esos
límites se saturan justo cuando el cociente está alto (mucho abierto, poco volumen). Nadie lo
arbitra porque requiere balance para aguantar la cadena, no información.

LO QUE ESTO NO ES

- NO es compresión → ruptura (S6, muerto: "lo quieto sigue quieto"). No hay ninguna condición de
  volatilidad baja, ni de rango estrecho, ni de ATR colapsado. El rango acá solo aporta el NIVEL;
  la condición es de apalancamiento, no de quietud.
- NO es Donchian/tendencia (S1, muerto): el régimen es LATERAL por construcción (sección RANGO), o
  sea que se opera donde no hay tendencia mayor que preste el retorno, y el banco la compara contra
  entradas al azar del mismo lado dentro de ese mismo régimen.
- NO es F047/F053, que en el mismo régimen y los mismos niveles apuestan a lo OPUESTO: ahí la mecha
  vuelve adentro y la ruptura falla. Acá el precio CIERRA afuera con cuerpo y el inventario está
  atascado. Las dos pueden ser ciertas: son dos poblaciones distintas de rupturas y el laboratorio
  necesita saber cuál de las dos mitades es real.

RIESGO CONOCIDO, DECLARADO: la misma fuente sostiene que el 87,8% del flujo forzado de un crash se
descarga en 30 minutos y que en barras de 1 h se llega tarde (es la razón por la que F001_cascada no
pasó). Si eso vale también para el desarme de un rango, esta hipótesis entra cuando la fiesta
terminó. La diferencia que apuesto: un rango que se rompe con inventario atascado no descarga un
stock de 30 minutos, inicia el tramo que lo descarga durante días, y por eso la salida natural es
trailing y la medida del rango, no un objetivo de una vela. Si el exceso se concentra en las
primeras dos barras y después desaparece, la fuente tiene razón y esto queda refutado.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F059_atasco",
    "seccion": "RANGO",
    "mecanismo": (
        "Cantidad nueva en el laboratorio: oi / volumen de 24 h, el inventario apalancado abierto "
        "medido contra la profundidad que tendría que absorberlo (las 11 hipótesis con interés "
        "abierto lo usaron como flujo —delta contra percentil— o como stock valuado a precios, "
        "nunca contra la rotación). Es adimensional y se juzga contra su propia historia de 30 "
        "días, no contra un umbral absoluto. La fuente de cascadas formaliza la liquidación en "
        "cadena como proceso de ramificación: lo que decide si se extingue o se propaga es la "
        "razón entre flujo obligado y profundidad, y ese cociente es su proxy disponible. En un "
        "rango los dos lados apoyan sus stops y sus precios de liquidación en los bordes; cuando "
        "el precio CIERRA fuera del rango con cuerpo, la tesis del lado perdedor queda ejecutada y "
        "falsada en la misma hora y su salida deja de ser una decisión: la ejecuta su stop o el "
        "motor de liquidación, que es taker puro y no mira precio. Todas las rupturas se parecen; "
        "lo que las separa es cuánto hay que cerrar contra la poca profundidad que quedó. No se "
        "arbitra porque el otro lado es proveer liquidez contra un flujo mecánico de tamaño "
        "desconocido, y los límites de inventario del creador de mercado se saturan justo cuando "
        "el cociente está alto. No es compresión-ruptura (no hay ninguna condición de volatilidad "
        "baja: S6 murió y acá la condición es de apalancamiento) ni tendencia (el régimen es "
        "lateral por construcción), y es lo contrario de F047/F053, que en el mismo nivel apuestan "
        "a que la ruptura falla: son dos poblaciones distintas de rupturas."
    ),
    "regla": (
        "En 1h (RANGO, los dos lados). (a) Ruptura con cuerpo: el cierre supera el techo de n_r "
        "barras previas (o pierde el piso) viniendo de un cierre anterior ADENTRO, y el cuerpo "
        "cierre-apertura mide >= m_disp ATR a favor. (b) Atasco: oi / suma de volumen de 24 h >= "
        "su cuantil q_at de los últimos 30 días en esa barra. Las dos -> entrada en la apertura "
        "siguiente, en el sentido de la ruptura. Calidad Q por señal (cuerpo en ATR, volumen "
        "relativo a su mediana de 10 días, dónde cerró dentro de la vela, tbuy/vol a favor): con "
        "3-4 de 4, colchón 1,0 ATR; con 2, colchón 1,5 ATR; con 1 o menos no se entra. Stop: AEL = "
        "extremo opuesto de las 12 barras cerradas previas (la base que dejó el impulso) menos el "
        "colchón. Rechazo si 1R > 6%. TP = 0,75 x ancho del rango proyectado desde el nivel, "
        "acotado a [1,3R, 3,5R]; vigencia max_b barras; una variante con trailing."
    ),
    "prediccion": (
        "n entre 250 y 600 en entrenamiento LATERAL sumando las 8 monedas (~0,2 señales por moneda "
        "y día, ~20 operaciones por moneda y año; el oi recorta el entrenamiento a ~2 años en 7 de "
        "las 8 monedas, y en walk-forward LATERAL hay 221 días x 8 monedas, suficiente para C1 con "
        "esta frecuencia: un disparo semanal como el de F050 solo juntó n=25). E > +0,30% neto por "
        "operación, PF >= 1,20, aciertos 38-44% con payoff ~2,0 R (R típico 1,5-3%, donde el 0,12% "
        "pesa 4-8% de R), SR/op >= 0,18. El exceso sobre el nulo tiene que CRECER con el cuantil: "
        "si q_at = 0,70 no rinde más que 0,55, el atasco no es el mecanismo. Racha perdedora "
        "esperada ~ ln(400)/ln(1/0,60) ~ 12, y hasta ~20 porque las 8 monedas rompen el mismo "
        "rango el mismo día."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa del cociente oi/volumen (si quitar la condición (b) deja "
        "el mismo resultado, lo que se cobra es una ruptura genérica de rango, que es S1/S6 y ya "
        "está muerto). La mata que el exceso se concentre en las primeras 1-2 barras y se apague "
        "después: ahí la fuente tiene razón y en 1 h se llega tarde a la cascada (es lo que mató a "
        "F001). La mata que el lado corto y el largo tengan signo opuesto con muestra parecida: "
        "sería el sesgo direccional del tramo, no el atasco. Y racha perdedora muy por encima de "
        "20 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 850,
    "variantes": [
        {"n_r": 36, "q_at": 0.55, "m_disp": 0.8, "max_b": 72, "k_tr": 0.0},
        {"n_r": 48, "q_at": 0.55, "m_disp": 0.8, "max_b": 72, "k_tr": 0.0},
        {"n_r": 48, "q_at": 0.70, "m_disp": 1.0, "max_b": 72, "k_tr": 0.0},
        {"n_r": 36, "q_at": 0.55, "m_disp": 0.8, "max_b": 48, "k_tr": 1.2},
    ],
}

VENT_PCT = 720      # 30 días: el atasco NORMAL de esta moneda (nunca un umbral absoluto)
VENT_TURN = 24      # un día: el volumen que de verdad rota el inventario
VENT_VOL = 240      # 10 días: el volumen normal de la moneda, para la Q
P_AEL = 12          # la base que dejó el último movimiento, en barras ya cerradas
MIN_1R = 0.006      # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060      # más que esto no es una ruptura operable
TP_MIN = 1.3
TP_MAX = 3.5
F_TP = 0.75         # la medida del rango, proyectada desde el nivel roto


def senales(df, n_r=36, q_at=0.55, m_disp=0.8, max_b=72, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # el rango vigente, sin la barra que lo está rompiendo
    techo = h.rolling(n_r).max().shift(1)
    piso = l.rolling(n_r).min().shift(1)

    # (b) inventario abierto contra la profundidad que lo tiene que absorber
    turn = vol.rolling(VENT_TURN).sum()
    atasco = (df["oi"] / turn).where(turn > 0)
    at_hi = atasco.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q_at).shift(1)
    cargado = atasco >= at_hi          # NaN -> False: sin dato de oi no hay señal

    # (a) ruptura con cuerpo, viniendo de un cierre adentro del rango
    cuerpo = (c - o) / a
    sube = (c > techo) & (c.shift(1) <= techo.shift(1)) & (cuerpo >= m_disp) & cargado
    baja = (c < piso) & (c.shift(1) >= piso.shift(1)) & (-cuerpo >= m_disp) & cargado

    # calidad Q del movimiento: las cuatro cosas que distinguen un impulso líquido
    rel_vol = vol / vol.rolling(VENT_VOL, min_periods=VENT_VOL // 2).median()
    pos = ((c - l) / (h - l)).where(h > l, 0.5)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    cv, hv, lv, av = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float), a.to_numpy(float)
    tv, pv = techo.to_numpy(float), piso.to_numpy(float)
    cuv, rvv = cuerpo.to_numpy(float), rel_vol.to_numpy(float)
    psv, tbv = pos.to_numpy(float), ratio_tb.to_numpy(float)
    up, dn = sube.to_numpy(), baja.to_numpy()
    out = []

    for i in np.flatnonzero(up | dn):
        i = int(i)
        d = 1 if up[i] else -1
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        ancho = tv[i] - pv[i]
        if not np.isfinite(ancho) or ancho <= 0:
            continue

        q = 0
        q += 1 if abs(cuv[i]) >= 1.5 * m_disp else 0                 # desplazamiento
        q += 1 if rvv[i] >= 1.3 else 0                               # volumen relativo
        q += 1 if (psv[i] >= 0.6 if d > 0 else psv[i] <= 0.4) else 0  # dónde cerró la vela
        q += 1 if (tbv[i] >= 0.55 if d > 0 else tbv[i] <= 0.45) else 0  # agresión a favor
        if q <= 1:
            continue                     # sin movimiento líquido no hay AEL, y sin AEL no se entra
        colchon = 1.0 if q >= 3 else 1.5

        j0 = max(0, i - P_AEL + 1)
        ael = lv[j0:i + 1].min() if d > 0 else hv[j0:i + 1].max()
        if not np.isfinite(ael):
            continue
        sl = ael - colchon * ai if d > 0 else ael + colchon * ai
        d1r = abs(ci - sl) / ci
        if d1r < MIN_1R:                 # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * MIN_1R)
        if d1r > MAX_1R:
            continue
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, F_TP * ancho / ci))
        out.append(Senal(i, d, sl=float(sl), tp=float(ci * (1.0 + d * dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F059"))
    return out
