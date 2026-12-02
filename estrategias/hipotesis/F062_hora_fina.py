# -*- coding: utf-8 -*-
"""F062 — La hora fina: impacto urgente en la hora en que no hay nadie (1h, RANGO, los dos lados).

LA CANTIDAD NUEVA: el volumen de la barra contra el volumen NORMAL DE ESA MISMA HORA DEL DÍA

Las 26 hipótesis que usaron volumen lo midieron siempre contra una mediana móvil de TODAS las horas
(`vol / mediana de 240`). Esa normalización mezcla las 04:00 UTC con las 15:00 UTC, que en cripto no
son el mismo mercado: la profundidad del libro, la cantidad de creadores de mercado despiertos y el
volumen normal cambian por un factor de 2 a 4 según la hora. Resultado: un volumen "alto" medido así
es, la mayoría de las veces, simplemente una hora de sesión activa, y un volumen de verdad anómalo en
la madrugada queda por debajo del umbral y no se ve. Acá el perfil horario se aprende de la PROPIA
moneda (mediana del volumen de esa hora en los últimos 14 días) y la sorpresa se mide contra él.

QUIÉN PIERDE

Un operador que elige CUÁNDO operar nunca ejecuta tamaño en la hora más fina del día: parte la orden
y la trabaja en las horas líquidas (es el pacing de la literatura de ejecución, y lo que F045 buscó
como rastro). Entonces, cuando en una hora estructuralmente fina aparece de golpe 2 a 3 veces el
volumen normal de esa hora Y el precio se desplaza más de 1 ATR, el que está operando no eligió el
momento: lo eligieron por él. Las tres poblaciones que ejecutan sin elegir la hora son el motor de
liquidación (taker puro, no mira precio), el stop disparado y la reducción de riesgo obligada. Esa
orden paga spread e impacto contra un libro que a esa hora tiene una fracción de su profundidad, y el
precio que imprime no contiene información: contiene urgencia. Kyle y toda la microestructura
posterior separan exactamente esas dos cosas, y la parte de impacto que viene de una orden sin
información se revierte cuando vuelven los participantes normales — que, por construcción del perfil
horario, vuelven unas horas después.

Del otro lado está el creador de mercado que absorbe el desbalance: se queda con inventario adverso y
cobra la reversión. No lo arbitra nadie más porque a esa hora hay poco capital despierto y los límites
de inventario son chicos justo cuando el flujo llega: el que quiere cobrar la reversión tiene que
aguantar posición direccional durante horas, no segundos.

LO QUE ESTO NO ES

- NO es reversión a la media de precio (S3 Bollinger H1, muerta): no hay banda, ni desvío respecto de
  una media, ni condición de sobreextensión. La condición es de CALENDARIO y de VOLUMEN; el precio
  solo aporta que hubo desplazamiento (si no hubo impacto, no hay nada que revertir).
- NO es la familia del turno (F034–F041, F056): esas fijan una ventana horaria rígida igual para las 8
  monedas y fadean el PRECIO hecho en esa ventana. Acá la hora no se declara: cada moneda descubre
  cuáles son sus horas finas, y lo que se fadea es un desbalance de VOLUMEN anómalo para esa hora, que
  puede caer en cualquier hora del día y en la mayoría de los días no cae en ninguna.
- NO es F061_impacto, que apostaba a lo contrario: ahí el flujo era enorme y el precio NO se movía
  (absorción). Acá el precio SÍ se mueve: es impacto consumado, no absorción.

RIESGO CONOCIDO, DECLARADO: si la urgencia de esa hora es informada (una noticia que sale de
madrugada), el impacto es permanente y el fade está del lado equivocado justo cuando el movimiento
sigue. El colchón de ATR por encima del extremo y el objetivo en el centro del día previo son la única
defensa; si el exceso se concentra en las monedas chicas y desaparece en BTC, es señal de que lo que
se cobró fue falta de profundidad y no urgencia, y entonces no sobrevive al deslizamiento triple (C6).
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F062_hora_fina",
    "seccion": "RANGO",
    "mecanismo": (
        "Cantidad nueva: el volumen de la barra contra el volumen normal de ESA MISMA HORA DEL DIA en "
        "la propia moneda (mediana de las ultimas 14 apariciones de esa hora). Las 26 hipotesis con "
        "volumen lo midieron contra una mediana de todas las horas, que mezcla las 04:00 UTC con las "
        "15:00 UTC pese a que la profundidad del libro cambia por un factor de 2 a 4 entre ellas: asi, "
        "un volumen alto suele ser solo una hora de sesion activa y una anomalia de madrugada no se "
        "ve. Quien pierde: el que elige cuando operar nunca ejecuta tamano en la hora mas fina del "
        "dia, la parte y la trabaja en las horas liquidas. Entonces 2-3 veces el volumen normal de una "
        "hora fina con desplazamiento mayor a 1 ATR identifica a alguien que NO eligio el momento: el "
        "motor de liquidacion (taker puro que no mira precio), un stop disparado o una reduccion de "
        "riesgo obligada. Esa orden paga impacto contra una fraccion de la profundidad habitual y el "
        "precio que imprime no lleva informacion sino urgencia; la parte de impacto sin informacion se "
        "revierte cuando vuelven los participantes normales, que por el propio perfil horario vuelven "
        "unas horas despues. No se arbitra porque a esa hora hay poco capital despierto y los limites "
        "de inventario del creador de mercado se saturan justo cuando llega el flujo: cobrar la "
        "reversion exige aguantar direccion durante horas. No es reversion a la media (no hay banda ni "
        "sobreextension: la condicion es de calendario y volumen), no es la familia del turno (ahi la "
        "ventana horaria es rigida e igual para las 8 monedas y se fadea el precio de la ventana; aca "
        "cada moneda descubre sus horas finas y se fadea un desbalance de volumen que puede caer en "
        "cualquier hora) y es lo opuesto a F061, donde el flujo era enorme y el precio no se movia."
    ),
    "regla": (
        "En 1h (RANGO, los dos lados). (a) Hora fina: el volumen normal de la hora de la barra, "
        "aprendido de las ultimas 14 apariciones de esa hora en la propia moneda, es <= f_thin veces "
        "el volumen horario normal de la moneda (mediana de 14 dias). (b) Impacto urgente: el volumen "
        "de la barra es >= u veces el normal de SU hora y el cuerpo cierre-apertura mide >= m_disp "
        "ATR. Las dos -> entrada en la apertura siguiente CONTRA el sentido del impacto. Calidad Q por "
        "senal: sorpresa >= 1,6u, tbuy/vol a favor del impacto (taker urgente, no deriva), cierre en "
        "la mitad extrema de la vela (la dislocacion aguanto al cierre) y la hora siguiente mas gruesa "
        "que esta (vuelven los normales dentro del plazo). Con 3-4 de 4, colchon 1,0 ATR; con 2, 1,5 "
        "ATR; con 1 o menos no se entra. Stop: AEL = extremo del impacto (esta barra y la previa, ya "
        "cerradas) mas el colchon, del lado del impacto. Rechazo si 1R > 5%. TP = el centro que "
        "dejaron los participantes normales del ultimo dia (mediana de los 24 cierres previos), "
        "acotado a [1,2R, 3,0R]; vigencia max_b barras; una variante con trailing."
    ),
    "prediccion": (
        "n entre 200 y 500 en entrenamiento LATERAL sumando las 8 monedas (~0,1 senales por moneda y "
        "dia de lateral, ~30 operaciones por moneda y ano; no usa derivados, asi que tiene los 4 anos "
        "completos de entrenamiento, y en walk-forward LATERAL hay 221 dias x 8 monedas, de sobra para "
        "C1). E > +0,25% neto por operacion, PF >= 1,20, aciertos 42-48% con payoff ~1,6 R (R tipico "
        "1,2-2,5%, donde el 0,12% pesa 5-10% de R), SR/op >= 0,18. El exceso sobre el nulo tiene que "
        "CRECER con u: si u = 3,0 no rinde mas que u = 2,2, lo que se cobra no es urgencia. Racha "
        "perdedora esperada ~ ln(300)/ln(1/0,56) ~ 10, y hasta ~18 porque las 8 monedas comparten las "
        "mismas horas finas y la misma madrugada."
    ),
    "refuta_si": (
        "La mata que reemplazar el perfil horario por la mediana movil de todas las horas de igual "
        "resultado: ahi no hay hora fina, hay un fade de pico de volumen y el ingrediente nuevo no "
        "aporta. La mata que el exceso no crezca con u ni con la Q. La mata que el exceso viva de las "
        "monedas chicas y sea <= 0 en BTC y ETH: eso seria cobrar falta de profundidad estructural y "
        "no sobrevive al deslizamiento triple (C6). La mata que los dos lados tengan signo opuesto con "
        "muestra parecida (seria el sesgo direccional del tramo, no la urgencia). Y racha perdedora muy "
        "por encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 600,
    "variantes": [
        {"u": 2.2, "f_thin": 0.85, "m_disp": 1.0, "max_b": 36, "k_tr": 0.0},
        {"u": 3.0, "f_thin": 0.85, "m_disp": 1.0, "max_b": 36, "k_tr": 0.0},
        {"u": 2.2, "f_thin": 0.70, "m_disp": 1.3, "max_b": 36, "k_tr": 0.0},
        {"u": 2.2, "f_thin": 0.85, "m_disp": 1.0, "max_b": 24, "k_tr": 1.2},
    ],
}

D_PERFIL = 14       # apariciones pasadas de la misma hora: el perfil horario propio de la moneda
VENT_NORM = 336     # 14 días: el volumen horario normal de la moneda, para saber qué hora es fina
VENT_ANCLA = 24     # el centro que dejaron los participantes normales del último día
MIN_1R = 0.005      # menos riesgo que esto y el 0,12% se come más del 24% de R
MAX_1R = 0.050      # más que esto no es un impacto de una hora, es un tramo
TP_MIN = 1.2
TP_MAX = 3.0
Q_SORP = 1.6        # sorpresa que cuenta como urgencia extrema en la Q


def senales(df, u=2.2, f_thin=0.85, m_disp=1.0, max_b=36, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # perfil horario PROPIO de la moneda: el volumen normal de ESTA hora, con sus apariciones pasadas
    hora = (df["t"] // 3600000) % 24
    base_h = vol.groupby(hora).transform(
        lambda s: s.shift(1).rolling(D_PERFIL, min_periods=D_PERFIL - 2).median())
    # (a) ¿es una hora fina para esta moneda? su normal contra el normal de todas las horas
    normal = vol.rolling(VENT_NORM, min_periods=VENT_NORM // 2).median().shift(1)
    fina = base_h <= f_thin * normal
    # el normal de la hora SIGUIENTE, tomado de la barra de hace 23 horas (todo pasado, nunca shift(-k))
    base_sig = base_h.shift(23)

    # (b) impacto urgente: sorpresa contra el normal de su hora, con desplazamiento consumado
    sorpresa = (vol / base_h).where(base_h > 0)
    cuerpo = (c - o) / a
    arriba = fina & (sorpresa >= u) & (cuerpo >= m_disp)    # impacto hacia arriba -> se vende
    abajo = fina & (sorpresa >= u) & (-cuerpo >= m_disp)    # impacto hacia abajo -> se compra

    pos = ((c - l) / (h - l)).where(h > l, 0.5)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    ancla = c.rolling(VENT_ANCLA).median().shift(1)

    cv, hv, lv, av = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float), a.to_numpy(float)
    spv, psv, tbv = sorpresa.to_numpy(float), pos.to_numpy(float), ratio_tb.to_numpy(float)
    bhv, bsv, anv = base_h.to_numpy(float), base_sig.to_numpy(float), ancla.to_numpy(float)
    up, dn = arriba.to_numpy(), abajo.to_numpy()
    out = []

    for i in np.flatnonzero(up | dn):
        i = int(i)
        if i == 0:
            continue
        imp = 1 if up[i] else -1       # sentido del impacto
        d = -imp                       # se opera CONTRA el impacto
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue

        q = 0
        q += 1 if spv[i] >= Q_SORP * u else 0                              # urgencia extrema
        q += 1 if (tbv[i] >= 0.58 if imp > 0 else tbv[i] <= 0.42) else 0   # taker que paga el spread
        q += 1 if (psv[i] >= 0.5 if imp > 0 else psv[i] <= 0.5) else 0     # la dislocación aguantó
        q += 1 if (np.isfinite(bsv[i]) and bsv[i] > bhv[i]) else 0         # la hora fina se termina
        if q <= 1:
            continue                   # sin urgencia medible no hay nada que revertir
        colchon = 1.0 if q >= 3 else 1.5

        # AEL del fade: el extremo del impacto, barras ya cerradas, y el stop más allá de la mecha
        if imp > 0:
            ael = max(hv[i - 1], hv[i])
            sl = ael + colchon * ai
        else:
            ael = min(lv[i - 1], lv[i])
            sl = ael - colchon * ai
        if not np.isfinite(sl):
            continue
        d1r = abs(ci - sl) / ci
        if d1r < MIN_1R:               # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * MIN_1R)
        if d1r > MAX_1R:
            continue

        dist = d * (anv[i] - ci) / ci if np.isfinite(anv[i]) else -1.0
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, dist))
        out.append(Senal(i, d, sl=float(sl), tp=float(ci * (1.0 + d * dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F062"))
    return out
