# -*- coding: utf-8 -*-
"""F068 — El rango de la sesión asiática, barrido cuando vuelve el que fija el precio (1h, RANGO).

EL NIVEL NO SALE DE UNA VENTANA MÓVIL: SALE DEL RELOJ

Las 57 hipótesis con ventanas móviles definen el nivel con `rolling(n).max()`: un techo que se
mueve barra a barra y que nadie mira. Acá el nivel es el máximo y el mínimo de las 00:00–08:00 UTC
del MISMO día, y eso es distinto en una cosa que importa: es un nivel que existe para todos al mismo
tiempo, se congela a una hora conocida y no se mueve más durante el resto del día. El rango asiático
es la referencia intradía más publicada del mercado (lo imprime la sesión con el libro más fino) y es
exactamente donde se apoyan las órdenes de parada: el que compró arriba del rango deja el stop debajo
del mínimo asiático, el que vendió abajo lo deja encima del máximo. A las 08:00 UTC abre Londres y a
las 13:00 Nueva York, y los que vuelven son los que mueven tamaño — los que NO estaban cuando se
imprimió ese rango.

QUIÉN PIERDE

Dos poblaciones, las dos identificables antes del hecho:

1. El que operó la ruptura del rango asiático. Rompió un extremo hecho sin los participantes
   grandes, con el libro fino, y su posición queda sostenida por un nivel que la sesión siguiente
   todavía no validó. Su stop está del otro lado del rango, o sea DENTRO, a pocas décimas.
2. Las paradas acumuladas justo afuera de los dos extremos. Son flujo taker puro: no miran precio,
   se ejecutan porque el precio los tocó.

Cuando el flujo que vuelve a las 08:00 pasa por encima del extremo y la hora CIERRA otra vez adentro
del rango, lo que acaba de pasar tiene nombre: se ejecutó el inventario que estaba apoyado en ese
nivel y no quedó nadie dispuesto a sostener el precio afuera. El que rompió está en pérdida con el
nivel en contra, y el que proveyó liquidez contra las paradas quedó con inventario que deshace
volviendo al centro del rango. Esa es la operación: contra el barrido, al medio del rango asiático.

POR QUÉ NO SE ARBITRA: porque la dirección no se sabe de antemano. El nivel es público, pero cuál de
los dos extremos se va a barrer en el día no lo es, y ponerse del otro lado exige aguantar riesgo
direccional durante horas con el stop afuera de la mecha. El que cobra esto no cobra una predicción:
cobra la prima de proveer liquidez a flujo obligado y quedarse con inventario.

LO QUE NO ES

- NO es la familia del turno (F034–F041, F056). Esas calculan el RETORNO de una ventana horaria y lo
  operan a favor o en contra en la apertura de la ventana siguiente: la hora es la señal. Acá la hora
  solo CONSTRUYE UN NIVEL, y el que decide es un hecho de precio que puede caer en cualquiera de las
  catorce horas siguientes, en cualquiera de las dos direcciones, y que en muchos días no cae.
- NO es F047/F053. Ahí el extremo es el de un rango móvil de 36–48 barras y la confluencia es de
  flujo o de funding. Acá el extremo es de calendario, el barrido se exige dentro de la ventana en que
  el mecanismo dice que vuelven los grandes, y el objetivo es el centro de ESE rango.
- NO es compresión → ruptura (S6, muerta): no se pide que el rango sea estrecho para que explote; se
  pide que sea un rango legible para que el barrido sea un hecho identificable, y se opera CONTRA la
  ruptura, no a favor.

RIESGO DECLARADO: si el barrido es informado (dato macro de las 12:30 UTC, por ejemplo), el precio no
vuelve y el colchón de ATR es la única defensa; por eso la calidad Q exige que el cierre vuelva al
tercio opuesto de la vela y que la agresión taker no acompañe la ruptura. Y si el exceso aparece
solo en las horas de 08 a 17 UTC y desaparece después, el mecanismo es el que se declara; si aparece
parejo a cualquier hora, lo que se cobró es reversión genérica y ya está medida en F047.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F068_barrido_asia",
    "seccion": "RANGO",
    "mecanismo": (
        "El nivel no sale de una ventana móvil sino del reloj: el máximo y el mínimo de las "
        "00:00-08:00 UTC del mismo día, que se congelan a una hora conocida, son iguales para todos y "
        "no se mueven más. Es la referencia intradía más publicada del mercado porque la imprime la "
        "sesión con el libro más fino, y es donde se apoyan las órdenes de parada: el que compró la "
        "ruptura deja el stop bajo el mínimo asiático y el que vendió lo deja sobre el máximo. A las "
        "08:00 abre Londres y a las 13:00 Nueva York: vuelven los que mueven tamaño, que son los que "
        "NO estaban cuando se imprimió ese rango. Quién pierde: (1) el que operó la ruptura de un "
        "extremo hecho sin los participantes grandes, con su stop del otro lado del nivel, o sea "
        "adentro y a pocas décimas; (2) las paradas acumuladas justo afuera de los extremos, que son "
        "flujo taker puro y se ejecutan porque el precio las tocó. Cuando el flujo que vuelve pasa por "
        "encima del extremo y la HORA CIERRA otra vez adentro, se ejecutó el inventario apoyado en ese "
        "nivel y no quedó nadie sosteniendo el precio afuera: el que rompió está en pérdida con el "
        "nivel en contra y el que proveyó liquidez contra las paradas deshace inventario volviendo al "
        "centro. No se arbitra porque el nivel es público pero no cuál de los dos extremos se barre: "
        "ponerse del otro lado exige aguantar riesgo direccional durante horas, así que lo que se cobra "
        "no es una predicción sino la prima de proveer liquidez a flujo obligado. No es la familia del "
        "turno (ahí la hora ES la señal, se opera el retorno de la ventana en la apertura de la "
        "siguiente; acá la hora solo construye un nivel y decide un hecho de precio que puede caer en "
        "cualquiera de las 14 horas siguientes, de cualquiera de los dos lados, y muchos días no cae) "
        "ni es F047/F053 (extremo de rango móvil con confluencia de flujo o funding)."
    ),
    "regla": (
        "En 1h (RANGO, los dos lados). Nivel: máximo y mínimo de las barras 00-07 UTC del día, con al "
        "menos 6 de esas 8 barras presentes y ancho entre 0,6 y w_max ATR (un rango legible, ni un "
        "punto ni una tendencia). Gatillo, solo en barras que abren entre las 08 y las 21 UTC y solo "
        "el PRIMER barrido del día: h > máximo asiático con cierre otra vez por debajo (-> corto), o "
        "l < mínimo asiático con cierre otra vez por encima (-> largo). Calidad Q por señal: cierre en "
        "el tercio opuesto de la vela, volumen >= su mediana de 20 (fue un evento de liquidez, no una "
        "deriva), agresión taker que NO acompaña la ruptura (tbuy/vol <= 0,60 en un barrido de techo) y "
        "barrido dentro del núcleo Londres-Nueva York (<= 17 UTC). Con 3-4 de 4, colchón 1,0 ATR; con "
        "2, 1,5 ATR; con menos de q_min no se entra. Stop: AEL = extremo del barrido (esta barra y la "
        "previa, cerradas) + colchón, del lado del barrido. Rechazo si 1R sale de [0,8%, 4,0%]. TP = el "
        "centro del rango asiático, acotado a [1,0R, 2,0R]; vigencia max_b barras (el nivel deja de "
        "importar cuando empieza la sesión asiática siguiente); una variante con trailing."
    ),
    "prediccion": (
        "n entre 400 y 900 en entrenamiento LATERAL sumando las 8 monedas (~0,2 señales por moneda y "
        "día lateral, ~20 operaciones por moneda y año; no usa derivados, así que tiene los 4 años "
        "completos de entrenamiento, y en walk-forward LATERAL hay 221 días x 8 monedas, de sobra para "
        "C1 con holgura, que es justo lo que le falta a F053). E > +0,25% neto por operación, PF >= "
        "1,20, aciertos 50-55% con payoff ~1,5 R (R típico 1,0-2,0%, donde el 0,12% pesa 6-12% de R), "
        "SR/op >= 0,20. La apuesta explícita contra C3: el acierto alto con payoff corto da menos "
        "dispersión por operación que el 45% a 2 R de las anteriores, y el Sharpe POR OPERACIÓN es un "
        "cociente, no una suma — con 55% a 1,2 R el SR/op sale ~0,25 aunque la E por operación sea "
        "parecida. Racha perdedora esperada ~ ln(600)/ln(1/0,48) ~ 9, y hasta ~15 porque las 8 monedas "
        "comparten la misma sesión asiática y el mismo día."
    ),
    "refuta_si": (
        "La mata que el exceso sea igual con el barrido a cualquier hora que dentro de las 08-17 UTC: "
        "ahí no hay retorno de los grandes, hay reversión genérica de rango, ya medida en F047. La mata "
        "que reemplazar el rango asiático por un rango móvil de 8 barras dé lo mismo: eso diría que el "
        "nivel de calendario no es un nivel compartido, solo un extremo cualquiera. La mata que el "
        "exceso no crezca con la Q ni dependa del ancho del rango. La mata que los dos lados tengan "
        "signo opuesto con muestra parecida (sería el sesgo del tramo, no el barrido). Y racha "
        "perdedora muy por encima de 15 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 300,
    "variantes": [
        {"w_max": 3.0, "q_min": 2, "max_b": 12, "k_tr": 0.0},
        {"w_max": 2.0, "q_min": 2, "max_b": 12, "k_tr": 0.0},
        {"w_max": 3.0, "q_min": 3, "max_b": 12, "k_tr": 0.0},
        {"w_max": 3.0, "q_min": 2, "max_b": 18, "k_tr": 1.2},
    ],
}

H_ASIA = 8          # 00:00-08:00 UTC: la sesión que imprime el nivel de referencia
N_ASIA_MIN = 6      # sin casi toda la sesión no hay nivel: huecos del archivo no generan señal
H_INI = 8           # desde las 08 UTC vuelve el que fija el precio (Londres, después Nueva York)
H_FIN = 21          # última hora con gatillo: la entrada es la apertura siguiente y no cruza el día
H_CORE = 17         # Londres + Nueva York: el tramo donde el retorno de los grandes es de verdad
VENT_VOL = 20       # el volumen normal de la moneda para saber si el barrido fue un evento
ANCHO_MIN = 0.6     # menos que esto no es un rango, es un punto
MIN_1R = 0.008      # al 0,8% de riesgo el 0,12% ya pesa 15% de R: el piso del método
MAX_1R = 0.040      # más que esto no es un barrido de una hora
TP_MIN = 1.0        # el objetivo es el centro del rango, no una extensión: payoff corto a propósito
TP_MAX = 2.0


def senales(df, w_max=3.0, q_min=2, max_b=12, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    hora = (df["t"] // 3600000) % 24
    dia = pd.Series((df["t"] // 86400000).to_numpy(), index=df.index)
    asia = hora < H_ASIA

    # el nivel del día: extremos de las barras 00-07, congelados y disponibles desde las 08
    ah = h.where(asia).groupby(dia).transform(lambda s: s.cummax().ffill())
    al = l.where(asia).groupby(dia).transform(lambda s: s.cummin().ffill())
    n_asia = asia.astype(float).groupby(dia).transform(lambda s: s.cumsum())

    ancho = (ah - al) / a
    legible = (n_asia >= N_ASIA_MIN) & (ancho >= ANCHO_MIN) & (ancho <= w_max)
    ventana = legible & (hora >= H_INI) & (hora <= H_FIN)

    # barrido: la hora pasa por encima del extremo y CIERRA otra vez adentro del rango
    arriba = (ventana & (h > ah) & (c < ah)).to_numpy()
    abajo = (ventana & (l < al) & (c > al)).to_numpy()

    pos = ((c - l) / (h - l)).where(h > l, 0.5)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    vmed = vol.rolling(VENT_VOL).median().shift(1)

    hv, lv, cv, av = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), a.to_numpy(float)
    ahv, alv = ah.to_numpy(float), al.to_numpy(float)
    psv, tbv = pos.to_numpy(float), ratio_tb.to_numpy(float)
    vlv, vmv = vol.to_numpy(float), vmed.to_numpy(float)
    hrv, dvv = hora.to_numpy(), dia.to_numpy()
    ultimo_dia = -1
    out = []

    for i in np.flatnonzero(arriba | abajo):
        i = int(i)
        if i == 0 or dvv[i] == ultimo_dia:
            continue                       # solo el PRIMER barrido del día
        if arriba[i] and abajo[i]:
            continue                       # barrió los dos extremos: no dice de qué lado está nadie
        d = -1 if arriba[i] else 1         # se opera CONTRA el barrido
        ci, ai = cv[i], av[i]
        medio = 0.5 * (ahv[i] + alv[i])
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(medio) and ci > 0 and ai > 0):
            continue

        q = 0
        q += 1 if (psv[i] <= 1 / 3 if d < 0 else psv[i] >= 2 / 3) else 0      # el rechazo es profundo
        q += 1 if (np.isfinite(vmv[i]) and vlv[i] >= vmv[i]) else 0           # evento, no deriva
        q += 1 if (tbv[i] <= 0.60 if d < 0 else tbv[i] >= 0.40) else 0        # la agresión no acompaña
        q += 1 if hrv[i] <= H_CORE else 0                                     # núcleo Londres-NY
        if q < q_min:
            continue
        colchon = 1.0 if q >= 3 else 1.5

        # AEL: el extremo del barrido en barras cerradas, y el stop más allá de la mecha (para por toque)
        if d < 0:
            sl = max(hv[i - 1], hv[i]) + colchon * ai
        else:
            sl = min(lv[i - 1], lv[i]) - colchon * ai
        if not np.isfinite(sl):
            continue
        d1r = abs(ci - sl) / ci
        if d1r < MIN_1R:                   # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * MIN_1R)
        if d1r > MAX_1R:
            continue

        dist = d * (medio - ci) / ci
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, dist))
        out.append(Senal(i, d, sl=float(sl), tp=float(ci * (1.0 + d * dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F068"))
        ultimo_dia = dvv[i]
    return out
