# -*- coding: utf-8 -*-
"""F054 — El que sangra no se va cuando rompe el precio: se va cuando le debitan y cuando puede.

(1h, VENTAS, solo cortos. Dos condiciones: apalancamiento + reloj.)

DE DÓNDE SALE

F049_renta_ventas es la mejor de la familia del alquiler en entrenamiento: n=414, E=+0,334%,
PF=1,24, SR/op +0,088, p_nulo 0,04, 6/8 monedas sobre el nulo, y falla SOLO C3 (Deflated Sharpe).
O sea: la cohorte está bien identificada —el comprador de pisos de un mercado bajista que lleva
w_h horas pagando cupón sin que el precio avance— y lo que falta es calidad por operación.

El diagnóstico dice dónde se pierde esa calidad, y no es en la cohorte: es en el GATILLO. F049
entraba con el quiebre del mínimo de 4 horas y agresión vendedora, es decir persiguiendo el primer
movimiento, con el stop colgado de un máximo que el quiebre ya dejó lejos. Sus salidas: TRAIL n=160
E=-1,572% y SL n=55 E=-4,217% contra TIEMPO n=138 E=+1,700% y TP n=61 E=+6,345%. Las operaciones que
le ganan plata son las que aguantan; las que la pierden son las que entraron tarde y las frenó el
ratchet. El quiebre de precio no es el momento en que el atrapado sale: es el momento en que YA
salió.

EL MOMENTO QUE SÍ PIDE EL MECANISMO (familia tiempo, no familia precio)

Si la tesis es un costo de inventario, el momento lo fija la caja, no el gráfico. Y la caja tiene
horario publicado: el funding se liquida a las 00, 08 y 16 UTC y se cobra sobre el nominal abierto
en ese instante. Ahí al largo le DEBITAN: no es una lectura de sentimiento, es un asiento. Un
apalancado al que le drenaron el margen tiene dos problemas a la vez y los resuelve en el mismo
acto: necesita que le debiten para enterarse del tamaño del agujero, y necesita profundidad para
salir sin empeorarlo.

De los tres sellos, solo uno está seguido de la sesión profunda: el de las 08:00 UTC. Después de él
abre el libro europeo y a las 13:00-14:00 llega el efectivo de EE.UU., el CME y la cobertura de los
ETF (la ventana que F041 ubicó). A las 00:00 el que quiere salir tiene enfrente el libro más fino
del día; a las 16:00 tiene por delante el final de la sesión. Entonces: se decide en la barra que
ABRE a las 08:00 —el sello ya está debitado adentro de esa barra, y la barra está cerrada— y se
entra en la apertura de las 09:00, con la sesión en marcha y la posición del lado de la salida.

ESTO NO ES F043. F043 operaba la discontinuidad en sí (el que esquiva el cupón y el que se amontona
para cobrarlo), con vigencia de 8 horas, en CUALQUIER dirección y sin una sola condición sobre quién
estaba cargado: E=-0,030% en 399 operaciones. Acá el sello no es la ventaja: es el RELOJ
de la salida de una cohorte ya identificada por la condición (b), la dirección la fija la sección, y
el movimiento se deja correr.

QUIÉN PIERDE: el comprador de pisos de un mercado bajista que lleva días pagando alquiler sin
avance. No decide con un gráfico: decide cuando le debitan y cuando hay con quién. Del otro lado
está el que cobra ese funding; pero cobrarlo delta-neutral no mueve el precio, así que la salida
forzada queda sin comprador natural y la paga el que esté corto direccional. Por eso no se arbitra:
exige riesgo direccional en bajista, que es exactamente lo que el carry no quiere tomar.

STOP Y SALIDA: el stop va detrás del último pivote de 3 barras YA CONFIRMADO (existe recién 3 barras
después), nunca más cerca que el máximo de las últimas 4 barras, y con colchón de 1 o 1,5 ATR según
si el rebote viene en expansión. Si el rebote se estiró tanto que 1R > 6%, no hay ancla pagable y no
se entra: esa es la calidad Q de esta hipótesis, porque acá la señal no la da una vela. Objetivo en
el mínimo de 72 h acotado a [1,8R, 4,0R]; la variante que se juzga va SIN trailing, que es lo que el
diagnóstico de F049 pide a gritos.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F054_renta_apertura",
    "seccion": "VENTAS",
    "deriva_de": "F049_renta_ventas",
    "mecanismo": (
        "F049 identificó bien la cohorte (comprador de pisos en bajista que lleva w_h horas pagando "
        "cupón sin avance: n=414 E=+0,334% SR/op +0,088 p_nulo 0,04 6/8, falla solo C3) y mal el "
        "momento: entraba con el quiebre del mínimo de 4 h, persiguiendo el primer movimiento, y sus "
        "salidas lo muestran (TRAIL n=160 E=-1,572% y SL n=55 E=-4,217% contra TIEMPO +1,700% y TP "
        "+6,345%). El quiebre de precio no es cuando el atrapado sale: es cuando ya salió. Si la "
        "tesis es un costo de inventario, el momento lo fija la caja: el funding se liquida a las "
        "00, 08 y 16 UTC sobre el nominal abierto en ese instante, y ahí al largo le DEBITAN —un "
        "asiento, no un sentimiento—. El apalancado con el margen drenado necesita el débito para "
        "medir el agujero y profundidad para salir sin empeorarlo, y de los tres sellos solo el de "
        "las 08:00 UTC está seguido por la sesión profunda (libro europeo y, a las 13:00-14:00, "
        "efectivo de EE.UU., CME y cobertura de ETF, la ventana de F041): a las 00:00 enfrente está "
        "el libro más fino del día y a las 16:00 el final de la sesión. No es F043, que operaba la "
        "discontinuidad en sí, en cualquier dirección, con vigencia de 8 h y sin ninguna condición "
        "sobre quién estaba cargado (E=-0,030%): acá el sello es el RELOJ de la salida de una cohorte "
        "ya identificada y el movimiento se deja correr. Del otro lado está el que cobra el funding, "
        "pero cobrarlo delta-neutral no mueve el precio: la salida forzada se la queda el corto "
        "direccional, y por eso no se arbitra."
    ),
    "regla": (
        "En 1h (VENTAS, solo cortos). (b) Sangría del largo: media(funding, w_h)*(w_h/8) - "
        "0,25*retorno(w_h) >= su cuantil q de 336 h, con alquiler medio positivo (los largos pagan "
        "de verdad). (c) La barra que ABRE a las h0=08:00 UTC, con el sello ya debitado adentro: "
        "se entra en la apertura de las 09:00, dentro de la sesión profunda. Stop: último pivote de "
        "3 barras confirmado (o el máximo de las últimas 4 si es más alto) + 1,0 ATR, o 1,5 ATR si "
        "alguna de las 6 barras previas superó 1,4 ATR. Rechazo si 1R sale de [0,6%, 6,0%]: un "
        "rebote estirado no deja ancla pagable. TP en el mínimo de 72 h acotado a [1,8R, 4,0R]; "
        "vigencia max_b barras; sin trailing en la variante que se juzga."
    ),
    "prediccion": (
        "Una decisión por moneda y día: n entre 250 y 500 en entrenamiento BAJISTA (334 días x 8 "
        "monedas, el cuantil deja ~40% y el rechazo por R otro recorte) y entre 80 y 150 en "
        "walk-forward, donde hay solo 42 días bajistas — es el límite conocido de un especialista "
        "bajista y la razón de elegir un gatillo diario y no uno de precio. E > +0,50% neto por "
        "operación en los dos tramos (contra +0,334% de F049), PF >= 1,30, acierto 45-50% con "
        "payoff ~1,8 R (R típico 2-3%, el 0,12% pesa ~5% de R), SR/op >= 0,20 y exceso sobre cortos "
        "al azar del mismo régimen en >= 6 de 8 monedas. SL por debajo del 30% de las salidas. "
        "Racha perdedora esperada ~ ln(350)/ln(1/0,53) ~ 9, y hasta ~17 porque las 8 monedas "
        "comparten el sello y el mismo reloj."
    ),
    "refuta_si": (
        "La mata la variante h0=0: si entrar en el sello de las 00:00 UTC —mismo débito, libro "
        "fino, sin sesión por delante— rinde lo mismo que a las 08:00, entonces la mitad del "
        "argumento (hace falta profundidad para que la salida forzada se ejecute) es falsa y lo que "
        "se cobra es deriva bajista genérica, que ya la cobra el nulo. La mata que E no supere a "
        "F049: si el gatillo de reloj no mejora al gatillo de quiebre, lo que F049 cobraba no era "
        "la salida del que paga alquiler. La mata que el reparto de salidas no se corra hacia "
        "TIEMPO y TP. Y racha perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 560,
    "variantes": [
        {"w_h": 60, "q": 0.60, "h0": 8, "max_b": 36, "k_tr": 0.0},
        {"w_h": 60, "q": 0.75, "h0": 8, "max_b": 36, "k_tr": 0.0},
        {"w_h": 48, "q": 0.60, "h0": 8, "max_b": 60, "k_tr": 0.0},
        {"w_h": 60, "q": 0.60, "h0": 0, "max_b": 36, "k_tr": 0.0},
    ],
}

VENT_PCT = 336      # 14 días: la sangría NORMAL del largo en esta moneda
KP = 3              # pivote de 3 barras a cada lado: se confirma recién 3 barras después
VENT_EXP = 6        # las 6 horas del rebote: ¿viene en expansión?
VENT_TP = 72        # 3 días: el piso al que vuelve si la cohorte se descarga
MIN_1R = 0.006
MAX_1R = 0.060
TP_MIN = 1.8
TP_MAX = 4.0


def senales(df, w_h=60, q=0.60, h0=8, max_b=36, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c = df["h"], df["l"], df["c"]
    a = atr(df, 14)
    hora = pd.to_datetime(df["t"], unit="ms", utc=True).dt.hour

    # (b) el largo lleva w_h horas pagando alquiler sin que el precio se lo devuelva
    renta = df["funding"].rolling(w_h, min_periods=w_h // 2).mean() * (w_h / 8.0)
    sangra = renta - 0.25 * (c / c.shift(w_h) - 1.0)
    alto = sangra.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q).shift(1)

    # (c) la barra que abre en el sello: el débito ya ocurrió adentro y la barra está cerrada
    cond = (hora == h0) & (renta > 0) & (sangra >= alto)

    # AEL: último máximo pivote YA CONFIRMADO; nunca más cerca que lo que hizo el precio desde él
    pico = h.where(h >= h.rolling(2 * KP + 1, center=True).max())
    ael = np.fmax(pico.shift(KP).ffill().to_numpy(float),
                  h.rolling(KP + 1).max().to_numpy(float))
    expan = (h - l).rolling(VENT_EXP).max().to_numpy(float)
    piso = l.rolling(VENT_TP).min().shift(1).to_numpy(float)
    cv, av = c.to_numpy(float), a.to_numpy(float)

    out = []
    for i in np.flatnonzero(cond.to_numpy()):
        i = int(i)
        ci, ai, aeli = cv[i], av[i], ael[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(aeli) and ci > 0 and ai > 0):
            continue
        sl = aeli + (1.5 if expan[i] > 1.4 * ai else 1.0) * ai
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:                      # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue                          # rebote estirado: no hay ancla pagable, no se entra
        objetivo = (ci - piso[i]) / ci if np.isfinite(piso[i]) else TP_MIN * d1r
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, objetivo))
        out.append(Senal(i, -1, sl=float(sl), tp=float(ci * (1.0 - dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F054"))
    return out
