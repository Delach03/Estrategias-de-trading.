# -*- coding: utf-8 -*-
"""F072 — El mínimo del día lo hizo el libro de madrugada (1h, COMPRAS, solo largos).

LA CANTIDAD NUEVA: LA HORA A LA QUE SE HIZO EL EXTREMO

Las 16 hipótesis del reloj midieron retornos acumulados POR VENTANA (F034-F043), o volumen contra el
volumen normal de esa misma hora (F062). Ninguna preguntó lo único que el reloj contesta gratis:
**¿a qué hora se hizo el extremo?** Acá la señal es exactamente eso. Se busca el mínimo de las
últimas v_min horas y se mira el reloj de la barra que lo hizo. Si ese mínimo se hizo entre las 00:00
y las 08:00 UTC, se hizo en el libro más fino del día: sin mesas de EE.UU., sin CME, sin la cobertura
de creaciones y rescates de los ETF. Es un dato de una línea y no se parece a ninguna media móvil.

POR QUÉ EL RELOJ DEL EXTREMO ES INFORMACIÓN, Y NO DECORACIÓN

Dos poblaciones distintas producen un mínimo:

1. **Venta con tamaño**, que elige cuándo transaccionar. Quien tiene que vender en serio espera las
   horas con profundidad, porque su costo de impacto es lo único que controla. Un mínimo hecho a las
   15:00 UTC es un mínimo caro de hacer: alguien lo pagó contra un libro grueso.
2. **Flujo obligado**, que NO elige cuándo. Un stop o una liquidación se ejecuta en el instante en
   que el precio toca el nivel, con el libro que haya. Y el libro que hay a las 03:00 UTC es un
   libro de juguete: el mismo tamaño mueve varias veces más precio. Por eso los mínimos baratos —los
   que se hacen con poco dinero— se concentran en la madrugada.

El mínimo de madrugada es entonces, con probabilidad desproporcionada, un precio producido por
alguien que no eligió el momento. Esa es la asimetría que esta hipótesis cobra: no "la madrugada
revierte" (eso es F002 y murió), sino **el extremo hecho en la madrugada es un extremo sin
contraparte real, y el precio vuelve a buscar la referencia cuando vuelve la profundidad.**

QUIÉN PIERDE: el largo liquidado o parado a las 03:00 UTC. Su venta se ejecutó contra un libro que no
podía absorberla, al peor precio del día, y lo recibió un creador de mercado que quedó con inventario
LARGO comprado abajo y sin forma de pasarlo hasta que haya volumen. Ese inventario es una posición
que alguien tiene que cerrar, y cerrarla es vender más arriba: para eso necesita que el precio suba,
y el momento en que puede empujarlo es cuando vuelve la sesión líquida. Los dos lados de la operación
están identificados y el que empuja es el que tiene inventario, no una creencia.

LAS DOS CONDICIONES (familias distintas, y nada más — COMPRAS murió cinco veces por muestra)

- (c) RELOJ: el mínimo de v_min horas se hizo en una barra que abre entre las 00:00 y las 07:00 UTC,
  está ya confirmado (al menos dos barras cerradas después) y la hora de la reconquista abre entre las
  13:00 y las 20:00 UTC, cuando el capital de referencia está en la mesa. Las dos mitades son del
  mismo reloj: cuentan como UNA condición.
- (a) FLUJO: la barra del mínimo tuvo volumen por encima de su mediana de 20 y tbuy/vol <= u_agr, o
  sea que el precio lo hizo bajar VENTA AGRESIVA y no una deriva pasiva. Sin esto, el mínimo de
  madrugada es simplemente un mercado dormido y no hay nadie a quien le hayan sacado nada.

El gatillo es el segundo movimiento, no el primero: no se compra el lavado, se compra la hora que
CIERRA por encima del estante de precio que el lavado rompió (el máximo de las 6 barras previas al
mínimo). Mientras el precio esté debajo de ese estante, el flujo obligado puede seguir.

LO QUE NO ES

- NO es F041/F039 (mesa contra madrugada): aquellas comparan dos retornos ACUMULADOS de 10-20 días y
  operan la contradicción de signo entre dos poblaciones, una señal lenta de posicionamiento. Acá no
  hay acumulación de nada: es un evento de un día, y lo que se mira es la hora de un extremo.
- NO es F002_finde ni "la madrugada revierte": no se opera por horario, se opera porque el extremo lo
  fijó el flujo obligado, y eso se verifica con volumen y agresión en esa barra concreta.
- NO es F001_cascada: F001 reaccionaba a la cascada en curso y llegaba tarde (el 87,8% del flujo
  forzado se completa en 30 minutos). Acá el lavado ya terminó —se exige que el mínimo sea un pivote
  confirmado— y lo que se opera es el inventario que quedó del otro lado, que dura horas.
- NO es F060_desapalanque: ahí el agotamiento se medía con la caída del oi. Acá no se usa ningún
  derivado, lo que deja los 4 años completos de entrenamiento y las 8 monedas desde 2020-01.

RIESGO DECLARADO: en una tendencia bajista de verdad los mínimos también se hacen de madrugada, y la
reconquista del estante es la trampa clásica. Contra eso hay dos defensas, ninguna estadística: el
filtro de sección (solo con BTC ALCISTA a 90 días) y el stop debajo del mínimo del lavado, que es el
único nivel cuya rotura prueba que el flujo no estaba agotado.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F072_minimo_fino",
    "seccion": "COMPRAS",
    "mecanismo": (
        "Cantidad nueva: la HORA A LA QUE SE HIZO EL EXTREMO. Las 16 hipótesis del reloj midieron "
        "retornos acumulados por ventana (F034-F043) o volumen contra el volumen normal de esa misma "
        "hora (F062); ninguna preguntó a qué hora se hizo el mínimo. Dos poblaciones producen un "
        "mínimo: la venta con TAMAÑO, que elige cuándo transaccionar y espera las horas con "
        "profundidad porque su costo de impacto es lo único que controla, y el flujo OBLIGADO, que no "
        "elige: un stop o una liquidación se ejecuta en el instante en que el precio toca el nivel, "
        "con el libro que haya. El libro de las 03:00 UTC es de juguete —sin mesas de EE.UU., sin "
        "CME, sin cobertura de ETF— y el mismo tamaño mueve varias veces más precio, así que los "
        "mínimos BARATOS se concentran en la madrugada. La tesis no es que la madrugada revierta "
        "(eso es F002 y murió) sino que el extremo hecho en la madrugada es un extremo sin "
        "contraparte real. Quién pierde: el largo liquidado o parado a las 03:00, cuya venta se "
        "ejecutó contra un libro que no podía absorberla, al peor precio del día; quien la recibió "
        "quedó con inventario LARGO comprado abajo y sin forma de pasarlo hasta que haya volumen, y "
        "cerrar ese inventario es vender más arriba, para lo cual necesita que el precio suba y el "
        "único momento en que puede empujarlo es cuando vuelve la sesión líquida: el que empuja "
        "tiene inventario, no una creencia. Dos condiciones de familias distintas, porque COMPRAS ya "
        "murió cinco veces por muestra: (c) reloj —el mínimo de v_min horas se hizo en una barra que "
        "abre entre 00 y 07 UTC, ya confirmado como pivote, y la reconquista abre entre 13 y 20 UTC, "
        "con el capital de referencia en la mesa (las dos mitades son el mismo reloj y cuentan como "
        "una)— y (a) flujo —la barra del mínimo tuvo volumen sobre su mediana de 20 y tbuy/vol <= "
        "u_agr, o sea que lo hundió venta AGRESIVA y no una deriva pasiva; sin eso es solo un mercado "
        "dormido y no hay a quién le hayan sacado nada. No es F041/F039, que comparan dos retornos "
        "acumulados de 10-20 días y operan una contradicción lenta de posicionamiento: acá no se "
        "acumula nada, es un evento de un día. No es F001, que reaccionaba a la cascada en curso y "
        "llegaba tarde (87,8% del flujo forzado en 30 minutos): acá el lavado ya terminó y lo que se "
        "opera es el inventario que quedó del otro lado, que dura horas. Y no usa ningún derivado, "
        "así que tiene los 4 años completos y las 8 monedas desde 2020-01."
    ),
    "regla": (
        "En 1h (COMPRAS, solo largos). Candidata: barra alcista que abre entre las 13:00 y las 20:00 "
        "UTC. Sobre las últimas v_min barras cerradas se ubica el mínimo (barra j). Condiciones: (c) "
        "j abre entre las 00:00 y las 07:00 UTC y j <= i-2 (pivote confirmado, nunca mirando "
        "adelante); (a) volumen de j >= su mediana de 20 y tbuy/vol de j <= u_agr (venta agresiva, no "
        "deriva). Reconquista: el cierre de i supera el estante que el lavado rompió (máximo de las 6 "
        "barras previas a j) y no pasaron más de q_rec barras desde j. -> largo en la apertura "
        "siguiente. Calidad Q por señal: la barra del lavado cerró en la mitad superior de su propio "
        "rango (el bid contestó adentro del lavado), tbuy/vol >= 0,55 en la reconquista (se pagó), "
        "volumen de la reconquista >= su mediana de 20 y el mínimo perforó en más de 0,5 ATR el "
        "mínimo de las v_min barras anteriores a j (fue un barrido de un nivel visible, no una nueva "
        "zona). Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,5 ATR; con menos no se entra. Stop: AEL = el "
        "mínimo del lavado - colchón (el motor para por toque y el hecho es una mecha). Rechazo si 1R "
        "sale de [0,7%, 4,5%]. TP = el máximo de las v_min barras previas al lavado (la referencia de "
        "antes del evento), acotado a [1,0R, 2,5R]; vigencia max_b barras; una entrada por lavado; "
        "una variante con trailing."
    ),
    "prediccion": (
        "n entre 250 y 550 en entrenamiento ALCISTA sumando las 8 monedas: el mínimo de 24 h cae en "
        "las 8 horas finas ~1 día de cada 3 por azar, el filtro de flujo se queda con ~40% de esos y "
        "la reconquista en horario de mesa con ~la mitad, o sea ~0,07 señales por moneda y día "
        "alcista x 616 días x 8 monedas. Supera con margen el mínimo de 150 que pidió el operador y, "
        "al no usar derivados, cuenta los 4 años completos; en walk-forward hay 285 días alcistas x 8 "
        "monedas, ~160 operaciones, suficiente para C1. ~12 operaciones por moneda y año. E > +0,40% "
        "neto por operación, PF >= 1,25, aciertos 46-52% con payoff ~1,6 R (R típico 1,2-2,5%, donde "
        "el 0,12% pesa 5-10% de R), SR/op >= 0,20. Exigencia sobre el ingrediente: el exceso sobre el "
        "nulo tiene que CAER si se acepta cualquier hora para el mínimo; si da lo mismo, la hora del "
        "extremo no informa nada y la hipótesis es comprar un barrido cualquiera. Racha perdedora "
        "esperada ~ ln(400)/ln(1/0,51) ~ 9, y hasta ~16 porque las 8 monedas se lavan la misma "
        "madrugada."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de la hora del mínimo (misma medición permitiendo cualquier "
        "hora): ahí no hay asimetría de profundidad, hay un barrido genérico, que es la RUPTURA tras "
        "retroceso del operador y ya dio bruto ~0 R con n=10.231. La mata que el exceso no dependa de "
        "que la reconquista sea en horario de mesa: si reconquistar a las 05:00 rinde igual, el "
        "inventario del creador de mercado no es el que empuja. La mata que el exceso sobre entradas "
        "al azar del mismo lado y régimen sea <= 0 pese a una E positiva: en alcista la E positiva la "
        "da la subida, y ese es el muro donde murieron F046, F050, F055, F057, F060, F063, F066 y "
        "F070. La mata que el SL se coma más del 50% de las salidas: querría decir que el lavado no "
        "estaba agotado. Y racha perdedora muy por encima de 16 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 250,
    "variantes": [
        {"v_min": 24, "u_agr": 0.45, "q_rec": 18, "max_b": 48, "k_tr": 0.0},
        {"v_min": 36, "u_agr": 0.45, "q_rec": 18, "max_b": 48, "k_tr": 0.0},
        {"v_min": 24, "u_agr": 0.40, "q_rec": 12, "max_b": 48, "k_tr": 0.0},
        {"v_min": 24, "u_agr": 0.45, "q_rec": 18, "max_b": 72, "k_tr": 1.5},
    ],
}

H_FIN_INI, H_FIN_FIN = 0, 7      # el libro fino: sin mesas de EE.UU., sin CME, sin cobertura de ETF
H_MESA_INI, H_MESA_FIN = 13, 20  # el capital de referencia operando: profundidad de verdad
VENT_VOL = 20                    # el volumen normal de la moneda, nunca un umbral absoluto
V_EST = 6                        # el estante de precio que el lavado rompió
MIN_1R = 0.007                   # menos riesgo que esto y el 0,12% pesa más del 17% de R
MAX_1R = 0.045                   # más que esto no es un lavado, es otra estructura
TP_MIN = 1.0
TP_MAX = 2.5


def senales(df, v_min=24, u_agr=0.45, q_rec=18, max_b=48, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    hora = (df["t"] // 3600000) % 24
    vmed = vol.rolling(VENT_VOL).median().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    # la reconquista: hora alcista con el capital de referencia en la mesa
    cand = (c > o) & (hora >= H_MESA_INI) & (hora <= H_MESA_FIN)

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, vlv, vmv = a.to_numpy(float), vol.to_numpy(float), vmed.to_numpy(float)
    tbv, hrv = ratio_tb.to_numpy(float), hora.to_numpy()
    ult_j = -1
    out = []

    for i in np.flatnonzero(cand.to_numpy()):
        i = int(i)
        if i < v_min * 2 + V_EST:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue

        # el mínimo de las últimas v_min horas y, sobre todo, LA HORA a la que se hizo
        ini = i - v_min + 1
        j = ini + int(np.argmin(lv[ini:i + 1]))
        if j > i - 2:
            continue                         # todavía no es un pivote confirmado
        if j == ult_j:
            continue                         # una sola entrada por lavado
        if not (H_FIN_INI <= hrv[j] <= H_FIN_FIN):
            continue                         # (c) el extremo no lo hizo el libro fino
        if i - j > q_rec:
            continue                         # tan tarde ya no es una reconquista

        # (a) lo hundió venta AGRESIVA con gente adentro, no una deriva de mercado dormido
        if not (np.isfinite(vmv[j]) and vlv[j] >= vmv[j] and tbv[j] <= u_agr):
            continue

        estante = hv[max(j - V_EST, 0):j].max()   # el precio que el lavado rompió
        if not (np.isfinite(estante) and ci > estante):
            continue
        techo = hv[max(j - v_min, 0):j].max()     # la referencia de antes del evento
        if not (np.isfinite(techo) and techo > ci):
            continue                              # sin recorrido por delante no se paga el 0,12%

        rango_j = hv[j] - lv[j]
        piso_ant = lv[max(j - v_min, 0):j].min()
        q_cal = 0
        q_cal += 1 if (cv[j] - lv[j]) >= 0.5 * rango_j else 0            # el bid contestó adentro
        q_cal += 1 if tbv[i] >= 0.55 else 0                              # la reconquista se pagó
        q_cal += 1 if (np.isfinite(vmv[i]) and vlv[i] >= vmv[i]) else 0  # con gente, no solo
        q_cal += 1 if (np.isfinite(piso_ant) and lv[j] <= piso_ant - 0.5 * ai) else 0
        if q_cal <= 1:
            continue
        colchon = 1.0 if q_cal >= 3 else 1.5

        sl = lv[j] - colchon * ai            # el motor para por toque: el stop va más allá del barrido
        if not np.isfinite(sl):
            continue
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:                     # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R or d1r <= 0:
            continue

        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, (techo - ci) / ci))
        out.append(Senal(i, 1, sl=float(sl), tp=float(ci * (1.0 + dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F072"))
        ult_j = j
    return out
