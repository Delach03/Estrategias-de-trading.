# -*- coding: utf-8 -*-
"""F050 — El pin tiene fecha de vencimiento: comprar la liberación del rango de la semana de expiración.

SECCIÓN COMPRAS (solo largos, BTC alcista a 90 días). El banco aplica el régimen y el lado.

QUÉ ES NUEVO: UN FLUJO CON TIMESTAMP QUE NADIE USÓ

El Manual de construcción (paso 7) lista tres relojes codificables con el timestamp: funding
(00/08/16 UTC), fin de semana y **vencimiento de opciones de Deribit los viernes a las 08:00 UTC,
con el último viernes del mes y del trimestre más pesados**. De los tres, el funding se usó en 7
hipótesis, el fin de semana en varias (F002, F039) y el vencimiento en NINGUNA. Es el único
ingrediente de la familia (c) sin estrenar, y la familia (c) es la de mejor hoja de servicios en
este laboratorio: 11 hipótesis, 10 por encima del azar, exceso mediano +1,17%.

EL MECANISMO: NO ES COMPRESIÓN QUE EXPLOTA, ES UN FLUJO QUE SE MUERE A UNA HORA CONOCIDA

Deribit liquida el ~80% del interés abierto de opciones de cripto y lo liquida a las 08:00 UTC
contra un índice promediado. En los días previos al vencimiento, el gamma de las opciones cortas
está concentrado en los strikes redondos más cercanos al spot, y el que las tiene en libro cubre
delta CONTRA el movimiento: vende lo que sube y compra lo que baja, no porque opine sino porque su
libro se lo exige. Mientras ese flujo es el marginal, el precio queda amarrado a la zona de los
strikes (pinning: Ni, Pearson y Poteshman, 2005, documentan el fenómeno en acciones justo antes de
la expiración) y el rango de la semana de vencimiento NO lo dibuja la oferta y la demanda del
activo: lo dibuja una cobertura.

A las 08:00 UTC del viernes ese interés abierto deja de existir. La cobertura que sostenía el techo
no se "debilita": se apaga, en un instante publicado y conocido. Y el nivel que ese flujo defendió
sigue en la pantalla de todo el mundo.

De ahí sale la operación: el primer cierre de 1h por encima del techo de la ventana de pre-expiración,
DESPUÉS de la liquidación, es la ruptura de un nivel que lo fabricó un flujo que ya no está. No es un
rango cualquiera: es un rango con causa identificada y con fecha de caducidad.

ESTO NO ES S6 NI F046, Y LA DIFERENCIA ES EL PUNTO

S6 murió pidiéndole a la compresión que explote, y este laboratorio midió el signo contrario: lo
quieto sigue quieto. F046 cobró eso aceptándolo (comprar el retroceso quieto PARA que siga quieto).
Acá no se le pide nada a la compresión: se identifica POR QUÉ el rango se mantuvo estrecho (una
cobertura) y se opera el momento en que esa razón se extingue por calendario. La contracción no es
el pronóstico, es el rastro que deja el flujo que vamos a cobrar cuando desaparezca. Si el rango de
la ventana de pre-expiración es ANCHO, el pin no estaba, no hay nada que liberar y no se opera.

QUIÉN PIERDE DEL OTRO LADO

1. El que vendió ese techo porque aguantó tres veces en la semana. Aguantó por una razón que venció
   el viernes a las 08:00 y él no la tiene en su gráfico: vendió un nivel cuyo defensor se retiró.
   Sus stops están apilados justo encima, y son compras a mercado.
2. El que cubrió delta contra la tendencia toda la semana y ahora recompra: al expirar las opciones,
   el delta corto que las compensaba se cierra en la dirección en que la deriva venía empujando. Es
   flujo mecánico, fechado y obligatorio, igual que el rebalanceo de F035 pero con hora publicada.

Por qué no se arbitra: exige comprar una ruptura en el día de la semana que todo el mundo asocia a
"ya pasó el evento, no hay nada", y exige no haber operado la semana entera (el pin se cobra
esperándolo, no peleándolo). Y el que sí conoce el flujo de opciones lo opera en opciones, no
comprando el perpetuo con stop estructural.

CONDICIONES (dos familias, ninguna repetida)

(c) calendario: la barra de 1h que abre a las 08:00 UTC de un viernes (la que contiene la
    liquidación de Deribit). Variante: solo el último viernes del mes, que es el vencimiento pesado.
    La ventana de vigencia del mecanismo son las w barras siguientes: la cobertura se apagó, la
    siguiente se empieza a construir con el ciclo que viene.
(a) precio y flujo agresor: el estado del pin (rango de las VENT_PRE horas previas a la liquidación
    no mayor que q veces lo normal de la moneda, y la deriva viva: cierre sobre la media de 20 días)
    y el gatillo tras cierre, que es el primer cierre por encima del techo de esa ventana con cuerpo
    en la mitad alta, volumen y tbuy a favor. Todo esto es UNA condición: define el estado y su
    disparo, no es confluencia.

No se agrega apalancamiento (oi, funding, largos_*): costaría la mitad del entrenamiento y el
mecanismo no dice nada sobre quién está cargado, dice quién se fue.

EL AGUJERO HONESTO: LAS OPCIONES VIVEN EN BTC Y ETH

Deribit lista opciones de BTC y ETH; de XRP, LTC, BCH, BNB, ADA y LINK no hay mercado de opciones
relevante en 2020-2025. El reclamo para las otras seis es de BETA: si la deriva de BTC está amarrada
por cobertura y se libera a una hora conocida, el complejo entero —que cotiza contra BTC— se libera
con ella, y cada moneda se mide contra SU PROPIO techo de pre-expiración. Es el eslabón débil de la
hipótesis y está escrito en `refuta_si`: si el exceso vive solo en BTC y ETH, C9 la mata y la
respuesta es correcta, porque entonces el mecanismo no se propaga.

STOP, CALIDAD Y SALIDA

AEL = el piso ya confirmado más cercano dentro del evento (el mínimo del tramo liquidación→gatillo si
tiene al menos K_CONF barras cerradas que no lo perforaron; si la ruptura salió directo de un mínimo
fresco no hay ancla confirmada ahí y el stop se va al piso del rango del pin, que es el nivel que
invalida la liberación). Colchón por señal según su Q (desplazamiento, volumen, cierre, tbuy/vol y si
rompió de verdad o raspó el nivel): 1 ATR con Q limpia, 1,5 ATR con Q pobre, sin entrada con Q mala.

Objetivo: movimiento medido del rango que fabricó la cobertura (techo + ancho del pin), que es el
único objetivo que el mecanismo autoriza: lo que estaba comprimido se expande por el tamaño de lo que
lo comprimía. Trailing de 1 R (= entrada→AEL) para cobrar cuando la liberación se agota antes.
`max_barras` = 168 (una semana): la vigencia del mecanismo termina cuando el ciclo de cobertura
siguiente ya está armado, no es un límite arbitrario de duración.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F050_vencimiento",
    "seccion": "COMPRAS",
    "mecanismo": "El Manual lista tres relojes codificables (funding, fin de semana, vencimiento de "
                 "opciones de Deribit los viernes 08:00 UTC) y el vencimiento es el único sin estrenar, "
                 "en la familia de mejor hoja de servicios acá (calendario: 10 de 11 por encima del "
                 "azar). Deribit liquida el ~80% del interés abierto de opciones de cripto a las 08:00 "
                 "UTC contra un índice promediado. En los días previos, el que tiene las opciones en "
                 "libro cubre delta CONTRA el movimiento (vende lo que sube, compra lo que baja) porque "
                 "su libro se lo exige, y mientras ese flujo es el marginal el precio queda amarrado a "
                 "la zona de strikes: pinning, documentado en acciones por Ni, Pearson y Poteshman "
                 "(2005). El rango de la semana de vencimiento no lo dibuja la oferta y demanda del "
                 "activo, lo dibuja una cobertura. A las 08:00 UTC ese interés abierto deja de existir: "
                 "la cobertura no se debilita, se apaga en un instante publicado, y el nivel que "
                 "defendió sigue en la pantalla de todos. Pierden dos: (1) el que vendió ese techo "
                 "porque aguantó tres veces en la semana, sin saber que aguantaba por una razón que "
                 "venció el viernes, con sus stops apilados justo encima convertidos en compras a "
                 "mercado; (2) el que cubrió delta contra la tendencia toda la semana y al expirar "
                 "recompra el delta corto en la dirección en que la deriva venía empujando: flujo "
                 "mecánico, fechado y obligatorio, como el rebalanceo de F035 pero con hora publicada. "
                 "NO es S6 ni F046: a la compresión no se le pide que explote (eso se midió y es falso, "
                 "lo quieto sigue quieto); se identifica POR QUÉ el rango se mantuvo estrecho y se opera "
                 "el momento en que esa razón se extingue por calendario. Si el rango previo es ancho, "
                 "el pin no estaba y no se opera. No se arbitra porque exige comprar una ruptura el día "
                 "que todos consideran que el evento ya pasó, y el que conoce el flujo de opciones lo "
                 "opera en opciones.",
    "regla": "En 1h, solo largos. Evento: la barra que abre a las 08:00 UTC de un viernes (contiene la "
             "liquidación de Deribit; variante solo_mes = último viernes del mes). Estado del pin en esa "
             "barra: (max h - min l) de las 72 barras previas / cierre <= q x su mediana de 480 barras, y "
             "deriva viva (cierre > media de 480). Gatillo tras cierre, en las w barras siguientes: el "
             "PRIMER cierre por encima del techo de esas 72 barras; se evalúa solo ese cruce y si no "
             "califica el evento se descarta. Q de la señal por desplazamiento (rango >= 1 ATR), volumen "
             "(>= 1,3 x mediana de 120), cierre en el 60% alto, tbuy/vol >= 0,55 y que el cierre supere el "
             "nivel por >= 0,15 ATR: colchón 1 ATR con Q >= 3 puntos, 1,5 ATR con 2, sin entrada con <= 1. "
             "Stop = piso confirmado del tramo liquidación->gatillo (o piso del rango del pin si el mínimo "
             "es más fresco que 2 barras) menos el colchón; se descarta con R fuera de [0,8; 4,5] ATR o R < "
             "0,8% del precio. Objetivo: techo + ancho del rango del pin (movimiento medido), exigiendo >= "
             "1,3 R. Trailing tr x R. max_barras 168 (hasta el ciclo de cobertura siguiente).",
    "prediccion": "~52 eventos por moneda y año, de los que pasan el régimen alcista (45% del "
                  "entrenamiento) y el estado de pin y gatillo ~1 de 10: 5 operaciones por moneda y año, "
                  "n entre 120 y 260 en entrenamiento y 60 y 130 en walk-forward sumando las 8 monedas. "
                  "Acierto 38-45% con payoff 2,0-2,6 R (el objetivo es un movimiento medido, no un "
                  "trailing de cola larga). E > +0,35% neto por operación en LOS DOS tramos, PF >= 1,20, "
                  "SR/op >= 0,25 en entrenamiento y >= 0,35 en walk-forward. Exceso sobre entradas al azar "
                  "del MISMO lado en el MISMO régimen y de igual duración > +0,30% con p < 0,05 y en >= 6 "
                  "de 8 monedas, con BTC y ETH entre las mejores (ahí están las opciones). Racha perdedora "
                  "esperada ~ ln(180)/ln(1/0,60) ~ 10, y hasta ~16 porque las 8 monedas comparten el mismo "
                  "calendario y la misma deriva: todas las señales de un evento nacen la misma hora.",
    "refuta_si": "La mata que el exceso viva solo en BTC y ETH: si las seis monedas sin mercado de "
                 "opciones no lo muestran, el mecanismo no se propaga por beta y lo que quedaría es un "
                 "hallazgo de dos monedas que C9 descarta con razón. La mata que rinda igual o mejor "
                 "tomando como evento un día y hora CUALQUIERA que no sea viernes 08:00 UTC: entonces no "
                 "es el vencimiento, es una ruptura de rango de 3 días y eso ya murió dos veces (S1, S6). "
                 "La mata que el estado de pin no aporte: si con q = 1,4 (rango previo ANCHO) rinde lo "
                 "mismo, no hay cobertura identificada y la causa es inventada. La mata que la variante "
                 "solo_mes (vencimiento pesado) rinda claramente PEOR que todos los viernes, porque el "
                 "mecanismo predice lo contrario: a más interés abierto que se apaga, más liberación. Y la "
                 "mata una racha perdedora muy por encima de 16 con R medio negativo.",
    "tf": "1h",
    "calentamiento": 800,
    "variantes": [
        {"q": 1.00, "w": 48, "solo_mes": 0, "tr": 1.0},
        {"q": 0.85, "w": 48, "solo_mes": 0, "tr": 1.0},
        {"q": 1.00, "w": 24, "solo_mes": 0, "tr": 1.0},
        {"q": 1.00, "w": 48, "solo_mes": 0, "tr": 0.0},
    ],
}

HORA_LIQ = 8          # 08:00 UTC: la barra que abre ahí contiene la liquidación de Deribit
VENT_PRE = 72         # 3 días: donde se concentra el gamma corto que amarra el precio
NORMAL = 480          # 20 días: "lo normal de la moneda" para decidir si hubo pin
SMA_LARGA = 480       # la deriva que la cobertura venía suprimiendo
MED_VOL = 120         # 5 días: volumen normal de la moneda
K_CONF = 2            # un piso existe recién con K_CONF barras cerradas que no lo perforaron
RR_MIN = 1.3          # sin esto el movimiento medido no paga el riesgo
R_MIN, R_MAX = 0.8, 4.5      # en ATR: fuera de ahí el stop no es estructural
MIN_R_PCT = 0.008     # 0,12% de ida y vuelta <= 15% de R
MAX_B = 168           # una semana: hasta que el ciclo de cobertura siguiente está armado


def senales(df, q=1.0, w=48, solo_mes=0, tr=1.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Lo de la barra i solo mira barras <= i."""
    h, l, c, vol = df["h"], df["l"], df["c"], df["vol"]
    a = atr(df)

    # --- familia (c): el instante publicado en que el interés abierto de opciones deja de existir
    ts = pd.to_datetime(df["t"], unit="ms", utc=True)
    viernes = ts.dt.dayofweek == 4
    if solo_mes:
        viernes = viernes & (ts.dt.day + 7 > ts.dt.days_in_month)   # último viernes del mes
    liquida = (viernes & (ts.dt.hour == HORA_LIQ)).to_numpy()

    # --- el rastro del pin: el rango que dibujó la cobertura, contra lo normal de ESTA moneda
    techo = h.rolling(VENT_PRE).max()
    piso = l.rolling(VENT_PRE).min()
    ancho_rel = (techo - piso) / c
    pin = (ancho_rel <= q * ancho_rel.rolling(NORMAL).median()).to_numpy()
    deriva = (c > c.rolling(SMA_LARGA).mean()).to_numpy()

    evento = liquida & pin & deriva

    tv, pv = techo.to_numpy(float), piso.to_numpy(float)
    cv, hv, lv = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float)
    av, vv = a.to_numpy(float), vol.to_numpy(float)
    mvv = vol.rolling(MED_VOL).median().to_numpy(float)
    rtb = (df["tbuy"] / vol).where(vol > 0).to_numpy(float)
    n = len(cv)

    out = []
    for e in np.flatnonzero(evento):
        e = int(e)
        nivel, suelo = tv[e], pv[e]
        if not (np.isfinite(nivel) and np.isfinite(suelo) and suelo > 0):
            continue
        ancho = nivel - suelo

        for i in range(e + 1, min(e + 1 + int(w), n)):
            if not (cv[i] > nivel and cv[i - 1] <= nivel):
                continue                      # todavía no se liberó nada
            # se evalúa SOLO el primer cruce del evento: si no califica, no se busca otro
            rango = hv[i] - lv[i]
            if not (np.isfinite(av[i]) and av[i] > 0 and np.isfinite(mvv[i]) and mvv[i] > 0 and rango > 0):
                break

            # calidad Q de ESTA señal: elige el colchón o descarta la entrada
            pts = 0
            pts += rango >= 1.0 * av[i]                        # desplazamiento
            pts += vv[i] >= 1.3 * mvv[i]                       # el que entra paga por entrar
            pts += (cv[i] - lv[i]) >= 0.6 * rango              # dónde cerró
            pts += np.isfinite(rtb[i]) and rtb[i] >= 0.55      # agresión compradora
            pts += (cv[i] - nivel) >= 0.15 * av[i]             # rompió de verdad, no raspó el nivel
            if pts <= 1:
                break
            colchon = 1.0 if pts >= 3 else 1.5

            # AEL: el piso ya confirmado más cercano; si el mínimo es fresco, el piso del pin
            p = e + int(np.argmin(lv[e:i + 1]))
            ael = lv[p] if i - p >= K_CONF else min(suelo, lv[p])

            sl = ael - colchon * av[i]
            riesgo = cv[i] - sl
            if riesgo <= 0 or not (R_MIN * av[i] <= riesgo <= R_MAX * av[i]):
                break
            if riesgo < MIN_R_PCT * cv[i]:
                break                         # el peaje se comería más del 15% de R
            tp = nivel + ancho                # lo comprimido se expande por el tamaño de lo que lo comprimía
            if tp - cv[i] < RR_MIN * riesgo:
                break
            out.append(Senal(i, 1, sl=float(sl), tp=float(tp),
                             trail=float(tr * riesgo) if tr > 0 else None,
                             max_barras=MAX_B, tag="F050"))
            break
    return out
