# -*- coding: utf-8 -*-
"""F069 — El punto de equilibrio del que viene pagando: la oferta tiene dirección y precio (1h, RANGO).

LA CANTIDAD NUEVA: EL PRECIO AL QUE LA COHORTE QUEDA EN CERO

Ninguna de las 67 hipótesis anteriores calculó un precio ponderado por volumen. Las que buscaron
"dónde está parada la gente" usaron el interés abierto como stock contra niveles (F044_censo, E
-0,136%, p_nulo 0,51) o el precio de una ventana horaria (familia del turno). Acá se calcula una sola
cosa, con dos datos que ya están en el df:

    equilibrio = VWAP(w_h) x (1 + alquiler acumulado de w_h horas)

El VWAP de las últimas w_h horas es la mejor aproximación disponible al precio medio al que se
ejecutó la cohorte que hoy está abierta; el alquiler acumulado —media del funding de la ventana por
la cantidad de períodos de 8 horas que entran en ella— es lo que esa cohorte larga ya transfirió al
otro lado por seguir ahí. La suma de las dos cosas es un PRECIO, no un indicador: el precio al que el
largo de los últimos días recupera su plata, cupón incluido. Por debajo de él, toda la cohorte está en
pérdida; al tocarlo, queda en cero.

QUIÉN PIERDE Y POR QUÉ VENDE AHÍ Y NO EN OTRO LADO

El efecto disposición (Odean 1998, en `_conocimiento/Conductual Disposition Effect Odean Momentum
Lecture.md`) dice qué hace esa cohorte: realizar ganancias rápido y aguantar pérdidas. Eso predice una
cosa concreta y falsable: la oferta no está repartida, está APILADA en el punto de equilibrio. El que
lleva tres días bajo el agua en un mercado lateral no vende en el mínimo —aguanta— y no espera una
ganancia —ya se convenció de que salir en cero es un buen final—. Vende cuando el precio vuelve a su
número. Y acá hay una segunda pata que el efecto disposición solo no tiene: esta cohorte además PAGÓ
el cupón cada 8 horas, así que su "cero" se corre hacia arriba con el tiempo y su paciencia tiene un
costo que corre. Es la misma cohorte que F049 y F053 ya midieron como real (F049 corto n=414
E=+0,334% p_nulo 0,04 6/8, F053 n=156 E=+0,510% PF 1,42 7/8, las dos fallan SOLO C3): lo que cambia
es que se la espera en su precio en vez de perseguir un quiebre o un barrido.

Del otro lado está el que compra el rebote hacia el equilibrio: paga contra una cola de órdenes de
venta que están ahí por una razón contable, no por una opinión. No se arbitra porque el nivel solo
existe si uno sabe CUÁNTO pagó la cohorte, y eso exige unir el precio ponderado por volumen con el
funding liquidado; y porque ponerse del otro lado obliga a comprar justo donde la oferta está apilada
y a pagar, uno mismo, el mismo cupón que drenó al que vende.

LO QUE CAMBIA RESPECTO DE F053, Y POR QUÉ LO PIDE EL DIAGNÓSTICO

1. El LUGAR. F053 entra en el techo del rango, donde el atrapado todavía tiene esperanza; acá entra
   en el punto donde se le cumple exactamente lo que estaba esperando. No hace falta que el precio
   llegue al extremo del rango: el 60% de las veces no llega, y esas son las que F053 no opera.
2. El PAGO. F053 apunta a la mitad del rango con el objetivo acotado a [1,3R, 3,0R] y consiguió 51%
   de aciertos con SR/op +0,150. El Sharpe por operación es un cociente: una ventaja parecida cobrada
   con objetivo corto y acierto alto da MENOS dispersión por operación y más SR/op. La oferta apilada
   es local —se agota en unas horas— así que el objetivo corto no es una concesión al estadístico: es
   lo que el mecanismo predice. Acá el objetivo es el origen del tramo que trajo el precio al
   equilibrio, acotado a [1,0R, 1,8R].
3. Solo cortos (el ingrediente con mejor hoja acá: 4 de 5 le ganaron al azar, exceso mediano +0,416%).
   El espejo —cortos pagando funding negativo que recompran en su equilibrio— es otra hipótesis, no
   esta, y ya se midió flojo en F057.

RIESGO DECLARADO: si el mercado deja de ser lateral y el tramo sigue, el equilibrio se pasa de largo
y la cohorte vende más arriba; el filtro de régimen de la sección y el colchón de ATR sobre el máximo
del rechazo son la defensa. Si el exceso aparece igual sin la pata del funding (o sea con el VWAP
pelado), lo que se cobró es reversión a un promedio móvil y eso ya murió en S3.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F069_equilibrio",
    "seccion": "RANGO",
    "deriva_de": "F053_techo_rentado",
    "mecanismo": (
        "Cantidad nueva: un PRECIO, no un indicador. equilibrio = VWAP(w_h) x (1 + alquiler acumulado "
        "de w_h horas). El VWAP de las últimas w_h horas aproxima el precio medio al que se ejecutó la "
        "cohorte hoy abierta; el alquiler acumulado (media del funding de la ventana por los períodos "
        "de 8 h que entran en ella) es lo que el largo ya transfirió al otro lado por seguir ahí. La "
        "suma es el precio al que ese largo recupera su plata, cupón incluido: por debajo toda la "
        "cohorte pierde, al tocarlo queda en cero. Ninguna de las 67 anteriores calculó un precio "
        "ponderado por volumen; F044 usó el interés abierto como stock contra niveles y dio E -0,136% "
        "con p_nulo 0,51. Quién pierde: el efecto disposición (Odean 1998) predice que esa cohorte "
        "realiza ganancias rápido y aguanta pérdidas, o sea que la oferta no está repartida sino "
        "APILADA en el punto de equilibrio: el que lleva días bajo el agua en un lateral no vende en el "
        "mínimo, vende cuando el precio vuelve a su número. Y a diferencia del efecto disposición "
        "puro, esta cohorte pagó cupón cada 8 horas: su cero se corre hacia arriba y su paciencia "
        "cuesta. Es la misma cohorte que F049 (corto n=414 E=+0,334% p_nulo 0,04 6/8) y F053 (n=156 "
        "E=+0,510% PF 1,42 7/8) midieron como real fallando solo C3, pero esperada en su PRECIO en vez "
        "de perseguida en un quiebre o un barrido. No se arbitra porque el nivel solo existe si se sabe "
        "cuánto pagó la cohorte —hay que unir el precio ponderado por volumen con el funding "
        "liquidado— y porque el otro lado obliga a comprar donde la oferta está apilada y a pagar uno "
        "mismo el cupón que drenó al vendedor."
    ),
    "regla": (
        "En 1h (RANGO, solo cortos). (a) Nivel: equilibrio = VWAP de w_h barras (precio típico "
        "ponderado por volumen) x (1 + max(alquiler acumulado, 0)). Se exige que el cierre haya estado "
        "POR DEBAJO del equilibrio en las m_bajo barras previas (hay cohorte bajo el agua) y que la "
        "barra actual lo toque por arriba y cierre otra vez por debajo (apareció la oferta). (b) "
        "Cohorte sangrando: el alquiler acumulado es positivo y está en su cuantil q_f de 336 h (los "
        "largos pagan de verdad, medido contra la propia historia de la moneda). Las dos -> corto en la "
        "apertura siguiente. Calidad Q por señal: cierre en el 40% inferior de la vela, tbuy/vol <= "
        "0,50 (la transferencia en el nivel fue venta taker), volumen >= su mediana de 20 (la cohorte "
        "está descargando de verdad) y tramo de llegada >= 1 ATR desde el mínimo de m_bajo barras (hubo "
        "un bid que empujó hasta ahí y se agotó). Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,5 ATR; con "
        "menos no se entra. Stop: AEL = máximo del rechazo (esta barra y la previa, cerradas) + "
        "colchón. Rechazo si 1R sale de [0,8%, 4,0%]. TP = mínimo de las últimas 12 barras (el origen "
        "del tramo que trajo el precio al equilibrio), acotado a [1,0R, 1,8R]; vigencia max_b; una "
        "variante con trailing."
    ),
    "prediccion": (
        "n entre 250 y 550 en entrenamiento LATERAL sumando las 8 monedas (~0,12 señales por moneda y "
        "día lateral, ~12 operaciones por moneda y año; el funding recorta el entrenamiento a ~2 años "
        "en 7 de las 8, y en walk-forward LATERAL hay 221 días x 8 monedas, ~200 operaciones: pasa C1 "
        "con menos holgura que F068 pero la pasa). E > +0,30% neto por operación, PF >= 1,30, aciertos "
        "55-60% con payoff ~1,2 R (R típico 1,0-2,0%, donde el 0,12% pesa 6-12% de R), SR/op >= 0,22. "
        "La apuesta contra C3 es explícita: F053 cobró +0,510% con 51% de aciertos y objetivo de hasta "
        "3R, y eso da dispersión ~3,4% por operación y SR/op 0,150; la misma ventaja con objetivo de "
        "1,2R y acierto 57% da dispersión ~1,5% y SR/op ~0,25 aunque la E caiga a +0,35%. Racha "
        "perdedora esperada ~ ln(400)/ln(1/0,43) ~ 7, y hasta ~12 porque las 8 monedas comparten el "
        "signo del funding y el mismo lateral."
    ),
    "refuta_si": (
        "La mata que el exceso sea igual con el VWAP pelado, sin la pata del funding: eso sería "
        "reversión a un promedio móvil ponderado, que ya murió en S3, y el nivel no sería un punto de "
        "equilibrio contable. La mata que no dependa de m_bajo (si da lo mismo que la cohorte haya "
        "estado 2 horas o 12 bajo el agua, no hay cohorte: hay un cruce de media). La mata que el "
        "acierto no supere el 52%: el objetivo corto solo paga si el acierto sube, y sin eso el 0,12% "
        "se come la mitad de la ventaja. La mata que los TP cobrados sean pocos y los SL se coman todo "
        "con el colchón ancho: querría decir que en el equilibrio no hay oferta apilada sino "
        "continuación. Y racha perdedora muy por encima de 12 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 600,
    "variantes": [
        {"w_h": 72, "q_f": 0.55, "m_bajo": 6, "max_b": 24, "k_tr": 0.0},
        {"w_h": 48, "q_f": 0.55, "m_bajo": 6, "max_b": 24, "k_tr": 0.0},
        {"w_h": 72, "q_f": 0.70, "m_bajo": 10, "max_b": 24, "k_tr": 0.0},
        {"w_h": 72, "q_f": 0.55, "m_bajo": 6, "max_b": 36, "k_tr": 1.0},
    ],
}

VENT_PCT = 336      # 14 días: el alquiler NORMAL de esta moneda, nunca un umbral absoluto
VENT_VOL = 20       # el volumen normal, para saber si en el nivel hubo transferencia
VENT_TP = 12        # el origen del tramo que trajo el precio hasta el equilibrio
MIN_1R = 0.008      # al 0,8% de riesgo el 0,12% ya pesa 15% de R: el piso del método
MAX_1R = 0.040      # más que esto no es un rechazo en un nivel
TP_MIN = 1.0        # objetivo corto A PROPÓSITO: la oferta apilada es local y el SR/op es un cociente
TP_MAX = 1.8


def senales(df, w_h=72, q_f=0.55, m_bajo=6, max_b=24, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # el precio medio al que se ejecutó la cohorte abierta: precio típico ponderado por volumen
    tipico = (h + l + c) / 3.0
    suma_pv = (tipico * vol).rolling(w_h).sum()
    suma_v = vol.rolling(w_h).sum()
    vwap = (suma_pv / suma_v).where(suma_v > 0)

    # lo que esa cohorte larga ya transfirió al otro lado por seguir ahí
    renta = df["funding"].rolling(w_h, min_periods=w_h // 2).mean() * (w_h / 8.0)
    equilibrio = vwap * (1.0 + renta.clip(lower=0.0))

    # (b) la cohorte paga de verdad, medido contra su propia historia
    alto = renta.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q_f).shift(1)
    cargado = (renta >= alto) & (renta > 0)

    # (a) había cohorte bajo el agua y la barra toca el equilibrio y vuelve a cerrar debajo
    sumergido = (c < equilibrio).astype(float).rolling(m_bajo).min().shift(1) > 0
    toque = cargado & sumergido & (h >= equilibrio) & (c < equilibrio)

    pos = ((c - l) / (h - l)).where(h > l, 0.5)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    vmed = vol.rolling(VENT_VOL).median().shift(1)
    piso_tramo = l.rolling(m_bajo).min()
    piso_tp = l.rolling(VENT_TP).min()

    hv, lv, cv, av = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), a.to_numpy(float)
    psv, tbv = pos.to_numpy(float), ratio_tb.to_numpy(float)
    vlv, vmv = vol.to_numpy(float), vmed.to_numpy(float)
    ptv, pfv = piso_tramo.to_numpy(float), piso_tp.to_numpy(float)
    out = []

    for i in np.flatnonzero(toque.to_numpy()):
        i = int(i)
        if i == 0:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue

        q = 0
        q += 1 if psv[i] <= 0.40 else 0                                       # el nivel rechazó
        q += 1 if tbv[i] <= 0.50 else 0                                       # la transferencia fue venta
        q += 1 if (np.isfinite(vmv[i]) and vlv[i] >= vmv[i]) else 0           # descarga, no deriva
        q += 1 if (np.isfinite(ptv[i]) and (hv[i] - ptv[i]) >= ai) else 0     # el bid que empujó se agotó
        if q <= 1:
            continue
        colchon = 1.0 if q >= 3 else 1.5

        # AEL: el máximo del rechazo en barras cerradas; el motor para por toque, el stop va más allá
        sl = max(hv[i - 1], hv[i]) + colchon * ai
        if not np.isfinite(sl):
            continue
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:                   # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue

        dist = (ci - pfv[i]) / ci if np.isfinite(pfv[i]) else -1.0
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, dist))
        out.append(Senal(i, -1, sl=float(sl), tp=float(ci * (1.0 - dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F069"))
    return out
