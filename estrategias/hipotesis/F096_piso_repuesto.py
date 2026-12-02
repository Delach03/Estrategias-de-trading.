# -*- coding: utf-8 -*-
"""F096 — La forma de la barra como huella de una orden pasiva: comprar el pinchazo absorbido cuando
toda la semana las mechas se hicieron para abajo (1h, COMPRAS, solo largos).

LA CANTIDAD NUEVA: LAS MECHAS, QUE NINGUNA DE LAS 95 HIPÓTESIS ANTERIORES MIRÓ

    rw = Σ(mecha inferior) / ( Σ(mecha inferior) + Σ(mecha superior) )   sobre las últimas W barras
    mecha superior = h − max(o, c)          mecha inferior = min(o, c) − l

Esta casa midió el precio por sus cierres (retornos, medias, rupturas, posición en el rango), por
sus extremos (máximos y mínimos móviles, barridos, pivotes, racimos), por su recorrido (ATR,
semivarianza, efficiency ratio), por su reparto de volumen y de agresión, y por el apalancamiento
que lo acompaña. Nunca midió la parte de la barra que el precio VISITÓ Y DEVOLVIÓ. Y es la única
parte que informa sobre un agente que no cruza el spread:

- El volumen no lo delata: una orden pasiva grande produce volumen normal, porque del otro lado hay
  uno solo que ejecuta.
- `tbuy` no lo delata: el pasivo no es taker. Si un comprador pasivo absorbe ventas, el desbalance
  taker queda del lado VENDEDOR, que es justo la lectura contraria a la correcta.
- El cierre no lo delata: la barra puede cerrar donde sea.
- Lo único que queda es la FORMA: el precio bajó, encontró a alguien, y volvió. Eso es una mecha
  inferior, y si el agente vuelve a poner la orden, aparece otra, y otra.

`rw` acumula esa forma sobre cinco días y la vuelve un número entre 0 y 1, comparable entre monedas
porque es una proporción entre las dos mechas de la misma serie. `rw` alto significa: en este tramo,
lo que se visitó y se devolvió está ABAJO. Hay alguien poniendo precio debajo del mercado y
reponiéndolo.

EL MECANISMO Y QUIÉN ESTÁ OBLIGADO

El diagnóstico de COMPRAS en este laboratorio es explícito y es el que ordena el diseño: comprar al
azar en régimen alcista ya gana por la subida (exceso mediano de las 8 hipótesis previas de la
sección: −0,458%), así que una compra solo agrega valor si identifica a alguien **obligado a
comprar**. Acá está, y es una sola persona: el que vendió el nuevo mínimo.

Un pinchazo que marca mínimo de J horas ejecuta dos órdenes de venta: la del que decidió vender ahí
y la del que tenía su stop ahí. Las dos van contra la orden pasiva repuesta. Cuando el precio vuelve
por encima del piso que acababa de perder —dentro de la misma hora— esas dos ventas están en
pérdida, su nivel de invalidación queda a centímetros, y su única salida es comprar. No es una
figura retórica: es el mismo precio pagando dos veces, primero al pasivo que absorbió y después al
que vende el mínimo y tiene que recomprar. En régimen alcista además no hay quien los rescate: la
tendencia mayor está en contra suya.

CONFLUENCIA MÍNIMA, A PROPÓSITO: DOS CONDICIONES, UN SOLO HECHO

1. **Estado (forma del tramo):** `rw >= u_w` en las últimas W barras. El agente pasivo está
   trabajando abajo desde hace días.
2. **Gatillo (la barra ya cerrada):** nuevo mínimo de J horas, mecha inferior ≥ 45% del rango de la
   barra, y cierre POR ENCIMA del piso perforado. El pinchazo ocurrió y se devolvió.

Nada más. COMPRAS exige ≥ 150 operaciones en entrenamiento y las cinco compras de noviembre murieron
por muestra (F046 n=20, F050 25, F056 3, F060 33, F057 93) por apilar filtros: acá hay dos
condiciones de la misma familia, que el método cuenta como UNA, y el evento es frecuente.

POR QUÉ NO SE ARBITRA: porque para verlo hay que mirar la forma de las barras de una semana y
sumarla, y porque la lectura inmediata de los datos que sí se miran apunta al lado contrario. En el
momento del pinchazo el desbalance taker es vendedor, el precio está haciendo mínimos y el panel de
flujo dice «venta». El que opera por esos paneles vende; el que mira la forma compra. Además el
colchón de volatilidad obliga a poner el stop por debajo del extremo de un barrido, que es
exactamente donde el operador manual no lo quiere poner.

LA SALIDA: EL TECHO DEL TRAMO

El objetivo no es «que suba»: es el máximo de las últimas 48 horas. Esa es la medida del tramo en
que el pasivo está trabajando y el lugar donde el que vendió el mínimo termina de recomprar. Se
rechaza la señal si ese techo no paga 1,2 veces el riesgo, porque la ventaja de este setup es
geométrica: el stop va debajo de un extremo que acaba de ser defendido, o sea lo más cerca que la
estructura permite. Vigencia 168 barras: el estado se midió sobre 120, y si en una semana el precio
no volvió al techo del tramo, la orden pasiva no estaba.

LO QUE NO ES

- NO es un barrido más. F024_falla, F023_tragado, F068_barrido_asia y F091 operan pinchazos de
  extremos; lo que decide acá no es el pinchazo (que es el gatillo, frecuente y neutro) sino el
  estado de la FORMA del tramo. Con `u_w = 0` esto es comprar cualquier mínimo recuperado en
  tendencia alcista, que es el nulo de C8: está escrito en `refuta_si`.
- NO es F083_semivarianza, que parte la varianza de los CIERRES por signo. Dos tramos con la misma
  semivarianza pueden tener `rw` 0,3 o 0,7: la semivarianza mide a dónde LLEGÓ el precio, `rw` mide
  a dónde fue y volvió. Son datos disjuntos (uno usa cierres, el otro los extremos contra el cuerpo).
- NO es F088_franja (ancho de los cierres contra ancho de los extremos): ese cociente es simétrico y
  mide compresión, un solo número sin lado. `rw` es un reparto por LADO y no dice nada del ancho.
- NO es F081_mapa_agresion: ahí el dato es la agresión taker repartida por precio. Acá no hay
  agresión en la cantidad —justamente porque el agente que se busca no es taker— y el eje no es el
  precio sino la geometría de cada barra.
- NO es absorción por volumen (F003, F073): no se afirma nada sobre cuánto se negoció.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F096_piso_repuesto",
    "seccion": "COMPRAS",
    "mecanismo": (
        "Cantidad nueva: las MECHAS, que ninguna de las 95 hipotesis anteriores miro. rw = suma de la "
        "mecha inferior / (suma de la mecha inferior + suma de la mecha superior) en las ultimas W "
        "barras, con mecha superior = h - max(o,c) y mecha inferior = min(o,c) - l. Esta casa midio el "
        "precio por sus cierres (retornos, medias, rupturas, posicion en el rango), por sus extremos "
        "(maximos y minimos moviles, barridos, pivotes, racimos), por su recorrido (ATR, semivarianza, "
        "efficiency ratio), por su reparto de volumen y de agresion y por el apalancamiento que lo "
        "acompana; nunca midio la parte de la barra que el precio VISITO Y DEVOLVIO, que es la unica "
        "que informa sobre un agente que no cruza el spread. El volumen no lo delata: una orden pasiva "
        "grande produce volumen normal porque del otro lado hay uno solo que ejecuta. tbuy no lo "
        "delata: el pasivo no es taker, y si un comprador pasivo absorbe ventas el desbalance taker "
        "queda del lado VENDEDOR, justo la lectura contraria a la correcta. El cierre no lo delata: la "
        "barra puede cerrar donde sea. Lo unico que queda es la FORMA: el precio bajo, encontro a "
        "alguien y volvio; eso es una mecha inferior, y si el agente repone la orden aparece otra, y "
        "otra. rw alto significa que en este tramo lo que se visito y se devolvio esta ABAJO: hay "
        "alguien poniendo precio debajo del mercado y reponiendolo. Mecanismo y obligado: el "
        "diagnostico de COMPRAS de este laboratorio ordena el diseno -comprar al azar en regimen "
        "alcista ya gana por la subida (exceso mediano de las 8 compras previas -0,458%), asi que una "
        "compra agrega valor solo si identifica a alguien OBLIGADO a comprar-, y aca es uno solo: el "
        "que vendio el nuevo minimo. Un pinchazo que marca minimo de J horas ejecuta dos ordenes de "
        "venta, la del que decidio vender ahi y la del que tenia su stop ahi, y las dos van contra la "
        "orden pasiva repuesta; cuando el precio vuelve por encima del piso que acababa de perder "
        "dentro de la misma hora, esas dos ventas estan en perdida, su invalidacion queda a "
        "centimetros y su unica salida es comprar. Es el mismo precio pagando dos veces: primero al "
        "pasivo que absorbio y despues al que vende el minimo y tiene que recomprar. En regimen "
        "alcista nadie los rescata porque la tendencia mayor esta en contra suya. No se arbitra porque "
        "para verlo hay que mirar la forma de las barras de una semana y sumarla, y porque la lectura "
        "inmediata de los datos que si se miran apunta al lado contrario: en el momento del pinchazo el "
        "desbalance taker es vendedor, el precio esta haciendo minimos y el panel de flujo dice "
        "'venta'; el que opera por esos paneles vende y el que mira la forma compra. Y el colchon "
        "obliga a poner el stop debajo del extremo de un barrido, exactamente donde el operador manual "
        "no lo quiere poner. No es un barrido mas (F024, F023, F068, F091 operan pinchazos: lo que "
        "decide aca no es el pinchazo, que es el gatillo frecuente y neutro, sino el estado de la FORMA "
        "del tramo). No es F083, que parte la varianza de los CIERRES por signo: dos tramos con la "
        "misma semivarianza pueden tener rw 0,3 o 0,7, porque la semivarianza mide a donde LLEGO el "
        "precio y rw mide a donde fue y volvio. No es F088 (ancho de cierres contra ancho de extremos), "
        "que es simetrico y mide compresion, un numero sin lado: rw es un reparto por LADO y no dice "
        "nada del ancho. No es F081 (agresion taker repartida por precio): aca no hay agresion en la "
        "cantidad, justamente porque el agente buscado no es taker. No es absorcion por volumen (F003, "
        "F073): no se afirma nada sobre cuanto se negocio."
    ),
    "regla": (
        "En 1h, seccion COMPRAS, solo largos. Estado: sobre las ultimas W = 120 barras (5 dias) se "
        "suman las mechas superiores (h - max(o,c)) y las inferiores (min(o,c) - l) y se pide "
        "rw = inferior/(inferior+superior) >= u_w. El tramo devuelve lo que visita abajo: hay una orden "
        "pasiva compradora reponiendose. Gatillo con la barra ya cerrada: (a) su minimo perfora el "
        "minimo de las J = 12 barras previas, (b) su mecha inferior es >= 45% de su propio rango y (c) "
        "cierra POR ENCIMA del piso perforado -el pinchazo ocurrio y se devolvio dentro de la hora-. "
        "Largo en la apertura siguiente, enfriamiento 6 barras. Dos condiciones de la misma familia, "
        "que el metodo cuenta como una: COMPRAS exige >= 150 operaciones y las cinco compras de "
        "noviembre murieron por apilar filtros. Calidad Q por senal, cuatro chequeos: mecha inferior "
        ">= 60% del rango (absorcion clara, no una barra cualquiera); volumen >= su mediana de 20 (el "
        "pasivo ejecuto de verdad); tbuy/vol <= 0,50 (la mecha la hizo venta agresiva, que es la huella "
        "correcta: si la hizo compra agresiva no hubo nadie pasivo, hubo persecucion); y cierre por "
        "encima de la apertura (el pinchazo se devolvio completo). Con 3-4 de 4 colchon 1,0 ATR, con 2 "
        "1,25, con 1 1,5, con 0 no se entra. SL = minimo de la barra de senal - colchon x ATR: en "
        "reversion el stop va MAS ALLA del extremo del barrido, porque el motor para por TOQUE. "
        "Objetivo estructural: el maximo de las ultimas 48 barras, la medida del tramo en que el pasivo "
        "trabaja y el lugar donde el que vendio el minimo termina de recomprar; se rechaza si no paga "
        "f_min = 1,2 veces el riesgo. Si 1R < 0,6% el stop se ensancha hasta ahi (nunca se achica) y si "
        "pasa de 5% no se entra. max_barras 168: el estado se midio sobre 120 barras, y si en una "
        "semana el precio no volvio al techo del tramo la orden pasiva no estaba. Variante con trailing."
    ),
    "prediccion": (
        "n entre 350 y 900 en entrenamiento ALCISTA sumando las 8 monedas, muy por encima del minimo de "
        "150 que pidio el operador para COMPRAS. Cuenta: 616 dias alcistas x 8 = 4.928 dias-moneda x 24 "
        "= ~118.000 barras (no usa derivados: cuentan los 4 anos completos y las 8 monedas sin NaN); un "
        "nuevo minimo de 12 horas ocurre en ~7% de las barras en regimen alcista, de esos ~30% tienen "
        "mecha inferior >= 45% y cierran sobre el piso, el estado rw >= 0,56 esta activo ~35% del "
        "tiempo, y entre el enfriamiento, la Q y los filtros de 1R y objetivo se descarta ~40%: ~0,004 "
        "senales por barra. En walk-forward hay 285 dias alcistas x 8 = 2.280 dias-moneda -> n ~ 170-400, "
        "comodo sobre C1 (100). E > +0,35% neto por operacion, PF >= 1,25, aciertos 48-55% con payoff "
        "~1,3 R (R tipico 0,9-2,0% porque el stop va pegado al extremo defendido, donde el 0,12% pesa "
        "6-13% de R), SR/op >= 0,25. Duracion 10-60 h, ~15-25 operaciones por moneda y ano alcista. "
        "Racha perdedora esperada ~ ln(600)/ln(1/0,48) ~ 9, y hasta ~15 porque las 8 monedas pinchan el "
        "mismo dia. Exigencia sobre el ingrediente: el exceso sobre el nulo tiene que CRECER con u_w "
        "(0,62 mejor que 0,56), porque si la forma del tramo informa, informa mas cuanto mas cargada "
        "esta de mechas inferiores. Lo que se quiere aprender: si la mecha -el dato mas barato y menos "
        "mirado de la serie- contiene algo que el volumen y la agresion no contienen."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de u_w: con u_w = 0 esto es comprar cualquier minimo "
        "recuperado en tendencia alcista, que es el nulo de C8 por construccion (mismo lado, mismo "
        "regimen, misma duracion), y si rinde lo mismo la forma del tramo no informa nada y la "
        "hipotesis es un barrido mas. La mata que el signo se invierta -que convenga comprar cuando "
        "dominan las mechas SUPERIORES-: querria decir que las mechas inferiores marcan debilidad "
        "persistente (el precio cae y rebota porque nadie sostiene) y no una orden repuesta, y entonces "
        "la lectura correcta es la contraria y es otra hipotesis. La mata que no dependa de W: si sumar "
        "las mechas de un dia rinde igual que las de cinco, no se esta midiendo un agente que trabaja "
        "dias sino el ruido de la ultima barra. La mata que haya que sacar el chequeo de tbuy/vol bajo "
        "de la Q y que ande mejor con tbuy/vol ALTO: eso significaria que el pinchazo lo recupero "
        "compra agresiva y que no hubo ningun pasivo, y entonces lo que se esta cobrando es momentum de "
        "una hora, que ya murio (S2). La mata que la mayoria salga por SL: el extremo del barrido mas el "
        "colchon tendria que contener si el pasivo repone, y si no contiene el pasivo era una sola orden "
        "y se consumio. La mata que n no llegue a 150 en entrenamiento (fracaso de muestra, el defecto "
        "que mato a las cinco COMPRAS anteriores). Y racha perdedora muy por encima de 15 con R medio "
        "negativo."
    ),
    "tf": "1h",
    "calentamiento": 450,
    "variantes": [
        {"W": 120, "J": 12, "u_w": 0.56, "k_tr": 0.0},
        {"W": 120, "J": 12, "u_w": 0.62, "k_tr": 0.0},
        {"W": 240, "J": 12, "u_w": 0.56, "k_tr": 0.0},
        {"W": 120, "J": 12, "u_w": 0.56, "k_tr": 1.0},
    ],
}

MECHA_G = 0.45    # la mecha del gatillo: menos que esto no es un pinchazo devuelto
MECHA_Q = 0.60    # absorción clara, para la Q
VENT_VOL = 20     # el volumen normal de la moneda
V_OBJ = 48        # el techo del tramo en que el pasivo trabaja
F_MIN = 1.2       # el techo tiene que pagar 1,2 veces el riesgo
ENFRIA = 6
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.050
MAX_B = 168       # 7 días: si el techo del tramo no llegó, la orden pasiva no estaba


def _forma(arriba, abajo, i, W):
    """rw de la barra i: proporción de mecha inferior sobre el total de mechas de las barras
    i-W+1..i, ninguna posterior. Se suma el tramo exacto (no un acumulado de toda la serie) para
    que el número no dependa de cuánta historia haya antes: con el calentamiento tiene que dar lo
    mismo que con los seis años."""
    if i < W - 1:
        return np.nan
    s_a = arriba[i - W + 1:i + 1].sum()
    s_b = abajo[i - W + 1:i + 1].sum()
    tot = s_a + s_b
    if not (tot > 0):
        return np.nan
    return s_b / tot


def senales(df, W=120, J=12, u_w=0.56, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    W, J = int(W), int(J)

    ov, hv, lv, cv = (o.to_numpy(float), h.to_numpy(float),
                      l.to_numpy(float), c.to_numpy(float))
    av, vlv = a.to_numpy(float), vol.to_numpy(float)
    agv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)
    vmv = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1).to_numpy(float)
    piso = l.rolling(J, min_periods=J).min().shift(1).to_numpy(float)      # el piso vigente
    techo = h.rolling(V_OBJ, min_periods=V_OBJ).max().to_numpy(float)      # el techo del tramo

    # las dos mechas de cada barra: lo que el precio visitó y devolvió, arriba y abajo
    arriba = np.maximum(hv - np.maximum(ov, cv), 0.0)
    abajo = np.maximum(np.minimum(ov, cv) - lv, 0.0)

    rango = hv - lv
    pinchazo = (np.isfinite(piso) & (lv < piso) & (cv > piso) & (rango > 0)
                & (abajo >= MECHA_G * rango))

    ult_i = -10 ** 9
    out = []
    for i in np.flatnonzero(pinchazo):
        i = int(i)
        if i - ult_i < ENFRIA:
            continue
        rw = _forma(arriba, abajo, i, W)       # el estado, solo donde hay gatillo
        if not (np.isfinite(rw) and rw >= float(u_w)):
            continue
        ci, ai, tc = cv[i], av[i], techo[i]
        if not (np.isfinite(ci) and ci > 0 and np.isfinite(ai) and ai > 0):
            continue
        if not (np.isfinite(tc) and np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        q_cal = 0
        q_cal += 1 if abajo[i] >= MECHA_Q * rango[i] else 0   # absorción clara
        q_cal += 1 if vlv[i] >= vmv[i] else 0                 # el pasivo ejecutó de verdad
        q_cal += 1 if agv[i] <= 0.50 else 0                   # la mecha la hizo venta agresiva
        q_cal += 1 if ci > ov[i] else 0                        # el pinchazo se devolvió completo
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        sl = lv[i] - colchon * ai          # más allá del extremo del barrido: el motor para por toque
        if not (np.isfinite(sl) and 0 < sl < ci):
            continue
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:                   # el colchón se ensancha, nunca se achica
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue
        if (tc - ci) < F_MIN * d1r * ci:   # el techo del tramo no paga el riesgo
            continue

        out.append(Senal(i, 1, sl=float(sl), tp=float(tc),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F096"))
        ult_i = i
    return out
