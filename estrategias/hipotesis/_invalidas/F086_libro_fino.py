# -*- coding: utf-8 -*-
"""F086 — El precio que nadie validó: revertir el borde del rango al que el precio llegó con el libro
vacío, cuando vuelve el volumen y vuelve del otro lado (1h, RANGO, los dos lados).

LA CANTIDAD NUEVA: EL PRECIO QUE CUESTA UNA UNIDAD DE VOLUMEN

Cuarenta y cinco hipótesis de esta casa usaron volumen y setenta usaron ATR. Las primeras midieron
CUÁNTO se negoció; las segundas, CUÁNTO se movió. Ninguna dividió una por la otra, y el cociente es
otra cantidad con otra unidad y otro significado:

    lam = Σ |Δc_t| / c_{t-1}   ÷   Σ (vol_t / mediana_168(vol))      en las últimas W barras

o sea cuánto recorrido de precio compró cada unidad de volumen normal de ESA moneda. Es la
profundidad implícita del libro, el λ de Kyle leído al revés: no se observa el libro, se observa su
precio. Dos tramos idénticos en ATR y en recorrido pueden tener lam 3 y lam 0,4 —uno se hizo contra
nadie y el otro contra todo el mundo— y para las 85 hipótesis anteriores eran el mismo tramo.

EL MECANISMO: UN PRECIO SIN SUBASTA NO ES UNA OPINIÓN DEL MERCADO

Un precio es un acuerdo entre dos partes sobre una cantidad. Cuando el precio recorre 2% con un
décimo del volumen habitual, no hubo acuerdo sobre ninguna cantidad: hubo ausencia de contraparte.
El que empujó no convenció a nadie, simplemente no encontró a nadie, y el precio al que terminó no
está respaldado por ningún inventario que lo defienda. Eso es lo que Wyckoff llamaba resultado sin
esfuerzo y lo que la microestructura llama libro fino: el impacto que deja un flujo en un libro
delgado es casi todo TEMPORAL, porque no incorporó información nueva, solo pagó la inmediatez de un
momento en que no había quién proveerla.

El corolario operable es de cuándo, no de qué: ese impacto temporal no se deshace por sí solo, se
deshace cuando vuelve la liquidez. Por eso el estado («el precio llegó acá con el libro vacío») no es
la señal; la señal es la primera barra en que el volumen reaparece y reaparece del lado contrario.
Ahí hay alguien dispuesto a tomar cantidad, y el precio vuelve a donde la cantidad se negociaba.

POR QUÉ RANGO Y LOS DOS LADOS

En un rango el precio tiene un lugar donde el negocio se hace y dos bordes donde no se hace. Los
bordes alcanzados con el libro fino son precios de nadie en los dos sentidos: un piso impreso contra
un libro vacío es tan hueco como un techo. El lado lo decide cuál borde se alcanzó, nunca una
etiqueta de acumulación o distribución.

LO QUE ESTA CASA MIDIÓ Y QUE APUNTA ACÁ

F065_mesa_cerrada operó el impacto temporal de una ejecución GRANDE —esfuerzo alto, resultado
chico— y dio E=-0,185% con PF 0,80 en n=179. Esta hipótesis se para en el otro extremo del mismo eje:
el movimiento que se revierte no es el que costó mucho volumen, es el que costó poco. El resultado
de F065 no es un detalle contrario: es la mitad del eje que ya se midió, y midió el signo que esta
hipótesis predice para esa mitad.

Y F061_impacto midió absorción (desbalance taker extremo y el precio NO se mueve: esfuerzo sin
resultado) con E=-0,286%. Las dos mitades del eje «esfuerzo contra resultado» que esta casa probó son
las dos que piden MUCHO volumen. La que falta —resultado sin esfuerzo— es la única que no se probó, y
es la única que el mecanismo del libro fino predice.

QUIÉN PIERDE, EXACTAMENTE

1. **El que leyó el movimiento como información.** Compró el borde porque el precio llegó ahí; lo que
   no vio es que llegó porque no había oferta, no porque hubiera demanda. Su posición está al peor
   precio del rango y nadie se la va a defender, porque el inventario que la defendería nunca se
   formó.
2. **El ejecutor que tuvo que operar en la ventana delgada.** No se equivocó de dirección: tenía un
   tamaño que mover y lo movió cuando no había libro. Pagó impacto, y ese impacto es exactamente la
   distancia que esta hipótesis cobra. Es la contraparte más estable que hay porque su restricción es
   un mandato, no una opinión.

POR QUÉ NO SE ARBITRA: el volumen y el precio son los dos datos más públicos que existen, pero
ningún panel muestra su cociente; los paneles muestran el volumen (barras al pie) y el precio
(velas) por separado, y el ojo los compara mal porque el volumen se dibuja en su propia escala
automática. Y corregirlo exige hacer lo más incómodo: vender un precio que acaba de subir sin
resistencia, o comprar uno que acaba de caer sin que nadie lo sostuviera. El que provee esa liquidez
cobra precisamente por aceptar eso.

LO QUE NO ES

- NO es compresión ni ruptura de rango (S6 muerta, «lo quieto sigue quieto»): la compresión mide
  recorrido CHICO; acá el recorrido tiene que ser grande —tiene que haber llegado al borde— y lo
  chico es el volumen que lo produjo. Son dos condiciones opuestas sobre el numerador.
- NO es F082_metronomo (dispersión del volumen) ni F062_hora_fina (volumen contra el normal de su
  hora): las dos miden el volumen solo. Acá el volumen no decide nada por su nivel; decide por cuánto
  precio compró.
- NO es F085_hora_nivel: ahí el filtro es CUÁNDO nació el nivel (su hora UTC) y el gatillo es un
  barrido con cierre adentro. Acá no hay barrido —el precio no tiene que pinchar nada— y lo que se
  mide es CON QUÉ se hizo el tramo, a cualquier hora.
- NO es F071_area_valor: el volumen por precio dice en qué banda se acumuló el negocio sumando todo
  el período; esto dice cuánto costó, en volumen, el tramo que acaba de ocurrir.
- Si el resultado no depende de lam, esto es revertir el borde de un rango con una vela en contra, que
  es media biblioteca de esta casa: es la primera línea de `refuta_si`.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F086_libro_fino",
    "seccion": "RANGO",
    "mecanismo": (
        "Cantidad nueva: el precio que cuesta una unidad de volumen. Las 45 hipótesis de acá que "
        "usaron volumen midieron CUÁNTO se negoció y las 70 que usaron ATR midieron CUÁNTO se movió; "
        "ninguna dividió una por la otra, y el cociente tiene otra unidad y otro significado: lam = "
        "suma de |Δc|/c sobre las últimas W barras dividida por la suma de vol/mediana_168(vol) de "
        "esas mismas barras, o sea cuánto recorrido de precio compró cada unidad de volumen normal de "
        "ESA moneda. Es la profundidad implícita del libro, el lambda de Kyle leído al revés: no se "
        "observa el libro, se observa su precio. Dos tramos idénticos en ATR y en recorrido pueden "
        "tener lam 3 y lam 0,4 —uno se hizo contra nadie y el otro contra todo el mundo— y para las 85 "
        "anteriores eran el mismo tramo. Mecanismo: un precio es un acuerdo entre dos partes sobre una "
        "cantidad, y cuando el precio recorre 2% con un décimo del volumen habitual no hubo acuerdo "
        "sobre ninguna cantidad sino ausencia de contraparte: el que empujó no convenció a nadie, no "
        "encontró a nadie, y el precio al que terminó no tiene inventario que lo defienda. Es el "
        "resultado sin esfuerzo de Wyckoff y el libro fino de la microestructura: el impacto que un "
        "flujo deja en un libro delgado es casi todo TEMPORAL porque no incorporó información, solo "
        "pagó la inmediatez de un momento en que no había quién proveerla. El corolario es de cuándo y "
        "no de qué: ese impacto no se deshace solo, se deshace cuando vuelve la liquidez, así que el "
        "estado («el precio llegó acá con el libro vacío») no es la señal —la señal es la primera "
        "barra en que el volumen reaparece y reaparece del lado contrario, porque ahí hay alguien "
        "dispuesto a tomar cantidad y el precio vuelve a donde la cantidad se negociaba—. Va en RANGO "
        "y con los dos lados porque en un rango el precio tiene un lugar donde el negocio se hace y "
        "dos bordes donde no, y un piso impreso contra un libro vacío es tan hueco como un techo: el "
        "lado lo decide cuál borde se alcanzó, nunca una etiqueta de acumulación o distribución. Esta "
        "casa ya midió las otras dos mitades del eje esfuerzo/resultado y las dos piden MUCHO volumen: "
        "F065_mesa_cerrada operó el impacto temporal de una ejecución GRANDE (esfuerzo alto, resultado "
        "chico) y dio E=-0,185%, PF 0,80, n=179, y F061_impacto operó absorción (desbalance taker "
        "extremo y el precio no se mueve) y dio E=-0,286%. La mitad que falta —resultado sin "
        "esfuerzo— es la única que nadie probó y la única que el mecanismo del libro fino predice. "
        "Pierden (1) el que leyó el movimiento como información: compró el borde porque el precio "
        "llegó ahí y no vio que llegó por falta de oferta y no por exceso de demanda, así que quedó al "
        "peor precio del rango y sin nadie que lo defienda porque el inventario que lo defendería "
        "nunca se formó, y (2) el ejecutor que tuvo que operar en la ventana delgada, que no se "
        "equivocó de dirección sino que tenía un tamaño que mover y lo movió cuando no había libro: "
        "pagó impacto, y ese impacto es la distancia que esto cobra, con la restricción de un mandato "
        "y no de una opinión. No se arbitra porque volumen y precio son los dos datos más públicos "
        "que existen pero ningún panel muestra su cociente —se dibujan por separado y el ojo los "
        "compara mal porque el volumen va en su propia escala automática— y corregirlo exige vender un "
        "precio que acaba de subir sin resistencia o comprar uno que acaba de caer sin que nadie lo "
        "sostuviera, que es exactamente lo que el proveedor de liquidez cobra por aceptar. No es "
        "compresión ni ruptura (S6 muerta, lo quieto sigue quieto): la compresión mide recorrido "
        "CHICO, acá el recorrido tiene que ser grande —tiene que haber llegado al borde— y lo chico es "
        "el volumen que lo produjo, o sea la condición opuesta sobre el numerador. No es F082 "
        "(dispersión del volumen) ni F062 (volumen contra el normal de su hora), que miden el volumen "
        "solo: acá el volumen no decide por su nivel sino por cuánto precio compró. No es F085, donde "
        "el filtro es la hora UTC en que nació el nivel y el gatillo es un barrido con cierre adentro: "
        "acá no hay barrido, el precio no pincha nada, y lo que se mide es con qué se hizo el tramo. "
        "No es F071: el volumen por precio dice en qué banda se acumuló el negocio del período, esto "
        "dice cuánto costó en volumen el tramo que acaba de ocurrir."
    ),
    "regla": (
        "En 1h, sección RANGO, los dos lados. Rango vigente: techo = máximo de las N barras anteriores "
        "y piso = mínimo de las N anteriores (sin la barra actual), ancho = techo - piso. lam = suma "
        "de |Δc|/c de las últimas W barras sobre la suma de vol/mediana_168(vol) de esas barras. "
        "Estado «el precio llegó al borde con el libro vacío», borde alto: el máximo de las últimas W "
        "barras está en el e_b superior del ancho, el cierre sigue en la mitad alta del rango, el "
        "precio no se escapó del rango (c <= techo + 0,5 ATR: si lo hizo es una ruptura y no un "
        "borde), y lam >= su percentil q_lam de las últimas 360 barras de la propia moneda (nunca un "
        "umbral absoluto: lam tiene unidades y cada moneda tiene su escala). Gatillo: la primera barra "
        "con volumen >= su percentil q_v de las últimas 120 que además cierra en contra del borde "
        "(c < o arriba, c > o abajo) —la liquidez volvió y volvió del otro lado—; entrada en la "
        "apertura siguiente, enfriamiento de 6 barras. El borde bajo es el espejo exacto. Calidad Q "
        "por señal, cuatro chequeos: el cierre quedó en el tercio de su barra opuesto al borde "
        "(rechazo con cuerpo y no un cierre en el medio); el flujo taker de la barra del gatillo va en "
        "el sentido de la entrada (tbuy/vol <= 0,45 para vender, >= 0,55 para comprar: la liquidez que "
        "volvió cruzó el spread); el volumen MEDIO de las W barras del tramo <= su mediana de 168 (el "
        "tramo fue delgado medido directo, no solo por el cociente); y el rango de la barra del "
        "gatillo <= 1,5 ATR (si es mayor hay expansión, que es la firma de una continuación y no del "
        "retorno ordenado de la liquidez). Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; con 1, 1,5; con "
        "0 no se entra. SL = extremo del tramo delgado (máximo de las W barras arriba, mínimo abajo) "
        "∓ colchón x ATR: más allá de toda la mecha del tramo, porque el motor para por toque, y si lo "
        "supera el movimiento consiguió contraparte y la tesis está mal. Objetivo estructural: el "
        "origen del tramo delgado, c de hace W barras —si el tramo no tiene validez se deshace "
        "entero—, recortado a 3 veces el riesgo para que sea alcanzable, y se rechaza la señal si no "
        "llega a f_min veces el riesgo. 1R se ensancha hasta 0,6% si queda más chico (nunca se "
        "achica) y se rechaza arriba de 6%. Vigencia 96 barras (4 días) como interruptor: un impacto "
        "temporal que cuatro días de liquidez normal no deshicieron era permanente."
    ),
    "prediccion": (
        "n entre 250 y 550 en entrenamiento LATERAL sumando las 8 monedas: 420 días laterales x 8 = "
        "3.360 días-moneda x 24 h = 80.640 barras-moneda, por ~0,4% de barras con el estado del borde "
        "delgado encendido y el gatillo de volumen en contra (0,2 de borde x 0,2 del percentil de lam "
        "x 0,2 del percentil de volumen x 0,5 del cierre en contra, x 2 lados), menos el enfriamiento "
        "y los rechazos por geometría. No usa derivados: cuentan los cuatro años de entrenamiento y "
        "las ocho monedas sin un solo NaN. En walk-forward 221 x 8 = 1.768 días-moneda → n ~ 130-290, "
        "sobre C1 (100). E > +0,45% neto por operación (el mejor RANGO medido acá es F053 con +0,510% "
        "usando funding, que lo recortaba a dos años; sin derivados y con los dos lados hay que "
        "igualarlo), PF >= 1,30, aciertos 42-48% con payoff ~1,7 R (R típico 1,0-2,2%, donde el 0,12% "
        "pesa 5-12% de R), SR/op >= 0,25. Reparto de salidas: SL por debajo del 45%. Duración esperada "
        "6-40 h; ~8-16 operaciones por moneda y año lateral, repartidas parecido entre los dos lados. "
        "Racha perdedora esperada ~ ln(400)/ln(1/0,55) ~ 10, y hasta ~17 porque las ocho monedas "
        "comparten el régimen y las horas delgadas son las mismas para todas. Exigencia sobre el "
        "ingrediente: el exceso sobre el nulo tiene que CRECER al endurecer q_lam (0,90 mejor que "
        "0,80) y tiene que ser mayor que el de la misma regla sin el filtro de lam; y el reparto por "
        "lado tiene que ser parecido, porque el mecanismo no tiene signo."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de q_lam: con q_lam bajo esto es revertir el borde de un "
        "rango con una vela en contra, que es media biblioteca de esta casa (F024, F047, F053, F085) y "
        "no agrega nada. La mata que lam ALTO rinda peor que lam bajo: querría decir que el movimiento "
        "barato en volumen es información —que el libro estaba fino porque nadie quería ponerse "
        "enfrente, y con razón— y entonces el mecanismo está dado vuelta; es la hipótesis contraria y "
        "hay que escribirla así, no retocar umbrales. La mata que no dependa del gatillo de volumen: "
        "si entrar en cualquier barra que cierre en contra rinde lo mismo que esperar a que el volumen "
        "vuelva, el retorno de la liquidez no es el reloj del mecanismo y lo que se está cobrando es "
        "otra cosa. La mata que el lado largo (borde bajo) sea negativo mientras el corto gana: el "
        "libro fino no tiene signo, así que una asimetría fuerte dice que lo que se cobra es el sesgo "
        "de dirección del régimen y no la profundidad. La mata que más del 45% de las operaciones "
        "muera en SL con el colchón ancho: ahí el tramo delgado seguía teniendo camino y el extremo "
        "del tramo no es el ancla. La mata que n no llegue a 100 en walk-forward. Y racha perdedora "
        "muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 800,
    "variantes": [
        {"W": 24, "q_lam": 0.80, "N": 72, "e_b": 0.15, "q_v": 0.80, "f_min": 1.2, "k_tr": 0.0},
        {"W": 24, "q_lam": 0.90, "N": 72, "e_b": 0.15, "q_v": 0.80, "f_min": 1.2, "k_tr": 0.0},
        {"W": 36, "q_lam": 0.80, "N": 96, "e_b": 0.15, "q_v": 0.80, "f_min": 1.2, "k_tr": 0.0},
        {"W": 24, "q_lam": 0.80, "N": 72, "e_b": 0.15, "q_v": 0.80, "f_min": 1.2, "k_tr": 1.5},
    ],
}

VENT_V = 168        # 7 días: el volumen normal de la moneda, para normalizar antes de dividir
VENT_L = 360        # 15 días: la profundidad NORMAL de ESTA moneda (lam tiene unidades)
VENT_G = 120        # 5 días: contra qué se mide que «el volumen volvió»
TOL_BORDE = 0.5     # más afuera que esto ya no es el borde del rango: es una ruptura
U_TB = 0.45         # el flujo que volvió cruzó el spread en el sentido de la entrada
EXP_MAX = 1.5       # barra del gatillo más grande que esto: expansión, no retorno de liquidez
ENFRIA = 6          # entre señales
MIN_1R = 0.006      # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060      # más que esto no es el borde de un rango: es el movimiento entero
TP_MAX = 3.0        # el origen del tramo, recortado para que el objetivo sea alcanzable
MAX_B = 96          # 4 días: un impacto que la liquidez normal no deshizo era permanente


def senales(df, W=24, q_lam=0.80, N=72, e_b=0.15, q_v=0.80, f_min=1.2, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # profundidad implícita: cuánto recorrido de precio compró cada unidad de volumen normal
    paso = (c.diff().abs() / c.shift(1))
    vmed = vol.rolling(VENT_V, min_periods=VENT_V).median().shift(1)
    vrel = (vol / vmed).where(vmed > 0)
    camino = paso.rolling(W, min_periods=W).sum()
    carga = vrel.rolling(W, min_periods=W).sum()
    lam = (camino / carga).where(carga > 0)
    corte_l = lam.rolling(VENT_L, min_periods=VENT_L // 3).quantile(q_lam).shift(1)
    fino = lam >= corte_l

    techo = h.rolling(N, min_periods=N).max().shift(1)
    piso = l.rolling(N, min_periods=N).min().shift(1)
    ancho = techo - piso
    pos = ((c - piso) / ancho).where(ancho > 0)

    # el tramo delgado llevó el precio al borde del rango, y el precio todavía está de ese lado
    pico_w = h.rolling(W, min_periods=W).max()
    fondo_w = l.rolling(W, min_periods=W).min()
    borde_alto = (pico_w >= piso + (1.0 - e_b) * ancho) & (pos >= 0.5) & (c <= techo + TOL_BORDE * a)
    borde_bajo = (fondo_w <= piso + e_b * ancho) & (pos <= 0.5) & (c >= piso - TOL_BORDE * a)

    # la liquidez volvió: volumen alto para la moneda, y el cierre va del otro lado
    corte_v = vol.rolling(VENT_G, min_periods=VENT_G).quantile(q_v).shift(1)
    volvio = vol >= corte_v
    arriba = fino & borde_alto & volvio & (c < o)
    abajo = fino & borde_bajo & volvio & (c > o)

    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    hv, lv, cv, av = (h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), a.to_numpy(float))
    vlv, vmv, tbv = vol.to_numpy(float), vmed.to_numpy(float), ratio_tb.to_numpy(float)
    ar, ab = arriba.to_numpy(), abajo.to_numpy()
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(ar | ab):
        i = int(i)
        if ar[i] and ab[i]:
            continue                                   # borde ambiguo: no se opera
        if i < N + VENT_V + W or i - ult_i < ENFRIA:
            continue
        d = -1 if ar[i] else 1
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        origen = cv[i - W]                             # de dónde arrancó el tramo sin contraparte
        if not np.isfinite(origen) or d * (ci - origen) <= 0:
            continue

        rango = hv[i] - lv[i]
        q_cal = 0
        if rango > 0:                                  # rechazo con cuerpo en la barra del gatillo
            borde = (ci - lv[i]) if d < 0 else (hv[i] - ci)
            q_cal += 1 if borde <= 0.33 * rango else 0
        q_cal += 1 if (tbv[i] <= U_TB if d < 0 else tbv[i] >= 1.0 - U_TB) else 0
        q_cal += 1 if np.nanmean(vlv[i - W + 1:i + 1]) <= vmv[i] else 0   # el tramo fue delgado
        q_cal += 1 if rango <= EXP_MAX * ai else 0                        # no es expansión
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        ael = hv[i - W + 1:i + 1].max() if d < 0 else lv[i - W + 1:i + 1].min()
        sl = ael - d * colchon * ai
        if not np.isfinite(sl) or d * (ci - sl) <= 0:
            continue
        d1r = abs(sl - ci) / ci
        if d1r < MIN_1R:                               # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * MIN_1R)
        if d1r > MAX_1R:
            continue

        dtp = min(abs(ci - origen) / ci, TP_MAX * d1r)
        if dtp < f_min * d1r:                          # el viaje de vuelta no paga el riesgo
            continue

        out.append(Senal(i, d, sl=float(sl), tp=float(ci * (1.0 + d * dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F086"))
        ult_i = i
    return out
