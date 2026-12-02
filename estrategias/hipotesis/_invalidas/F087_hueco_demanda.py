# -*- coding: utf-8 -*-
"""F087 — El retest que nunca llegó: comprar la reanudación cuando el retroceso se detuvo ANTES de
tocar el nivel roto (1h, COMPRAS, solo largos).

LA CANTIDAD NUEVA: LA DISTANCIA QUE EL RETROCESO NO RECORRIÓ

Las 86 hipótesis anteriores midieron lo que el precio HIZO: dónde llegó, cuánto se movió, cuántas
veces tocó un nivel (F073), cuánto tardó, con qué volumen. Esta mide lo que el precio NO hizo: el
hueco que quedó entre el fondo del retroceso y el nivel que la ruptura dejó atrás.

    faltante = (fondo del retroceso − nivel roto) / ATR,     con 0 < faltante <= g_max

Es un número que solo existe cuando el retroceso FRACASA en llegar al nivel, y por eso nadie lo
calculó: es la medida de una ausencia.

EL MECANISMO: LA ORDEN LÍMITE QUE NUNCA SE LLENA

Cuando el precio rompe un máximo de N horas, queda un nivel que todo el mundo mira y una instrucción
que todo el mundo repite: esperá el retest. Miles de órdenes límite de compra se apilan en ese precio
exacto. Eso crea una situación que no tiene equilibrio estable: si la demanda es genuina, el que
quiere entrar sabe que hay una cola delante de él, y la única manera de estar adelante de la cola es
subir su orden un poco. El de al lado hace lo mismo. El retroceso se frena a medio camino y el nivel
nunca se toca.

El resultado es un flujo de compra OBLIGADO, que es justo lo que la sección COMPRAS necesita y lo que
nunca encontró: el que puso su límite en el nivel y no se llenó no deja de necesitar la posición. Su
mandato es estar adentro, no estar adentro a un precio. Cuando el precio reanuda hacia arriba, él
cancela y compra a mercado —cruza el spread, paga lo que haya— y lo hace al mismo tiempo que los
otros que tampoco se llenaron, porque todos miraban el mismo nivel. El retroceso corto y fallido no
es un retest de mala calidad: es la prueba de que la cola existía.

POR QUÉ EL SIGNO ES ÉSTE Y NO EL CONTRARIO

La lectura habitual dice lo opuesto: un retroceso que no llega al nivel no «confirmó» nada, y hay
que esperar. El mecanismo dice que esa espera es la pérdida. Un retroceso que PERFORA el nivel roto
prueba que debajo de la cola no había nada —las órdenes límite se llenaron todas y sobró oferta— y
ahí la ruptura fue un barrido. Un retroceso que se detiene a media vela del nivel prueba que había
más demanda que oferta en un rango de precios ancho. Las dos poblaciones se ven casi iguales en el
gráfico y tienen contrapartes opuestas.

POR QUÉ ESTO REVISA UN SETUP QUE YA SE MIDIÓ MUERTO, Y CON QUÉ MECANISMO NUEVO

El registro de la casa es explícito: «RUPTURA con cuerpo tras retroceso» en versión mecánica dio
bruto ≈ 0 R con n=10.231. Esta hipótesis sostiene que ese 0 R es el promedio de dos poblaciones de
signo opuesto mezcladas por una medición que nadie hizo: el retroceso que toca o perfora el nivel
(barrido, signo negativo) y el que se queda corto (cola de demanda, signo positivo). Un promedio de
cero entre diez mil casos es exactamente lo que se espera si las dos mitades existen y se cancelan;
`faltante` es el único número que las separa, y el mecanismo lo pedía de antemano. No es un
parámetro elegido mirando el resultado: es la condición que define de qué lado está la contraparte.

POR QUÉ PUEDE LLEGAR A LA MUESTRA QUE LA SECCIÓN EXIGE

COMPRAS está 1 de 7 y todas murieron por n (F046 20, F050 25, F056 3, F060 33, F057 93, F066 66)
porque buscaron al comprador obligado donde aparece poco: en el apalancamiento (el desapalanque
agotado, el corto que cobra alquiler, el inventario corto). Las rupturas de máximos de N horas en un
régimen alcista son uno de los eventos más frecuentes que existen, y la condición selectiva es
geométrica y gratis. El comprador obligado de esta hipótesis no es raro: es el que llega tarde, y
llega tarde todos los días.

QUIÉN PIERDE, EXACTAMENTE

1. **El que puso su límite en el nivel roto y lo dejó ahí.** No pierde dinero directamente: pierde la
   posición, y después la compra peor. Su flujo de recompra es la ganancia de esta hipótesis, y su
   restricción es un mandato de estar invertido, no una opinión sobre el precio.
2. **El que vendió el retroceso esperando el retest completo.** Vendió creyendo que el nivel era un
   imán; el nivel era un piso de órdenes que nunca se consumió, y su stop está arriba del máximo
   previo, exactamente donde la reanudación va a buscarlo.

POR QUÉ NO SE ARBITRA: porque la ventaja nace de un consejo correcto aplicado en masa. «Esperá el
retest» es buena disciplina y por eso todo el mundo la sigue; cuando todo el mundo la sigue, el
retest deja de ocurrir, y la única manera de aprovecharlo es hacer lo que el manual prohíbe —comprar
sin confirmación en el nivel—. El que quisiera corregirlo tendría que dejar de usar órdenes límite,
o sea pagar el spread siempre. Esa es la fricción que lo sostiene.

LO QUE NO ES

- NO es S1 ni un Donchian: la ruptura no es la entrada, es solo el acta que fija el nivel. La entrada
  ocurre después del retroceso y puede estar muy por debajo del máximo de la ruptura.
- NO es F073_bid_gastado, que cuenta cuántas VECES se tocó un nivel y cuánta venta agresiva se comió
  adentro. Acá el nivel no se toca NUNCA —ésa es toda la hipótesis— y lo que se mide es a qué
  distancia se dejó de tocar.
- NO es F070_vacio_oferta: ahí la cantidad es un cociente de FLUJOS taker entre el impulso y el
  retroceso. Acá la cantidad es una distancia de PRECIO, y el flujo del retroceso entra solo como uno
  de los cuatro chequeos de calidad.
- NO es F055_ancla_liviana ni F046_sequia: no se usa ninguna medida de magnitud ni de compresión; el
  retroceso tiene que ser real (>= r_min ATR) solo para que exista un ancla estructural.
- Si el resultado es el mismo con y sin la condición `fondo > nivel`, esta hipótesis es el setup
  muerto de siempre y la cantidad nueva es un adorno: es la primera línea de `refuta_si`.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F087_hueco_demanda",
    "seccion": "COMPRAS",
    "mecanismo": (
        "Cantidad nueva: la distancia que el retroceso NO recorrió. Las 86 anteriores midieron lo que "
        "el precio HIZO (dónde llegó, cuánto se movió, cuántas veces tocó un nivel en F073, cuánto "
        "tardó, con qué volumen); esta mide lo que NO hizo: faltante = (fondo del retroceso - nivel "
        "roto)/ATR, con 0 < faltante <= g_max, un número que solo existe cuando el retroceso FRACASA "
        "en llegar al nivel, y por eso nadie lo calculó —es la medida de una ausencia—. Mecanismo: "
        "cuando el precio rompe un máximo de N horas queda un nivel que todos miran y una instrucción "
        "que todos repiten, «esperá el retest», y miles de órdenes límite de compra se apilan en ese "
        "precio exacto. Eso no tiene equilibrio estable: si la demanda es genuina, el que quiere "
        "entrar sabe que hay una cola delante y la única manera de estar adelante de la cola es subir "
        "su orden un poco, y el de al lado hace lo mismo; el retroceso se frena a medio camino y el "
        "nivel nunca se toca. El resultado es un flujo de compra OBLIGADO, que es justo lo que COMPRAS "
        "necesita y nunca encontró: el que puso su límite en el nivel y no se llenó no deja de "
        "necesitar la posición —su mandato es estar adentro, no estar adentro a un precio—, así que "
        "cuando el precio reanuda cancela y compra a mercado cruzando el spread, al mismo tiempo que "
        "los otros que tampoco se llenaron porque todos miraban el mismo nivel. El retroceso corto y "
        "fallido no es un retest de mala calidad: es la prueba de que la cola existía. El signo es "
        "éste y no el contrario porque un retroceso que PERFORA el nivel prueba que debajo de la cola "
        "no había nada (las límites se llenaron todas y sobró oferta) y ahí la ruptura fue un barrido, "
        "mientras uno que se detiene a media vela prueba que había más demanda que oferta en un rango "
        "ancho de precios: dos poblaciones casi idénticas en el gráfico con contrapartes opuestas. Eso "
        "es el mecanismo NUEVO con el que esta hipótesis revisa un setup que la casa ya midió muerto: "
        "«RUPTURA con cuerpo tras retroceso» en versión mecánica dio bruto ~0 R con n=10.231, y un "
        "promedio de cero entre diez mil casos es exactamente lo que se espera si las dos mitades "
        "existen y se cancelan; faltante es el único número que las separa y el mecanismo lo pedía de "
        "antemano, no se eligió mirando el resultado. Puede llegar a la muestra que la sección exige: "
        "COMPRAS está 1 de 7 y todas murieron por n (F046 20, F050 25, F056 3, F060 33, F057 93, F066 "
        "66) porque buscaron al comprador obligado en el apalancamiento, donde aparece poco (el "
        "desapalanque agotado, el corto que cobra alquiler, el inventario corto); las rupturas de "
        "máximos de N horas en régimen alcista son de los eventos más frecuentes que hay y la "
        "condición selectiva es geométrica y gratis, y el comprador obligado de acá no es raro: es el "
        "que llega tarde, y llega tarde todos los días. Pierden (1) el que puso su límite en el nivel "
        "y lo dejó ahí, que no pierde dinero sino la posición y después compra peor —su flujo de "
        "recompra es la ganancia de esta hipótesis y su restricción es un mandato de estar invertido, "
        "no una opinión— y (2) el que vendió el retroceso esperando el retest completo, que creyó que "
        "el nivel era un imán cuando era un piso de órdenes que nunca se consumió, y tiene el stop "
        "arriba del máximo previo, exactamente donde la reanudación va a buscarlo. No se arbitra "
        "porque la ventaja nace de un consejo correcto aplicado en masa: «esperá el retest» es buena "
        "disciplina, por eso todos la siguen, y cuando todos la siguen el retest deja de ocurrir; la "
        "única manera de aprovecharlo es hacer lo que el manual prohíbe, y corregirlo exigiría dejar "
        "de usar órdenes límite, o sea pagar el spread siempre. No es S1 ni un Donchian: la ruptura no "
        "es la entrada, es el acta que fija el nivel, y la entrada ocurre después del retroceso. No es "
        "F073, que cuenta cuántas VECES se tocó un nivel y cuánta venta se comió adentro: acá el nivel "
        "no se toca NUNCA, ésa es toda la hipótesis, y lo que se mide es a qué distancia se dejó de "
        "tocar. No es F070, donde la cantidad es un cociente de FLUJOS taker entre impulso y "
        "retroceso: acá la cantidad es una distancia de PRECIO y el flujo entra solo como chequeo de "
        "calidad. No es F055 ni F046: no hay ninguna medida de magnitud ni de compresión."
    ),
    "regla": (
        "En 1h, sección COMPRAS, solo largos, todo con barras cerradas. (1) El acta: nivel = máximo de "
        "las N barras previas a la barra j que cerró por encima de él (c_j > techo_j); se usa la "
        "ruptura MÁS RECIENTE y solo si ocurrió dentro de las últimas V barras. (2) El impulso y su "
        "retroceso: pico = máximo entre j e i-1; fondo = mínimo entre la barra del pico y i-2, con al "
        "menos dos barras desde el fondo y el mínimo de la barra actual por encima de él (pivote "
        "confirmado sin mirar adelante). (3) La cantidad nueva: fondo > nivel —el retroceso NO tocó el "
        "nivel— y faltante = (fondo - nivel)/ATR <= g_max: se detuvo cerca, a menos de una vela de "
        "distancia; si se quedó lejísimo no hubo retroceso al nivel sino otra cosa. (4) El retroceso "
        "fue real: pico - fondo >= r_min x ATR, que es lo que deja un ancla estructural usable. "
        "Gatillo: el primer cierre que supera el máximo de las J barras anteriores (la reanudación, el "
        "segundo movimiento: el impulso fue el primero); entrada en la apertura siguiente, "
        "enfriamiento de 6 barras. Calidad Q por señal, cuatro chequeos: el volumen de la barra de la "
        "ruptura >= su mediana de 20 (el acta se firmó con gente; un nivel roto sin volumen no deja "
        "cola de órdenes); el volumen medio del retroceso <= su mediana de 20 (el retroceso fue seco, "
        "o sea no hubo oferta, que es el mecanismo medido en volumen); tbuy/vol de la barra del "
        "gatillo >= 0,55 (la reanudación la pagó compra agresiva cruzando el spread, que es la huella "
        "del que no se llenó); y el cierre del gatillo quedó en el tercio superior del rango de su "
        "barra. Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; con 1, 1,5; con 0 no se entra. SL = fondo "
        "del retroceso - colchón x ATR, que por construcción queda POR DEBAJO del nivel roto: si el "
        "precio llega ahí, la cola de órdenes se consumió y la tesis está refutada. Objetivo "
        "estructural: extensión de ext x la pierna del retroceso medida desde el fondo (1,272 por "
        "defecto), o sea un poco más allá del pico, que es donde terminan de entrar los que no se "
        "llenaron; se rechaza la señal si no está a f_min veces el riesgo, lo que descarta las "
        "entradas que llegan con el pico ya encima. 1R se ensancha hasta 0,6% si queda más chico "
        "(nunca se achica) y se rechaza arriba de 6%. Vigencia 96 barras (4 días) como interruptor: "
        "la cola de órdenes que no se llenó se resuelve en días, no en semanas."
    ),
    "prediccion": (
        "n entre 200 y 450 en entrenamiento ALCISTA sumando las 8 monedas, sobre el mínimo de 150 que "
        "pide la sección: 616 días alcistas x 8 = 4.928 días-moneda x 24 h = 118.272 barras-moneda, "
        "por ~0,3% (10% de barras con cierre sobre el máximo de 6, x 50% con una ruptura de N dentro "
        "de las últimas V barras, x 40% con un retroceso de al menos 1 ATR ya confirmado, x 15% en que "
        "ese retroceso se detuvo entre 0 y 0,8 ATR por encima del nivel), menos el enfriamiento y los "
        "rechazos por geometría. No usa derivados: cuatro años completos y ocho monedas sin un NaN. En "
        "walk-forward 285 x 8 = 2.280 días-moneda → n ~ 95-210, en el límite de C1 (100), y por eso la "
        "regla tiene una sola condición selectiva además del gatillo. E > +0,30% neto por operación "
        "CON el azar de la sección ya descontado —es el número que importa: comprar al azar en alcista "
        "ya gana por la subida, y las siete COMPRAS anteriores tienen exceso mediano -0,481%—, PF >= "
        "1,25, aciertos 44-50% con payoff ~1,4 R (R típico 1,0-2,0%, donde el 0,12% pesa 6-12% de R), "
        "SR/op >= 0,25. Duración esperada 8-50 h; ~6-12 operaciones por moneda y año alcista. Racha "
        "perdedora esperada ~ ln(300)/ln(1/0,53) ~ 9, y hasta ~16 porque las ocho monedas rompen sus "
        "máximos el mismo día. Exigencia sobre el ingrediente: el exceso sobre el nulo tiene que "
        "CAER al aflojar g_max (0,8 ATR mejor que 2,0) y las señales en las que el retroceso SÍ tocó "
        "el nivel —el espejo de esta regla— tienen que ser peores; si las dos mitades rinden igual, "
        "faltante no separa nada y el 0 R del setup mecánico no era un promedio de dos poblaciones."
    ),
    "refuta_si": (
        "La mata que el resultado no dependa de que el retroceso NO haya tocado el nivel: si las "
        "señales con fondo por debajo del nivel rinden igual o mejor, esto es el setup «ruptura con "
        "cuerpo tras retroceso» que ya se midió en 0 R con n=10.231, la cantidad nueva es un adorno y "
        "queda refutada la lectura de que ese cero mezclaba dos poblaciones. La mata que no dependa de "
        "g_max: si aceptar retrocesos que se detuvieron a 3 ATR del nivel rinde lo mismo, el nivel no "
        "es la referencia de nada y lo que se está comprando es momentum de corto plazo. La mata que "
        "no dependa del volumen seco del retroceso (chequeo 2): sin eso la ausencia de oferta no está "
        "medida por ningún lado y el mecanismo queda sin apoyo. La mata que la mayoría muera en SL: el "
        "fondo del retroceso más el colchón debería contener, porque la tesis es que debajo hay una "
        "cola de órdenes; si no contiene, la cola no existe. La mata que el exceso sobre entradas al "
        "azar del mismo lado y duración sea <= 0: ahí no hay nada más que el beta de la tendencia "
        "alcista de la sección, que es lo que mató a S1 y al momentum entre monedas. La mata que n no "
        "llegue a 150 en entrenamiento, que es el fracaso de muestra que ya mató a seis COMPRAS. Y "
        "racha perdedora muy por encima de 16 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 300,
    "variantes": [
        {"N": 48, "g_max": 0.8, "r_min": 1.0, "J": 6, "V": 72, "ext": 1.272, "f_min": 1.2, "k_tr": 0.0},
        {"N": 48, "g_max": 0.5, "r_min": 1.0, "J": 6, "V": 72, "ext": 1.272, "f_min": 1.2, "k_tr": 0.0},
        {"N": 72, "g_max": 0.8, "r_min": 1.0, "J": 8, "V": 96, "ext": 1.272, "f_min": 1.2, "k_tr": 0.0},
        {"N": 48, "g_max": 0.8, "r_min": 1.0, "J": 6, "V": 72, "ext": 1.272, "f_min": 1.2, "k_tr": 1.5},
    ],
}

VENT_VOL = 20       # el volumen normal de la moneda: el acta y el retroceso se miden contra él
U_TB = 0.55         # la reanudación la pagó compra agresiva
CONF_MIN = 2        # barras desde el fondo: el pivote está confirmado sin mirar adelante
ENFRIA = 6          # entre señales
MIN_1R = 0.006      # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060      # más que esto no es un retroceso dentro de una tendencia
MAX_B = 96          # 4 días: la cola de órdenes que no se llenó se resuelve en días


def senales(df, N=48, g_max=0.8, r_min=1.0, J=6, V=72, ext=1.272, f_min=1.2, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    techo = h.rolling(N, min_periods=N).max().shift(1)    # el nivel que la ruptura deja atrás
    rup = (c > techo).to_numpy()
    idx = np.arange(len(c))
    ultima = np.maximum.accumulate(np.where(rup, idx, -1))   # la ruptura más reciente, sin mirar adelante

    # la reanudación: el primer cierre que supera la estructura corta del retroceso
    gatillo = (c > h.rolling(J, min_periods=J).max().shift(1)).to_numpy()

    vmed = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    hv, lv, cv, av = (h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), a.to_numpy(float))
    tv, vlv, vmv = techo.to_numpy(float), vol.to_numpy(float), vmed.to_numpy(float)
    tbv = ratio_tb.to_numpy(float)
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(gatillo):
        i = int(i)
        if i < N + V + VENT_VOL or i - ult_i < ENFRIA:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        j = int(ultima[i - 1])                       # el acta: la última ruptura ya cerrada
        if j < 0 or (i - j) > V or (i - j) < CONF_MIN + 2:
            continue
        nivel = tv[j]
        if not np.isfinite(nivel):
            continue

        p = j + int(np.argmax(hv[j:i]))              # el pico del impulso
        if p > i - CONF_MIN - 1:                     # todavía no hubo retroceso confirmado
            continue
        tramo = lv[p + 1:i - CONF_MIN + 1]           # el retroceso, sin las barras de confirmación
        if tramo.size == 0:
            continue
        fondo = float(tramo.min())
        pico = hv[p]
        if not (np.isfinite(fondo) and np.isfinite(pico)):
            continue
        if lv[i] <= fondo or lv[i - 1] <= fondo:     # el fondo es un mínimo ya confirmado
            continue

        if fondo <= nivel:                           # el retroceso TOCÓ el nivel: otra población
            continue
        if (fondo - nivel) / ai > g_max:             # se quedó lejos: no fue un retroceso al nivel
            continue
        if (pico - fondo) < r_min * ai:              # sin retroceso real no hay ancla
            continue

        rango = hv[i] - lv[i]
        q_cal = 0
        q_cal += 1 if (np.isfinite(vmv[j]) and vlv[j] >= vmv[j]) else 0      # el acta se firmó con gente
        q_cal += 1 if np.nanmean(vlv[p + 1:i]) <= vmv[i] else 0              # el retroceso fue seco
        q_cal += 1 if tbv[i] >= U_TB else 0                                  # la reanudación cruzó el spread
        q_cal += 1 if (rango > 0 and (hv[i] - ci) <= 0.33 * rango) else 0
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        sl = fondo - colchon * ai                    # queda por debajo del nivel: la cola se consumió
        if not np.isfinite(sl) or sl >= ci:
            continue
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:                             # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue

        tp = fondo + ext * (pico - fondo)            # donde terminan de entrar los que no se llenaron
        if (tp - ci) / ci < f_min * d1r:
            continue

        out.append(Senal(i, 1, sl=float(sl), tp=float(tp),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F087"))
        ult_i = i
    return out
