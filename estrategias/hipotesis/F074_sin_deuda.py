# -*- coding: utf-8 -*-
"""F074 — El avance que NO se compró con plata prestada: comprar su retroceso (1h, COMPRAS, largos).

LA CANTIDAD NUEVA: LA ELASTICIDAD DEL ALQUILER AL PRECIO, NO SU NIVEL

Las doce hipótesis con `funding` de este laboratorio lo usaron siempre como NIVEL o como CUPÓN
ACUMULADO: cuánto se paga, cuánto se pagó en w horas, en qué cuantil está esa sangría (F010, F015,
F048, F049, F053, F054, F057). Nunca se usó su DERIVADA contra el precio, que es otra cosa y tiene
otro significado económico: el funding es el PRECIO DE MERCADO de la demanda de apalancamiento largo.
Entonces, de un avance de W horas se pueden medir dos cosas independientes:

    ret_W   = cuánto subió el precio
    d_alq   = cuánto subió el alquiler medio mientras subía el precio
              (media de funding de las últimas W horas − la media de las W anteriores)

Un avance con `d_alq` alto es un avance comprado con margen: cada dólar de suba vino con más demanda
de apalancamiento, y el precio del apalancamiento subió para equilibrarla. Un avance con `d_alq`
bajo o negativo es el mismo precio conseguido SIN que nadie pidiera prestado más de lo habitual: lo
movieron compradores al contado, tesorerías, flujo de ETF, o cortos que se cerraron. El gráfico de
los dos es idéntico. Su fragilidad no.

QUIÉN PIERDE DEL OTRO LADO

El que vende el retroceso de un avance NO apalancado. Su operación tiene una tesis implícita que es
casi siempre correcta en cripto y acá es falsa: que debajo del precio hay una cohorte larga con
margen agotado, y que cualquier retroceso se convierte en cascada porque el flujo obligado la
amplifica. Ese es el mecanismo real de F001 y de media docena de hipótesis de este laboratorio, y
depende de que exista apalancamiento nuevo que liquidar. Cuando `d_alq` dice que no entró
apalancamiento nuevo, no hay nadie con margen agotado: el tenedor marginal no tiene llamada de
margen, no tiene fecha de vencimiento y no paga cupón creciente por esperar. El retroceso se queda
sin su combustible y muere a la mitad; el que lo vendió tiene que recomprar más arriba, y su recompra
es la continuación.

Del mismo lado pierde el que confunde "mercado caliente" con "mercado cargado". El alquiler que no
sube es la prueba observable de que no está cargado.

POR QUÉ NO SE ARBITRA

Porque obliga a comprar lo que se ve peor. Un avance financiado con apalancamiento es un avance con
funding alto, volumen alto, `oi` creciendo y titulares: se ve fuerte y se compra. Uno sin deuda es
chato, de volumen mediocre y funding aburrido: se ve débil. El que mira la pantalla paga por la
primera. La ventaja está en un dato que hay que cruzar con el precio para que signifique algo —el
nivel de funding por sí solo no dice nada, porque cada moneda tiene su propio sesgo de largos y su
propia escala— y por eso nunca aparece en una pantalla.

POR QUÉ ESTA ES LA FORMA DE HACER UNA COMPRAS QUE AGREGUE ALGO

La sección COMPRAS está 1 de 6 y la razón es estructural: en régimen alcista comprar al azar ya gana
por la subida, así que una compra solo agrega valor si identifica algo que el azar no ve. Las COMPRAS
anteriores buscaron un comprador OBLIGADO (F060 el liquidado, F066 el corto, F063 el desertor) y se
quedaron sin muestra: 20, 25, 33, 66, 93, 136 operaciones. Un comprador obligado es, por definición,
un evento raro. Acá el objeto no es un comprador obligado: es la AUSENCIA de un vendedor obligado,
que es un ESTADO y dura semanas, y por lo tanto admite un gatillo frecuente y barato. Es la única
forma que se le encuentra de cumplir las 150 operaciones que pidió el operador sin apilar filtros.

LAS DOS CONDICIONES, DE FAMILIAS DISTINTAS, Y NADA MÁS

 (b) apalancamiento: el avance de W horas no vino con más alquiler que lo habitual en esta moneda
     (`d_alq` en el cuantil q_e inferior de sus propias 480 lecturas).
 (a) precio: después de un retroceso de al menos u_pb ATR desde el máximo local de V horas, la
     primera hora que cierra por encima del máximo de la hora anterior. El retroceso es el primer
     movimiento; el gatillo es el segundo.

LO QUE NO ES

- No es F046_sequia (comprar el retroceso QUIETO): aquella mide la VOLATILIDAD del retroceso y usa
  el hallazgo de magnitud; acá la volatilidad no entra, y lo que se mide es quién financió la pierna
  previa. Un retroceso ruidoso con alquiler plano es una compra para esta hipótesis y no para F046.
- No es F057 ni F015 (nivel de funding, o su signo): el nivel es un corte en la demanda de
  apalancamiento; esto es su cambio contra el precio. Dos avances con el mismo funding medio pueden
  tener `d_alq` de signo opuesto.
- No es F070 (esfuerzo contra resultado entre dos piernas, con `tbuy`): ahí la pregunta era cuánta
  venta costó el retroceso; acá el retroceso solo da el punto de entrada y el AEL.

COSTO DEL DATO: funding existe desde 2020-09 en BTC y 2021-12 en las otras siete, así que el
entrenamiento efectivo son ~2 años y medio de días alcistas. Donde no hay dato la comparación da
False y no hay señal.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F074_sin_deuda",
    "seccion": "COMPRAS",
    "mecanismo": (
        "Cantidad nueva: la ELASTICIDAD del alquiler al precio, no su nivel. Las doce hipótesis con "
        "funding de este laboratorio lo usaron como nivel o como cupón acumulado (F010, F015, F048, "
        "F049, F053, F054, F057); nunca como derivada contra el precio, que significa otra cosa: el "
        "funding es el precio de mercado de la demanda de apalancamiento largo. De un avance de W "
        "horas se miden dos cosas independientes: cuánto subió el precio, y cuánto subió el alquiler "
        "medio mientras subía (media de funding de las últimas W horas menos la de las W anteriores). "
        "Un avance con ese cambio alto se compró con margen: cada dólar de suba vino con más demanda "
        "de apalancamiento. Uno con el cambio bajo o negativo consiguió el mismo precio sin que nadie "
        "pidiera prestado más de lo habitual: lo movieron compradores al contado, tesorerías, flujo "
        "de ETF o cortos cerrándose. El gráfico de los dos es idéntico; su fragilidad no. Pierde el "
        "que vende el retroceso de un avance NO apalancado: su tesis implícita es que debajo del "
        "precio hay una cohorte larga con margen agotado y que cualquier retroceso se vuelve cascada "
        "—el mecanismo real de F001— y eso depende de que exista apalancamiento nuevo que liquidar. "
        "Si el alquiler no subió, no hay nadie con margen agotado: el tenedor marginal no tiene "
        "llamada de margen ni cupón creciente por esperar, el retroceso se queda sin combustible y "
        "muere a la mitad, y la recompra del que lo vendió es la continuación. No se arbitra porque "
        "obliga a comprar lo que se ve peor: el avance financiado con apalancamiento tiene funding "
        "alto, volumen alto y oi creciendo, se ve fuerte y se compra; el avance sin deuda es chato y "
        "aburrido. Y el dato solo significa algo cruzado con el precio y medido contra la propia "
        "escala de la moneda, por eso no está en ninguna pantalla. Es además la única forma que se le "
        "encuentra a una COMPRAS de llegar a 150 operaciones: las anteriores (F060, F063, F066) "
        "buscaron un comprador OBLIGADO, que por definición es raro y las dejó con n de 20 a 136; "
        "acá el objeto es la AUSENCIA de un vendedor obligado, que es un estado que dura semanas y "
        "admite un gatillo frecuente. No es F046_sequia, que mide la volatilidad del retroceso y no "
        "quién financió la pierna previa (un retroceso ruidoso con alquiler plano es compra acá y no "
        "allá), ni F070, donde el retroceso se medía con tbuy y acá solo da la entrada y el AEL."
    ),
    "regla": (
        "En 1h (COMPRAS, solo largos). (b) El avance: c/c[-W] − 1 >= 0,5 veces el recorrido normal de "
        "W barras (ATR/c·√W) y el cambio del alquiler medio d_alq = media(funding, W) − media(funding, "
        "W)[-W] está en el cuantil q_e inferior de sus propias 480 lecturas. (a) El gatillo: el cierre "
        "de la barra anterior estaba al menos u_pb ATR debajo del máximo de las V horas previas "
        "(hubo retroceso) y esta barra cierra por encima del máximo de la anterior, todavía debajo de "
        "ese máximo local → largo en la apertura siguiente. AEL = el mínimo del retroceso: la hora que "
        "hizo el máximo local se localiza con barras cerradas y se toma el mínimo desde ahí. Calidad Q "
        "por señal: volumen >= su mediana de 20, tbuy/vol >= 0,55, cierre en el tercio superior de su "
        "rango y el mínimo del retroceso hecho con volumen seco (<= su mediana de 20). Con 3-4 de 4, "
        "colchón 1,0 ATR; con 2, 1,25; con 1, 1,5; con 0 no se entra. SL = AEL − colchón·ATR; si 1R "
        "queda debajo de 0,6% el stop se ensancha hasta ahí (nunca se achica) y si pasa de 6,0% no se "
        "entra. TP = extensión 1,272 de la pierna AEL→máximo local, acotado a "
        "[1,2R, 3,5R]; vigencia max_b; enfriamiento de 12 barras; una variante con trailing."
    ),
    "prediccion": (
        "n entre 300 y 600 en entrenamiento ALCISTA sumando las 8 monedas, muy por encima de las 150 "
        "que pidió el operador: ~0,15 señales por moneda y día alcista sobre los ~2.500 días-moneda "
        "alcistas con funding publicado (el dato arranca 2021-12 en siete de las ocho, así que se "
        "pierde buena parte del tramo 2020-21). En walk-forward, 285 días alcistas x 8 monedas dan "
        "n ~ 340. E > +0,35% neto por operación y, lo que importa para C8, exceso sobre compras al "
        "azar del mismo régimen > +0,30%: la hipótesis no se cobra la subida, se cobra elegir qué "
        "retroceso no tiene cascada detrás. PF >= 1,20, aciertos 44-50% con payoff ~1,5 R (R típico "
        "1,2-2,5%, donde el 0,12% pesa 5-10% de R), SR/op >= 0,20. Exigencia sobre el ingrediente: el "
        "exceso tiene que CRECER al endurecer q_e (0,30 mejor que 0,50). Racha perdedora esperada ~ "
        "ln(450)/ln(1/0,54) ~ 10, y hasta ~17 porque las 8 monedas comparten el ciclo de "
        "apalancamiento y el signo del funding."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de q_e: si comprar el retroceso rinde lo mismo con el "
        "alquiler subiendo que con el alquiler plano, la elasticidad no mide fragilidad y esto es "
        "comprar retrocesos en una tendencia, que es S1 con otra ropa y ya está muerto. La mata que "
        "el signo se invierta —que rinda MEJOR cuando d_alq es alto—: querría decir que el "
        "apalancamiento nuevo es confirmación de demanda y no combustible, y entonces lo que hay que "
        "operar es F011 y no esto. La mata que más de la mitad de las operaciones salgan por SL: con "
        "el AEL en el mínimo del retroceso y sin cohorte apalancada debajo, ese mínimo tendría que "
        "aguantar; si no aguanta, el retroceso sí tenía flujo obligado y la lectura del alquiler es "
        "falsa. La mata que n quede por debajo de 150 en entrenamiento (sería el sexto fracaso de "
        "muestra de la sección y habría que abandonar el gatillo, no el mecanismo). Y racha perdedora "
        "muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 800,
    "variantes": [
        {"W": 72, "V": 24, "q_e": 0.50, "u_pb": 1.0, "max_b": 96, "k_tr": 0.0},
        {"W": 120, "V": 24, "q_e": 0.50, "u_pb": 1.0, "max_b": 96, "k_tr": 0.0},
        {"W": 72, "V": 24, "q_e": 0.30, "u_pb": 1.5, "max_b": 96, "k_tr": 0.0},
        {"W": 72, "V": 24, "q_e": 0.50, "u_pb": 1.0, "max_b": 72, "k_tr": 1.5},
    ],
}

U_AV = 0.5        # el avance tiene que ser un avance: medio recorrido normal de W barras
VENT_E = 480      # 20 días: lo normal del CAMBIO de alquiler en esta moneda, nunca un umbral absoluto
VENT_VOL = 20     # el volumen normal de la moneda
ENFRIA = 12       # el mismo retroceso no se compra dos veces
F_EXT = 0.272     # extensión 1,272 de la pierna del retroceso, medida desde el AEL
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060    # más que esto el retroceso no es un retroceso
TP_MIN = 1.2
TP_MAX = 3.5


def senales(df, W=72, V=24, q_e=0.50, u_pb=1.0, max_b=96, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # (b) el avance, y cuánto subió el ALQUILER mientras subía el precio
    esc = (a / c) * np.sqrt(W)                      # el recorrido normal de W barras de esta moneda
    avance = (c / c.shift(W) - 1.0) >= U_AV * esc
    f_med = df["funding"].rolling(W, min_periods=W // 2).mean()
    d_alq = f_med - f_med.shift(W)                  # la derivada del precio del apalancamiento
    corte = d_alq.rolling(VENT_E, min_periods=VENT_E // 2).quantile(q_e)
    sin_deuda = d_alq <= corte                      # nadie pidió prestado más de lo habitual

    # (a) el retroceso (primer movimiento) y la recuperación (segundo)
    techo_loc = h.rolling(V).max().shift(1)         # el máximo local, sin la barra que está decidiendo
    retro = (c <= techo_loc - u_pb * a).shift(1, fill_value=False)
    gatillo = c > h.shift(1)

    vmed = vol.rolling(VENT_VOL).median().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    cand = avance & sin_deuda & retro & gatillo

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, tv = a.to_numpy(float), techo_loc.to_numpy(float)
    vlv, vmv, tbv = vol.to_numpy(float), vmed.to_numpy(float), ratio_tb.to_numpy(float)
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(cand.to_numpy()):
        i = int(i)
        if i < W + V + 2 or i - ult_i < ENFRIA:
            continue
        ci, ai, ti = cv[i], av[i], tv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(ti) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue
        if ci >= ti:
            continue                                 # se compra el retroceso, no la ruptura del máximo

        # AEL: el mínimo que dejó el retroceso, contado desde la hora que hizo el máximo local
        jm = i - V + 1 + int(np.argmax(hv[i - V + 1:i + 1]))
        jp = jm + int(np.argmin(lv[jm:i + 1]))
        ael = lv[jp]
        if not np.isfinite(ael):
            continue

        rango = hv[i] - lv[i]
        q_cal = 0
        q_cal += 1 if vlv[i] >= vmv[i] else 0                             # la recuperación tuvo gente
        q_cal += 1 if tbv[i] >= 0.55 else 0                               # y la hizo compra agresiva
        q_cal += 1 if rango > 0 and (ci - lv[i]) >= 0.67 * rango else 0   # cerró en el tercio alto
        q_cal += 1 if (np.isfinite(vmv[jp]) and vmv[jp] > 0
                       and vlv[jp] <= vmv[jp]) else 0                     # el mínimo fue con volumen seco
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        sl = ael - colchon * ai
        if not np.isfinite(sl):
            continue
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:                             # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue

        objetivo = ti + F_EXT * max(ti - ael, 0.0)   # extensión 1,272 de la pierna del retroceso
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, (objetivo - ci) / ci))
        out.append(Senal(i, 1, sl=float(sl), tp=float(ci * (1.0 + dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F074"))
        ult_i = i
    return out
