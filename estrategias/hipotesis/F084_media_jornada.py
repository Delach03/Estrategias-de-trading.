# -*- coding: utf-8 -*-
"""F084 — La media jornada que ya se jugó: comprar a las 12:00 UTC a favor de lo que hizo el precio
entre 00:00 y 12:00, cuando hizo algo (1h, COMPRAS, solo largos).

LA DIFERENCIA: UNA APUESTA DE CALENDARIO **CONDICIONAL**

El calendario es el mejor ingrediente medido de este laboratorio: 18 hipótesis, 13 le ganaron al
azar, exceso mediano +0,294%, y la mejor de toda la biblioteca (F025_quintil) es de calendario. Pero
las dieciocho son INCONDICIONALES: fijan de antemano un horario y un lado («largo de 12 a 20 UTC»,
«la mesa de h0 contra la madrugada»), y lo que varían es qué ventana y contra qué. Ninguna dejó que
el día de hoy decidiera la dirección.

Acá el horario no dice el lado: el horario dice CUÁNDO MIRAR. El lado lo pone el retorno de las doce
primeras horas de ESTE día, que a las 12:00 UTC ya es un hecho cerrado e idéntico para todos.

EL MECANISMO: LA COTIZACIÓN SESGADA DEL PROVEEDOR DE LIQUIDEZ

Bitcoin y sus perpetuos no tienen apertura: no hay subasta de apertura, ni cierre, ni precio oficial
de referencia. Un formador de mercado que opera 24/7 no puede reiniciar su inventario todos los días,
así que arrastra el que tiene; y cuando lleva medio día vendiéndole a una corriente de compradores,
queda corto de inventario y sube sus dos cotizaciones para dejar de atraer compra y empezar a atraer
venta. Ese desplazamiento del punto medio no es información: es gestión de inventario, y empuja el
precio en la misma dirección que ya traía.

Shen, Urquhart & Wang (2022), *Bitcoin intraday time-series momentum*, Financial Review 57, 319–344
(versión libre: https://centaur.reading.ac.uk/100181/) miden el efecto y —esto es lo que lo hace
usable— verifican que el canal es la PROVISIÓN DE LIQUIDEZ y no información que llega tarde. Esa
distinción es la que decide si sobrevive a 0,12%: un efecto de información se arbitra en minutos
cuando la información se publica; una restricción de inventario dura todo el tiempo que el
inventario esté desequilibrado, y se renueva cada día porque el inventario se vuelve a desequilibrar.

POR QUÉ 12:00 UTC Y NO OTRA HORA

Porque es la partición que el dato de 1h permite y además es la hora en la que el desequilibrio
acumulado es máximo justo antes de que entre el capital que puede corregirlo: a las 12:00 UTC Asia ya
cerró su jornada, Europa está en la mitad y Estados Unidos todavía no abrió. El inventario que el
formador acumuló en las horas delgadas tiene que atravesar la sesión más líquida del día con el signo
que le quedó.

POR QUÉ COMPRAS, Y POR QUÉ ESTA PUEDE SER LA QUE LLEGUE A LA MUESTRA

La sección COMPRAS está 1 de 7 y todas murieron por lo mismo: muestra. F046 n=20, F050 25, F056 3,
F060 33, F057 93, F066 66. La causa no fue el mecanismo sino la forma de buscarlo: se apilaron
filtros de apalancamiento sobre eventos raros (el desapalancamiento agotado, el corto que cobra
alquiler, el inventario corto) para encontrar a alguien OBLIGADO a comprar, y ese alguien aparece
pocas veces. Esta hipótesis cambia la clase de evento: una media jornada con dirección definida
ocurre casi todos los días en casi todas las monedas, así que el filtro puede ser exigente y la
muestra sigue siendo grande. Y no necesita un comprador obligado: necesita un VENDEDOR restringido,
que es el formador de mercado corto de inventario, y ese está todos los días.

EL FILTRO: TIENE QUE HABER PASADO ALGO

Media jornada que terminó donde empezó no deja inventario desequilibrado ni deja estructura. Se exige
que el recorrido de las doce horas sea un movimiento real contra el ruido propio de la moneda
(ret12 >= u x ATR/precio x raíz(12)), que es lo mismo que dice el paper cuando reporta que el efecto
es más fuerte en los días de volatilidad alta, pero expresado como condición de entrada en lugar de
como tamaño de posición (acá el tamaño no se elige). Ese filtro hace doble trabajo: también garantiza
que el movimiento fue líquido y por lo tanto que dejó un ancla estructural usable.

QUIÉN PIERDE, EXACTAMENTE

1. **El formador de mercado corto de inventario.** No pierde por equivocarse: su pérdida es el costo
   de haber provisto inmediatez, y la paga desplazando su cotización, que es precisamente la señal.
   Es la contraparte más estable que hay porque su restricción es contable, no una opinión.
2. **El que vende la continuación intradía a las 12:00 porque «ya subió mucho hoy».** Es la lectura
   más común sobre una media jornada fuerte, y el paper mide que en Bitcoin es la equivocada: la
   dirección de las primeras horas predice la de las siguientes, no las contradice.

POR QUÉ NO SE ARBITRA: el retorno de las primeras doce horas es público y trivial de calcular, y por
eso mismo el efecto no puede ser grande; lo que lo sostiene no es el secreto sino el costo de
corregirlo. Arbitrarlo exige tomar el inventario que el formador quiere soltar, en la dirección
contraria a la corriente del día, y aguantarlo hasta que la corriente se agote. Eso es el riesgo de
inventario, y es lo que el formador está cobrando con el spread justamente porque nadie se lo quiere
comprar barato.

LO QUE NO ES

- NO es F041_turno_apertura ni F037/F040: ésas suman el retorno POR SESIÓN a lo largo de n días y
  apuestan a la divergencia entre dos sesiones (un flujo lento, 5 días de vigencia). Acá no hay
  ninguna acumulación de varios días: hay un solo día, se mira una sola vez y la posición vive lo que
  queda de ESE día. Si se corre un día hacia atrás, la señal cambia por completo.
- NO es S2 (momentum de la primera media hora en M15, muerto por costos): la escala es la razón de su
  muerte, no el signo. Un movimiento de doce horas filtrado por magnitud tiene recorrido para pagar
  0,12%; el de treinta minutos no lo tiene. Es el mismo descubrimiento que esta casa ya hizo con
  F041 (entrar en 1h y dejar correr) contra F001/F005/F006/F009/F020/F022.
- NO es S1 ni un cruce de medias: la ventana no es móvil, es el DÍA, y empieza siempre a las 00:00
  UTC. Una media móvil de 12 barras mide lo mismo a toda hora; esto solo existe una vez por día y
  solo porque el inventario se mide contra el reloj.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F084_media_jornada",
    "seccion": "COMPRAS",
    "mecanismo": (
        "Apuesta de calendario CONDICIONAL: el calendario es el mejor ingrediente medido de esta casa "
        "(18 hipótesis, 13 le ganaron al azar, exceso mediano +0,294%, y la mejor de la biblioteca es "
        "F025_quintil), pero las 18 son incondicionales —fijan de antemano horario y lado («largo de "
        "12 a 20 UTC», «la mesa de h0 contra la madrugada»)— y ninguna dejó que el día de hoy "
        "decidiera la dirección. Acá el horario dice CUÁNDO MIRAR y el lado lo pone el retorno de las "
        "doce primeras horas de ESTE día, que a las 12:00 UTC ya es un hecho cerrado e idéntico para "
        "todos. Mecanismo: los perpetuos no tienen apertura ni cierre ni precio oficial de "
        "referencia, así que un formador de mercado 24/7 no reinicia su inventario: lo arrastra. "
        "Cuando lleva medio día vendiéndole a una corriente de compradores queda corto de inventario "
        "y sube sus dos cotizaciones para dejar de atraer compra y empezar a atraer venta; ese "
        "desplazamiento del punto medio no es información, es gestión de inventario, y empuja el "
        "precio en la dirección que ya traía. Shen, Urquhart & Wang (2022), Bitcoin intraday "
        "time-series momentum, Financial Review 57, 319-344 "
        "(https://centaur.reading.ac.uk/100181/) miden el efecto y verifican que el canal es la "
        "PROVISIÓN DE LIQUIDEZ y no información tardía, que es lo que decide si sobrevive a 0,12%: un "
        "efecto de información se arbitra en minutos cuando la información se publica, una "
        "restricción de inventario dura mientras el inventario esté desequilibrado y se renueva todos "
        "los días. La hora es 12:00 UTC porque es la partición que permite el dato de 1h y porque es "
        "cuando el desequilibrio acumulado es máximo justo antes de que entre el capital que podría "
        "corregirlo: Asia ya cerró, Europa va por la mitad y Estados Unidos todavía no abrió, así que "
        "el inventario acumulado en las horas delgadas tiene que atravesar la sesión más líquida del "
        "día con el signo que le quedó. Va en COMPRAS y puede ser la que llegue a la muestra: la "
        "sección está 1 de 7 y todas murieron por n (F046 20, F050 25, F056 3, F060 33, F057 93, F066 "
        "66) porque se apilaron filtros de apalancamiento sobre eventos raros buscando a alguien "
        "OBLIGADO a comprar; acá la clase de evento es distinta (una media jornada con dirección "
        "definida ocurre casi todos los días en casi todas las monedas, así que el filtro puede ser "
        "exigente y la muestra sigue siendo grande) y no hace falta un comprador obligado sino un "
        "VENDEDOR restringido, el formador corto de inventario, que está todos los días. Filtro: "
        "media jornada que terminó donde empezó no deja inventario desequilibrado ni deja estructura, "
        "así que se exige que el recorrido sea real contra el ruido propio de la moneda (ret12 >= u x "
        "ATR/precio x raíz(12)); es lo mismo que el paper reporta cuando dice que el efecto es más "
        "fuerte en los días de volatilidad alta, pero como condición de entrada y no como tamaño de "
        "posición, y hace doble trabajo porque garantiza que el movimiento fue líquido y dejó un "
        "ancla usable. Pierden (1) el formador de mercado corto de inventario, cuya pérdida no es un "
        "error sino el costo de haber provisto inmediatez, que paga desplazando su cotización —o sea "
        "produciendo la señal— y cuya restricción es contable y no una opinión, y (2) el que vende la "
        "continuación a las 12:00 porque «ya subió mucho hoy», que es la lectura más común y la que el "
        "paper mide como equivocada en Bitcoin. No se arbitra, y por eso mismo el efecto no puede ser "
        "grande: el retorno de las primeras doce horas es público y trivial, lo que lo sostiene es el "
        "costo de corregirlo —tomarle al formador el inventario que quiere soltar, contra la corriente "
        "del día, y aguantarlo hasta que la corriente se agote—, que es exactamente el riesgo de "
        "inventario que él está cobrando con el spread porque nadie se lo compra barato. No es F041 "
        "ni F037/F040: ésas suman el retorno POR SESIÓN a lo largo de n días y apuestan a la "
        "divergencia entre dos sesiones (flujo lento, 5 días de vigencia); acá no hay acumulación de "
        "varios días, hay un solo día, se mira una sola vez y la posición vive lo que queda de ESE "
        "día. No es S2 (momentum de la primera media hora en M15, muerto por costos): la escala fue "
        "la causa, no el signo, y doce horas filtradas por magnitud tienen recorrido para pagar "
        "0,12% —es el mismo hallazgo de F041 contra F001/F005/F006/F009/F020/F022—. No es un cruce de "
        "medias: la ventana no es móvil, es el DÍA, empieza siempre a las 00:00 UTC y existe una sola "
        "vez por jornada."
    ),
    "regla": (
        "En 1h, sección COMPRAS, solo largos. La barra que abre a las 11:00 UTC cierra a las 12:00: "
        "ahí se decide y se entra en la apertura de la barra de las 12:00. ret12 = c/c[-12] - 1, o "
        "sea el recorrido entre el precio de las 00:00 UTC y el de las 12:00 (se exige que la barra "
        "de hace 12 sea la que abre a las 23:00 del día anterior: si falta dato, no hay señal). "
        "Condición: ret12 > 0 y ret12 >= u x (ATR/c) x raíz(12), un movimiento real contra el ruido "
        "propio de la moneda. Calidad Q por señal, cuatro chequeos sobre la media jornada: volumen "
        "medio de las 12 barras >= la mediana de las últimas 240 (la corriente tuvo gente, o sea el "
        "movimiento fue líquido y el ancla sirve); tbuy/vol medio de las 12 barras >= 0,52 (la "
        "compra cruzó el spread: es la corriente que descarga el inventario del formador, no una "
        "subida por retiro de oferta); el retroceso desde el máximo de la jornada no se comió más de "
        "la mitad de la distancia al ancla (no se entra después de que el movimiento falló); y el "
        "mínimo de la media jornada se marcó en sus primeras 6 horas (la corriente estuvo en pie toda "
        "la mañana, no es una V de la última hora). Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; con "
        "1, 1,5; con 0 no se entra. SL = AEL - colchón x ATR con AEL = mínimo de las últimas J barras "
        "ya cerradas, que es el ancla que dejó el último empuje líquido de la mañana (no el mínimo de "
        "toda la jornada, que está demasiado lejos). Objetivo: la repetición del recorrido de la "
        "media jornada (tp = entrada x (1 + g x ret12)), que es literalmente lo que predice la "
        "fuente; se rechaza la señal si ese objetivo no está a f_min veces el riesgo, lo que deja "
        "afuera las mañanas que subieron haciendo zigzag ancho. 1R se ensancha hasta 0,6% si queda "
        "más chico (nunca se achica) y se rechaza arriba de 6%. max_barras = 12: la vigencia es el "
        "resto de la jornada UTC, porque el desequilibrio de inventario que se cobra es el de ESTE "
        "día; a las 00:00 empieza otro y la afirmación caduca. Variante con trailing para no devolver "
        "el movimiento si se agota antes."
    ),
    "prediccion": (
        "n entre 350 y 900 en entrenamiento ALCISTA sumando las 8 monedas, muy por encima del mínimo "
        "de 150 que pide la sección: 616 días alcistas x 8 = 4.928 días-moneda, de los que ~55% "
        "tienen media jornada positiva, ~40% de ésos superan el filtro de magnitud (0,8 desvíos de un "
        "paseo al azar de 12 barras) y ~60% de ésos pasan el chequeo de que el objetivo pague el "
        "riesgo → ~0,12 señales por día-moneda. En walk-forward 285 x 8 = 2.280 días-moneda → n ~ "
        "270, cómodo sobre C1 (100). No usa derivados: cuatro años completos y ocho monedas sin NaN. "
        "E > +0,25% neto por operación con el azar de la sección ya descontado (es el número que "
        "importa: comprar al azar en alcista ya gana, y las siete COMPRAS anteriores tienen exceso "
        "mediano -0,481%), PF >= 1,20, aciertos 44-50% con payoff ~1,3 R (R típico 1,0-2,0%, donde el "
        "0,12% pesa 6-12% de R), SR/op >= 0,25. Duración 1-12 h con tope duro en 12: es la hipótesis "
        "más corta de la casa y por eso el filtro de magnitud no es negociable. ~12-20 operaciones por "
        "moneda y año alcista. Racha perdedora esperada ~ ln(600)/ln(1/0,53) ~ 10, y hasta ~17 porque "
        "las ocho monedas comparten la jornada: cuando la mañana de BTC fue falsa, lo fue en todas, y "
        "esta hipótesis entra el mismo día en todas. Exigencia sobre el ingrediente: el exceso sobre "
        "el nulo tiene que CRECER con u (los días de recorrido grande mejor que los flojos, como "
        "reporta la fuente) y la variante que decide a las 14:00 UTC, con dos horas más de jornada "
        "medida y dos menos para cobrarla, tiene que quedar parecida y no mejor: si fuera mucho "
        "mejor, lo que se está cobrando es la sesión americana y no el inventario de la mañana."
    ),
    "refuta_si": (
        "La mata que el exceso sobre entradas al azar de la misma duración y el mismo lado sea <= 0: "
        "ahí no hay efecto intradía, hay beta de la tendencia alcista de la sección, y es exactamente "
        "lo que mató a S1 y al momentum entre monedas. La mata que el signo se invierta —que las "
        "mañanas fuertes sean seguidas por tardes negativas—: querría decir que lo que se mide es "
        "agotamiento y no inventario, y entonces la hipótesis es la contraria y hay que escribirla "
        "así, no retocar umbrales. La mata que no dependa de la hora: si decidir a las 08:00, a las "
        "12:00 o a las 16:00 rinde lo mismo, la ventana no es «la media jornada» sino una media móvil "
        "de 12 barras y esto es momentum de 12 horas, que no necesita ningún reloj. La mata que no "
        "dependa de u: sin filtro de magnitud esto es S2 con velas más grandes y los costos se lo "
        "comen. La mata que convenga estirar max_barras más allá del día (si rinde más con 24 o 48 "
        "barras, el desequilibrio de inventario diario no es el mecanismo: es momentum de varios días "
        "y ya se midió en F018 y en el momentum entre monedas). Y racha perdedora muy por encima de "
        "17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 400,
    "variantes": [
        {"h0": 12, "u": 0.8, "J": 6, "g": 1.0, "f_min": 1.0, "k_tr": 0.0},
        {"h0": 12, "u": 1.2, "J": 6, "g": 1.0, "f_min": 1.0, "k_tr": 0.0},
        {"h0": 12, "u": 0.8, "J": 8, "g": 1.0, "f_min": 1.0, "k_tr": 1.5},
        {"h0": 14, "u": 0.8, "J": 6, "g": 1.0, "f_min": 1.0, "k_tr": 0.0},
    ],
}

VENT_VOL = 240    # 10 días: el volumen normal de la moneda, nunca un umbral absoluto
U_TB = 0.52       # la compra de la mañana cruzó el spread
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060    # más que esto no es una media jornada: es un evento
BARRAS_DIA = 24


def senales(df, h0=12, u=0.8, J=6, g=1.0, f_min=1.0, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    hora = (df["t"] // 3600000) % BARRAS_DIA
    m = int(h0)                                   # las horas ya jugadas de la jornada
    decide = hora == (h0 - 1) % BARRAS_DIA        # la barra que CIERRA a las h0:00
    # c[-m] es el cierre de la barra que abre a las 23:00, o sea el precio de las 00:00 UTC: el origen
    # de la jornada. Si esa barra no es la de las 23:00 hay un hueco de datos y no hay señal.
    alineada = hora.shift(m) == BARRAS_DIA - 1

    ret = c / c.shift(m) - 1.0
    material = ret >= u * (a / c) * np.sqrt(float(m))
    cond = (decide & alineada & (ret > 0) & material).to_numpy()

    vbase = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    hv, lv, cv, av = (h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), a.to_numpy(float))
    vlv, vbv = vol.to_numpy(float), vbase.to_numpy(float)
    tbv, rv = ratio_tb.to_numpy(float), ret.to_numpy(float)
    out = []

    for i in np.flatnonzero(cond):
        i = int(i)
        if i < VENT_VOL + m:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vbv[i]) and vbv[i] > 0):
            continue

        jornada_l = lv[i - m + 1:i + 1]           # las m barras ya cerradas de la media jornada
        jornada_h = hv[i - m + 1:i + 1]
        ael = lv[i - J + 1:i + 1].min()           # el ancla del último empuje líquido de la mañana
        if not (np.isfinite(ael) and ael < ci):
            continue

        q_cal = 0
        q_cal += 1 if np.nanmean(vlv[i - m + 1:i + 1]) >= vbv[i] else 0   # la corriente tuvo gente
        q_cal += 1 if np.nanmean(tbv[i - m + 1:i + 1]) >= U_TB else 0     # y cruzó el spread
        q_cal += 1 if (jornada_h.max() - ci) <= 0.5 * (ci - ael) else 0   # el movimiento no falló
        q_cal += 1 if int(np.argmin(jornada_l)) < m // 2 else 0           # estuvo en pie toda la mañana
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        sl = ael - colchon * ai
        if not np.isfinite(sl) or sl >= ci:
            continue
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:                          # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue

        dtp = g * rv[i]                            # la fuente predice la repetición del recorrido
        if dtp < f_min * d1r:
            continue

        out.append(Senal(i, 1, sl=float(sl), tp=float(ci * (1.0 + dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=BARRAS_DIA - m, tag="F084"))
    return out
