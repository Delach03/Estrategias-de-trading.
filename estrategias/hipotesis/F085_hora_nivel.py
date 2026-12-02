# -*- coding: utf-8 -*-
"""F085 — Un nivel vale lo que valía la subasta que lo hizo: barrer y fallar en el extremo del rango
SOLO si ese extremo se imprimió en una hora líquida (1h, RANGO, los dos lados).

LA CANTIDAD NUEVA: LA HORA DEL DÍA EN QUE SE CREÓ EL NIVEL

Las 84 hipótesis anteriores tomaron sus niveles de un máximo o mínimo móvil, de un VWAP, de un número
redondo, del volumen por precio, del coste de una cohorte, de un racimo de pivotes o de la sesión de
Asia. Todas trataron el nivel como un PRECIO: un número, sin historia. Pero cada nivel tiene una
partida de nacimiento que el dato de 1h conserva entera —en qué barra se imprimió y, por lo tanto, a
qué hora UTC— y nadie la miró.

Importa porque un máximo de 36 horas no es un hecho homogéneo:

    Impreso a las 04:00 UTC, es el precio al que unas pocas órdenes barrieron un libro vacío. No hubo
    subasta: hubo ausencia de contraparte. Nadie acordó nada ahí.
    Impreso a las 15:00 UTC, es el precio en el que la oferta frenó a la demanda con todo el mundo
    mirando. Ahí hubo una subasta de verdad, y la gente que la perdió sabe dónde está.

La diferencia no es estética: decide si el nivel tiene dueños. Un nivel con dueños es un nivel que se
defiende —y que, cuando se pincha y el precio vuelve adentro, deja a los que compraron la ruptura sin
nadie detrás—. Un nivel sin dueños no tiene por qué contener nada, y pincharlo no informa.

LO QUE ESTA CASA YA MIDIÓ, Y POR QUÉ APUNTA EN ESTA DIRECCIÓN

F068_barrido_asia usó el máximo y el mínimo de las 00:00-08:00 UTC COMO nivel y fue una de las peores
de la biblioteca: n=1.932, E=-0,192%, PF 0,75, 2/8 monedas. La lectura corriente de ese resultado es
«los barridos de niveles no sirven». Esta hipótesis propone la otra lectura, que es la que el
mecanismo predice: los niveles de la madrugada son los PEORES niveles que se pueden elegir, porque se
hicieron sin subasta, y F068 no midió que los barridos no sirven sino que barrer un libro vacío no es
barrer nada. Si eso es cierto, el mismo gatillo sobre niveles de hora líquida tiene que rendir lo
contrario.

DE DÓNDE SALE EL GATILLO Y QUÉ CAMBIA

Se hereda de F053_techo_rentado, la mejor RANGO de la casa: barrido del extremo del rango con cierre
de vuelta adentro y sin agresión taker confirmando (n=156, E=+0,510%, PF 1,42, p_nulo 0,01, 7/8
monedas, falla SOLO C3, o sea le falta Sharpe por operación). Que falle únicamente C3 dice exactamente
qué le falta: SELECTIVIDAD, no otra idea. Y el mecanismo pedía esta selectividad de antemano —un
barrido solo informa si el nivel barrido era un precio de subasta—, no es un parámetro elegido mirando
el resultado.

Los dos cambios respecto de la madre, los dos por el mismo motivo:

1. **Sale `funding` y entra la hora de creación.** El alquiler acumulado de la cohorte larga es una
   razón para que el techo falle, pero solo existe con dato de derivados: recortaba el entrenamiento a
   ~2 años en 7 de las 8 monedas y dejaba n=156, insuficiente para C1 en walk-forward. La hora de
   creación está en el timestamp: cuatro años completos, ocho monedas, cero NaN.
2. **Entran los dos lados.** F053 operó solo el techo porque el funding solo acusa a los largos. La
   partida de nacimiento de un nivel no tiene signo: un piso impreso a las 04:00 UTC es tan hueco
   como un techo de las 04:00, y el lado lo decide cuál extremo se barrió, nunca una etiqueta.

QUIÉN PIERDE, EXACTAMENTE

1. **El que compró la ruptura del extremo.** Entró arriba de un nivel que una subasta líquida había
   fijado, sin que esa subasta se repitiera: el precio volvió adentro en la misma hora y su posición
   quedó con el peor precio del rango y sin ningún comprador agresivo que lo acompañe (es lo que mide
   el flujo taker del gatillo). Su stop está del otro lado del extremo, a pocos puntos básicos.
2. **El que puso la orden de ruptura sin mirar quién hizo el nivel.** Es la parte mecánica: miles de
   órdenes stop-buy esperan arriba de un máximo visible, y un pinchazo las ejecuta a todas. El que
   las dejó no distinguió el máximo que fijó una subasta del que fijó un libro vacío, porque los dos
   se ven igual en el gráfico. El primero devuelve el precio; el segundo, a veces, no.

POR QUÉ NO SE ARBITRA: el timestamp de cada barra es el dato más público que existe y nadie lo usa
así, porque la herramienta estándar entrega el nivel sin su hora —un máximo móvil es un número, y
ningún panel dice a qué hora nació—. Para corregirlo habría que dejar de poner órdenes de ruptura
arriba de los máximos de la madrugada, y eso exige distinguir dos cosas que en la pantalla son
idénticas.

LO QUE NO ES

- NO es F068_barrido_asia: ahí el nivel ES el extremo de la sesión de Asia (un rango horario fijo,
  recalculado cada día). Acá el nivel es el extremo del rango de N horas, se tome a la hora que se
  tome, y la hora solo se usa para ACEPTAR o DESCARTAR el nivel. Las dos hipótesis se contradicen:
  F068 compraba la importancia de los niveles de madrugada, ésta los tira a la basura.
- NO es F062_hora_fina ni F041: ahí la hora entra como propiedad de la barra que opera (su volumen
  normal, su sesión). Acá la hora que importa no es la de la entrada —puede ser cualquiera— sino la de
  una barra PASADA que ya nadie mira, la que imprimió el nivel.
- NO es F071_area_valor: el volumen por precio dice cuánto se negoció en una banda sumando todo el
  período; esto dice en qué momento del día se fijó UN precio. Un máximo impreso en la madrugada
  puede tener mucho volumen acumulado debajo y seguir siendo un máximo hueco.
- Si el resultado no depende de la hora de creación, esta hipótesis es F053 sin funding y con dos
  lados, y no agrega nada: es la primera línea de `refuta_si`.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F085_hora_nivel",
    "seccion": "RANGO",
    "deriva_de": "F053_techo_rentado",
    "mecanismo": (
        "Cantidad nueva: la HORA DEL DÍA EN QUE SE CREÓ EL NIVEL. Las 84 anteriores tomaron sus "
        "niveles de un extremo móvil, un VWAP, un número redondo, el volumen por precio, el coste de "
        "una cohorte, un racimo de pivotes o la sesión de Asia, y todas trataron el nivel como un "
        "PRECIO: un número sin historia. Pero cada nivel tiene partida de nacimiento y el dato de 1h "
        "la conserva entera (en qué barra se imprimió y a qué hora UTC), y nadie la miró. Importa "
        "porque un máximo de 36 horas no es un hecho homogéneo: impreso a las 04:00 UTC es el precio "
        "al que unas pocas órdenes barrieron un libro vacío —no hubo subasta, hubo ausencia de "
        "contraparte, nadie acordó nada ahí—, e impreso a las 15:00 UTC es el precio en el que la "
        "oferta frenó a la demanda con todo el mundo mirando, una subasta de verdad cuyos perdedores "
        "saben dónde está. Eso decide si el nivel tiene dueños: un nivel con dueños se defiende, y "
        "cuando se pincha y el precio vuelve adentro deja a los que compraron la ruptura sin nadie "
        "detrás; un nivel sin dueños no tiene por qué contener nada y pincharlo no informa. Esta casa "
        "ya midió algo que apunta acá: F068_barrido_asia usó el máximo y el mínimo de 00:00-08:00 UTC "
        "COMO nivel y fue de las peores de la biblioteca (n=1.932, E=-0,192%, PF 0,75, 2/8 monedas). "
        "La lectura corriente es «los barridos de niveles no sirven»; la que predice el mecanismo es "
        "que los niveles de madrugada son los PEORES que se pueden elegir porque se hicieron sin "
        "subasta, y que F068 no midió que barrer no sirve sino que barrer un libro vacío no es barrer "
        "nada. Si eso es cierto, el mismo gatillo sobre niveles de hora líquida rinde lo contrario. El "
        "gatillo se hereda de F053_techo_rentado, la mejor RANGO de la casa (barrido del extremo con "
        "cierre de vuelta adentro y sin agresión taker confirmando: n=156, E=+0,510%, PF 1,42, p_nulo "
        "0,01, 7/8 monedas, falla SOLO C3). Que falle únicamente C3 dice qué le falta: SELECTIVIDAD, "
        "no otra idea; y el mecanismo pedía esta selectividad de antemano —un barrido solo informa si "
        "el nivel barrido era un precio de subasta—, no es un parámetro elegido mirando el resultado. "
        "Dos cambios respecto de la madre por el mismo motivo: (1) sale funding y entra la hora de "
        "creación, porque el alquiler acumulado de la cohorte larga solo existe con derivados y "
        "recortaba el entrenamiento a ~2 años en 7 de 8 monedas dejando n=156, insuficiente para C1 en "
        "walk-forward, mientras la hora está en el timestamp (cuatro años, ocho monedas, cero NaN); "
        "(2) entran los dos lados, porque F053 operó solo el techo ya que el funding solo acusa a los "
        "largos, y la partida de nacimiento de un nivel no tiene signo: un piso impreso a las 04:00 es "
        "tan hueco como un techo de las 04:00, y el lado lo decide cuál extremo se barrió. Pierden (1) "
        "el que compró la ruptura del extremo, que entró arriba de un nivel fijado por una subasta "
        "líquida sin que la subasta se repitiera, se quedó con el peor precio del rango y sin ningún "
        "comprador agresivo acompañándolo —es lo que mide el flujo taker del gatillo— y tiene el stop "
        "del otro lado del extremo a pocos puntos básicos, y (2) el que deja la orden de ruptura sin "
        "mirar quién hizo el nivel: miles de stop-buy esperan arriba de un máximo visible y un "
        "pinchazo las ejecuta todas, y el que las dejó no distinguió el máximo que fijó una subasta "
        "del que fijó un libro vacío porque los dos se ven igual en el gráfico. No se arbitra porque "
        "el timestamp es el dato más público que existe y nadie lo usa así: la herramienta estándar "
        "entrega el nivel sin su hora (un máximo móvil es un número y ningún panel dice a qué hora "
        "nació), y corregirlo exige dejar de operar rupturas de máximos de madrugada, o sea distinguir "
        "dos cosas que en la pantalla son idénticas. No es F068, donde el nivel ES el extremo de un "
        "rango horario fijo recalculado cada día: acá el nivel es el extremo del rango de N horas, se "
        "tome a la hora que se tome, y la hora solo ACEPTA o DESCARTA el nivel (las dos se "
        "contradicen: F068 compraba la importancia de los niveles de madrugada y ésta los tira). No es "
        "F062 ni F041, donde la hora es propiedad de la barra que opera: acá la hora que importa no es "
        "la de la entrada, que puede ser cualquiera, sino la de una barra PASADA que ya nadie mira. No "
        "es F071: el volumen por precio dice cuánto se negoció en una banda sumando el período, y esto "
        "dice en qué momento del día se fijó UN precio —un máximo de madrugada puede tener mucho "
        "volumen debajo y seguir siendo hueco—."
    ),
    "regla": (
        "En 1h, sección RANGO, los dos lados. Rango vigente: techo = máximo de las N barras anteriores "
        "(sin la barra actual) y piso = mínimo de las N anteriores. Barrido con falla EN LA MISMA "
        "BARRA (upthrust/spring clásico, todo con la barra ya cerrada): arriba, h > techo y c < techo "
        "y c < o y tbuy/vol <= u_tb (el pinchazo no lo acompañó compra agresiva); abajo, l < piso y "
        "c > piso y c > o y tbuy/vol >= 1 - u_tb. Filtro nuevo: se identifica la barra que imprimió el "
        "nivel —la aparición MÁS RECIENTE del máximo (o del mínimo) dentro de esas N barras— y se pide "
        "que su hora UTC caiga en la ventana líquida [h_ini, h_ini + h_dur): si el nivel se hizo fuera "
        "de ella, no hay señal. Entrada en la apertura de la barra siguiente, con enfriamiento de 6 "
        "barras. Calidad Q por señal, cuatro chequeos: el volumen de la barra que creó el nivel >= su "
        "mediana de 20 (hubo subasta, no solo hora); el nivel tiene al menos 6 barras de antigüedad "
        "(algo de hace dos horas no es un nivel); el cierre del barrido quedó en el tercio del rango "
        "de su barra opuesto al pinchazo (rechazo limpio y no un cierre en el medio); y el rango de la "
        "barra del barrido <= 1,2 ATR (si es mayor hay expansión, que es la firma de una ruptura de "
        "verdad y no de un pinchazo). Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; con 1, 1,5; con 0 no "
        "se entra. SL = extremo de la barra del barrido ∓ colchón x ATR: va más allá de la mecha, que "
        "es la única defensa contra el stop por toque. Objetivo estructural: el centro del rango, "
        "0,5 x (techo + piso), que es el precio al que el rango devuelve lo que pinchó; se rechaza la "
        "señal si no está a f_min veces el riesgo —y no se recorta el objetivo para que entre, porque "
        "eso sería aceptar barridos del extremo con el precio ya en el medio del rango—. 1R se "
        "ensancha hasta 0,6% si queda más chico (nunca se achica) y se rechaza arriba de 6%. Vigencia "
        "72 barras (3 días): un rango que no devolvió el pinchazo en tres días dejó de ser el rango."
    ),
    "prediccion": (
        "n entre 400 y 900 en entrenamiento LATERAL sumando las 8 monedas: 420 días laterales x 8 = "
        "3.360 días-moneda por ~0,08 barridos con falla por día-moneda y lado (x2 lados) por ~0,42 de "
        "la ventana líquida (10 horas de 24) → ~0,07 por día-moneda. Es 3 a 5 veces la n=156 de la "
        "madre, y el aumento viene de los dos cambios estructurales (los dos lados y los cuatro años "
        "completos en lugar de los dos que permitía funding), no de aflojar el gatillo. En "
        "walk-forward 221 x 8 = 1.768 días-moneda → n ~ 125-220, sobre C1 (100), que es justamente lo "
        "que la madre no podía alcanzar. E > +0,55% neto por operación (la madre dio +0,510% sin el "
        "filtro de hora; si el filtro no sube la cifra, no sirve), PF >= 1,35, aciertos 44-50% con "
        "payoff ~1,6 R (R típico 1,2-2,5%, donde el 0,12% pesa 5-10% de R), SR/op >= 0,25 contra el "
        "+0,150 de la madre: subir el Sharpe por operación es el único objetivo de esta derivación y "
        "es el único criterio que la justifica. Reparto de salidas: SL por debajo del 40%. Duración "
        "esperada 8-40 h; ~8-14 operaciones por moneda y año lateral. Racha perdedora esperada ~ "
        "ln(600)/ln(1/0,53) ~ 10, y hasta ~17 porque las ocho monedas comparten el rango y el reloj: "
        "la hora líquida es la misma para todas. Exigencia sobre el ingrediente: el exceso sobre el "
        "nulo de las señales con nivel de hora líquida tiene que ser MAYOR que el de las señales que "
        "el filtro descarta, y el reparto por lado tiene que ser parecido (si solo funciona el techo, "
        "lo que informa es el funding de la madre y no la hora)."
    ),
    "refuta_si": (
        "La mata que el resultado no dependa de la hora de creación: si las señales con nivel de "
        "madrugada rinden igual o mejor, esto es F053 sin funding y con dos lados, la cantidad nueva "
        "es un adorno y además queda refutada la lectura que esta hipótesis hace de F068. La mata que "
        "no dependa de h_dur: si aceptar 16 horas rinde lo mismo que aceptar 10, «hora líquida» no "
        "está midiendo ninguna subasta, está midiendo que la mayoría de las barras caen de día. La "
        "mata que el lado largo (barrido del piso) sea negativo mientras el corto gana: querría decir "
        "que lo que la madre cobraba era la sangría de funding de los largos y no la calidad del "
        "nivel, y entonces el mecanismo de esta hipótesis es falso aunque la estrategia quede "
        "rentable. La mata que el SL se coma más del 45% de las salidas con el colchón ancho: ahí el "
        "pinchazo de un nivel líquido es una ruptura de verdad y la premisa está al revés. La mata que "
        "n no llegue a 100 en walk-forward, que sería el mismo fracaso de la madre con otra cara. Y "
        "racha perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 200,
    "variantes": [
        {"N": 36, "h_ini": 12, "h_dur": 10, "u_tb": 0.45, "f_min": 1.2, "k_tr": 0.0},
        {"N": 48, "h_ini": 12, "h_dur": 10, "u_tb": 0.45, "f_min": 1.2, "k_tr": 0.0},
        {"N": 36, "h_ini": 8, "h_dur": 12, "u_tb": 0.45, "f_min": 1.2, "k_tr": 0.0},
        {"N": 36, "h_ini": 12, "h_dur": 10, "u_tb": 0.45, "f_min": 1.2, "k_tr": 1.5},
    ],
}

VENT_VOL = 20       # la subasta normal de la moneda: volumen de la barra que creó el nivel
ANTIG_MIN = 6       # un precio de hace dos horas no es un nivel
COLCHON_EXP = 1.2   # barra del barrido por encima de esto: expansión, no pinchazo
ENFRIA = 6          # entre señales
MIN_1R = 0.006      # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060      # más que esto no es un barrido, es una ruptura
MAX_B = 72          # 3 días: un rango que no devolvió el pinchazo dejó de ser el rango


def _ultima_aparicion(ventana, buscar_max):
    """Índice (dentro de la ventana) de la aparición MÁS RECIENTE del extremo: la última vez que ese
    precio se defendió es la que dejó los dueños del nivel."""
    rev = ventana[::-1]
    pos = int(np.argmax(rev) if buscar_max else np.argmin(rev))
    return ventana.size - 1 - pos


def senales(df, N=36, h_ini=12, h_dur=10, u_tb=0.45, f_min=1.2, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    techo = h.rolling(N, min_periods=N).max().shift(1)      # el rango vigente, sin la barra que pincha
    piso = l.rolling(N, min_periods=N).min().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    # barrido y falla en la MISMA barra cerrada: pincha el extremo y cierra adentro, sin flujo que acompañe
    arriba = (h > techo) & (c < techo) & (c < o) & (ratio_tb <= u_tb)
    abajo = (l < piso) & (c > piso) & (c > o) & (ratio_tb >= 1.0 - u_tb)

    hora = ((df["t"] // 3600000) % 24).to_numpy()
    vmed = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)

    hv, lv, cv, av = (h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), a.to_numpy(float))
    tv, pv = techo.to_numpy(float), piso.to_numpy(float)
    vlv, vmv = vol.to_numpy(float), vmed.to_numpy(float)
    ar, ab = arriba.to_numpy(), abajo.to_numpy()
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(ar | ab):
        i = int(i)
        if i < N + VENT_VOL or i - ult_i < ENFRIA:
            continue
        d = -1 if ar[i] else 1
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(tv[i]) and np.isfinite(pv[i])):
            continue

        # la barra que imprimió el nivel y la hora UTC a la que lo hizo
        ventana = hv[i - N:i] if d < 0 else lv[i - N:i]
        j = i - N + _ultima_aparicion(ventana, d < 0)
        if ((int(hora[j]) - int(h_ini)) % 24) >= int(h_dur):
            continue                                  # nivel hecho en el libro vacío: no informa

        rango = hv[i] - lv[i]
        q_cal = 0
        q_cal += 1 if (np.isfinite(vmv[j]) and vlv[j] >= vmv[j]) else 0   # hubo subasta, no solo hora
        q_cal += 1 if (i - j) >= ANTIG_MIN else 0                        # el nivel tiene edad
        if rango > 0:                                                    # rechazo limpio en su barra
            borde = (ci - lv[i]) if d < 0 else (hv[i] - ci)
            q_cal += 1 if borde <= 0.33 * rango else 0
        q_cal += 1 if rango <= COLCHON_EXP * ai else 0                   # pinchazo, no expansión
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        ael = hv[i] if d < 0 else lv[i]               # el extremo de la mecha del barrido
        sl = ael - d * colchon * ai
        if not np.isfinite(sl) or d * (ci - sl) <= 0:
            continue
        d1r = abs(sl - ci) / ci
        if d1r < MIN_1R:                              # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * MIN_1R)
        if d1r > MAX_1R:
            continue

        medio = 0.5 * (tv[i] + pv[i])                 # el rango devuelve lo que pinchó: su centro
        if d * (medio - ci) < f_min * d1r * ci:
            continue

        out.append(Senal(i, d, sl=float(sl), tp=float(medio),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F085"))
        ult_i = i
    return out
