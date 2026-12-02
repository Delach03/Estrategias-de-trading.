# -*- coding: utf-8 -*-
"""F079 — El depósito de stops ajenos como OBJETIVO: vender el máximo descendente confirmado cuando
hay un racimo de mínimos de swing al alcance (1h, VENTAS, solo cortos).

LA CANTIDAD NUEVA: CUÁNTOS MÍNIMOS DE SWING COMPARTEN LA MISMA BANDA DE PRECIO

Las 78 hipótesis anteriores tomaron el nivel de un extremo móvil, de un VWAP, de un número redondo,
de la sesión de Asia, del volumen por precio o del coste de una cohorte. Ninguna midió la
AGLOMERACIÓN de estructura: cuántos mínimos de swing CONFIRMADOS de las últimas M barras caen dentro
de una misma banda de `b` ATR. (F073 fue la primera en contar toques, pero contaba visitas a un nivel
dado; acá el nivel no se da: lo construye el racimo.)

Importa porque el stop protector de un largo se pone debajo del último mínimo de swing. Eso no es una
teoría: es la instrucción que da cualquier manual, el rulebook de esta casa incluido (§7.1, AEL). Si
tres o cuatro mínimos de swing distintos quedaron en la misma banda estrecha, los stops de tres o
cuatro cohortes de largos que entraron en momentos distintos están apilados en los mismos 40 puntos
básicos. Eso es un depósito de órdenes de venta a mercado, condicionadas y acumuladas, cuyo precio de
disparo se puede leer desde afuera contando pivotes.

EL MECANISMO: EL DEPÓSITO ES UN IMÁN, Y SE USA COMO OBJETIVO — NO COMO GATILLO

Acá está la diferencia con todo lo que se probó. Las hipótesis de liquidez de este laboratorio
reaccionaron al barrido (F001 cascada, F068 barrido de Asia, F053 barrido del techo): esperaban el
evento y operaban después. La fuente de cascadas (`_fuentes/Liquidaciones Liquidation Cascades
Branching And Timing.txt`) muestra por qué eso no puede andar en barras de 1 h: el 87,8% del flujo
forzado ocurre en 30 minutos, así que cuando la barra cierra ya pasó todo. F001 y F060 murieron de
eso.

Esta hipótesis invierte el uso. El depósito no es el gatillo: es el DESTINO. Se entra arriba, antes
de que nada se dispare, y el racimo de stops es el objetivo de la operación —el lugar al que el
mercado tiene un motivo mecánico para ir, porque ahí hay flujo de venta esperando que se alimenta a
sí mismo—. Lo que se cobra es el viaje hasta el imán, no la cascada. Y se sale en el BORDE SUPERIOR
del racimo: al primer stop del depósito, antes del desorden, que es donde está el comprador que dejó
órdenes limitadas debajo del pozo esperando justamente la cascada. Esa es la parte del movimiento que
se puede ejecutar con 0,12% de costo y sin pedirle al motor que acierte un caos de 30 minutos.

EL GATILLO: EL MÁXIMO DESCENDENTE CONFIRMADO (SEGUNDO MOVIMIENTO, NO PRIMERO)

Un pivote alto de `k` barras recién EXISTE en la barra `j+k`: ahí se sabe que el rebote terminó. Si
ese máximo quedó debajo del máximo de swing anterior, el rebote fracasó más abajo que el anterior y
la estructura de máximos sigue descendiendo. Ese es el momento con la mejor relación entre el riesgo
(el stop va arriba del máximo que acaba de confirmarse, a pocas barras) y el camino libre (todo lo
que separa el precio del depósito). No se entra en el primer quiebre de nada.

QUIÉN PIERDE, EXACTAMENTE

1. **El largo cuyo stop está en el montón.** No pierde por estar equivocado sobre el activo: pierde
   porque puso su orden donde la pusieron todos, y un flujo que se ejecuta junto se ejecuta peor. Su
   venta es obligada, es a mercado y su precio es conocido de antemano por quien cuente pivotes.
2. **El que compra arriba del depósito.** Compra un retroceso en tendencia bajista teniendo debajo,
   a pocos ATR, un pozo de liquidez que el mercado va a visitar. Está largo contra el único flujo del
   mercado que no se cansa ni cambia de opinión.

POR QUÉ NO SE ARBITRA: el que quisiera arbitrarlo tendría que comprar justo arriba de un depósito de
stops, o retirar su stop de ahí, y la segunda cosa es exactamente lo que nadie hace porque el stop
está ahí por una razón técnica correcta (debajo del mínimo que invalida su idea). El nivel es
público-pero-no-publicado: cualquiera puede contar pivotes y casi nadie lo hace; lo que se mira es el
último mínimo, no cuántos mínimos comparten banda.

UNA SOLA IDEA, Y ES DELIBERADO

La ventaja es el depósito; el máximo descendente confirmado es su gatillo y la Q elige el colchón. No
se apila una segunda familia: F046 apiló seis condiciones y se quedó con n=20, y VENTAS tiene 42 días
bajistas en walk-forward, así que cada filtro extra es un riesgo directo de no llegar a C1. No usa
ningún derivado: los 4 años completos de entrenamiento en las 8 monedas, sin NaN.

LO QUE NO ES

- NO es S1 Donchian ni F068: no se rompe ni se barre nada para entrar, y el nivel no es un extremo de
  ventana sino el centro de un racimo. Si el resultado no depende de `m` (el tamaño del racimo), esta
  hipótesis ES una venta de retroceso en tendencia y está muerta: está en `refuta_si`.
- NO es F073_bid_gastado, que cuenta toques de un nivel dado y mide la venta agresiva absorbida
  adentro. Acá no se cuenta ninguna visita: se cuenta cuántas ESTRUCTURAS distintas dejaron su borde
  en la misma banda, y el racimo se usa como objetivo y no como lugar de entrada.
- NO es F071_area_valor: el racimo no tiene nada que ver con el volumen negociado por precio. Un
  depósito de stops está, por definición, donde NO se negoció (debajo de los mínimos).
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F079_iman",
    "seccion": "VENTAS",
    "mecanismo": (
        "Cantidad nueva: la AGLOMERACIÓN de estructura. Cuántos mínimos de swing CONFIRMADOS de las "
        "últimas M barras caen dentro de una misma banda de b ATR. Las 78 anteriores tomaron el nivel "
        "de un extremo móvil, un VWAP, un número redondo, la sesión de Asia, el volumen por precio o "
        "el coste de una cohorte; ninguna midió cuántas estructuras distintas comparten banda (F073 "
        "contó toques, pero de un nivel dado: acá el nivel no se da, lo construye el racimo). Importa "
        "porque el stop protector de un largo va debajo del último mínimo de swing, que es la "
        "instrucción de cualquier manual y del rulebook de esta casa (§7.1, AEL): si tres o cuatro "
        "mínimos de swing distintos quedaron en la misma banda estrecha, los stops de tres o cuatro "
        "cohortes que entraron en momentos distintos están apilados en los mismos 40 puntos básicos. "
        "Es un depósito de órdenes de venta a mercado, condicionadas y acumuladas, cuyo precio de "
        "disparo se lee desde afuera contando pivotes. La diferencia con todo lo probado: las "
        "hipótesis de liquidez de acá REACCIONARON al barrido (F001, F068, F053) y la fuente de "
        "cascadas explica por qué no puede andar en 1h (87,8% del flujo forzado en 30 minutos: cuando "
        "la barra cierra ya pasó todo; de eso murieron F001 y F060). Esta invierte el uso: el depósito "
        "no es el gatillo, es el DESTINO. Se entra arriba, antes de que nada se dispare, y el racimo "
        "es el objetivo: el lugar al que el mercado tiene un motivo mecánico para ir porque ahí hay "
        "venta esperando que se alimenta a sí misma. Se cobra el viaje hasta el imán, no la cascada, y "
        "se sale en el BORDE SUPERIOR del racimo —al primer stop, antes del desorden, donde espera el "
        "comprador con limitadas debajo del pozo—: es la parte del movimiento ejecutable con 0,12% de "
        "costo sin pedirle al motor que acierte un caos de 30 minutos. Gatillo: un pivote alto de k "
        "barras recién EXISTE en la barra j+k, y si quedó debajo del máximo de swing anterior el "
        "rebote fracasó más abajo que el previo; ahí el stop va arriba de un máximo de pocas barras y "
        "el camino libre es todo lo que separa el precio del depósito. Pierden (1) el largo cuyo stop "
        "está en el montón, que no pierde por estar equivocado sobre el activo sino porque puso su "
        "orden donde la pusieron todos, y un flujo que se ejecuta junto se ejecuta peor, y (2) el que "
        "compra arriba del depósito, largo contra el único flujo que no se cansa ni cambia de opinión. "
        "No se arbitra porque habría que comprar justo arriba del pozo o retirar el stop de ahí, y eso "
        "nadie lo hace: el stop está en el lugar técnicamente correcto. No es S1 ni F068 (no se rompe "
        "ni se barre nada para entrar y el nivel no es un extremo de ventana), no es F073 (ahí se "
        "cuentan visitas a un nivel y se entra en él; acá se cuentan estructuras y el racimo es el "
        "objetivo) y no es F071 (un depósito de stops está, por definición, donde NO se negoció)."
    ),
    "regla": (
        "En 1h (VENTAS, solo cortos). Pivotes confirmados sin mirar adelante: el mínimo de la barra "
        "j es pivote si es el menor de las 2k+1 barras centradas en j, y se CONFIRMA en la barra j+k "
        "(ídem máximos). Pivotes separados por menos de 2k+1 barras se cuentan como uno (se conserva "
        "el más extremo). Depósito: entre los mínimos de swing confirmados en las últimas M barras que "
        "estén al menos 1 ATR debajo del cierre, se busca la banda de b ATR que contenga MÁS pivotes "
        "(entre empates, la más cercana al precio); hace falta un racimo de al menos m pivotes y que "
        "su borde superior esté a 8 ATR o menos (el imán tiene que estar al alcance). Gatillo: en la "
        "barra que confirma un pivote ALTO cuyo precio es menor que el del pivote alto anterior "
        "(máximo descendente) → corto en la apertura siguiente, con enfriamiento de 6 barras. Calidad "
        "Q por señal: volumen >= su mediana de 20, tbuy/vol <= 0,45, cierre en el tercio inferior de "
        "su rango y volumen medio de la pierna del rebote <= la mediana de 20 (el rebote se hizo sin "
        "participación: la oferta de arriba no tuvo que esforzarse). Con 3-4 de 4, colchón 1,0 ATR; "
        "con 2, 1,25; con 1, 1,5; con 0 no se entra. SL = AEL + colchón·ATR con AEL = máximo de las "
        "2k+1 barras del pivote recién confirmado (si lo supera, el máximo no era descendente). "
        "Objetivo: el borde SUPERIOR del racimo, o sea el más alto de los mínimos de swing que lo "
        "forman. Se rechaza si el objetivo no está a f_min veces el riesgo, si 1R < 0,6% (se ensancha "
        "hasta ahí, nunca se achica) o si 1R > 6,0%. Vigencia 120 barras (5 días): el imán tiene "
        "fecha, porque un racimo que el precio no visitó en una semana deja de ser el pozo más cercano."
    ),
    "prediccion": (
        "n entre 400 y 900 en entrenamiento BAJISTA sumando las 8 monedas: ~0,25 señales por moneda y "
        "día bajista (un máximo descendente confirmado con racimo al alcance pasa cada 3-4 días por "
        "moneda) × 334 días bajistas × 8; no usa derivados, así que cuentan los 4 años completos. En "
        "walk-forward hay 42 días bajistas × 8 = 336 días-moneda → n ~ 85-120, en el límite de C1 "
        "(100): es el riesgo declarado de la sección y por eso la regla tiene una sola condición "
        "además del gatillo. E > +0,35% neto por operación, PF >= 1,30, aciertos 52-58% con payoff "
        "~1,1 R (R típico 1,2-2,5%, donde el 0,12% pesa 5-10% de R), SR/op >= 0,25. El perfil tiene "
        "que ser el contrario al de F075: muchos aciertos chicos al objetivo y pocas pérdidas, porque "
        "el objetivo es corto y mecánico. Duración esperada 10-40 h. ~12-20 operaciones por moneda y "
        "año bajista. Racha perdedora esperada ~ ln(600)/ln(1/0,45) ~ 8, y hasta ~15 por el régimen "
        "compartido entre las 8 monedas. Exigencia sobre el ingrediente: el exceso sobre el nulo tiene "
        "que CRECER con m (4 pivotes mejor que 3) y caer si se ensancha b hasta que 'racimo' deje de "
        "significar algo."
    ),
    "refuta_si": (
        "La mata que el resultado no dependa de m: con m=1 esto es vender un máximo descendente con "
        "objetivo en el último mínimo, que es una venta de retroceso en tendencia (S1) y está muerta; "
        "si m=1 rinde igual que m=4, el depósito no existe. La mata que el precio llegue al objetivo "
        "con la misma frecuencia que a una banda de control a la misma distancia SIN racimo: ahí lo "
        "que se cobra es la distancia, no el imán (es el mismo test que C8 hace con el azar, pero "
        "sobre el nivel). La mata que la mayoría de las operaciones muera en SL: el máximo recién "
        "confirmado más el colchón debería contener mientras el precio busca el pozo; si no contiene, "
        "el rebote no había terminado y el pivote de k barras es demasiado corto. La mata que convenga "
        "sistemáticamente poner el objetivo DEBAJO del racimo en lugar de en su borde superior: "
        "querría decir que la cascada se puede perseguir en 1h, y eso ya se refutó dos veces (F001, "
        "F060). La mata que n no llegue a 100 en walk-forward (fracaso de muestra de la sección, no "
        "del mecanismo: el mismo depósito existe en RANGO y ahí hay 221 días). Y racha perdedora muy "
        "por encima de 15 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 900,
    "variantes": [
        {"k": 3, "M": 480, "m": 3, "b": 0.5, "f_min": 1.0, "k_tr": 0.0},
        {"k": 3, "M": 480, "m": 4, "b": 0.5, "f_min": 1.0, "k_tr": 0.0},
        {"k": 4, "M": 600, "m": 3, "b": 0.75, "f_min": 1.0, "k_tr": 0.0},
        {"k": 3, "M": 480, "m": 3, "b": 0.5, "f_min": 1.0, "k_tr": 1.0},
    ],
}

VENT_VOL = 20     # el volumen normal de la moneda
D_MIN = 1.0       # el racimo tiene que estar al menos esto (en ATR) debajo del cierre
D_MAX = 8.0       # y como máximo esto: un imán más lejos no es el pozo más cercano
ENFRIA = 6        # entre señales
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060    # más que esto no es un máximo descendente: es el movimiento entero
MAX_B = 120       # 5 días: el imán tiene fecha de vencimiento


def _pivotes(serie_ext, conf, k, extremo_bajo):
    """Lista (barra_de_confirmación, precio) de pivotes ya confirmados, fusionando los que están a
    menos de 2k+1 barras entre sí (se conserva el más extremo). Nada depende de barras futuras:
    el pivote en j se publica en la barra j+k."""
    salida = []
    for t in np.flatnonzero(conf):
        t = int(t)
        if t - k < 0:
            continue
        pr = float(serie_ext[t - k])
        if not np.isfinite(pr):
            continue
        if salida and t - salida[-1][0] < 2 * k + 1:
            mejor = pr < salida[-1][1] if extremo_bajo else pr > salida[-1][1]
            if mejor:
                salida[-1] = (t, pr)
            continue
        salida.append((t, pr))
    return salida


def senales(df, k=3, M=480, m=3, b=0.5, f_min=1.0, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    w = 2 * k + 1

    # pivote confirmado EN la barra t: el extremo de las w barras que terminan en t está en el centro
    conf_bajo = (l.rolling(w, min_periods=w).min() == l.shift(k))
    conf_alto = (h.rolling(w, min_periods=w).max() == h.shift(k))

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av = a.to_numpy(float)
    vmed = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)
    vlv, vmv = vol.to_numpy(float), vmed.to_numpy(float)
    tbv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)

    pisos = _pivotes(lv, conf_bajo.to_numpy(), k, True)
    techos = _pivotes(hv, conf_alto.to_numpy(), k, False)
    if len(pisos) < m or len(techos) < 2:
        return []
    t_pisos = np.array([p[0] for p in pisos])
    pr_pisos = np.array([p[1] for p in pisos])

    ult_i = -10 ** 9
    out = []

    for n_t in range(1, len(techos)):
        i, pr_alto = techos[n_t]
        if pr_alto >= techos[n_t - 1][1]:      # no es un máximo DESCENDENTE
            continue
        if i < M + w or i - ult_i < ENFRIA:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        # los mínimos de swing publicados en las últimas M barras que están debajo del precio
        ini = np.searchsorted(t_pisos, i - M, side="right")
        fin = np.searchsorted(t_pisos, i, side="right")
        cand = pr_pisos[ini:fin]
        cand = cand[cand <= ci - D_MIN * ai]
        if cand.size < m:
            continue

        # la banda de b ATR con MÁS pivotes; entre empates, la más cercana al precio
        banda = b * ai
        mejor_cnt, mejor_hi = 0, np.nan
        for x in np.sort(cand)[::-1]:
            dentro = cand[(cand >= x) & (cand <= x + banda)]
            if dentro.size > mejor_cnt:
                mejor_cnt, mejor_hi = dentro.size, float(dentro.max())
        if mejor_cnt < m or not np.isfinite(mejor_hi):
            continue
        if (ci - mejor_hi) > D_MAX * ai:       # el imán no está al alcance
            continue

        rango = hv[i] - lv[i]
        q_cal = 0
        q_cal += 1 if vlv[i] >= vmv[i] else 0                             # el giro tuvo gente
        q_cal += 1 if tbv[i] <= 0.45 else 0                               # venta agresiva
        q_cal += 1 if rango > 0 and (ci - lv[i]) <= 0.33 * rango else 0   # cerró en el tercio bajo
        pierna = vlv[i - 2 * k:i - k + 1]
        q_cal += 1 if pierna.size and np.nanmean(pierna) <= vmv[i] else 0  # rebote sin participación
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        ael = hv[i - 2 * k:i + 1].max()        # el máximo recién confirmado, en barras cerradas
        sl = ael + colchon * ai
        if not np.isfinite(sl) or sl <= ci:
            continue
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:                       # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue
        if (ci - mejor_hi) < f_min * (sl - ci):    # el viaje hasta el imán no paga el riesgo
            continue

        out.append(Senal(i, -1, sl=float(sl), tp=float(mejor_hi),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F079"))
        ult_i = i
    return out
