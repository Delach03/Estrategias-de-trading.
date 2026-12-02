# -*- coding: utf-8 -*-
"""F081 — El mapa de agresión por PRECIO: vender cuando la parte alta del tramo se hizo sin que nadie
pagara el spread y la parte baja sí (1h, VENTAS, solo cortos).

LA CANTIDAD NUEVA: LA AGRESIÓN CONDICIONADA A DÓNDE ESTABA EL PRECIO

Treinta y siete hipótesis de este laboratorio usaron `tbuy`. Todas lo midieron en el TIEMPO: el
desbalance de la última barra, de las últimas w barras, su racha, su percentil. Ninguna lo midió en
el PRECIO. Y el dato permite hacerlo, porque cada barra trae a la vez su precio y su agresión:

    asim = (tbuy/vol promedio ponderado por volumen de las barras que cerraron en el TERCIO ALTO
            del rango de las últimas W barras)
         - (lo mismo para las que cerraron en el TERCIO BAJO)

Es un mapa: dice, dentro del mismo tramo de precio, en qué zonas el movimiento lo hicieron takers que
pagaron el spread y en qué zonas no. F071_area_valor repartió el VOLUMEN por precio; esto reparte la
AGRESIÓN, que es otra cosa: el volumen dice cuánto se negoció, la agresión dice quién tenía apuro.

LO QUE SIGNIFICA CADA SIGNO

`asim > 0` es lo normal y lo sano: la parte alta del tramo se hizo con compradores que cruzaron el
spread para entrar. Alguien pagó por esos precios. Son precios con dueño.

`asim <= 0` describe un tramo donde los máximos se hicieron SIN compra agresiva —el precio subió
porque la oferta se retiró, no porque alguien comprara— mientras la agresión aparecía abajo, donde
los vendedores sí cruzaron el spread para salir. O sea: el único dinero que se movió de verdad en ese
tramo se movió para vender, y las subidas son aire. Nadie pagó por los precios de arriba y por lo
tanto nadie los defiende.

EL GATILLO: EL VUELCO DEL MAPA, NO UN PRECIO

Acá está la diferencia estructural con todo lo demás. Las 80 hipótesis anteriores disparan con un
evento de precio: una ruptura, un barrido, un retest, un pivote confirmado, un cruce de nivel. Esta
dispara con el vuelco de la cantidad misma: cuando el mapa de agresión entra en su cuartil más
invertido de los últimos 20 días, se vende; el precio no tiene que hacer nada en particular, porque
lo que cambió no es el precio, es quién lo está empujando. El umbral es un percentil propio de la
moneda —cada moneda tiene su sesgo de takers— y no un cero absoluto.

El estado se re-arma cada 12 barras mientras dura: el mapa no es un evento instantáneo sino una
condición del tramo, y mientras siga invertido la afirmación sigue en pie (el motor mantiene una
sola posición por moneda, así que no se apilan entradas).

QUIÉN PIERDE, EXACTAMENTE

1. **El que compró los máximos leyendo volumen como demanda.** En la parte alta de este tipo de tramo
   hay negocio, pero el que cruzaba el spread no era él: compró donde el precio subía por ausencia de
   oferta y su posición no tiene abajo ningún comprador que haya pagado por ese nivel. Es el que
   confunde «se negoció mucho arriba» con «hay demanda arriba».
2. **El que vende abajo.** Está haciéndolo con apuro, a mercado, y su flujo es el que revela el mapa.
   No es la contraparte de esta operación: es su evidencia. La contraparte es el primero.

POR QUÉ NO SE ARBITRA: el desbalance taker se publica agregado por barra y cualquiera puede verlo,
pero mirarlo CONDICIONADO AL PRECIO exige guardar las dos series juntas y recomponer el tramo. Lo que
se mira en cambio es el desbalance del momento, que es lo que ofrece cualquier panel, y ese número no
distingue un tramo donde se pagó arriba de uno donde se pagó abajo: puede ser idéntico en los dos.

UNA SOLA IDEA, Y ES DELIBERADO

La ventaja es el mapa. No hay segunda tesis: ni funding, ni interés abierto, ni reloj. VENTAS tiene
42 días bajistas en walk-forward y cada filtro adicional es un riesgo directo de no llegar a C1
(F046 apiló seis condiciones y se quedó con n=20). La Q elige el colchón del stop por señal, que es
lo que pide el método, pero no agrega una afirmación. No usa derivados: los 4 años completos de
entrenamiento en las 8 monedas, sin NaN.

LO QUE NO ES

- NO es F071_area_valor: ahí el reparto por precio es de volumen y el nivel resultante (el área de
  valor) es dónde se entra. Acá el reparto es de agresión y no produce ningún nivel: produce un signo.
- NO es F061_impacto, que mide el desbalance taker de w horas contra el resultado del precio. Eso es
  una pregunta temporal (¿cuánto se movió el precio dado el flujo?). Acá el flujo total de la ventana
  puede ser idéntico: lo que se mide es su reparto GEOGRÁFICO dentro del tramo.
- NO es F070_vacio_oferta, que compara el flujo de dos PIERNAS (impulso y retroceso) separadas en el
  tiempo. Las barras del tercio alto de este mapa pueden venir de tres rebotes distintos y de
  cualquier momento de la ventana: el eje es el precio, no la secuencia.
- NO es S1 ni F075: no se rompe nada para entrar. Si el resultado no depende de q_a (el percentil del
  mapa), esta hipótesis es una venta en tendencia bajista y está muerta; es la primera línea de
  `refuta_si`.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F081_mapa_agresion",
    "seccion": "VENTAS",
    "mecanismo": (
        "Cantidad nueva: la agresión taker condicionada a DÓNDE ESTABA EL PRECIO. Las 37 hipótesis de "
        "acá que usaron tbuy lo midieron en el TIEMPO (desbalance de la última barra, de w barras, su "
        "racha, su percentil); ninguna lo midió en el PRECIO, y el dato lo permite porque cada barra "
        "trae su precio y su agresión juntos. asim = (tbuy/vol ponderado por volumen de las barras "
        "que cerraron en el tercio ALTO del rango de las últimas W barras) - (lo mismo del tercio "
        "BAJO). Es un mapa: dice en qué zonas del mismo tramo el movimiento lo hicieron takers que "
        "pagaron el spread y en qué zonas no. F071 repartió el VOLUMEN por precio; esto reparte la "
        "AGRESIÓN, que es otra cosa: el volumen dice cuánto se negoció, la agresión dice quién tenía "
        "apuro. asim > 0 es lo sano: la parte alta se hizo con compradores que cruzaron el spread, "
        "son precios con dueño. asim <= 0 describe un tramo donde los máximos se hicieron SIN compra "
        "agresiva —el precio subió porque la oferta se retiró, no porque alguien comprara— mientras "
        "la agresión aparecía abajo, donde los vendedores sí cruzaron el spread: el único dinero que "
        "se movió de verdad se movió para vender y las subidas son aire; nadie pagó por los precios "
        "de arriba y nadie los va a defender. El gatillo es estructuralmente distinto a todo lo "
        "anterior: las 80 hipótesis previas disparan con un evento de precio (ruptura, barrido, "
        "retest, pivote confirmado, cruce de nivel) y esta dispara con el vuelco de la cantidad "
        "misma, cuando el mapa entra en su cuartil más invertido de los últimos 20 días. El precio no "
        "tiene que hacer nada: lo que cambió no es el precio, es quién lo empuja. El umbral es un "
        "percentil propio de la moneda porque cada moneda tiene su sesgo de takers, y el estado se "
        "re-arma cada 12 barras mientras dura porque es una condición del tramo y no un evento. "
        "Pierden (1) el que compró los máximos leyendo volumen como demanda: arriba hubo negocio pero "
        "el que cruzaba el spread no era él, compró donde el precio subía por ausencia de oferta y "
        "debajo no tiene ningún comprador que haya pagado por ese nivel —confundió 'se negoció mucho "
        "arriba' con 'hay demanda arriba'—; y (2) el que vende abajo con apuro, que no es la "
        "contraparte sino la evidencia del mapa. No se arbitra porque el desbalance taker es público "
        "pero mirarlo CONDICIONADO AL PRECIO exige guardar las dos series juntas y recomponer el "
        "tramo: lo que ofrece cualquier panel es el desbalance del momento, y ese número puede ser "
        "idéntico en un tramo donde se pagó arriba y en uno donde se pagó abajo. No es F071 (ahí el "
        "reparto es de volumen y produce un nivel donde entrar; acá produce un signo), no es F061 "
        "(flujo de w horas contra el resultado del precio, una pregunta temporal: acá el flujo total "
        "de la ventana puede ser idéntico y lo que cambia es su reparto geográfico), no es F070 (que "
        "compara dos PIERNAS consecutivas: las barras del tercio alto pueden venir de tres rebotes "
        "distintos y de cualquier momento) y no es S1 ni F075 porque no se rompe nada para entrar."
    ),
    "regla": (
        "En 1h, sección VENTAS, solo cortos. Para cada barra se toman las últimas W barras, se define "
        "el rango con su máximo y su mínimo, y se separan las barras según su CIERRE: tercio alto y "
        "tercio bajo. En cada grupo se calcula el promedio de tbuy/vol ponderado por volumen, y "
        "asim = alto - bajo. Hace falta que cada tercio tenga al menos el 10% del volumen de la "
        "ventana (si no, el mapa no significa nada y no hay señal). Estado: asim <= su percentil q_a "
        "de las últimas 480 barras, o sea el mapa está entre los más invertidos de los últimos 20 "
        "días para ESTA moneda. Gatillo: la barra que cierra con el estado activo → corto en la "
        "apertura siguiente; se re-arma cada 12 barras mientras el estado siga. Calidad Q por señal: "
        "tbuy/vol de la barra <= 0,45; cierre en el tercio inferior de su propio rango; volumen >= su "
        "mediana de 20; y la huella de distribución, que el volumen acumulado del tercio alto sea <= "
        "el del tercio bajo (arriba se negoció menos de lo que se negocia abajo: la subida no "
        "convocó a nadie). Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; con 1, 1,5; con 0 no se entra. "
        "SL = AEL + colchón x ATR con AEL = máximo de las 12 barras cerradas previas (el techo que "
        "invalidaría el mapa: si se supera, alguien está pagando arriba). Objetivo estructural: el "
        "piso del tramo mapeado, el mínimo de las W barras. Se rechaza si el objetivo no está a f_min "
        "veces el riesgo, si 1R < 0,6% (el stop se ensancha hasta ahí, nunca se achica) o si "
        "1R > 6,0%. Vigencia 240 barras (10 días) como interruptor de emergencia."
    ),
    "prediccion": (
        "n entre 400 y 900 en entrenamiento BAJISTA sumando las 8 monedas: 334 días bajistas x 8 = "
        "2.672 días-moneda por ~0,25 señales por día-moneda (el estado está activo ~25% del tiempo "
        "por construcción del percentil, se re-arma dos veces por día y entre la Q y el f_min se "
        "descarta la mitad). No usa derivados, así que cuentan los 4 años completos. Riesgo "
        "declarado: en walk-forward hay 42 días bajistas x 8 = 336 días-moneda → n ~ 85-130, en el "
        "límite de C1 (100); es el riesgo estructural de la sección y por eso la regla tiene una sola "
        "condición. E > +0,40% neto por operación, PF >= 1,25, aciertos 42-48% con payoff ~1,5 R (R "
        "típico 1,2-2,5%, donde el 0,12% pesa 5-10% de R), SR/op >= 0,25. ~12-20 operaciones por "
        "moneda y año bajista. Racha perdedora esperada ~ ln(600)/ln(1/0,55) ~ 11, y hasta ~18 porque "
        "las 8 monedas comparten el régimen. Exigencia sobre el ingrediente: el exceso sobre el nulo "
        "tiene que CRECER al endurecer q_a (0,15 mejor que 0,25 mejor que 0,40); eso es lo que se "
        "quiere aprender, porque si el mapa de agresión por precio informa algo, informa más cuanto "
        "más invertido está."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de q_a: con q_a = 1 esto es vender cualquier barra en "
        "tendencia bajista cada 12 horas, que es el nulo de C8 por definición; si rinde lo mismo, el "
        "mapa no informa nada. La mata que el signo se invierta —que convenga vender cuando asim es "
        "ALTO—: querría decir que la compra agresiva en los máximos es agotamiento y no validación, "
        "que es la lectura de clímax, y entonces el mapa hay que leerlo al revés. La mata que no "
        "dependa de W: si mapear 3 días rinde igual que mapear 10, no se está midiendo la geografía "
        "de un tramo sino ruido. La mata que haga falta sacar el requisito de volumen mínimo por "
        "tercio: eso significaría que el resultado lo producen mapas calculados con dos o tres barras "
        "en un tercio, que es un artefacto. La mata que la mayoría salga por SL: el techo local más "
        "el colchón debería contener mientras el aire de arriba se desinfla; si no contiene, había "
        "compradores que no aparecían en el mapa. La mata que n no llegue a 100 en walk-forward "
        "(fracaso de muestra de la sección, no del mecanismo: el mismo mapa existe en RANGO, donde "
        "hay 221 días laterales). Y racha perdedora muy por encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 900,
    "variantes": [
        {"W": 168, "q_a": 0.25, "f_min": 1.2, "k_tr": 0.0},
        {"W": 168, "q_a": 0.15, "f_min": 1.2, "k_tr": 0.0},
        {"W": 240, "q_a": 0.25, "f_min": 1.2, "k_tr": 0.0},
        {"W": 168, "q_a": 0.25, "f_min": 1.2, "k_tr": 1.0},
    ],
}

VENT_A = 480      # 20 días: lo normal del mapa EN ESTA MONEDA
VENT_VOL = 20     # el volumen normal de la moneda
V_AEL = 12        # el techo local que invalidaría el mapa
ENFRIA = 12       # el estado es una condición del tramo: se re-arma medio día
MIN_VOL_T = 0.10  # volumen mínimo de la ventana en cada tercio para que el mapa signifique algo
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060    # más que esto no es el aire de un tramo: es el movimiento entero
MAX_B = 240       # 10 días: interruptor de emergencia, no una duración


def _mapa(cv, vlv, agv, hv, lv, W):
    """asim por barra y volumen de cada tercio. Para la barra i solo se usan las barras i-W+1..i:
    nada depende del futuro. Devuelve tres arrays con NaN donde el mapa no es calculable."""
    n = cv.size
    asim = np.full(n, np.nan)
    v_alto = np.full(n, np.nan)
    v_bajo = np.full(n, np.nan)
    for i in range(W - 1, n):
        ini = i - W + 1
        techo = hv[ini:i + 1].max()
        piso = lv[ini:i + 1].min()
        if not (np.isfinite(techo) and np.isfinite(piso)) or techo <= piso:
            continue
        seg_c, seg_v, seg_a = cv[ini:i + 1], vlv[ini:i + 1], agv[ini:i + 1]
        tot = seg_v.sum()
        if not (tot > 0):
            continue
        lim_a = piso + 2.0 * (techo - piso) / 3.0
        lim_b = piso + (techo - piso) / 3.0
        m_a, m_b = seg_c >= lim_a, seg_c <= lim_b
        va, vb = seg_v[m_a].sum(), seg_v[m_b].sum()
        if va < MIN_VOL_T * tot or vb < MIN_VOL_T * tot:
            continue                      # un tercio vacío no es un mapa
        asim[i] = ((seg_a[m_a] * seg_v[m_a]).sum() / va
                   - (seg_a[m_b] * seg_v[m_b]).sum() / vb)
        v_alto[i], v_bajo[i] = va, vb
    return asim, v_alto, v_bajo


def senales(df, W=168, q_a=0.25, f_min=1.2, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    ag = (tbuy / vol).where(vol > 0, 0.5)

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    vlv, agv, av = vol.to_numpy(float), ag.to_numpy(float), a.to_numpy(float)

    asim, v_alto, v_bajo = _mapa(cv, vlv, agv, hv, lv, int(W))
    corte = (pd.Series(asim).rolling(VENT_A, min_periods=VENT_A // 3)
             .quantile(q_a).to_numpy(float))
    invertido = np.isfinite(asim) & np.isfinite(corte) & (asim <= corte)

    pos = ((c - l) / (h - l)).where(h > l, 0.5).to_numpy(float)
    vmv = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1).to_numpy(float)
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(invertido):
        i = int(i)
        if i < W + V_AEL or i - ult_i < ENFRIA:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        q_cal = 0
        q_cal += 1 if agv[i] <= 0.45 else 0               # la barra del vuelco la hizo venta agresiva
        q_cal += 1 if pos[i] <= 0.33 else 0               # y cerró en el tercio bajo de su rango
        q_cal += 1 if vlv[i] >= vmv[i] else 0             # con participación, no en el vacío
        q_cal += 1 if v_alto[i] <= v_bajo[i] else 0       # huella: arriba se negoció menos que abajo
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        ael = hv[i - V_AEL:i + 1].max()        # si se supera, alguien está pagando arriba
        sl = ael + colchon * ai
        objetivo = lv[i - W + 1:i + 1].min()   # el piso del tramo mapeado
        if not (np.isfinite(sl) and np.isfinite(objetivo)) or sl <= ci:
            continue
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:                       # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue
        if (ci - objetivo) < f_min * d1r * ci:
            continue

        out.append(Senal(i, -1, sl=float(sl), tp=float(objetivo),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F081"))
        ult_i = i
    return out
