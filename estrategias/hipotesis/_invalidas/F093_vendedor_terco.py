# -*- coding: utf-8 -*-
"""F093 — La TASA de fracaso del vendedor agresivo: comprar el retroceso seco en el tramo donde
vender a mercado viene saliendo mal una vez tras otra (1h, COMPRAS, solo largos).

LA CANTIDAD NUEVA: UNA FRECUENCIA CONDICIONAL, NO UN EVENTO

    obstinacion = (barras con venta taker neta que CERRARON en la mitad alta de su propio rango)
                  / (barras con venta taker neta)        sobre las últimas W barras

Cuarenta y cinco hipótesis de esta casa usaron `tbuy`, y todas lo usaron como MAGNITUD de un momento:
el desbalance de la barra, de w barras, su racha, su percentil, su reparto por precio (F081), su
relación con el movimiento (F061). La absorción apareció como EVENTO —una vela que se come a la
anterior (F023), una barra que absorbe (F003)—, y un evento es ruido la mitad de las veces: en
cualquier tramo hay velas absorbidas por azar.

Esto no mide un evento ni una magnitud: mide con qué FRECUENCIA le sale mal al que vende a mercado.
Es una probabilidad condicional estimada sobre la propia moneda, adimensional, acotada entre 0 y 1,
directamente comparable entre BTC y ADA sin percentilar nada y sin normalizar por volatilidad. Y
tiene un valor de referencia conocido: si vender a mercado no informara nada, la tasa estaría cerca
de la proporción incondicional de barras que cierran arriba (~0,40-0,45 en estos datos, porque la
venta agresiva normalmente SÍ baja el precio). Una tasa de 0,50 o más dice que, en ese tramo, el que
cruzó el spread para vender terminó la hora mirando el precio por encima de donde vendió, más veces
de las que no.

EL MECANISMO: DEL OTRO LADO HAY UN PROGRAMA, NO UNA OPINIÓN

Para que la venta agresiva falle sistemáticamente durante días tiene que haber alguien del otro lado
comprando con órdenes pasivas, en cantidad, sin apuro y sin mover el precio: un programa de
acumulación. Es el único tipo de participante que puede absorber decenas de barras de oferta sin
dejar huella direccional —si tuviera apuro, cruzaría el spread y se vería en `tbuy`—. Un comprador
así no está opinando sobre la próxima hora: está llenando un tamaño que decidió antes.

De ese hecho salen las dos cosas que se operan:

1. **El vendedor que insiste está acumulando una pérdida mecánica.** Vendió a mercado (pagó el
   spread), el precio no bajó, y en tendencia alcista declarada —sección COMPRAS— el carry y la
   deriva corren en su contra. Cada intento fallido deja un corto más arriba del que lo precedió, con
   el stop en el mismo lugar que todos: por encima del último máximo.
2. **El programa de compra deja de defender solo cuando termina.** Mientras esté trabajando, cada
   retroceso se encuentra con su bid. Por eso el gatillo no es la ruptura (ahí el programa ya no
   necesita comprar: el precio se fue) sino el RETROCESO SECO: el precio baja y no aparece oferta
   —volumen por debajo de su mediana— y la barra cierra arriba de su propio rango. El retroceso sin
   volumen es la prueba de que la oferta que venía insistiendo se agotó, y es el único momento en que
   se compra al mismo precio que el programa.

QUIÉN PIERDE, EXACTAMENTE: el vendedor direccional que paga el spread contra un bid que no se mueve,
en un mercado cuya tendencia mayor va en su contra. No es una inferencia sobre «manos fuertes»: es la
cuenta de sus propios intentos, barra por barra, en el dato de agresión. El otro que pierde es el que
compra la RUPTURA del mismo tramo, porque llega cuando el programa ya dejó de sostener el precio y
compra la liquidez que el programa está usando para salir de su propio inventario.

POR QUÉ NO SE ARBITRA: el desbalance taker se publica agregado por barra y todo el mundo lo mira como
nivel («hay más venta que compra ahora»). La tasa condicional exige guardar la serie, clasificar cada
barra por el signo de su flujo y recién después preguntar por el resultado del precio en ESAS barras:
es un cálculo de dos pasos sobre un historial, no una lectura de panel. Y lo que pide hacer es
comprar un retroceso en el que no hay volumen, que es exactamente lo que cualquier manual llama
«falta de confirmación».

POR QUÉ ES COMPRAS, Y FRECUENTE A PROPÓSITO

COMPRAS está 2 de 8 con exceso mediano -0,458%, y las COMPRAS de esta casa murieron casi todas por
MUESTRA (F046 n=20, F056 n=3, F060 n=33, F066 n=66, F067 n=11). El pedido del operador es explícito:
evento frecuente y como máximo dos condiciones. Acá hay una sola afirmación (la tasa de fracaso del
vendedor) y un gatillo (el retroceso seco que rechaza), las dos de la familia precio/flujo, y NO usa
derivados: `tbuy` existe desde 2020-01 en las 8 monedas, así que cuentan los cuatro años completos de
entrenamiento. El evento esperado es de cientos de operaciones, no de decenas.

LO QUE NO ES

- NO es F003_absorcion ni F023_tragado: ésas disparan con UNA barra absorbida. Acá una barra
  absorbida no es señal de nada; lo que se mide es la proporción de intentos fallidos en 5 días, y la
  barra que dispara es otra (un retroceso seco, que ni siquiera tiene que ser absorbida).
- NO es F061_impacto, que compara el desbalance acumulado de w horas contra el resultado del precio
  del tramo entero. Acá el desbalance total del tramo puede ser cero: lo que se cuenta es, barra por
  barra, cuántas veces el signo del flujo y el signo del resultado NO coincidieron.
- NO es F081_mapa_agresion (agresión repartida por precio: eje precio, y vende) ni F091 (conteo de
  vuelcos de funding: otro dato y otra familia).
- NO es S6 ni compresión: el volumen seco no se usa para anticipar una explosión de magnitud (eso
  está muerto), se usa como prueba de que la OFERTA que venía insistiendo se terminó.
- Si el resultado no depende de `u` (el umbral de la tasa), esto es comprar retrocesos en tendencia
  alcista, que es lo que hace el nulo de C8 por construcción: primera línea de `refuta_si`.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F093_vendedor_terco",
    "seccion": "COMPRAS",
    "mecanismo": (
        "Cantidad nueva: una FRECUENCIA CONDICIONAL. obstinacion = (barras con venta taker neta que "
        "cerraron en la mitad ALTA de su propio rango) / (barras con venta taker neta) en las últimas "
        "W barras. Las 45 hipótesis de acá que usaron tbuy lo usaron como magnitud de un momento "
        "(desbalance de la barra, de w barras, racha, percentil, reparto por precio en F081, relación "
        "con el movimiento en F061), y la absorción apareció como EVENTO: una vela que se come a la "
        "anterior (F023), una barra que absorbe (F003). Un evento es ruido la mitad de las veces: en "
        "cualquier tramo hay velas absorbidas por azar. Esto no mide un evento ni una magnitud: mide "
        "con qué FRECUENCIA le sale mal al que vende a mercado. Es una probabilidad condicional "
        "estimada sobre la propia moneda, adimensional, entre 0 y 1, comparable entre BTC y ADA sin "
        "percentilar nada y sin normalizar por volatilidad, y con un valor de referencia conocido: si "
        "vender a mercado no informara nada, la tasa estaría cerca de la proporción incondicional de "
        "barras que cierran arriba (~0,40-0,45, porque la venta agresiva normalmente SÍ baja el "
        "precio); 0,50 o más dice que en ese tramo el que cruzó el spread para vender terminó la hora "
        "mirando el precio por encima de donde vendió, más veces de las que no. Mecanismo: para que la "
        "venta agresiva falle sistemáticamente durante días tiene que haber alguien del otro lado "
        "comprando con órdenes PASIVAS, en cantidad, sin apuro y sin mover el precio, o sea un "
        "programa de acumulación; es el único participante que puede absorber decenas de barras de "
        "oferta sin dejar huella direccional, porque si tuviera apuro cruzaría el spread y se vería en "
        "tbuy. Un comprador así no opina sobre la próxima hora: está llenando un tamaño que decidió "
        "antes. De ahí las dos cosas que se operan: (1) el vendedor que insiste acumula una pérdida "
        "mecánica -pagó el spread, el precio no bajó, y en tendencia alcista declarada el carry y la "
        "deriva corren en su contra-, y cada intento fallido deja un corto más arriba del anterior con "
        "el stop donde el de todos, arriba del último máximo; (2) el programa deja de defender solo "
        "cuando termina, así que el gatillo no es la ruptura (ahí ya no necesita comprar: el precio se "
        "fue) sino el RETROCESO SECO, el precio que baja sin que aparezca oferta -volumen por debajo "
        "de su mediana- y cierra arriba de su rango. El retroceso sin volumen es la prueba de que la "
        "oferta que insistía se agotó, y es el único momento en que se compra al mismo precio que el "
        "programa. Pierde el vendedor direccional que paga el spread contra un bid que no se mueve en "
        "un mercado cuya tendencia mayor va en su contra, y no es una inferencia sobre 'manos "
        "fuertes': es la cuenta de sus propios intentos, barra por barra, en el dato de agresión. "
        "También pierde el que compra la RUPTURA del tramo, que llega cuando el programa ya dejó de "
        "sostener y le compra la liquidez con la que el programa sale de su inventario. No se arbitra "
        "porque el desbalance taker se publica agregado y se mira como nivel ('hay más venta que "
        "compra ahora'): la tasa condicional exige guardar la serie, clasificar cada barra por el "
        "signo de su flujo y recién después preguntar por el resultado del precio en ESAS barras, un "
        "cálculo de dos pasos sobre un historial y no una lectura de panel; y lo que pide hacer es "
        "comprar un retroceso sin volumen, que es lo que cualquier manual llama falta de confirmación. "
        "No es F003 ni F023 (una barra absorbida no es señal acá, y la barra que dispara es otra), no "
        "es F061 (que compara el desbalance acumulado del tramo contra el resultado del tramo: acá el "
        "desbalance total puede ser cero y lo que se cuenta es cuántas veces NO coincidieron los "
        "signos barra por barra), no es F081 ni F091, y no es compresión: el volumen seco no se usa "
        "para anticipar magnitud (eso está muerto) sino como prueba de que la oferta se terminó."
    ),
    "regla": (
        "En 1h, sección COMPRAS, solo largos. Barra vendedora: tbuy/vol <= 0,48. Barra vendedora "
        "FALLIDA: además cierra en la mitad alta de su propio rango. obstinacion = fallidas / "
        "vendedoras en las últimas W = 120 barras (5 días), calculada hasta la barra ANTERIOR, y solo "
        "si hubo al menos 20 barras vendedoras en la ventana (si no, la tasa no significa nada y no "
        "hay señal). Estado: obstinacion >= u = 0,50. Gatillo con la barra ya cerrada, tres hechos de "
        "la misma barra: (a) el precio retrocedió al menos 0,5 ATR desde el máximo de las 24 barras "
        "previas; (b) volumen SECO, <= v_seco = 0,80 veces su mediana de 20 (la oferta que insistía no "
        "apareció en el retroceso); (c) cierre en el tercio alto de su propio rango y por debajo de "
        "ese máximo de 24 barras (es el retroceso, no la ruptura). Enfriamiento 8 barras. AEL: el "
        "último mínimo pivote de 3 barras YA CONFIRMADO (existe recién 3 barras después de formarse), "
        "buscado entre 3 y 30 barras atrás, y se exige movimiento líquido: desplazamiento AEL -> "
        "máximo de 24 barras >= 1,0 ATR y volumen medio del arranque del impulso >= su mediana de 20. "
        "Sin AEL confirmado o sin movimiento líquido no se entra. Calidad Q por señal, cuatro "
        "chequeos: cierre en el cuarto alto de su rango; tbuy/vol de la barra >= 0,50 (en el retroceso "
        "el que cruzó el spread fue el comprador); volumen aún más seco (<= 0,65 de la mediana); y la "
        "tasa holgada (obstinacion >= u + 0,05). Con 3-4 de 4 colchón 1,0 ATR, con 2 1,25, con 1 1,5, "
        "con 0 no se entra. SL = AEL - colchón x ATR (por debajo del pivote, porque el motor para por "
        "TOQUE). Objetivo estructural: extensión 1,272 de la pierna AEL -> máximo de 24 barras, "
        "acotada a [1,5R, 4,0R]. Se rechaza si 1R < 0,6% (el stop se ensancha hasta ahí, nunca se "
        "achica) o si 1R > 4%. max_barras 360 (15 días) como interruptor de emergencia: la operación "
        "dura lo que dure el tramo. Variante con trailing."
    ),
    "prediccion": (
        "n entre 350 y 900 en entrenamiento ALCISTA sumando las 8 monedas, muy por encima del mínimo "
        "de 150 que pidió el operador para COMPRAS: 616 días alcistas x 8 = 4.928 días-moneda x 24 = "
        "118.000 barras, todas utilizables porque no usa derivados (tbuy existe desde 2020-01 en las 8 "
        "monedas); el estado está activo ~25% del tiempo, el retroceso seco con rechazo ocurre en ~5% "
        "de las barras, entre Q, AEL confirmado, movimiento líquido y filtros de 1R se descarta ~50%, "
        "y con una sola posición por moneda y duración media de 30-60 h el solapamiento recorta el "
        "resto: ~0,12 operaciones por día-moneda. En walk-forward 285 días alcistas x 8 = 2.280 "
        "días-moneda -> n ~ 250, cómodo sobre C1 (100). E > +0,30% neto por operación POR ENCIMA del "
        "nulo largo en alcista (que ya gana por la subida: es lo que mató a las COMPRAS anteriores), "
        "PF >= 1,20, aciertos 45-52% con payoff ~1,4 R (R típico 0,8-1,8%, donde el 0,12% pesa 7-15% "
        "de R), SR/op >= 0,25. ~10-18 operaciones por moneda y año alcista. Racha perdedora esperada ~ "
        "ln(500)/ln(1/0,52) ~ 10, y hasta ~16 porque las 8 monedas comparten el régimen y el programa "
        "de acumulación, si existe, termina en todas a la vez. Exigencia sobre el ingrediente: el "
        "exceso sobre el nulo tiene que CRECER con u (0,55 mejor que 0,50) y con el secado del volumen "
        "(v_seco más chico, mejor), porque si la tasa de fracaso del vendedor informa, informa más "
        "cuanto más alta es."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de u: con u = 0 esto es comprar retrocesos secos en "
        "tendencia alcista, que es casi el nulo de C8 por construcción (compras del mismo lado y del "
        "mismo régimen); si rinde igual, la tasa de fracaso del vendedor no informa nada y el "
        "mecanismo del programa pasivo es falso. La mata que no dependa de v_seco: si comprar el "
        "retroceso CON volumen alto rinde lo mismo, entonces no se está comprando el agotamiento de la "
        "oferta sino cualquier retroceso, y la segunda mitad del mecanismo se cae. La mata que el "
        "signo se invierta -que convenga VENDER cuando la tasa es alta-: querría decir que la venta "
        "agresiva que no mueve el precio es distribución sigilosa y no absorción (el vendedor pasivo "
        "sería el grande), lectura exactamente opuesta y que sería un hallazgo; es otra hipótesis. La "
        "mata que no dependa de W: si contar 1 día rinde igual que contar 5, no hay ningún programa "
        "trabajando y lo que se mide es ruido del clasificador. La mata que la mayoría salga por SL: "
        "el pivote confirmado más el colchón tendría que contener mientras el bid siga ahí; si no "
        "contiene, el bid no era un programa. La mata que haya que bajar MIN_SEL (20 barras "
        "vendedoras) para que aparezcan señales: con 5 u 8 barras la tasa es una estimación de dos "
        "decimales sobre nada, y eso es un artefacto. Y racha perdedora muy por encima de 16 con R "
        "medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 600,
    "variantes": [
        {"W": 120, "u": 0.50, "v_seco": 0.80, "k_tr": 0.0},
        {"W": 120, "u": 0.55, "v_seco": 0.80, "k_tr": 0.0},
        {"W": 240, "u": 0.50, "v_seco": 0.80, "k_tr": 0.0},
        {"W": 120, "u": 0.50, "v_seco": 0.80, "k_tr": 1.0},
    ],
}

D_AGR = 0.02      # zona muerta alrededor de 0,5: una barra con 0,499 no es una barra vendedora
MIN_SEL = 20      # barras vendedoras mínimas para que la tasa sea una estimación y no un artefacto
V_ALTO = 24       # el máximo del que viene el retroceso
V_PIV = 3         # pivote de 3 barras: existe recién en j+3
V_BUSCA = 30      # hasta dónde atrás se busca el AEL confirmado
M_MOV = 1.0       # desplazamiento mínimo del movimiento líquido que deja el ancla
VENT_VOL = 20
EXT = 1.272       # extensión estructural de la pierna
ENFRIA = 8
MIN_1R = 0.006
MAX_1R = 0.040
MAX_B = 360       # 15 días: interruptor de emergencia, no una duración


def senales(df, W=120, u=0.50, v_seco=0.80, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    W = int(W)

    agr = (tbuy / vol).where(vol > 0, 0.5)
    pos = ((c - l) / (h - l)).where(h > l, 0.5)

    vende = agr <= 0.5 - D_AGR
    falla = vende & (pos >= 0.5)                 # vendió a mercado y el precio le quedó arriba
    n_v = vende.astype(float).rolling(W, min_periods=W).sum()
    n_f = falla.astype(float).rolling(W, min_periods=W).sum()
    obst = (n_f / n_v).where(n_v >= MIN_SEL).shift(1)   # hasta la barra anterior: estado y gatillo
    #                                                     son dos pruebas independientes

    alto_r = h.rolling(V_ALTO, min_periods=V_ALTO).max().shift(1)
    vmed = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    vlv, av = vol.to_numpy(float), a.to_numpy(float)
    agv, posv = agr.to_numpy(float), pos.to_numpy(float)
    obv, arv, vmv = obst.to_numpy(float), alto_r.to_numpy(float), vmed.to_numpy(float)

    estado = np.isfinite(obv) & (obv >= u)
    ok = np.isfinite(arv) & np.isfinite(vmv) & np.isfinite(av) & (vmv > 0) & (av > 0)
    retro = (arv - lv) >= 0.5 * av               # hubo retroceso desde el máximo reciente
    seco = vlv <= v_seco * vmv                   # y la oferta no apareció
    rechazo = (posv >= 0.66) & (cv < arv)        # cerró arriba de su rango, pero por debajo del máximo

    ult_i = -10 ** 9
    out = []
    for i in np.flatnonzero(estado & ok & retro & seco & rechazo):
        i = int(i)
        if i < W + V_BUSCA + V_PIV or i - ult_i < ENFRIA:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and ci > 0):
            continue

        ael, ini_imp = np.nan, -1                 # último pivote de 3 barras YA CONFIRMADO
        for j in range(i - V_PIV, i - V_BUSCA - 1, -1):
            if lv[j] <= lv[j - V_PIV:j + V_PIV + 1].min():
                ael = lv[j]
                ini_imp = j
                break
        if not np.isfinite(ael) or ael >= ci:
            continue
        if (arv[i] - ael) < M_MOV * ai:           # sin desplazamiento no hay ancla confiable
            continue
        seg = vlv[ini_imp:min(ini_imp + 6, i + 1)]
        if not (seg.size > 0 and seg.mean() >= vmv[i]):   # el impulso tuvo que ser líquido
            continue

        q_cal = 0
        q_cal += 1 if posv[i] >= 0.75 else 0
        q_cal += 1 if agv[i] >= 0.50 else 0       # en el retroceso el agresor fue el comprador
        q_cal += 1 if vlv[i] <= 0.65 * vmv[i] else 0
        q_cal += 1 if obv[i] >= u + 0.05 else 0
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        sl = ael - colchon * ai
        if not (0.0 < sl < ci):
            continue
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:                          # el colchón se ensancha, nunca se achica
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue
        objetivo = ael + EXT * (arv[i] - ael)
        objetivo = min(max(objetivo, ci * (1.0 + 1.5 * d1r)), ci * (1.0 + 4.0 * d1r))

        out.append(Senal(i, 1, sl=float(sl), tp=float(objetivo),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F093"))
        ult_i = i
    return out
