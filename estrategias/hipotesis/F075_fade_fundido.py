# -*- coding: utf-8 -*-
"""F075 — La hoja de resultados del que provee liquidez: romper hacia abajo cuando fadear viene
perdiendo plata (1h, VENTAS, solo cortos).

LA CANTIDAD NUEVA: CUÁNTO RINDIÓ FADEAR, EN ESTA MONEDA, EN LAS ÚLTIMAS W HORAS

Todas las hipótesis de este laboratorio miden el MERCADO (precio, flujo, apalancamiento, reloj).
Ninguna midió el RESULTADO DEL OTRO LADO. Y se puede, con una línea:

    fade = Σ(−r_t · r_{t−1}) / Σ(r_t²)      sobre las últimas W barras de 1h

Es exactamente el P&L, normalizado por la varianza, de la estrategia mecánica que vende la hora
siguiente a cada hora que subió y compra la hora siguiente a cada hora que bajó: el oficio del que
provee liquidez, destilado a un número sin unidades y comparable entre monedas. `fade > 0` significa
que en estas W horas el que se paró del otro lado de cada empujón cobró el retroceso. `fade < 0`
significa que lo atropellaron: cada vez que absorbió, el precio siguió.

(Es el negativo de la autocorrelación de orden 1 de los retornos horarios, escalado. No es
`efficiency_ratio`, que mide desplazamiento sobre camino y se usó 4 veces acá con mal resultado: el
ER es una medida de forma de la trayectoria y no dice de qué signo es la dependencia serial. Dos
tramos con el mismo ER pueden tener `fade` de signo opuesto.)

EL MECANISMO: LA MISMA RUPTURA TIENE DOS SECUELAS SEGÚN QUIÉN ESTÉ GANANDO

Una ruptura del mínimo de k horas es un evento neutro. Lo que decide qué pasa después no es la
ruptura: es si el libro que la tiene que absorber está cobrando o pagando. Quien absorbe una venta
agresiva queda con inventario largo y solo se le paga de una forma: con el retroceso. Si en la última
semana esos retrocesos ocurrieron (`fade` alto), el proveedor está capitalizado, confiado y va a
poner tamaño otra vez: la ruptura se reabsorbe y vuelve adentro —que es, exactamente, lo que miden
las once hipótesis de RANGO de este laboratorio y por eso fadear bordes es el oficio dominante acá.
Si en la última semana NO ocurrieron (`fade` bajo o negativo), el que absorbió viene perdiendo: tiene
inventario adverso acumulado, su límite de riesgo está más cerca, su reacción documentada es retirar
profundidad y, si el precio sigue, liquidar el inventario A MERCADO en el sentido del movimiento.
Esa es la única venta que no se cansa: la del que estaba comprando.

QUIÉN PIERDE, EXACTAMENTE

1. **El que acaba de absorber.** Está largo contra la ruptura con un límite de pérdida y sin la
   expectativa de retroceso que justificaba su posición. Su salida es una venta a mercado.
2. **El contrarian mecánico.** Es el que opera la media de la distribución sin mirar el régimen: en
   cripto a 1h los retornos horarios suelen tener dependencia serial ligeramente NEGATIVA (rebote
   entre puntas, reversión del ruido), así que fadear es el oficio con razón la mayor parte del
   tiempo. Esta hipótesis solo opera cuando ese oficio dejó de pagar, y lo que cobra es la cola de
   los que siguen ejerciéndolo por costumbre.

POR QUÉ NO SE ARBITRA: ponerse del otro lado exige proveer liquidez justo en el régimen en que
proveerla viene perdiendo plata. Nadie que mida su propio P&L hace eso, y el que no lo mide es el que
paga. La condición es además de ESTADO y no de evento: no hay una barra que avisa, hay un tramo de
días en que el mercado dejó de devolver lo que se le aguanta.

UNA SOLA IDEA, Y ES DELIBERADO

La ventaja central es el régimen de la contraparte; la ruptura del mínimo de k horas es solo su
gatillo (el precio declarando que el proveedor va a tener que decidir). No se apila una segunda
familia: F046 apiló seis condiciones y se quedó con n=20, y VENTAS tiene 42 días bajistas en
walk-forward, con lo cual cada filtro adicional es un riesgo directo de no llegar a C1. La calidad Q
elige el colchón del stop por señal, que es lo que pide el método, pero no agrega una tesis.

LO QUE NO ES

- NO es S1 Donchian ni S6. Aquellas rompen un extremo y punto. Acá la MISMA ruptura se opera o no
  según un número que no está en el precio del momento sino en la dependencia serial de la semana
  previa. Si el resultado no depende de q_f, esta hipótesis ES S1 y está muerta: está escrito en
  `refuta_si` como condición de muerte.
- NO es F035_rebalanceo (razón entre la volatilidad de m días y la de L días): esa compara NIVELES de
  volatilidad en dos horizontes para inferir el flujo de los mandatos de volatilidad objetivo. `fade`
  no tiene nada que ver con el nivel de volatilidad: con la misma volatilidad en los dos horizontes,
  puede ser +0,3 o −0,3 según en qué orden vinieron los retornos.
- NO es F045_rastro, que exige una racha de agresión del mismo signo y `oi` subiendo para inferir una
  orden madre. Acá no hay ninguna afirmación sobre el flujo agresor ni sobre quién ejecuta: la
  afirmación es sobre el resultado del lado PASIVO, que es el otro lado de la misma moneda y se mide
  solo con el precio.
- No usa ningún derivado: 4 años completos de entrenamiento en las 8 monedas, sin NaN.

RIESGO DE MUESTRA, DECLARADO: VENTAS tiene 334 días bajistas en entrenamiento y 42 en walk-forward.
Con ~0,38 señales por moneda y día bajista, el walk-forward queda en ~130 operaciones, apenas sobre
el mínimo de C1. Se elige igual VENTAS y no RANGO porque el mecanismo no es simétrico: el que absorbe
en una tendencia bajista acumula inventario largo en caída, que es la única cohorte cuya liquidación
es forzada y no opcional.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F075_fade_fundido",
    "seccion": "VENTAS",
    "mecanismo": (
        "Cantidad nueva: el RESULTADO DEL OTRO LADO. Las 74 hipótesis anteriores miden el mercado "
        "(precio, flujo, apalancamiento, reloj); ninguna midió cuánto viene rindiendo proveer "
        "liquidez. Se mide con fade = Σ(−r_t·r_{t−1}) / Σ(r_t²) sobre las últimas W barras de 1h, que "
        "es el P&L normalizado por varianza de la estrategia mecánica que vende después de cada hora "
        "que subió y compra después de cada hora que bajó: el oficio del proveedor de liquidez, en un "
        "número sin unidades y comparable entre monedas. fade alto = el que se paró del otro lado de "
        "cada empujón cobró el retroceso; fade bajo = lo atropellaron. Es el negativo de la "
        "autocorrelación de orden 1, y no es efficiency_ratio (desplazamiento sobre camino, 4 usos "
        "con mal resultado): dos tramos con el mismo ER pueden tener fade de signo opuesto. El "
        "mecanismo: una ruptura del mínimo de k horas es un evento neutro, y lo que decide su secuela "
        "es si el libro que la absorbe está cobrando o pagando. Al que absorbe una venta agresiva le "
        "queda inventario largo y se le paga de una sola forma, con el retroceso. Si esos retrocesos "
        "ocurrieron toda la semana, el proveedor está capitalizado y vuelve a poner tamaño: la "
        "ruptura se reabsorbe —y eso es lo que cobran las once hipótesis de RANGO de acá, por eso "
        "fadear bordes es el oficio dominante. Si no ocurrieron, el que absorbió viene perdiendo: "
        "tiene inventario adverso, su límite de riesgo está más cerca, retira profundidad y si el "
        "precio sigue liquida ese inventario A MERCADO en el sentido del movimiento. Es la única "
        "venta que no se cansa: la del que estaba comprando. Pierden (1) el que acaba de absorber, "
        "largo contra la ruptura sin la expectativa de retroceso que justificaba su posición, y (2) "
        "el contrarian mecánico, que en cripto a 1h tiene razón la mayor parte del tiempo porque la "
        "dependencia serial horaria suele ser negativa, y acá se lo opera justo cuando su oficio dejó "
        "de pagar. No se arbitra porque ponerse del otro lado exige proveer liquidez en el régimen en "
        "que proveerla viene perdiendo plata: nadie que mida su P&L lo hace, y el que no lo mide es "
        "el que paga. Una sola idea a propósito: la ruptura es el gatillo, no una segunda tesis "
        "(F046 apiló seis condiciones y se quedó con n=20, y VENTAS tiene 42 días bajistas en "
        "walk-forward). No es F035, que compara NIVELES de volatilidad en dos horizontes: con la "
        "misma volatilidad, fade puede ser +0,3 o −0,3 según el orden de los retornos. No es F045, "
        "que afirma algo sobre el flujo agresor y el oi; acá la afirmación es sobre el lado pasivo y "
        "se mide solo con el precio."
    ),
    "regla": (
        "En 1h (VENTAS, solo cortos). Estado: fade = suma de (−r_t·r_{t−1}) dividida por la suma de "
        "r_t² sobre las últimas W barras (r = log(c/c[-1])). Se opera solo si fade <= su cuantil q_f "
        "de las propias 480 lecturas de la moneda (proveer liquidez viene rindiendo menos que lo "
        "habitual acá). Gatillo: una barra que CIERRA debajo del mínimo de las k barras previas → "
        "corto en la apertura siguiente, con enfriamiento de 6 barras (mientras el precio sigue "
        "debajo el mecanismo sigue vigente —el inventario se sigue liquidando— y el motor ya "
        "mantiene una sola posición por moneda, así que no se apilan entradas). Calidad Q "
        "por señal: volumen >= su mediana de 20, tbuy/vol <= 0,45, cierre en el tercio inferior de su "
        "rango y |c−o| >= 0,8 ATR (movimiento líquido). Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; "
        "con 1, 1,5; con 0 no se entra. SL = AEL + colchón·ATR, con AEL = máximo de las 12 barras "
        "cerradas previas (el techo local que invalidaría la ruptura). Si 1R queda debajo de 0,6% el "
        "stop se ensancha hasta ahí (nunca se achica) y si pasa de 6,0% no se entra. Sin objetivo en "
        "la variante que se juzga —el final de la liquidación de un inventario "
        "no es un precio—: trailing a la distancia entrada→SL y vigencia de 240 barras (10 días) como "
        "interruptor de emergencia. Una variante usa tp = f_tp·R para comparar."
    ),
    "prediccion": (
        "n entre 700 y 1.200 en entrenamiento BAJISTA sumando las 8 monedas (~0,38 señales por moneda "
        "y día bajista x 334 días x 8; no usa derivados, así que cuenta los 4 años completos). Riesgo "
        "declarado: en walk-forward hay 42 días bajistas x 8 monedas, o sea n ~ 130, apenas sobre el "
        "mínimo de C1. E > +0,45% neto por operación, PF >= 1,25, aciertos 33-40% con payoff ~2,2 R "
        "(R típico 1,5-3%, donde el 0,12% pesa 4-8% de R), SR/op >= 0,22. La forma del resultado tiene "
        "que ser de cola derecha: muchas salidas chicas por trailing y unas pocas muy grandes, no un "
        "acierto alto. Exigencia sobre el ingrediente: el exceso sobre el nulo tiene que CRECER al "
        "endurecer q_f (0,20 mejor que 0,35 mejor que 0,50); si es plano, el régimen de la "
        "contraparte no existe. Racha perdedora esperada ~ ln(900)/ln(1/0,64) ~ 15, y hasta ~24 "
        "porque las 8 monedas comparten el régimen de liquidez y rompen el mismo día."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de q_f: ahí no se está cobrando el régimen del proveedor de "
        "liquidez sino la ruptura de un mínimo de k horas, que es S1 Donchian y ya está muerto. La "
        "mata que el signo se invierta —que la ruptura rinda más cuando fadear viene PAGANDO—: "
        "querría decir que el retroceso reciente es señal de continuación y no de absorción "
        "capitalizada, y entonces lo correcto es fadear la ruptura, que es F024/F047 y también se "
        "midió. La mata que no dependa de W (si 72 h rinde igual que 168 h, no se está midiendo un "
        "régimen que dura, se está midiendo ruido). La mata que más de la mitad de las operaciones "
        "salgan por SL: el techo local más el colchón debería contener mientras el inventario se "
        "liquida; si no contiene, no había inventario liquidándose. La mata que n no llegue a 100 en "
        "walk-forward (sería un fracaso de muestra de la sección, no del mecanismo, y habría que "
        "llevar el mismo estado a RANGO). Y racha perdedora muy por encima de 24 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 800,
    "variantes": [
        {"k": 12, "W": 168, "q_f": 0.50, "k_tr": 1.0, "f_tp": 0.0},
        {"k": 24, "W": 168, "q_f": 0.50, "k_tr": 1.0, "f_tp": 0.0},
        {"k": 12, "W": 72, "q_f": 0.35, "k_tr": 1.0, "f_tp": 0.0},
        {"k": 12, "W": 168, "q_f": 0.50, "k_tr": 0.0, "f_tp": 2.0},
    ],
}

VENT_F = 480      # 20 días: lo normal del negocio de proveer liquidez EN ESTA MONEDA
VENT_VOL = 20     # el volumen normal de la moneda
V_AEL = 12        # el techo local que invalidaría la ruptura
ENFRIA = 6        # entre señales
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060    # más que esto no es una ruptura: es el movimiento entero
MAX_B = 240       # 10 días: interruptor de emergencia, no una duración


def senales(df, k=12, W=168, q_f=0.50, k_tr=1.0, f_tp=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # el P&L normalizado de fadear la hora anterior: el oficio del otro lado, en un número
    r = np.log(c / c.shift(1))
    num = (-(r * r.shift(1))).rolling(W, min_periods=W // 2).sum()
    den = (r * r).rolling(W, min_periods=W // 2).sum()
    fade = (num / den).where(den > 0)
    corte = fade.rolling(VENT_F, min_periods=VENT_F // 2).quantile(q_f)
    rendido = fade <= corte               # absorber viene rindiendo menos que lo habitual acá

    piso = l.rolling(k).min().shift(1)    # el mínimo vigente, sin la barra que lo está rompiendo
    quiebre = c < piso

    vmed = vol.rolling(VENT_VOL).median().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    cand = rendido & quiebre

    ov, hv, lv, cv = o.to_numpy(float), h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, vlv, vmv, tbv = (a.to_numpy(float), vol.to_numpy(float),
                         vmed.to_numpy(float), ratio_tb.to_numpy(float))
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(cand.to_numpy()):
        i = int(i)
        if i < max(W, k) + V_AEL or i - ult_i < ENFRIA:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        rango = hv[i] - lv[i]
        q_cal = 0
        q_cal += 1 if vlv[i] >= vmv[i] else 0                             # la ruptura tuvo gente
        q_cal += 1 if tbv[i] <= 0.45 else 0                               # la hizo venta agresiva
        q_cal += 1 if rango > 0 and (ci - lv[i]) <= 0.33 * rango else 0   # cerró en el tercio bajo
        q_cal += 1 if (ov[i] - ci) >= 0.8 * ai else 0                     # desplazamiento: hay AEL
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        ael = hv[i - V_AEL:i + 1].max()   # el techo local, todo en barras ya cerradas
        sl = ael + colchon * ai
        if not np.isfinite(sl):
            continue
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:                  # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue

        out.append(Senal(i, -1, sl=float(sl),
                         tp=float(ci * (1.0 - f_tp * d1r)) if f_tp > 0 else None,
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F075"))
        ult_i = i
    return out
