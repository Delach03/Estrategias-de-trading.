# -*- coding: utf-8 -*-
"""F094 — El traspaso de inventario: contar las barras en que los grandes SUELTAN largo mientras el
censo de cuentas lo RECOGE, y vender el rebote que flaquea (1h, VENTAS, solo cortos).

LA CANTIDAD NUEVA: LA TASA DE BARRAS EN QUE LAS DOS COHORTES SE MUEVEN EN SENTIDO CONTRARIO

    traspaso = ( #barras con Δlargos_top_posicion < 0 y Δlargos_cuentas > 0
               - #barras con Δlargos_top_posicion > 0 y Δlargos_cuentas < 0 ) / W

Binance publica dos censos distintos y esta casa los usó once veces, siempre de la misma forma: como
NIVEL o como PERCENTIL de una de las dos series (F017, F029-F033, F044, F063, F067), o como la
BRECHA entre las dos en un instante (F008_cohortes), o como la correlación de una de ellas con el
precio (F089). Nunca se midió la relación entre los CAMBIOS de las dos, que es una pregunta distinta:
no «quién está más largo» sino «hacia dónde se está moviendo el inventario».

El nivel no sirve para esta pregunta y es fácil ver por qué: dos mercados con la misma brecha entre
cohortes pueden estar uno en calma y el otro en plena transferencia. El nivel es una foto del
balance; el conteo de barras con signos opuestos es el registro de las operaciones que lo cambiaron.

EL MECANISMO: DISTRIBUIR ES UNA TRANSFERENCIA, Y ACÁ SE VE DIRECTAMENTE

Distribución no es un dibujo en el gráfico: es un cambio de manos. Para que una posición grande se
deshaga alguien tiene que tomarla, y en un perpetuo ese alguien está contado. Si durante días el
tamaño de posición de los top traders se corre del lado largo en las MISMAS barras en que la fracción
de todas las cuentas se corre hacia el largo, el inventario largo está pasando de pocas manos grandes
a muchas manos chicas. Eso tiene tres consecuencias mecánicas, no interpretativas:

1. **El apalancamiento promedio del lado largo sube** aunque el precio no se mueva: la misma
   exposición queda repartida entre cuentas más chicas, con menos colateral por contrato.
2. **Los stops se juntan.** Las cuentas chicas entran casi todas en los mismos días y con el mismo
   gatillo (el rebote), así que su nivel de dolor es común y está a pocos por ciento.
3. **El que compraría en la caída ya no está.** El grande que vendió su largo no es comprador de
   soporte: acaba de usar el rebote como su ventanilla de salida.

En sección VENTAS —BTC bajando más de 15% a 90 días— esto describe exactamente la mecánica del rebote
de mercado bajista: el rebote existe porque alguien grande necesita vender a un precio menos malo, y
termina cuando terminó de vender.

EL GATILLO: EL REBOTE QUE FLAQUEA, DESPUÉS DEL CIERRE

Con el traspaso en curso, se vende la primera barra que (a) está en la mitad alta del rango de las
últimas 48 horas —o sea el rebote llegó a algún lado, no se vende el medio de la caída— y (b) cierra
en el tercio bajo de su propio rango, que es el rebote fallando dentro de su propia hora. No se
rompe nada: romper es el primer movimiento y es tarde (es lo que diagnosticó F054 sobre F049). El
estado se re-arma cada 12 barras mientras el traspaso siga, porque es una condición del tramo y no un
evento; el motor mantiene una sola posición por moneda, así que no se apilan.

QUIÉN PIERDE, EXACTAMENTE: la cuenta chica que compra el rebote de un mercado bajista y que está
contada, una por una, en `largos_cuentas`. No es «el retail» como figura retórica: es el aumento de
la fracción de cuentas en largo medido en las mismas horas en que el tamaño grande se iba. Del otro
lado, el que pierde dos veces es el que lee los paneles de long/short ratio como nivel y concluye
«hay demasiados largos, ya va a girar»: ese número, solo, no distingue un mercado con muchos largos
estables de uno en el que los largos cambiaron de dueño la semana pasada.

POR QUÉ NO SE ARBITRA: las dos series son públicas y gratis, y por eso mismo se consumen como
titulares de nivel («el ratio está en 2,5»). Mirar los CAMBIOS CONJUNTOS exige guardar las dos
series alineadas, diferenciarlas, filtrar el ruido de publicación con una zona muerta propia de cada
moneda y recién entonces contar coincidencias de signo: un cálculo sobre historial, no una lectura.
Y lo que pide hacer es vender un rebote que todavía sube, en el único régimen en el que todo el mundo
está esperando el piso.

LO QUE NO ES

- NO es F008_cohortes: ahí la señal es la BRECHA de nivel (largos_top_posicion - largos_cuentas) en
  un instante. Acá los niveles pueden ser cualquiera y la brecha puede estar quieta; lo que importa
  es cuántas barras las dos series se movieron en sentido contrario.
- NO es F089_demanda_atrapada, que correlaciona Δlargos_cuentas con Δprecio. Esa pregunta involucra
  el PRECIO; esta no mira el precio en absoluto: compara dos poblaciones entre sí. Un traspaso puede
  ocurrir con el precio perfectamente plano.
- NO es F036_concentracion (los dos ratios top como niveles en 1d, una de las peores) ni F067_apinado
  (el censo como nivel/percentil).
- NO es F091 (conteo de vuelcos de funding: otro dato, y el conteo es de UNA serie que cruza cero;
  acá son DOS series que divergen) ni F081 (agresión repartida por precio).
- Si el resultado no depende de `u`, esto es vender rebotes en tendencia bajista, que es lo que hace
  el nulo de C8 por construcción: primera línea de `refuta_si`.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F094_traspaso",
    "seccion": "VENTAS",
    "mecanismo": (
        "Cantidad nueva: la tasa de barras en que los DOS censos se mueven en sentido contrario. "
        "traspaso = (#barras con delta largos_top_posicion < 0 y delta largos_cuentas > 0 - #barras "
        "con los signos al revés) / W. Binance publica dos censos y esta casa los usó once veces "
        "siempre igual: como NIVEL o percentil de una de las series (F017, F029-F033, F044, F063, "
        "F067), como BRECHA entre las dos en un instante (F008) o como correlación de una de ellas con "
        "el precio (F089). Nunca se midió la relación entre los CAMBIOS de las dos, que es otra "
        "pregunta: no 'quién está más largo' sino 'hacia dónde se está moviendo el inventario'. El "
        "nivel no sirve para eso y se ve por qué: dos mercados con la misma brecha pueden estar uno en "
        "calma y el otro en plena transferencia; el nivel es la foto del balance, el conteo de barras "
        "con signos opuestos es el registro de las operaciones que lo cambiaron. Mecanismo: distribuir "
        "no es un dibujo, es un cambio de manos, y para que una posición grande se deshaga alguien "
        "tiene que tomarla -en un perpetuo ese alguien está contado-. Si durante días el tamaño de "
        "posición de los top traders se corre del lado largo en las MISMAS barras en que la fracción "
        "de todas las cuentas se corre hacia el largo, el inventario largo está pasando de pocas manos "
        "grandes a muchas manos chicas, y eso tiene tres consecuencias mecánicas y no "
        "interpretativas: (1) el apalancamiento promedio del lado largo sube aunque el precio no se "
        "mueva, porque la misma exposición queda repartida entre cuentas con menos colateral por "
        "contrato; (2) los stops se juntan, porque las cuentas chicas entran casi todas en los mismos "
        "días con el mismo gatillo -el rebote- y su nivel de dolor es común y está a pocos por ciento; "
        "(3) el que compraría en la caída ya no está, porque el grande que vendió su largo no es "
        "comprador de soporte: acaba de usar el rebote como ventanilla de salida. En sección VENTAS "
        "eso describe la mecánica del rebote de mercado bajista: existe porque alguien grande necesita "
        "vender a un precio menos malo y termina cuando terminó de vender. Pierde la cuenta chica que "
        "compra el rebote y que está contada una por una en largos_cuentas: no es 'el retail' como "
        "figura retórica, es el aumento de la fracción de cuentas en largo medido en las mismas horas "
        "en que el tamaño grande se iba. Y pierde el que lee el panel de long/short ratio como nivel y "
        "concluye 'hay demasiados largos, ya va a girar': ese número solo no distingue un mercado con "
        "muchos largos estables de uno donde los largos cambiaron de dueño la semana pasada. No se "
        "arbitra porque las dos series son públicas y gratis y por eso se consumen como titulares de "
        "nivel; mirar los cambios CONJUNTOS exige guardar las dos series alineadas, diferenciarlas, "
        "filtrar el ruido de publicación con una zona muerta propia de cada moneda y recién entonces "
        "contar coincidencias de signo, un cálculo sobre historial y no una lectura de panel, y lo que "
        "pide hacer es vender un rebote que todavía sube en el único régimen en que todos esperan el "
        "piso. No es F008 (brecha de nivel en un instante: acá los niveles pueden ser cualquiera y la "
        "brecha puede estar quieta), no es F089 (correlación de un censo con el PRECIO: esta no mira "
        "el precio, compara dos poblaciones entre sí, y un traspaso puede ocurrir con el precio "
        "plano), no es F036 ni F067 (los ratios como niveles) y no es F091 (conteo de vuelcos de UNA "
        "serie que cruza cero, con otro dato)."
    ),
    "regla": (
        "En 1h, sección VENTAS, solo cortos. Los cambios se miden en 4 barras (el dato publicado tiene "
        "ruido de muestreo): dtop = largos_top_posicion(i) - largos_top_posicion(i-4), dret = "
        "largos_cuentas(i) - largos_cuentas(i-4). Zona muerta propia de cada moneda y de cada serie: "
        "0,5 x la mediana de |cambio| de las últimas 480 barras. Barra de entrega: dtop por debajo de "
        "-zona y dret por encima de +zona (el grande suelta largo, el censo lo recoge); barra de "
        "devolución: lo contrario. traspaso = (entregas - devoluciones) / W en las últimas W = 168 "
        "barras (7 días). Estado: traspaso >= u = 0,08, el 80% de las barras de la ventana con dato de "
        "los dos censos (sin dato no hay señal) y largos_cuentas(i) > largos_cuentas(i-W), o sea que "
        "la cohorte chica efectivamente creció. Gatillo con la barra ya cerrada: el cierre está en la "
        "mitad alta del rango de las últimas 48 barras (el rebote llegó a algún lado; no se vende el "
        "medio de la caída) y la barra cierra en el tercio bajo de su propio rango (el rebote falla "
        "dentro de su hora). No se rompe nada: el quiebre es el primer movimiento y llega tarde. El "
        "estado se re-arma cada 12 barras mientras el traspaso siga. Calidad Q por señal, cuatro "
        "chequeos: tbuy/vol <= 0,48 (la barra la hizo venta agresiva); cierre en el quinto bajo de su "
        "rango; volumen >= su mediana de 20; y rebote extendido (cierre en el 70% alto del rango de 48 "
        "barras: mejor lugar para vender). Con 3-4 de 4 colchón 1,0 ATR, con 2 1,25, con 1 1,5, con 0 "
        "no se entra. SL = máximo de las últimas 18 barras cerradas + colchón x ATR: ese máximo es el "
        "techo del rebote y superarlo invalida la tesis (querría decir que el grande no estaba "
        "vendiendo), y el colchón va por fuera porque el motor para por TOQUE. Objetivo estructural: "
        "el mínimo de las últimas 72 barras, el piso desde el que salió el rebote. Se rechaza si el "
        "objetivo no paga f_min = 1,3 veces el riesgo, si 1R < 0,6% (el stop se ensancha hasta ahí, "
        "nunca se achica) o si 1R > 6%. max_barras 240 (10 días) como interruptor de emergencia: la "
        "operación dura lo que dure el tramo de distribución."
    ),
    "prediccion": (
        "n entre 220 y 600 en entrenamiento BAJISTA sumando las 8 monedas. Cuenta: 334 días bajistas x "
        "8 = 2.672 días-moneda, de los que se caen los anteriores a 2021-12 en las 7 monedas que no "
        "son BTC (no hay censos) y quedan ~2.000 x 24 = ~48.000 barras; el estado del traspaso está "
        "activo ~15% del tiempo, el rebote que flaquea en la mitad alta del rango ocurre en ~15% de "
        "las barras, el re-armado cada 12 barras y los filtros de Q, 1R y objetivo recortan el resto, "
        "y con una sola posición por moneda y duración media de 20-50 h quedan ~0,15 señales por "
        "día-moneda. RIESGO DECLARADO de la sección: en walk-forward hay 42 días bajistas x 8 = 336 "
        "días-moneda -> n ~ 60-110, en el límite de C1 (100). Es el riesgo estructural de VENTAS (lo "
        "mismo declaró F081) y por eso la regla tiene una sola afirmación y un gatillo, sin filtros "
        "extra. E > +0,40% neto por operación, PF >= 1,25, aciertos 42-48% con payoff ~1,5 R (R típico "
        "1,2-2,5%, donde el 0,12% pesa 5-10% de R), SR/op >= 0,25. ~12-20 operaciones por moneda y año "
        "bajista. Racha perdedora esperada ~ ln(350)/ln(1/0,55) ~ 10, y hasta ~17 porque las 8 monedas "
        "comparten el régimen y el traspaso de inventario ocurre en todas en los mismos meses. "
        "Exigencia sobre el ingrediente: el exceso sobre el nulo tiene que CRECER con u (0,12 mejor "
        "que 0,08), porque si el traspaso informa, informa más cuanto más barras lo registran."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de u: con u = -1 esto es vender rebotes en tendencia "
        "bajista, que es el nulo de C8 por construcción (cortos del mismo lado y del mismo régimen); "
        "si rinde igual, el conteo conjunto de los dos censos no agrega nada y el mecanismo de la "
        "transferencia es falso. La mata que rinda igual contando solo UNA de las dos series (solo que "
        "el censo de cuentas sube, o solo que el tamaño grande baja): ahí la hipótesis se reduce a "
        "F063/F067 o a F036 y la idea de que lo que importa es la COINCIDENCIA se cae. La mata que el "
        "signo se invierta -que convenga comprar cuando hay traspaso-: querría decir que el tamaño "
        "grande vende temprano y mal y que la cohorte chica tiene razón, que sería un hallazgo y es "
        "otra hipótesis. La mata que no dependa de la zona muerta: si contar los cambios sin filtrar "
        "el ruido de publicación rinde lo mismo, se están contando errores de muestreo y no "
        "decisiones. La mata que no dependa de W: si 2 días rinden igual que 7, no hay ninguna "
        "transferencia en curso, hay ruido. La mata que la mayoría salga por SL: el techo del rebote "
        "más el colchón tendría que contener mientras el grande siga vendiendo; si no contiene, el "
        "traspaso que se midió no era una salida. La mata que n no llegue a 100 en walk-forward: eso "
        "es fracaso de MUESTRA de la sección y no del mecanismo -el mismo traspaso existe en RANGO, "
        "donde hay 221 días laterales-, y ahí lo que corresponde es la versión RANGO y no tocar esta. "
        "Y racha perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 900,
    "variantes": [
        {"W": 168, "u": 0.08, "f_min": 1.3, "k_tr": 0.0},
        {"W": 168, "u": 0.12, "f_min": 1.3, "k_tr": 0.0},
        {"W": 336, "u": 0.08, "f_min": 1.3, "k_tr": 0.0},
        {"W": 168, "u": 0.08, "f_min": 1.3, "k_tr": 1.0},
    ],
}

D_S = 4           # los censos se publican con ruido de muestreo: el cambio se mide en 4 barras
VENT_S = 480      # la escala propia de cada serie EN ESTA MONEDA (20 días)
Z_M = 0.5         # zona muerta en unidades de esa escala: por debajo es ruido de publicación
MIN_DATO = 0.80   # fracción mínima de barras de la ventana con dato de los dos censos
V_RANGO = 48      # el tramo del rebote
V_AEL = 18        # el techo del rebote: superarlo invalida la tesis
V_OBJ = 72        # el piso desde el que salió el rebote
VENT_VOL = 20
ENFRIA = 12       # el traspaso es una condición del tramo: el estado se re-arma medio día
MIN_1R = 0.006
MAX_1R = 0.060
MAX_B = 240       # 10 días: interruptor de emergencia, no una duración


def senales(df, W=168, u=0.08, f_min=1.3, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    W = int(W)

    top, ret = df["largos_top_posicion"], df["largos_cuentas"]
    dtop, dret = top.diff(D_S), ret.diff(D_S)
    z_top = Z_M * dtop.abs().rolling(VENT_S, min_periods=VENT_S // 3).median()
    z_ret = Z_M * dret.abs().rolling(VENT_S, min_periods=VENT_S // 3).median()

    entrega = (dtop < -z_top) & (dret > z_ret)      # el grande suelta largo, el censo lo recoge
    devuelve = (dtop > z_top) & (dret < -z_ret)
    tras = (entrega.astype(float) - devuelve.astype(float)).rolling(W, min_periods=W).mean()
    cob = (dtop.notna() & dret.notna() & z_top.notna() & z_ret.notna()).astype(float) \
        .rolling(W, min_periods=W).mean()
    crecio = ret > ret.shift(W)                     # la cohorte chica efectivamente creció

    hi_r = h.rolling(V_RANGO, min_periods=V_RANGO).max()
    lo_r = l.rolling(V_RANGO, min_periods=V_RANGO).min()
    pos_r = ((c - lo_r) / (hi_r - lo_r)).where(hi_r > lo_r, 0.5)
    pos = ((c - l) / (h - l)).where(h > l, 0.5)
    vmed = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    vlv, av = vol.to_numpy(float), a.to_numpy(float)
    agv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)
    posv, prv, vmv = pos.to_numpy(float), pos_r.to_numpy(float), vmed.to_numpy(float)
    trv, cbv = tras.to_numpy(float), cob.to_numpy(float)

    estado = (np.isfinite(trv) & (trv >= u) & np.isfinite(cbv) & (cbv >= MIN_DATO)
              & crecio.to_numpy(bool))
    flaquea = np.isfinite(prv) & (prv >= 0.50) & (posv <= 0.33)

    ult_i = -10 ** 9
    out = []
    for i in np.flatnonzero(estado & flaquea):
        i = int(i)
        if i < W + VENT_S // 3 + V_OBJ or i - ult_i < ENFRIA:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and ci > 0 and np.isfinite(ai) and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        q_cal = 0
        q_cal += 1 if agv[i] <= 0.48 else 0          # la hora la hizo venta agresiva
        q_cal += 1 if posv[i] <= 0.20 else 0
        q_cal += 1 if vlv[i] >= vmv[i] else 0        # con participación: alguien transfirió
        q_cal += 1 if prv[i] >= 0.70 else 0          # rebote extendido: mejor lugar para vender
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        ael = hv[i - V_AEL + 1:i + 1].max()          # el techo del rebote
        objetivo = lv[i - V_OBJ + 1:i + 1].min()     # el piso del que salió
        if not (np.isfinite(ael) and np.isfinite(objetivo)):
            continue
        sl = ael + colchon * ai
        if not (sl > ci) or objetivo >= ci:
            continue
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:                             # el colchón se ensancha, nunca se achica
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R or (ci - objetivo) < f_min * d1r * ci:
            continue

        out.append(Senal(i, -1, sl=float(sl), tp=float(objetivo),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F094"))
        ult_i = i
    return out
