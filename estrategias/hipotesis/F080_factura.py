# -*- coding: utf-8 -*-
"""F080 — La FACTURA del alquiler (tasa x contratos abiertos) y la hora en que se cobra: operar
contra el lado que acaba de pagar un alquiler grande por un precio que no se movió (1h, RANGO).

LA CANTIDAD NUEVA: funding x oi — EL TAMAÑO DEL ALQUILER, NO SU PRECIO

Trece hipótesis de este laboratorio usaron `funding` (F010, F015, F048, F049, F053, F054, F057,
F074...) y dieciocho usaron `oi`. Ninguna las multiplicó. Y el producto no es un adorno: es otra
cantidad, con otra unidad y otro significado económico.

    `funding` es el PRECIO del alquiler (una tasa, sin unidades).
    `funding x oi` es el ALQUILER (monedas por período).

Una tasa de 0,10% sobre un interés abierto diminuto es un precio alto que nadie paga: cuando esa
gente se cansa y cierra, su flujo no mueve nada. Una tasa de 0,01% sobre un interés abierto enorme es
un precio barato que paga una multitud: cuando ESA cohorte se cansa, lo que entra al libro es una
montaña de contratos. Lo que importa para el precio no es cuánto le duele a cada uno: es cuántas
monedas van a tener que cambiar de manos cuando dejen de pagar.

Y la factura se mide en MONEDAS, no en dólares, a propósito: el libro de órdenes no absorbe dólares,
absorbe contratos. Medir la transferencia en dólares (funding x oi x precio) mezclaría el tamaño de
la cohorte con el precio del activo, que es justo la variable que queremos predecir.

Como cada moneda tiene su escala de interés abierto y su sesgo de funding, la factura NO se compara
contra un umbral absoluto sino contra su propio percentil de los últimos 25 días.

EL SEGUNDO INGREDIENTE NUEVO: EL RELOJ DEL COBRO (00, 08 y 16 UTC)

El funding no se paga continuamente: se liquida en tres instantes fijos y públicos. Entre liquidación
y liquidación el costo es un devengamiento, un número que se mira; a las 00:00, 08:00 y 16:00 UTC es
un movimiento de efectivo en la cuenta. Esa distinción no es contable: es conductual, y es la razón
por la que el momento de la decisión está en el reloj y no en el precio. El que viene aguantando una
posición que no avanza no la cierra en una hora cualquiera: la cierra cuando le vuelven a cobrar.

Acá eso nunca se midió. F042_turno_peaje lo intentó y quedó INVÁLIDA: no generó una sola señal, con
lo cual el reloj de liquidación sigue sin dato en este laboratorio. Y vale la pena medirlo porque los
dos ingredientes que se cruzan son los dos mejores de la biblioteca: calendario/hora (18 hipótesis,
13 le ganaron al azar, exceso mediano +0,294%, la mejor de todas) y funding (13, 10 le ganaron,
+0,108%). Nunca se usaron juntos.

EL TERCER INGREDIENTE: EL PRECIO NO FUE A NINGUNA PARTE

La carga solo es irracional si no compró nada. Un largo que paga 0,6% semanal mientras el activo sube
8% está comprando apreciación barata y no tiene motivo para irse. El mismo largo que pagó lo mismo
sobre un precio que terminó donde empezó pagó por nada, y esa es la posición cuyo dueño se pregunta
qué está haciendo (es el mecanismo del idea #3 del investigador: arXiv 2212.06888 sobre fundamentos
de perpetuos, con el carry trade de Sharpe 6,45 en 2020-2024 cayendo a 4,06 y a negativo).

«No fue a ninguna parte» se mide contra el RUIDO PROPIO de la moneda y no con un rango móvil: el
movimiento de W barras comparado con lo que daría un paseo al azar con su ATR horario
(u x ATR/precio x raiz(W)). Es una definición de lateralidad sin máximos ni mínimos móviles, que es
lo que usaron las trece hipótesis de RANGO de acá.

QUIÉN PIERDE, EXACTAMENTE

1. **El que acaba de pagar la factura.** No pierde por estar equivocado sobre el activo: pierde
   porque alquiló exposición, el alquiler se le cobró tres veces por día y el activo no le devolvió
   nada. Su salida es voluntaria pero inevitable, y está agendada: ocurre junto a la de los demás
   inquilinos, en las horas en que a todos les cobran.
2. **El que sigue del otro lado del alquiler sin mirar el tamaño.** Cobrar funding es un negocio
   cuyo riesgo es exactamente este: que la cohorte que te paga sea tan grande que al salir te pase
   por encima. Quien mira solo la tasa no puede ver esa diferencia, porque la tasa es la misma con
   una multitud o con cuatro cuentas.

POR QUÉ NO SE ARBITRA: ponerse del otro lado exige seguir alquilando una posición que cuesta y no
rinde, justo cuando el alquiler está en su percentil más alto. El dato es público —Binance publica
funding y open interest— pero lo que se mira es la tasa, porque es el número comparable entre monedas
y el que sale en las pantallas. El producto no está en ninguna pantalla y es el único que tiene
unidades de flujo.

LOS DOS LADOS, Y POR QUÉ ESO ES RANGO

El lado lo decide quién paga, no una etiqueta: factura en su percentil alto = pagan los largos, se
vende; factura en su percentil bajo (funding negativo sobre mucho interés abierto) = pagan los
cortos, se compra. Esa simetría solo es operable en RANGO, que admite los dos lados; y es además la
sección donde vive el mecanismo, porque la condición de disparo EXIGE que el precio no se haya
movido. En ALCISTA el alquiler alto es apreciación comprada barata y el mecanismo no aplica.

LO QUE NO ES

- NO es F010/F048/F049/F053/F054/F057 (nivel de la tasa o cupón acumulado): dos tramos con el mismo
  cupón acumulado tienen facturas que difieren en un orden de magnitud según el interés abierto.
- NO es F074_sin_deuda, que midió la ELASTICIDAD de la tasa al precio.
- NO es F059_atasco (oi / volumen de 24 h: rotación del inventario) ni F077_coste_cohorte (un precio
  construido con el oi). Acá el oi no es ni stock ni flujo ni precio: es el multiplicador que
  convierte una tasa en un flujo de monedas.
- NO es F062/F065/F068/F041, que usan el reloj del día o de la sesión. Este reloj no es horario de
  actividad: son los tres instantes en que se ejecuta una transferencia de efectivo.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F080_factura",
    "seccion": "RANGO",
    "mecanismo": (
        "Cantidad nueva: funding x oi, el TAMAÑO del alquiler y no su precio. Trece hipótesis de acá "
        "usaron funding y dieciocho usaron oi; ninguna las multiplicó, y el producto es otra cantidad "
        "con otra unidad: funding es el PRECIO del alquiler (una tasa sin unidades) y funding x oi es "
        "el ALQUILER (monedas por período). Una tasa de 0,10% sobre un interés abierto diminuto es un "
        "precio alto que nadie paga: cuando esa gente cierra, su flujo no mueve nada. Una tasa de "
        "0,01% sobre un interés abierto enorme es un precio barato que paga una multitud, y cuando esa "
        "cohorte se cansa lo que entra al libro es una montaña de contratos. Lo que importa no es "
        "cuánto le duele a cada uno sino cuántas monedas van a cambiar de manos cuando dejen de pagar; "
        "por eso la factura se mide en MONEDAS y no en dólares (el libro no absorbe dólares, absorbe "
        "contratos, y multiplicar por el precio mezclaría el tamaño de la cohorte con la variable que "
        "se quiere predecir). Se compara contra su propio percentil de 25 días, no contra un umbral. "
        "Segundo ingrediente nuevo: el RELOJ DEL COBRO. El funding no se paga continuamente, se "
        "liquida a las 00, 08 y 16 UTC: entre liquidaciones el costo es un devengamiento que se mira, "
        "en esos instantes es un movimiento de efectivo. El que aguanta una posición que no avanza no "
        "la cierra en una hora cualquiera: la cierra cuando le vuelven a cobrar. Nunca se midió acá "
        "(F042_turno_peaje quedó INVÁLIDA sin generar una sola señal), y cruza los dos mejores "
        "ingredientes de la biblioteca, que nunca se usaron juntos: calendario/hora (18 usos, 13 le "
        "ganaron al azar, +0,294%) y funding (13 usos, 10 le ganaron, +0,108%). Tercer ingrediente: "
        "la carga solo es irracional si no compró nada; un largo que paga 0,6% semanal mientras el "
        "activo sube 8% compra apreciación barata y no se va, el mismo largo sobre un precio que "
        "terminó donde empezó pagó por nada (mecanismo del arXiv 2212.06888 que trajo el "
        "investigador: el carry trade rindió Sharpe 6,45 en 2020-2024 y se dio vuelta). 'No fue a "
        "ninguna parte' se mide contra el ruido PROPIO de la moneda (movimiento de W barras contra "
        "u x ATR/precio x raiz(W)), no con un rango móvil como las trece hipótesis de RANGO de acá. "
        "Pierden (1) el que acaba de pagar la factura, que no se equivocó sobre el activo sino que "
        "alquiló exposición, se le cobró tres veces por día y el activo no le devolvió nada: su "
        "salida es voluntaria pero inevitable y está agendada junto con la de los demás inquilinos; y "
        "(2) el que cobra el alquiler sin mirar el tamaño, cuyo único riesgo real es que la cohorte "
        "que le paga sea tan grande que al salir le pase por encima, algo que la tasa no puede "
        "mostrar porque es la misma con una multitud o con cuatro cuentas. No se arbitra porque el "
        "otro lado exige seguir alquilando una posición que cuesta y no rinde con el alquiler en su "
        "percentil más alto; el dato es público pero lo que se mira es la tasa, que es lo comparable "
        "entre monedas y lo que sale en las pantallas: el producto no está en ninguna pantalla y es "
        "el único con unidades de flujo. No es nivel de tasa ni cupón acumulado (F010, F048, F049, "
        "F053, F054, F057), no es la elasticidad de F074, no es la rotación de F059 ni el precio de "
        "F077 (acá el oi no es stock, flujo ni precio: es el multiplicador que convierte una tasa en "
        "un flujo de monedas) y no es el reloj de actividad de F041/F062/F065/F068."
    ),
    "regla": (
        "En 1h, sección RANGO, los dos lados. Factura = media de (funding x oi) de las últimas W "
        "barras (el funding publicado se repite entre liquidaciones, así que la media por barra es "
        "proporcional a la transferencia del período). Estado: la factura está en su percentil q_b o "
        "más alto de sus propias P barras y es POSITIVA (pagan los largos → se vende) o en 1-q_b o menos "
        "y es NEGATIVA (pagan los cortos → se compra); el signo se exige además del percentil porque "
        "una factura baja pero positiva no es nadie pagando, es poca gente pagando poco, y el lado lo "
        "decide quién paga. Además el precio no fue a ninguna parte: |c/c[-W] - 1| <= u x (ATR/c) x "
        "raiz(W). Gatillo: la barra que CONTIENE la liquidación (apertura a las 00, 08 o 16 UTC, cierre "
        "una hora después) y que confirma el lado con su propio cuerpo —para vender, cierre por debajo "
        "de la apertura y en el tercio inferior de su rango; al revés para comprar—; entrada en la "
        "apertura siguiente, enfriamiento de 24 barras. Calidad Q por señal: volumen >= su mediana de "
        "20; tbuy/vol <= 0,45 vendiendo (>= 0,55 comprando); |c-o| >= 0,6 ATR (desplazamiento: hay "
        "AEL); y esfuerzo contra resultado, (h-l)/vol >= su mediana de 20 (cada unidad de volumen "
        "mueve más precio que lo normal: el otro lado no está defendiendo). Con 3-4 de 4, colchón 1,0 "
        "ATR; con 2, 1,25; con 1, 1,5; con 0 no se entra. SL = AEL ∓ colchón x ATR, con AEL = extremo "
        "de las 12 barras cerradas previas. Objetivo estructural: el otro extremo del tramo en que la "
        "cohorte quedó encerrada (mínimo de las W barras vendiendo, máximo comprando). Se rechaza si "
        "el objetivo no está a f_min veces el riesgo, si 1R < 0,6% (ahí el stop se ensancha, nunca se "
        "achica) o si 1R > 6,0%. Vigencia 240 barras (10 días) como interruptor de emergencia: el "
        "desalojo de una cohorte grande lleva días."
    ),
    "prediccion": (
        "n entre 200 y 500 en entrenamiento LATERAL sumando las 8 monedas. Cuenta de servilleta: 420 "
        "días laterales en entrenamiento, pero los derivados arrancan en 2020-09 (BTC) y 2021-12 (las "
        "otras 7), así que quedan ~230 días laterales con dato x 8 monedas = ~1.800 días-moneda, por "
        "~0,15 señales por día-moneda (de las 3 liquidaciones diarias, el estado está activo ~20% del "
        "tiempo y el cuerpo confirma la mitad de las veces). En walk-forward hay 221 días laterales x "
        "8 con dato completo = ~1.770 días-moneda → n ~ 265, sobre el mínimo de C1 (100): la sección "
        "RANGO es la que mejor protege la muestra y por eso se elige acá y no VENTAS. Los dos lados "
        "van a quedar muy desparejos y eso es parte de la predicción: el funding de cripto es "
        "positivo la mayor parte del tiempo, así que se esperan ~80% de ventas y ~20% de compras, y "
        "el lado corto es el que tiene que mostrar el mecanismo; si el exceso viene del lado largo "
        "con n chico, es ruido. E > +0,40% neto "
        "por operación, PF >= 1,25, aciertos 44-50% con payoff ~1,4 R (R típico 1,2-2,5%, donde el "
        "0,12% pesa 5-10% de R), SR/op >= 0,25. ~8-15 operaciones por moneda y año lateral. Racha "
        "perdedora esperada ~ ln(300)/ln(1/0,54) ~ 9, y hasta ~16 porque las 8 monedas comparten el "
        "ciclo de funding y les cobran a la misma hora. Exigencia sobre el ingrediente, que es lo que "
        "se quiere aprender: el exceso sobre el nulo tiene que CRECER al endurecer q_b (0,90 mejor "
        "que 0,80) y tiene que ser mayor que el de la misma regla con la tasa sola; si la factura no "
        "le gana a la tasa, el interés abierto no agrega nada y el laboratorio deja de tener que "
        "multiplicarlos."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de q_b: ahí no se está cobrando el desalojo de una cohorte "
        "grande sino otra cosa. La mata que la misma regla con `funding` solo (sin multiplicar por "
        "oi) rinda igual: el tamaño del alquiler sería irrelevante y la cantidad nueva no existiría. "
        "La mata que el resultado no dependa de la hora: si disparar en una hora cualquiera del día "
        "rinde lo mismo que en la hora del cobro, el reloj de liquidación no es un momento de "
        "decisión y lo único que queda es un filtro de funding, que ya se midió siete veces. La mata "
        "que el signo se invierta —que con la factura alta convenga COMPRAR—: querría decir que el "
        "alquiler alto señala demanda que sigue pagando por entrar y no una cohorte agotada, y "
        "entonces lo correcto es acompañarla. La mata que haya que sacar la condición de precio "
        "quieto para que funcione: sin ella esto es un filtro de funding en cualquier contexto, que "
        "es S5 y está muerto. La mata que n no llegue a 100 en walk-forward. Y racha perdedora muy "
        "por encima de 16 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 950,
    "variantes": [
        {"W": 120, "P": 600, "q_b": 0.80, "u": 1.0, "f_min": 1.2, "k_tr": 0.0},
        {"W": 120, "P": 600, "q_b": 0.90, "u": 1.0, "f_min": 1.2, "k_tr": 0.0},
        {"W": 168, "P": 480, "q_b": 0.80, "u": 0.7, "f_min": 1.2, "k_tr": 0.0},
        {"W": 120, "P": 600, "q_b": 0.80, "u": 1.0, "f_min": 1.2, "k_tr": 1.0},
    ],
}

VENT_VOL = 20     # el volumen y el filo normales de la moneda
V_AEL = 12        # el extremo local que invalidaría la salida de la cohorte
ENFRIA = 24       # un día entre señales: hay tres cobros por día y la decisión es una
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060    # más que esto no es el desalojo de una cohorte: es el movimiento entero
MAX_B = 240       # 10 días: interruptor de emergencia, no una duración


def senales(df, W=120, P=600, q_b=0.80, u=1.0, f_min=1.2, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # LA FACTURA: tasa x contratos abiertos = monedas de alquiler por período, no una tasa
    factura = (df["funding"] * df["oi"]).rolling(W, min_periods=W // 2).mean()
    alto_f = factura.rolling(P, min_periods=P // 3).quantile(q_b)
    bajo_f = factura.rolling(P, min_periods=P // 3).quantile(1.0 - q_b)

    # el precio no fue a ninguna parte CONTRA SU PROPIO RUIDO (sin rangos móviles)
    deriva = (c / c.shift(W) - 1.0).abs()
    quieto = deriva <= u * (a / c) * np.sqrt(float(W))

    # el reloj del cobro: la barra que contiene la liquidación de funding
    hora = (df["t"] // 3600000) % 24
    cobro = (hora == 0) | (hora == 8) | (hora == 16)

    pos = ((c - l) / (h - l)).where(h > l, 0.5)
    # el lado lo decide QUIÉN PAGA: hace falta que la factura exista y sea extrema, no solo extrema
    estado = cobro & quieto
    vende = estado & (factura > 0) & (factura >= alto_f) & (c < o) & (pos <= 0.35)
    compra = estado & (factura < 0) & (factura <= bajo_f) & (c > o) & (pos >= 0.65)

    vmed = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    filo = ((h - l) / vol).where(vol > 0)                      # rango por unidad de volumen
    filo_n = filo / filo.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)

    ov, hv, lv, cv = o.to_numpy(float), h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, vlv, vmv = a.to_numpy(float), vol.to_numpy(float), vmed.to_numpy(float)
    tbv, fnv = ratio_tb.to_numpy(float), filo_n.to_numpy(float)
    vn, cp = vende.to_numpy(), compra.to_numpy()
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(vn | cp):
        i = int(i)
        if i < W + V_AEL or i - ult_i < ENFRIA:
            continue
        d = -1 if vn[i] else 1
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        q_cal = 0
        q_cal += 1 if vlv[i] >= vmv[i] else 0                                  # el cobro tuvo gente
        q_cal += 1 if (tbv[i] <= 0.45 if d < 0 else tbv[i] >= 0.55) else 0     # taker del lado que sale
        q_cal += 1 if abs(cv[i] - ov[i]) >= 0.6 * ai else 0                   # desplazamiento: hay AEL
        q_cal += 1 if (np.isfinite(fnv[i]) and fnv[i] >= 1.0) else 0           # nadie defiende el paso
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        if d < 0:
            ael = hv[i - V_AEL:i + 1].max()
            sl = ael + colchon * ai
            objetivo = lv[i - W + 1:i + 1].min()      # el otro extremo del encierro
        else:
            ael = lv[i - V_AEL:i + 1].min()
            sl = ael - colchon * ai
            objetivo = hv[i - W + 1:i + 1].max()
        if not (np.isfinite(sl) and np.isfinite(objetivo)):
            continue
        if d * (ci - sl) <= 0:                        # el stop tiene que estar del lado que invalida
            continue
        d1r = abs(sl - ci) / ci
        if d1r < MIN_1R:                              # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * MIN_1R)
        if d1r > MAX_1R:
            continue
        if d * (objetivo - ci) < f_min * d1r * ci:    # el viaje no paga el riesgo
            continue

        out.append(Senal(i, d, sl=float(sl), tp=float(objetivo),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F080"))
        ult_i = i
    return out
