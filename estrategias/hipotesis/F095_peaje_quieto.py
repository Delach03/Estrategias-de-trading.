# -*- coding: utf-8 -*-
"""F095 — El peaje medido en unidades de lo que el mercado da: operar la RENDICIÓN del lado que
paga alquiler en un mercado que no se mueve (1h, RANGO, los dos lados).

LA CANTIDAD NUEVA: EL ALQUILER DIVIDIDO POR EL RANGO, NO POR EL PRECIO

    carga = 3 x funding / ((max(h,24) - min(l,24)) / c suavizado 3 días)

`funding` es una tasa sobre el nocional: dice qué fracción del precio paga el lado cargado cada 8
horas. Las quince hipótesis de esta casa que lo usaron lo tomaron siempre en esa unidad —el nivel
(F010, F015, F048, F049, F053, F054, F057), el cupón acumulado, la elasticidad al precio (F074), el
producto por el interés abierto (F080), el conteo de vuelcos de signo (F091)— y en esa unidad el
número no se puede interpretar, porque al que paga no le importa qué fracción del PRECIO entrega:
le importa qué fracción del MOVIMIENTO que puede esperar entrega. Son cosas distintas y la
diferencia es de un orden de magnitud:

- funding 0,05% por período en una moneda que recorre 6% por día: paga 0,15% diario contra 6% de
  recorrido, el 2,5% de la oportunidad. Es ruido y lo paga con la mano en el bolsillo.
- el MISMO 0,05% en la misma moneda cuando recorre 1,2% por día: paga 0,15% contra 1,2%, el 12,5%
  de la oportunidad diaria, cada día. En ocho días entregó un día entero de recorrido.

`carga` es ese cociente: el peaje expresado en unidades de lo único que lo puede compensar. Es
adimensional, es comparable entre monedas y entre épocas, y no existe en ninguna hipótesis previa.

POR QUÉ ESTO PERTENECE A RANGO Y NO A OTRA SECCIÓN

El denominador es la volatilidad realizada. Un alquiler caro se vuelve insoportable exactamente
cuando el mercado deja de moverse, y el régimen en que el mercado no se mueve es el que define la
sección RANGO. No es una preferencia de muestra: la hipótesis solo tiene sentido ahí. En tendencia
el que paga está siendo compensado por el precio y la carga es chica por construcción, porque el
denominador es grande. Es la «trampa lateral» que describe la fuente de funding del operador, pero
medida: el mercado quieto es el que cobra el peaje más caro.

EL MECANISMO: LA RENDICIÓN NO ES UNA LIQUIDACIÓN

Hay dos formas de que una posición apalancada se cierre. Una es la liquidación, que es violenta,
visible y la miraron veinte hipótesis de acá por el lado del interés abierto. La otra es la
rendición: el que paga alquiler sin recibir movimiento no se funde, se aburre y se va. Es más lenta,
no deja un pico en ningún panel, y por eso no está arbitrada. Lo que la hace predecible es que el
costo es contractual y el aburrimiento está sincronizado: todos los que entraron en la misma semana
pagan el mismo peaje contra el mismo rango muerto y revisan su posición cuando el precio les hace la
primera pregunta seria. Ese es el gatillo: la primera barra que cierra contra ellos, con gente
adentro, después de tres días sin que el precio les haya dado nada.

Tres condiciones de dos familias, y ninguna repite a otra:
1. **Apalancamiento:** `|carga|` por encima de un piso absoluto Y de 1,8 veces la mediana de la
   propia moneda (hay monedas cuyo alquiler es siempre caro y monedas donde nunca lo es: el piso
   evita disparar en las segundas y la mediana propia evita disparar siempre en las primeras).
2. **Precio, parte 1 — que no haya habido compensación:** el retorno de las últimas W_p horas, en
   valor absoluto, es menor que 0,75 veces lo que la moneda recorre en un día. Tres días de pagar y
   el precio sigue donde estaba. Esta es la condición que convierte el costo en pérdida.
3. **Precio, parte 2 — el gatillo, con la barra ya cerrada:** cierre en el tercio adverso de su
   propio rango y cuerpo en contra del que paga. No se rompe nada, no hay borde de rango, no hay
   barrido: el único evento es el que paga mirando su pantalla.

QUIÉN PIERDE, EXACTAMENTE: el que mantiene una posición apalancada en el lado que financia porque
mide su costo en por ciento del precio («0,05% es nada») en vez de medirlo contra el recorrido que
el mercado le está ofreciendo («12% de lo que este mercado da por día, todos los días»). Del otro
lado del trade está su cierre. Y pierde doble el que lee los paneles de funding por nivel y concluye
«el alquiler está normal»: el mismo nivel es trivial en un mercado de 6% diario y confiscatorio en
uno de 1,2%, y el panel no muestra el denominador.

POR QUÉ NO SE ARBITRA: la tasa de funding está en la primera pantalla de cualquier exchange y por
eso se consume como nivel. Para ver la carga hay que dividirla por la volatilidad realizada de la
propia moneda y compararla con su propia historia, que es un cálculo sobre dos series y no una
lectura. Y lo que la hipótesis pide hacer es vender un mercado que no se mueve, que es la operación
con la peor fama del oficio: todo el mundo está esperando la ruptura y nadie quiere pagar comisión
por un mercado lateral.

LA SALIDA: NO HAY UN PRECIO

La rendición de una cohorte no termina en un nivel, termina cuando se fue. No se puede poner un
objetivo estructural honesto, así que la variante que se juzga no lleva `tp`: lleva trailing a la
distancia entrada→SL y un interruptor de emergencia de 168 barras, que es la vigencia del mecanismo
(a los siete días el alquiler se normalizó o la posición ya se cerró). Una variante usa tp = f_tp·R
para medir cuánto de la ventaja está en la cola.

LO QUE NO ES

- NO es F091_vaiven_rentado: ahí la cantidad es el CONTEO de cruces de signo del funding y la
  operación es fadear un barrido del borde de un rango, con objetivo en el borde opuesto. Acá el
  signo del funding no cambia nunca durante la señal, no hay rango dibujado, no hay borde, no hay
  barrido y no hay objetivo. El funding puede estar perfectamente estable: lo que importa es su
  tamaño contra la volatilidad.
- NO es F069_equilibrio, que construía un PRECIO (VWAP x alquiler acumulado) y lo operaba como
  nivel. Acá no se construye ningún precio: se comparan dos retornos adimensionales.
- NO es F080_factura (funding x oi: el TAMAÑO del pago en dólares, un número con unidad de dinero
  que crece con el mercado) ni F074_sin_deuda (la elasticidad del alquiler al precio).
- NO es compresión y no apuesta a ninguna explosión (S6 está muerta): la baja volatilidad acá no
  predice nada por sí misma, es el DENOMINADOR que convierte un peaje normal en un peaje caro. Con
  funding cero, un mercado quieto no genera ninguna señal.
- Si el resultado no depende de `u`, esto es vender cualquier barra roja en un mercado lateral, que
  es el nulo de C8 por construcción. Es la primera línea de `refuta_si`.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F095_peaje_quieto",
    "seccion": "RANGO",
    "fuente": "_fuentes/Funding Crowded Longs Funding Tax And Backtest.txt",
    "mecanismo": (
        "Cantidad nueva: el alquiler dividido por el RANGO y no por el precio. carga = 3 x funding / "
        "((max(h,24) - min(l,24))/c suavizado 3 dias). funding es una tasa sobre el nocional: dice que "
        "fraccion del PRECIO entrega el lado cargado cada 8 h, y las quince hipotesis de esta casa que "
        "lo usaron lo tomaron siempre en esa unidad (nivel en F010/F015/F048/F049/F053/F054/F057, cupon "
        "acumulado, elasticidad al precio en F074, producto por el oi en F080, conteo de vuelcos de "
        "signo en F091). En esa unidad el numero no se puede interpretar, porque al que paga no le "
        "importa que fraccion del precio entrega sino que fraccion del MOVIMIENTO que puede esperar, y "
        "la diferencia es de un orden de magnitud: funding 0,05% por periodo en una moneda que recorre "
        "6% diario es 0,15% contra 6%, el 2,5% de la oportunidad, ruido; el MISMO 0,05% cuando recorre "
        "1,2% diario es el 12,5% de la oportunidad todos los dias, y en ocho dias entrego un dia entero "
        "de recorrido. carga es ese cociente: el peaje en unidades de lo unico que lo puede compensar, "
        "adimensional y comparable entre monedas y epocas. Pertenece a RANGO por construccion y no por "
        "conveniencia de muestra: el denominador es la volatilidad realizada, asi que un alquiler caro "
        "se vuelve insoportable exactamente cuando el mercado deja de moverse, que es el regimen que "
        "define la seccion; en tendencia el que paga esta siendo compensado y la carga es chica porque "
        "el denominador es grande. Es la 'trampa lateral' de la fuente de funding del operador, pero "
        "medida. Mecanismo: hay dos formas de cerrar una posicion apalancada. La liquidacion es "
        "violenta, visible y la miraron veinte hipotesis de aca por el lado del oi. La rendicion es la "
        "otra: el que paga alquiler sin recibir movimiento no se funde, se aburre y se va. Es lenta, no "
        "deja pico en ningun panel y por eso no esta arbitrada; lo que la hace predecible es que el "
        "costo es contractual y el aburrimiento esta sincronizado, porque todos los que entraron la "
        "misma semana pagan el mismo peaje contra el mismo rango muerto y revisan la posicion cuando el "
        "precio les hace la primera pregunta seria. Pierde el que mide su costo en por ciento del "
        "precio ('0,05% es nada') en vez de medirlo contra el recorrido que el mercado ofrece ('12% de "
        "lo que este mercado da por dia, todos los dias'): del otro lado del trade esta su cierre. Y "
        "pierde doble el que lee el panel de funding por nivel y concluye 'esta normal', porque el "
        "mismo nivel es trivial en un mercado de 6% diario y confiscatorio en uno de 1,2% y el panel no "
        "muestra el denominador. No se arbitra porque la tasa esta en la primera pantalla de cualquier "
        "exchange y por eso se consume como nivel: ver la carga exige dividirla por la volatilidad "
        "realizada de la propia moneda y compararla con su propia historia, un calculo sobre dos series "
        "y no una lectura, y lo que pide hacer es vender un mercado que no se mueve, la operacion con "
        "peor fama del oficio. No es F091 (ahi la cantidad es el conteo de cruces de signo y la "
        "operacion es fadear un barrido de borde con objetivo en el borde opuesto: aca el signo no "
        "cambia durante la senal, no hay rango dibujado ni borde ni barrido ni objetivo, y el funding "
        "puede estar estable porque lo que importa es su tamano contra la volatilidad). No es F069, que "
        "construia un PRECIO (VWAP x alquiler acumulado) y lo operaba como nivel: aca no se construye "
        "ningun precio, se comparan dos retornos adimensionales. No es F080 (funding x oi es el TAMANO "
        "del pago en dinero) ni F074 (elasticidad). No es compresion ni apuesta a ninguna explosion (S6 "
        "esta muerta): la baja volatilidad no predice nada por si misma, es el denominador que convierte "
        "un peaje normal en un peaje caro, y con funding cero un mercado quieto no genera senal."
    ),
    "regla": (
        "En 1h, seccion RANGO, los dos lados. Estado de apalancamiento: carga = 3 x funding / mov, con "
        "mov = (maximo de 24 barras - minimo de 24 barras)/c promediado sobre 72 barras (lo que la "
        "moneda recorre en un dia, suavizado en tres). Se exige |carga| >= u (piso absoluto) Y "
        "|carga| >= 1,8 x la mediana de |carga| de las ultimas 600 barras de ESTA moneda: el piso evita "
        "disparar en monedas de alquiler siempre barato y la mediana propia evita disparar siempre en "
        "las de alquiler siempre caro. Sin dato de funding no hay senal. Estado de precio: "
        "|log(c/c[-W_p])| <= 0,75 x mov, o sea que en W_p = 72 horas el precio no le dio al que paga "
        "mas de tres cuartos de un dia de recorrido: pago y no avanzo. Gatillo con la barra ya cerrada: "
        "cierre en el tercio adverso de su propio rango y cuerpo en contra del que paga (si carga > 0 "
        "pagan los largos -> corto; si carga < 0 pagan los cortos -> largo). No se rompe nada, no hay "
        "borde ni barrido: el unico evento es el que paga mirando su pantalla. Enfriamiento de 8 barras "
        "(el estado dura dias y el motor mantiene una sola posicion por moneda). Calidad Q por senal, "
        "cuatro chequeos: cierre en el quinto adverso de su rango; volumen >= su mediana de 20 (la "
        "rendicion tuvo contraparte); tbuy/vol <= 0,45 en cortos y >= 0,55 en largos (el que se rinde "
        "cruza el spread para salir); y cuerpo >= 0,5 ATR (movimiento liquido: sin eso no hay ancla y "
        "el stop seria arbitrario). Con 3-4 de 4 colchon 1,0 ATR, con 2 1,25, con 1 1,5, con 0 no se "
        "entra. SL = AEL +- colchon x ATR con AEL = el maximo (o el minimo) de las 12 barras ya "
        "cerradas: ese nivel es el que invalidaria la tesis, porque recuperarlo significa que el precio "
        "SI esta compensando el alquiler. Si 1R < 0,6% el stop se ensancha hasta ahi (nunca se achica) "
        "y si pasa de 5% no se entra. Sin tp en la variante que se juzga -la rendicion de una cohorte "
        "no termina en un precio, termina cuando se fue-: trailing a la distancia entrada->SL y "
        "max_barras 168 como vigencia del mecanismo (a los 7 dias el alquiler se normalizo o la "
        "posicion ya se cerro). Una variante usa tp = f_tp x R para medir cuanto esta en la cola."
    ),
    "prediccion": (
        "n entre 250 y 550 en entrenamiento LATERAL sumando las 8 monedas. Cuenta: 420 dias laterales x "
        "8 = 3.360 dias-moneda, de los que se caen los anteriores a 2020-09 en BTC y a 2021-12 en las "
        "otras siete (sin funding) y quedan ~2.200 x 24 = ~53.000 barras; el estado de carga extrema "
        "esta activo ~12% del tiempo, el precio sin compensacion ~45%, el gatillo adverso ~18% de las "
        "barras, y entre el enfriamiento, la Q y los filtros de 1R se descarta ~40%: ~0,006 senales por "
        "barra. En walk-forward hay 221 dias laterales x 8 = 1.768 dias-moneda, TODOS con dato de "
        "funding -> n ~ 220-300, comodo sobre C1 (100): es la ventaja de hacer esto en RANGO y no en "
        "VENTAS. Mayoria de cortos, porque el funding de cripto es positivo mas seguido que negativo "
        "(si los cortos fueran menos del 10% de la muestra habria que mirarlo: querria decir que el "
        "lado largo de la carga nunca ocurre y la hipotesis es de un solo lado). E > +0,30% neto por "
        "operacion, PF >= 1,20, aciertos 35-42% con payoff ~2,0 R (R tipico 1,0-2,0%, donde el 0,12% "
        "pesa 6-12% de R), SR/op >= 0,22. Forma esperada del resultado: cola derecha, muchas salidas "
        "chicas por trailing y pocas grandes. Duracion 20-100 h, ~12-20 operaciones por moneda y ano "
        "lateral. Racha perdedora esperada ~ ln(400)/ln(1/0,62) ~ 13, y hasta ~20 porque el funding de "
        "las 8 monedas se encarece el mismo mes. Exigencia sobre el ingrediente: el exceso sobre el "
        "nulo tiene que CRECER con u (0,055 mejor que 0,035), porque si la carga informa, informa mas "
        "cuanto mas caro es el peaje contra lo que el mercado da."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de u: con u = 0 esto es vender cualquier barra roja en un "
        "mercado lateral, que es el nulo de C8 por construccion, y si rinde lo mismo el denominador no "
        "agrega nada. La mata que rinda igual usando funding CRUDO en vez de carga: ahi la idea entera "
        "-que lo que importa es el peaje contra el recorrido- es falsa y la hipotesis se reduce a F010. "
        "La mata que rinda igual usando solo el denominador (vender en mercados quietos, sin mirar el "
        "alquiler): eso seria compresion, que ya esta muerta (S6), y querria decir que el funding es "
        "decorativo. La mata que el signo se invierta -que convenga COMPRAR cuando los largos pagan "
        "caro en un mercado quieto-: querria decir que el alquiler caro mide convencimiento informado y "
        "no costo, lo que seria un hallazgo y es otra hipotesis. La mata que no dependa de la condicion "
        "de no compensacion (|retorno de W_p| chico): si da lo mismo con el precio habiendo avanzado, "
        "no se esta midiendo una perdida acumulada sino el nivel del funding otra vez. La mata que la "
        "mayoria salga por SL: el techo de 12 barras mas el colchon deberia contener mientras la "
        "cohorte se va, y si no contiene lo que habia no era una rendicion. La mata que los cortos "
        "ganen y los largos pierdan sistematicamente con la misma |carga|: eso seria el sesgo de "
        "direccion del mercado y no el mecanismo del peaje, que es simetrico. Y racha perdedora muy por "
        "encima de 20 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 900,
    "variantes": [
        {"u": 0.035, "W_p": 72, "k_tr": 1.0, "f_tp": 0.0},
        {"u": 0.055, "W_p": 72, "k_tr": 1.0, "f_tp": 0.0},
        {"u": 0.035, "W_p": 168, "k_tr": 1.0, "f_tp": 0.0},
        {"u": 0.035, "W_p": 72, "k_tr": 0.0, "f_tp": 1.5},
    ],
}

PER_DIA = 3.0     # tres períodos de funding por día: el alquiler es diario, el rango también
V_DIA = 24        # lo que la moneda recorre en un día
V_SUAVE = 72      # suavizado en tres días: el denominador no puede depender de una sola jornada
VENT_C = 600      # 25 días: la escala propia del peaje EN ESTA MONEDA
M_C = 1.8         # cuántas veces su propia mediana para que el peaje sea caro para ella
Z_Q = 0.75        # "no avanzó": W_p horas de retorno neto por debajo de 3/4 de un día de recorrido
VENT_VOL = 20     # el volumen normal de la moneda
V_AEL = 12        # el nivel cuya recuperación significaría que el precio SÍ compensa el alquiler
ENFRIA = 8
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.050    # más que esto no es una rendición: es el movimiento entero
MAX_B = 168       # 7 días: vigencia del mecanismo, no una duración elegida


def senales(df, u=0.035, W_p=72, k_tr=1.0, f_tp=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    W_p = int(W_p)

    # el denominador económico: lo que esta moneda da en un día, promediado en tres
    recorrido = (h.rolling(V_DIA, min_periods=V_DIA).max()
                 - l.rolling(V_DIA, min_periods=V_DIA).min()) / c
    mov = recorrido.rolling(V_SUAVE, min_periods=V_SUAVE).mean()

    # el peaje en unidades de ese recorrido, y la escala propia de la moneda
    carga = (PER_DIA * df["funding"]) / mov.where(mov > 0)
    esc = carga.abs().rolling(VENT_C, min_periods=VENT_C // 3).median()
    umbral = np.maximum(float(u), M_C * esc)
    caro = carga.abs() >= umbral

    # "pagó y no avanzó": el precio no le devolvió ni tres cuartos de un día de recorrido
    sin_pago = np.log(c / c.shift(W_p)).abs() <= Z_Q * mov

    rango = h - l
    pos = ((c - l) / rango).where(rango > 0, 0.5)
    vmed = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)
    ag = (tbuy / vol).where(vol > 0, 0.5)

    estado = caro.to_numpy(bool) & sin_pago.to_numpy(bool)
    cgv = carga.to_numpy(float)
    corto = estado & (cgv > 0) & (pos.to_numpy(float) <= 0.35) & (c < o).to_numpy(bool)
    largo = estado & (cgv < 0) & (pos.to_numpy(float) >= 0.65) & (c > o).to_numpy(bool)

    ov, hv, lv, cv = (o.to_numpy(float), h.to_numpy(float),
                      l.to_numpy(float), c.to_numpy(float))
    av, vlv, vmv, agv, posv = (a.to_numpy(float), vol.to_numpy(float), vmed.to_numpy(float),
                               ag.to_numpy(float), pos.to_numpy(float))

    ult_i = -10 ** 9
    out = []
    for i in np.flatnonzero(corto | largo):
        i = int(i)
        if i < V_AEL or i - ult_i < ENFRIA:
            continue
        direc = -1 if corto[i] else 1
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and ci > 0 and np.isfinite(ai) and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        q_cal = 1 if vlv[i] >= vmv[i] else 0                    # la rendición tuvo contraparte
        if direc < 0:
            q_cal += 1 if posv[i] <= 0.20 else 0
            q_cal += 1 if agv[i] <= 0.45 else 0                 # el que se va cruza el spread
            q_cal += 1 if (ov[i] - ci) >= 0.5 * ai else 0       # movimiento líquido: hay ancla
        else:
            q_cal += 1 if posv[i] >= 0.80 else 0
            q_cal += 1 if agv[i] >= 0.55 else 0
            q_cal += 1 if (ci - ov[i]) >= 0.5 * ai else 0
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        if direc < 0:
            ael = hv[i - V_AEL + 1:i + 1].max()   # recuperarlo = el precio sí compensa el alquiler
            sl = ael + colchon * ai
            if not (np.isfinite(sl) and sl > ci):
                continue
            d1r = (sl - ci) / ci
            if d1r < MIN_1R:                      # el colchón se ensancha, nunca se achica
                d1r = MIN_1R
                sl = ci * (1.0 + d1r)
            if d1r > MAX_1R:
                continue
            tp = ci * (1.0 - f_tp * d1r) if f_tp > 0 else None
        else:
            ael = lv[i - V_AEL + 1:i + 1].min()
            sl = ael - colchon * ai
            if not (np.isfinite(sl) and 0 < sl < ci):
                continue
            d1r = (ci - sl) / ci
            if d1r < MIN_1R:
                d1r = MIN_1R
                sl = ci * (1.0 - d1r)
            if d1r > MAX_1R:
                continue
            tp = ci * (1.0 + f_tp * d1r) if f_tp > 0 else None

        out.append(Senal(i, direc, sl=float(sl),
                         tp=float(tp) if tp is not None else None,
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F095"))
        ult_i = i
    return out
