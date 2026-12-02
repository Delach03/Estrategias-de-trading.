# -*- coding: utf-8 -*-
"""F067 — Apiñado con confirmación de precio, y salida en el costo de la cohorte
(1h, RANGO, los dos lados).

LO QUE LA FUENTE AGREGA Y ACÁ NUNCA SE PROBÓ: LA CONFIRMACIÓN

El laboratorio usó el censo de cuentas (`largos_cuentas`) diez veces y casi siempre igual: como NIVEL
o como cuantil que, por sí solo, decide entrar. F017 lo probó directo en 4h y murió; se descompuso en
F029-F033 buscando el sub-mecanismo y ninguno pasó; F063 lo usó en su cuantil bajo como señal de
deserción (n=136, E=+0,482%, pero p_nulo 0,75). El método de la fuente dice explícitamente que eso
está mal: un mercado concurrido NO es una señal de entrada, es un mercado donde el riesgo/beneficio de
seguir a la multitud se deterioró. La entrada se ejecuta SOLO tras una confirmación de PRECIO —un
rechazo o un fallo de continuación—. Esa segunda mitad no se probó nunca acá, y es la que convierte un
estado en un evento con hora.

QUIÉN PIERDE

En un mercado lateral, el censo de cuentas en su propio percentil 90 de 30 días dice que la mayoría de
las cuentas está de un lado: el combustible ya se gastó, no queda nadie a quien convencer, y el que
está ahí entró en los últimos días a precios del rango. Que estén apiñados no obliga a nadie a nada
mientras el precio no les muestre que se equivocaron. El evento es la vela que barre el extremo —nuevo
máximo de n_rech barras con agresión compradora taker— y CIERRA en el 40% bajo de su propio rango: la
multitud pagó el spread arriba, alguien se la absorbió toda y el precio volvió. Esa barra hace dos
cosas a la vez: le muestra la pérdida a la cohorte apiñada y deja atrapado al último que compró, en el
peor precio del rango, con el stop a la vista debajo. Su salida es a mercado y, como son muchas cuentas
pequeñas, llega en cadena y no de una vez.

Y HASTA DÓNDE: EL COSTO DEL APIÑADO (la salida que pide el mecanismo)

Si lo que empuja el precio es la salida de esa cohorte, el flujo se termina donde la cohorte se
constituyó. El censo permite calcularlo: ponderando el precio de cierre por los INCREMENTOS del censo
de los últimos w_c barras sale el precio medio al que esa multitud se formó. Cuando el precio llega
ahí, el que entró más temprano ya está plano, el dolor se pagó y no queda flujo obligado por delante:
el objetivo es ese nivel, no el borde del rango. La misma lectura descarta señales: si el precio YA
está en el costo de la cohorte, el mecanismo no tiene nada por delante y no se entra. F007 y F044
calcularon un costo parecido con el `oi` y lo usaron como señal de ENTRADA (los dos NO_PASA); acá es
el objetivo y el criterio de rechazo, que es el uso que el mecanismo pide.

POR QUÉ NO SE ARBITRA: el dato es público y gratis, y por eso el nivel del censo no paga nada —está en
el precio—. Lo que no es gratis es el momento: hay que vender el máximo nuevo del rango, en la hora en
que la agresión compradora es más fuerte, contra el consenso de la mayoría de las cuentas; y hay que
leer el percentil contra la propia historia de la moneda, porque cada moneda tiene su sesgo de largos
y un 55% de cuentas largas es apiñado en una y normal en otra.

LO QUE ESTO NO ES

- NO es F017 ni F063: ésas entran POR el nivel del censo. Acá el nivel solo habilita, y sin la vela de
  rechazo no hay entrada; es la diferencia que la fuente marca como central.
- NO es UPTHRUST mecánico (uno de los cuatro setups del operador, bruto ~ 0 R con n=10.231): el
  barrido que cierra adentro es el GATILLO, no la ventaja. La ventaja es que del otro lado haya una
  mayoría apiñada con el combustible gastado; sin esa condición esto es el setup muerto, y el
  `refuta_si` lo mide.
- NO es F047/F053: ésas definen el extremo por el rango de 36-48 h y la cohorte por el funding
  (dólares de alquiler). Acá el extremo es un máximo/mínimo de n_rech barras y la cohorte es el CENSO
  (cantidad de cuentas, no dólares), que es la serie del minorista; y el objetivo sale del censo, no
  de la geometría del rango.
- NO es F062: eso revierte una barra de volumen sorpresa en las horas finas, sin posicionamiento.

Fuente: `_fuentes/Posicionamiento Crowded Market Report Cot Positioning.txt` (ficha en
`_conocimiento/`), candidata H1, trasladada de 4h a 1h y del percentil de 365 días al de 30, porque en
el laboratorio los derivados arrancan en 2021-12 y un percentil anual deja casi sin muestra al tramo
lateral con datos.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F067_apinado",
    "seccion": "RANGO",
    "fuente": "_fuentes/Posicionamiento Crowded Market Report Cot Positioning.txt",
    "mecanismo": (
        "El censo de cuentas (largos_cuentas) se uso diez veces aca y casi siempre como NIVEL que por si "
        "solo decide entrar: F017 directo en 4h murio, se descompuso en F029-F033 sin que pasara "
        "ninguno, F063 lo uso en su cuantil bajo (n=136, E=+0,482%, p_nulo 0,75). El metodo de la fuente "
        "dice que eso esta mal: un mercado concurrido no es una senal de entrada, es un mercado donde el "
        "riesgo/beneficio de seguir a la multitud se deterioro, y la entrada se ejecuta SOLO tras una "
        "confirmacion de PRECIO (rechazo o fallo de continuacion). Esa mitad nunca se probo y es la que "
        "convierte un estado en un evento con hora. Quien pierde: en lateral, el censo en su percentil 90 "
        "de 30 dias dice que la mayoria de las cuentas esta de un lado, el combustible ya se gasto y los "
        "que estan ahi entraron en los ultimos dias a precios del rango; pero nada los obliga mientras el "
        "precio no les muestre el error. El evento es la vela que barre el extremo (nuevo maximo de "
        "n_rech barras con agresion compradora taker) y CIERRA en el 40% bajo de su propio rango: la "
        "multitud pago el spread arriba, alguien la absorbio y el precio volvio. Esa barra muestra la "
        "perdida a la cohorte y deja atrapado al ultimo que compro, en el peor precio del rango y con el "
        "stop a la vista; como son muchas cuentas chicas, su salida llega en cadena. El flujo termina "
        "donde la cohorte se constituyo, y el censo permite calcularlo: el cierre ponderado por los "
        "INCREMENTOS del censo de las ultimas w_c barras es el precio medio al que se formo la multitud, "
        "y ahi el dolor ya se pago. Ese es el objetivo, y si el precio ya esta en ese costo no se entra. "
        "F007 y F044 calcularon un costo parecido con el oi y lo usaron como senal de entrada (los dos "
        "NO_PASA); aca es objetivo y criterio de rechazo. No se arbitra porque el dato es publico y "
        "gratis -por eso el nivel no paga nada- y lo que no es gratis es el momento: vender el maximo "
        "nuevo del rango, en la hora de mayor agresion compradora, contra el consenso de la mayoria, "
        "leyendo el percentil contra la propia historia de la moneda (55% de cuentas largas es apinado en "
        "una y normal en otra). No es F017/F063 (entran por el nivel), no es el UPTHRUST mecanico (bruto "
        "~ 0 R, n=10.231: el barrido es el gatillo, no la ventaja), no es F047/F053 (extremo por rango de "
        "36-48 h y cohorte por funding, en dolares) y no es F062 (barra de volumen sorpresa sin "
        "posicionamiento)."
    ),
    "regla": (
        "En 1h (RANGO, los dos lados). Lado corto: largos_cuentas >= su cuantil q_lc de 720 barras "
        "(multitud larga) y la barra hace un nuevo maximo de n_rech barras pero cierra en el 40% bajo de "
        "su rango. Lado largo: simetrico con el cuantil 1-q_lc y nuevo minimo que cierra en el 40% alto. "
        "Entrada en la apertura siguiente, contra la multitud. Costo del apinado = cierre ponderado por "
        "los incrementos del censo a favor de la multitud en las ultimas w_c barras; si el precio ya lo "
        "cruzo, no se entra (no queda flujo obligado por delante). Calidad Q por senal (rango de la vela "
        ">= 1,2 ATR, volumen >= 1,2 veces su mediana de 10 dias, tbuy/vol >= 0,58 del lado de la multitud "
        "-su agresion fue absorbida-, y el censo seguia creciendo a su favor en las ultimas 6 barras): "
        "con 3-4 de 4, colchon 1,0 ATR; con 2, 1,5 ATR; con 1 o menos no se entra. Stop: AEL = extremo "
        "de la vela de rechazo (barras cerradas) mas el colchon, mas alla de la mecha del barrido. "
        "Rechazo si 1R sale de [0,6%, 5,0%]. TP = el costo del apinado, acotado a [1,2R, 3,0R]; vigencia "
        "max_b barras; una variante con trailing."
    ),
    "prediccion": (
        "n entre 150 y 400 en entrenamiento LATERAL sumando las 8 monedas y los dos lados. La cuenta: "
        "420 dias laterales, pero el censo empieza en 2020-09 para BTC y 2021-12 para las otras siete, "
        "asi que quedan ~2000 dias-moneda utiles (~48.000 barras) y el gatillo pide ~0,5% de las barras "
        "(10% de apinamiento x ~3% de barrido que cierra contra la multitud, por dos lados). E > +0,35% "
        "neto por operacion, PF >= 1,25, aciertos 42-48% con payoff ~1,7 R (R tipico 1,0-2,0%, donde el "
        "0,12% pesa 6-12% de R), SR/op >= 0,20, >= 6 de 8 monedas sobre el nulo. Los dos lados positivos: "
        "el percentil es relativo a cada moneda, asi que la asimetria del sesgo de largos no deberia "
        "dejar un lado vacio ni un lado perdedor. Gradiente del mecanismo: la variante con q_lc = 0,95 "
        "(mas apinado) tiene que dar MAS exceso por operacion que la juzgada con 0,90, aunque con menos "
        "n. Racha perdedora esperada ~ ln(300)/ln(1/0,55) ~ 10, y hasta ~17 porque las 8 monedas comparten "
        "el rango y el sesgo del minorista."
    ),
    "refuta_si": (
        "La mata que quitar la condicion del censo deje el mismo resultado: ahi no hay multitud apinada, "
        "hay un UPTHRUST o un SPRING mecanico, ya medidos en bruto ~ 0 R con n=10.231. La mata que el "
        "exceso no dependa de q_lc (si 0,95 rinde igual o menos que 0,90, el percentil no mide "
        "apinamiento y vuelve a pasar lo de F017). La mata que entrar por el nivel del censo SIN la vela "
        "de rechazo rinda lo mismo: ahi la confirmacion de precio que propone la fuente no agrega nada y "
        "el aporte de esta hipotesis es nulo. La mata que las salidas por TP en el costo del apinado "
        "rindan como las de tiempo: querria decir que ese nivel no es donde se termina el flujo y que el "
        "censo no localiza a la cohorte. La mata que la mayoria de las salidas sean por SL con el colchon "
        "de 1,5 ATR: el extremo de la vela no seria ancla y el barrido era ruptura. Y racha perdedora muy "
        "por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 950,
    "variantes": [
        {"q_lc": 0.90, "n_rech": 10, "w_c": 240, "max_b": 48, "k_tr": 0.0},
        {"q_lc": 0.95, "n_rech": 10, "w_c": 240, "max_b": 48, "k_tr": 0.0},
        {"q_lc": 0.90, "n_rech": 20, "w_c": 360, "max_b": 48, "k_tr": 0.0},
        {"q_lc": 0.90, "n_rech": 10, "w_c": 240, "max_b": 36, "k_tr": 1.5},
    ],
}

VENT_PCT = 720      # 30 días: el apiñamiento NORMAL de esta moneda, nunca un umbral absoluto
VENT_VOL = 240      # 10 días: el volumen normal, para la Q
M_CENSO = 6         # las horas en las que el censo tiene que seguir creciendo a favor de la multitud
P_RECH = 0.40       # dónde cierra la vela de rechazo dentro de su propio rango
EXP_Q = 1.2         # rango de la vela que cuenta como barrido expansivo en la Q
MIN_1R = 0.006      # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.050      # más que esto no es el rechazo de un extremo
TP_MIN = 1.2
TP_MAX = 3.0


def senales(df, q_lc=0.90, n_rech=10, w_c=240, max_b=48, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    lc = df["largos_cuentas"]

    # el apiñamiento, contra la propia historia de la moneda (cada una tiene su sesgo de largos)
    alto = lc.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q_lc).shift(1)
    bajo = lc.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(1.0 - q_lc).shift(1)

    # el costo del apiñado: el precio al que esa multitud se CONSTITUYÓ, por lado
    inc = lc.diff()
    sube, baja = inc.clip(lower=0), (-inc).clip(lower=0)
    pl = sube.rolling(w_c, min_periods=w_c // 2).sum()
    ps = baja.rolling(w_c, min_periods=w_c // 2).sum()
    costo_l = (((c * sube).rolling(w_c, min_periods=w_c // 2).sum()) / pl).where(pl > 0)
    costo_s = (((c * baja).rolling(w_c, min_periods=w_c // 2).sum()) / ps).where(ps > 0)

    # la confirmación de precio: barrido del extremo que cierra contra la multitud
    pos = ((c - l) / (h - l)).where(h > l, 0.5)
    techo = h.rolling(n_rech).max().shift(1)
    piso = l.rolling(n_rech).min().shift(1)
    rech_alto = (lc >= alto) & (h > techo) & (pos <= P_RECH)     # NaN -> False: sin censo no hay señal
    rech_bajo = (lc <= bajo) & (l < piso) & (pos >= 1.0 - P_RECH)

    up = (rech_alto & ~rech_alto.shift(1, fill_value=False)).to_numpy()
    dn = (rech_bajo & ~rech_bajo.shift(1, fill_value=False)).to_numpy()

    rel_vol = vol / vol.rolling(VENT_VOL, min_periods=VENT_VOL // 2).median()
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    cv, hv, lv, av = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float), a.to_numpy(float)
    klv, ksv, lcv = costo_l.to_numpy(float), costo_s.to_numpy(float), lc.to_numpy(float)
    rvv, tbv = rel_vol.to_numpy(float), ratio_tb.to_numpy(float)
    out = []

    for i in np.flatnonzero(up | dn):
        i = int(i)
        if i < M_CENSO:
            continue
        d = -1 if up[i] else 1              # se opera CONTRA la multitud apiñada
        ci, ai = cv[i], av[i]
        costo = klv[i] if up[i] else ksv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(costo) and ci > 0 and ai > 0):
            continue
        if d * (costo - ci) <= 0:
            continue        # el precio ya está en el costo del apiñado: el dolor se pagó, no hay flujo

        q = 0
        q += 1 if (hv[i] - lv[i]) >= EXP_Q * ai else 0                      # barrido expansivo
        q += 1 if rvv[i] >= 1.2 else 0                                      # alguien absorbió tamaño
        q += 1 if (tbv[i] >= 0.58 if d < 0 else tbv[i] <= 0.42) else 0      # la multitud agredió y falló
        q += 1 if d * (lcv[i] - lcv[i - M_CENSO]) < 0 else 0                # seguía sumando gente
        if q <= 1:
            continue            # sin barrido medible no hay nadie que acabe de quedar atrapado
        colchon = 1.0 if q >= 3 else 1.5

        # AEL: el extremo de la propia vela de rechazo; el stop va más allá de la mecha del barrido
        ael = hv[i] if d < 0 else lv[i]
        sl = ael - d * colchon * ai
        d1r = abs(ci - sl) / ci
        if d1r < MIN_1R:        # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * MIN_1R)
        if d1r > MAX_1R:
            continue

        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, d * (costo - ci) / ci))
        out.append(Senal(i, d, sl=float(sl), tp=float(ci * (1.0 + d * dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F067"))
    return out
