# -*- coding: utf-8 -*-
"""F063 — El desertor: el retroceso en el que el minorista se baja de una tendencia que sigue
(1h, COMPRAS, solo largos).

LA SECCIÓN COMPRAS ESTÁ 0 DE 3 Y SE SABE POR QUÉ

F055, F057 y F060 perdieron contra el nulo (exceso mediano -0,654%): en régimen alcista, comprar al
azar YA gana por la subida, así que una compra solo agrega valor si identifica a alguien OBLIGADO A
COMPRARLE más arriba. Las tres anteriores no lo hacían: dos describían una condición del precio y una
el agotamiento de una cascada. Esta declara la cohorte: el que se bajó.

QUIÉN PIERDE

`largos_cuentas` es la fracción de TODAS las cuentas de Binance que está en largo: cuenta cabezas, no
dólares, así que es el censo del minorista. En una tendencia alcista de la moneda, un retroceso en el
que esa fracción cae a su cuantil más bajo de 30 días dice algo muy concreto: mientras el precio
bajaba, el minorista cerró largos o dio vuelta la posición. Es el efecto disposición al revés —vender
el ganador que se puso incómodo— y es la cohorte peor posicionada que existe, porque su posición (plana
o corta) es contraria a la tendencia mayor que sigue viva: el precio sigue arriba de su media de 20
días y el techo de 5 días sigue siendo el techo. Esa gente tiene que volver a comprar más arriba, por
recompra o por stop si dio vuelta, y mientras ella vuelve el precio recorre justamente el tramo que va
del retroceso al techo previo. El gatillo es el SEGUNDO movimiento, no el primero: se espera el cierre
que recupera el máximo de las últimas horas, que es el precio al que el que se bajó empieza a estar
equivocado.

POR QUÉ NO SE ARBITRA: ponerse del otro lado es vender un retroceso dentro de una tendencia alcista
contra una cohorte que, por definición, no tiene posición y por lo tanto no se puede medir en el libro.
El dato existe (Binance lo publica) pero es de cuentas, no de tamaño, y el que gestiona tamaño lo mira
poco precisamente por eso: no se puede estimar el flujo en dólares que viene detrás, solo su signo.

LO QUE ESTO NO ES

- NO es F017_promediar (4h), que usó `largos_cuentas` como señal directa y continua, sin régimen y sin
  gatillo de precio; sus defectos de medición quedaron documentados en F030/F031. Acá es una condición
  de CONTEXTO con cuantil propio de 30 días, dentro del régimen alcista y con la entrada decidida por
  la recuperación de la estructura.
- NO es un cruce de medias ni un Donchian (S1, muerto): el máximo de 5 días no es la entrada, es el
  OBJETIVO; la entrada está en el retroceso, debajo de él.
- NO es el setup mecánico de "ruptura con cuerpo tras retroceso" del operador (bruto ≈ 0 R, n=10.231):
  ese es exactamente el gatillo de precio sin cohorte. La diferencia medible es la condición (b); si
  quitarla da el mismo resultado, esta hipótesis es ese setup otra vez y queda refutada.

RIESGO CONOCIDO, DECLARADO: los derivados empiezan en 2021-12 para 7 de las 8 monedas, y los días
alcistas del entrenamiento con dato son sobre todo 2023; la muestra de entrenamiento es de ~2 años y
de un solo tramo alcista. El walk-forward tiene 285 días alcistas, que es la prueba real.

Fuente: `_fuentes/Posicionamiento Binance Long Short Ratio Sentiment.txt` (el ratio de cuentas como
indicador contrario; su candidata H1 propone el extremo bajo del percentil móvil para el lado largo).
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F063_desertor",
    "seccion": "COMPRAS",
    "fuente": "_fuentes/Posicionamiento Binance Long Short Ratio Sentiment.txt",
    "mecanismo": (
        "La seccion COMPRAS esta 0 de 3 (exceso mediano -0,654%) y la razon es estructural: en regimen "
        "alcista comprar al azar ya gana por la subida, asi que una compra solo agrega valor si "
        "identifica a alguien obligado a comprarle mas arriba. F055, F057 y F060 describian condiciones "
        "de precio o el agotamiento de una cascada, no una cohorte. Esta declara la cohorte: el que se "
        "bajo. largos_cuentas cuenta cabezas y no dolares, asi que es el censo del minorista; en una "
        "tendencia alcista de la moneda, un retroceso en el que esa fraccion cae a su cuantil mas bajo "
        "de 30 dias dice que mientras el precio bajaba el minorista cerro largos o dio vuelta la "
        "posicion. Es el efecto disposicion al reves -vender el ganador que se puso incomodo- y deja a "
        "esa cohorte plana o corta contra una tendencia que sigue viva (precio sobre su media de 20 "
        "dias, el techo de 5 dias intacto): tiene que volver a comprar mas arriba, por recompra o por "
        "stop, y mientras vuelve el precio recorre el tramo que va del retroceso al techo previo. El "
        "gatillo es el segundo movimiento: el cierre que recupera el maximo de las ultimas horas, el "
        "precio al que el que se bajo empieza a estar equivocado. No se arbitra porque el otro lado es "
        "vender un retroceso en tendencia alcista contra una cohorte que por definicion no tiene "
        "posicion y no se ve en el libro: el dato es de cuentas y no de tamano, asi que da el signo del "
        "flujo que viene y no su magnitud, y el que gestiona tamano lo descarta por eso. No es F017 "
        "(senal directa y continua del ratio en 4h, sin regimen ni gatillo, con los defectos de "
        "medicion de F030/F031), no es un Donchian (el maximo de 5 dias es el objetivo, no la entrada) "
        "y no es el setup mecanico de ruptura tras retroceso del operador, que es este gatillo sin "
        "cohorte: si quitar la condicion de posicionamiento da lo mismo, es ese setup y queda refutada."
    ),
    "regla": (
        "En 1h (COMPRAS, solo largos). (a) Tendencia propia viva con retroceso: cierre por encima de su "
        "media de 480 barras (20 dias) y el minimo de las ultimas 24 barras esta >= p_ret ATR por "
        "debajo del maximo de 120 barras (5 dias). (b) Desercion: largos_cuentas <= su cuantil q_lc de "
        "las ultimas 720 barras (30 dias) en esa barra (sin dato no hay senal). (c) Gatillo tras cierre, "
        "la primera barra que cumple todo: cierre por encima del maximo de las r_rec barras previas, "
        "vela alcista y tbuy/vol >= 0,50. Entrada en la apertura siguiente. Calidad Q por senal (cuerpo "
        "en ATR, volumen relativo a su mediana de 10 dias, donde cerro la vela, agresion compradora): "
        "con 3-4 de 4, colchon 1,0 ATR; con 2, 1,5 ATR; con 1 o menos no se entra. Stop: AEL = el minimo "
        "del retroceso, ya confirmado por 3 barras, menos el colchon. Rechazo si 1R > 6%. TP = el maximo "
        "de 5 dias, acotado a [1,3R, 3,5R]; vigencia max_b barras; una variante con trailing."
    ),
    "prediccion": (
        "n entre 150 y 400 en entrenamiento ALCISTA sumando las 8 monedas (~0,1 senales por moneda y dia "
        "alcista con dato, ~20 operaciones por moneda y ano; los derivados arrancan en 2021-12 en 7 de "
        "las 8, asi que el entrenamiento efectivo es ~2 anos y casi todo 2023, y en walk-forward hay 285 "
        "dias alcistas x 8 monedas, de sobra para C1). E > +0,40% neto por operacion y, sobre todo, "
        "exceso sobre el nulo > +0,30% (es la cifra que importa: las tres COMPRAS anteriores dieron "
        "entre -0,654% y -0,726%), PF >= 1,25, aciertos 38-44% con payoff ~2,0 R (R tipico 1,5-3%, donde "
        "el 0,12% pesa 4-8% de R), SR/op >= 0,20 y >= 6 de 8 monedas sobre el nulo. El gradiente importa "
        "mas que el nivel: la variante con q_lc = 0,20 (desercion mas extrema) tiene que dar MAS exceso "
        "que la juzgada con 0,30; si da menos, el cuantil no mide desercion. Racha perdedora esperada "
        "~ ln(250)/ln(1/0,60) ~ 11, y hasta ~18 porque las 8 monedas retroceden el mismo dia."
    ),
    "refuta_si": (
        "La mata que quitar la condicion (b) deje el mismo resultado: ahi no hay desertor, hay una "
        "ruptura tras retroceso, que ya se midio en bruto ~ 0 R con n=10.231. La mata que el exceso no "
        "dependa de q_lc (si 0,20 rinde igual o menos que 0,30, el cuantil no mide desercion). La mata "
        "que el exceso sobre el nulo siga negativo como en las tres COMPRAS anteriores: querria decir "
        "que en regimen alcista el censo de cuentas no agrega nada sobre comprar cualquier retroceso. "
        "La mata que la mayoria de las salidas sean por SL con el colchon de 1,5 ATR: el minimo del "
        "retroceso no seria el ancla. Y racha perdedora muy por encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 950,
    # la juzgada usa q_lc 0,30 y no 0,20 por muestra, no por resultado: el minorista tiende a
    # COMPRAR los retrocesos, asi que exigir su cuantil 0,20 justo ahi puede dejar n < 100 (C1 mato
    # a F046, F050, F051, F056 y F060). La de 0,20 va al lado para medir el gradiente del mecanismo.
    "variantes": [
        {"q_lc": 0.30, "p_ret": 1.5, "r_rec": 6, "max_b": 120, "k_tr": 0.0},
        {"q_lc": 0.20, "p_ret": 1.5, "r_rec": 6, "max_b": 120, "k_tr": 0.0},
        {"q_lc": 0.30, "p_ret": 2.5, "r_rec": 8, "max_b": 120, "k_tr": 0.0},
        {"q_lc": 0.30, "p_ret": 1.5, "r_rec": 6, "max_b": 72, "k_tr": 1.5},
    ],
}

VENT_TEND = 480     # 20 días: la tendencia propia de la moneda, en el mismo df de 1h
VENT_TECHO = 120    # 5 días: el techo del que viene el retroceso y al que vuelve el precio
VENT_PCT = 720      # 30 días: el posicionamiento NORMAL de esta moneda, nunca un umbral absoluto
VENT_VOL = 240      # 10 días: el volumen normal, para la Q
P_PIVOTE = 24       # la ventana donde tiene que estar el mínimo del retroceso
K_CONF = 3          # barras que confirman el pivote: existe recién en j+3
MIN_1R = 0.006      # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060      # más que esto no es un retroceso operable
TP_MIN = 1.3
TP_MAX = 3.5


def senales(df, q_lc=0.20, p_ret=1.5, r_rec=6, max_b=120, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # (a) la tendencia propia sigue viva y el precio viene de un retroceso medido en ATR
    tendencia = c > c.rolling(VENT_TEND).mean()
    techo = h.rolling(VENT_TECHO).max().shift(1)
    piso_loc = l.rolling(P_PIVOTE).min()
    retroceso = ((techo - piso_loc) / a) >= p_ret

    # (b) el censo del minorista en su propio extremo bajo: se bajaron mientras el precio caía
    lc = df["largos_cuentas"]
    bajo = lc.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q_lc).shift(1)
    desercion = lc <= bajo              # NaN -> False: sin dato de posicionamiento no hay señal

    # (c) el SEGUNDO movimiento: el cierre que recupera el máximo de las últimas horas
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    reclamo = (c > h.rolling(r_rec).max().shift(1)) & (c > o) & (ratio_tb >= 0.50)

    cond = tendencia & retroceso & desercion & reclamo
    primera = cond & ~cond.shift(1, fill_value=False)   # solo la primera de la secuencia

    rel_vol = vol / vol.rolling(VENT_VOL, min_periods=VENT_VOL // 2).median()
    pos = ((c - l) / (h - l)).where(h > l, 0.5)
    cuerpo = (c - o) / a

    cv, lv, av = c.to_numpy(float), l.to_numpy(float), a.to_numpy(float)
    tcv = techo.to_numpy(float)
    cuv, rvv = cuerpo.to_numpy(float), rel_vol.to_numpy(float)
    psv, tbv = pos.to_numpy(float), ratio_tb.to_numpy(float)
    out = []

    for i in np.flatnonzero(primera.to_numpy()):
        i = int(i)
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue

        # el AEL tiene que ser un pivote YA confirmado: el mínimo no puede ser de las últimas 3 barras
        j0 = max(0, i - P_PIVOTE + 1)
        ventana = lv[j0:i + 1]
        if not np.isfinite(ventana).all():
            continue
        j = j0 + int(np.argmin(ventana))
        if i - j < K_CONF:
            continue

        q = 0
        q += 1 if cuv[i] >= 0.8 else 0                  # desplazamiento del gatillo
        q += 1 if rvv[i] >= 1.2 else 0                  # volumen relativo
        q += 1 if psv[i] >= 0.6 else 0                  # cerró en el tercio alto
        q += 1 if tbv[i] >= 0.55 else 0                 # agresión compradora
        if q <= 1:
            continue                 # sin movimiento líquido no hay AEL, y sin AEL no se entra
        colchon = 1.0 if q >= 3 else 1.5

        sl = lv[j] - colchon * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:             # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue

        dist = (tcv[i] - ci) / ci if np.isfinite(tcv[i]) else -1.0
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, dist))
        out.append(Senal(i, 1, sl=float(sl), tp=float(ci * (1.0 + dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F063"))
    return out
