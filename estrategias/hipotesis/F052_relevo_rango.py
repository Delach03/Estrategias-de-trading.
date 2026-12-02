# -*- coding: utf-8 -*-
"""F052 — Quién absorbió el borde: la rotación del tamaño de los top traders como relevo del rango.

SECCIÓN RANGO (los dos lados, BTC lateral a 90 días). El banco aplica el régimen y el lado.

EL DATO QUE SE USÓ COMO NIVEL Y NUNCA COMO FLUJO

Binance publica, del mismo grupo de top traders, dos cosas distintas: la fracción de CUENTAS en
largo (`largos_top_cuentas`) y la fracción del TAMAÑO de posición en largo (`largos_top_posicion`).
La segunda es la única serie de este laboratorio ponderada por dólares: dice de qué lado está el
dinero, no de qué lado está la gente.

Acá se usó dos veces y las dos como NIVEL: F008 midió la brecha entre el tamaño y las cuentas, y
F036 cruzó las dos series de top traders para sacar el tamaño medio de posición. Ninguna la usó como
FLUJO —la rotación de la serie contra su propia historia— que es exactamente lo que la fuente de
posicionamiento (Virtual Barrels Ep. 4) propone como su estrategia 1: media móvil sobre las
posiciones del dinero grande, para SEGUIR su rotación, no para fadear su nivel. Nivel y flujo no son
lo mismo: un nivel alto dice que el dinero está largo (y la lectura popular de eso es contraria,
"están todos cargados"); una rotación al alza dice que está COMPRANDO, y eso solo se puede hacer
contra alguien que vende.

POR QUÉ EN RANGO, Y POR QUÉ EN EL BORDE

Un rango no existe porque el precio "no sepa a dónde ir": existe porque en cada extremo alguien con
tamaño absorbe lo que llega. Mientras ese alguien está, el borde aguanta; cuando se va, el rango se
rompe. Esa es la única pregunta que decide la operación en un lateral, y es la pregunta que la serie
de tamaño responde: si el precio bajó al piso del rango y la fracción del TAMAÑO en largo de los
top traders subió durante esas 48 horas por encima de lo que acostumbra, entonces el dinero grande
compró mientras el precio caía. Compró A ALGUIEN: al que vendió el piso.

El borde es además el único lugar del eje de precios donde se sabe qué órdenes esperan, y acá no hay
que suponer quién absorbe: la serie de tamaño lo dice, y el nivel estructural dice a qué precio.
Es la combinación que F024 no tenía (operó el borde sin saber quién estaba del otro lado y murió con
E -0,276%) y que F008 y F036 no tenían (midieron el posicionamiento sin un nivel donde cobrarlo).

QUIÉN PIERDE DEL OTRO LADO

El que vende el piso del rango —o compra el techo— porque "esta vez rompe". Su stop está a centavos
del borde, y el borde es donde el tamaño está absorbiendo. En un mercado lateral su ruptura no tiene
flujo macro que la sostenga: el precio vuelve adentro y su stop es una compra a mercado que empuja
hacia el otro extremo. Simétrico arriba: cuando la fracción del tamaño en largo CAE mientras el
precio sube al techo, el dinero grande distribuyó, y el que compra la ruptura le está comprando
inventario.

Por qué no se arbitra: el uso público de estas series es contrario y apunta al headcount minorista
("fade the crowd"); seguir al tamaño exige comprar cuando el titular de sentimiento se ve peor. Y la
serie es un ratio publicado con retraso, que no dice a qué precio se operó: solo sirve si la
estructura dice dónde estaba el precio mientras rotaba, que es lo que hace esta regla.

CONDICIONES (dos familias, ninguna repetida)

(a) precio: rango de n_r barras con ancho >= 2 ATR; sondeo del borde (el extremo de las últimas 8
    barras cae en el quinto inferior —o superior— del rango), hecho hace entre 2 y 6 barras para que
    esté confirmado; el precio todavía en la mitad de su lado; y el gatillo tras cierre, que es el
    giro: la barra cierra por encima del máximo de la previa (o por debajo del mínimo) y en la mitad
    buena de su rango. Sondeo -> aguante -> giro es el segundo movimiento, no el primero.
(b) posicionamiento: la rotación de `largos_top_posicion` en 48 barras está por encima de su cuantil
    qp (para largos) o por debajo de 1-qp (para cortos), medida contra las últimas 480 barras de la
    MISMA moneda, porque cada moneda tiene su escala y su sesgo de largos.

No se agrega `largos_cuentas` ni funding: son la misma familia (b) y según el Manual contarían como
una sola condición. El mecanismo no necesita saber qué hace el minorista; necesita saber qué hizo el
tamaño, y eso lo dice una sola serie.

STOP, CALIDAD Y SALIDA

AEL = el extremo del sondeo, con el colchón más allá de la mecha (el motor para por TOQUE, no por
cierre). Es el nivel que invalida la tesis de absorción: si el borde cede pasado el extremo que el
tamaño defendió, el que absorbía dejó de absorber. Colchón por señal según su Q (tamaño de la mecha
del sondeo, volumen del giro, dónde cerró, tbuy/vol y qué tan extrema fue la rotación): 1 ATR con Q
limpia, 1,5 ATR con Q pobre, sin entrada con Q mala.

Objetivo: el borde OPUESTO del rango, que es lo que el mecanismo autoriza y nada más, recortado a
3,5 R; si el borde opuesto no paga 1,3 R, no se entra. Trailing de 1 R en las variantes con `tr`.
`max_barras` = 120 (5 días) como interruptor: un rango de 3 días que no devolvió el precio al otro
lado en cinco ya no es el rango que se operó.

DATOS: `largos_top_posicion` existe desde 2020-09 en BTC y 2021-12 en las otras siete. El
entrenamiento útil es ~2 años y las comparaciones con NaN dan False, así que no se genera señal sin
dato.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F052_relevo_rango",
    "seccion": "RANGO",
    "mecanismo": "`largos_top_posicion` es la única serie ponderada por DÓLARES de este laboratorio: dice "
                 "de qué lado está el dinero, no de qué lado está la gente. Se usó dos veces y las dos "
                 "como NIVEL (F008 la brecha contra las cuentas, F036 el tamaño medio de posición); nunca "
                 "como FLUJO, que es lo que la fuente de posicionamiento propone como su estrategia 1: "
                 "seguir la rotación del dinero grande en vez de fadear su nivel. Nivel y flujo no son lo "
                 "mismo: un nivel alto dice que el dinero está largo (y la lectura popular de eso es "
                 "contraria), una rotación al alza dice que está COMPRANDO, y comprar solo se puede hacer "
                 "contra alguien que vende. Un rango no existe porque el precio no sepa a dónde ir: "
                 "existe porque en cada extremo alguien con tamaño absorbe lo que llega, y cuando ese "
                 "alguien se va, se rompe. Si el precio bajó al piso del rango y la fracción del TAMAÑO "
                 "en largo subió durante esas 48 horas más de lo que acostumbra, el dinero grande compró "
                 "mientras el precio caía, y le compró al que vendió el piso. Pierde el que vende el piso "
                 "(o compra el techo) porque 'esta vez rompe': su stop está a centavos del borde, que es "
                 "donde el tamaño absorbe, y en lateral su ruptura no tiene flujo macro que la sostenga; "
                 "el precio vuelve adentro y su stop es una compra a mercado hacia el otro extremo. "
                 "Simétrico arriba: si la fracción del tamaño CAE mientras el precio sube al techo, el "
                 "dinero grande distribuyó y el que compra la ruptura le compra inventario. F024 operó el "
                 "borde sin saber quién estaba del otro lado (E -0,276%); F008 y F036 midieron el "
                 "posicionamiento sin un nivel donde cobrarlo. No se arbitra porque el uso público de "
                 "estas series es contrario y apunta al headcount minorista: seguir al tamaño exige "
                 "comprar cuando el titular de sentimiento se ve peor, y la serie es un ratio con retraso "
                 "que no dice a qué precio se operó, así que solo sirve anclada a la estructura.",
    "regla": "En 1h, los dos lados. Rango: techo y piso de n_r barras previas con ancho >= 2 ATR. LARGO: el "
             "mínimo de las últimas 8 barras cae en el quinto inferior del rango y se hizo hace entre 2 y 6 "
             "barras, el cierre sigue en la mitad inferior del rango, la rotación de largos_top_posicion en "
             "48 barras >= su cuantil qp de las últimas 480, y gatillo tras cierre: la barra cierra por "
             "encima del máximo de la previa y en el 60% alto de su rango. CORTO: espejo exacto con el "
             "quinto superior y la rotación <= cuantil 1-qp. Q por mecha del sondeo (>= 1 ATR), volumen del "
             "giro (>= 1,2 x mediana de 120), cierre en el 70% a favor, tbuy/vol a favor y rotación más "
             "allá del cuantil 0,85 / 0,15: colchón 1 ATR con Q >= 3, 1,5 ATR con 2, sin entrada con <= 1. "
             "Stop = extremo del sondeo +/- colchón (más allá de la mecha: el motor para por toque); se "
             "descarta con R fuera de [0,8; 4,5] ATR o R < 0,8% del precio. Objetivo: el borde opuesto del "
             "rango, recortado a 3,5 R y exigiendo >= 1,3 R. Trailing tr x R. max_barras 120.",
    "prediccion": "~8 operaciones por moneda y año de régimen lateral; n entre 180 y 400 en entrenamiento "
                  "(420 días laterales, con posicionamiento disponible desde 2021-12 en las 7 no-BTC) y "
                  "entre 110 y 240 en walk-forward (221 días laterales). Acierto 44-50% con payoff 1,5-2,0 "
                  "R: operación de rango, objetivo cercano y acotado, no cola larga. E > +0,30% neto por "
                  "operación en LOS DOS tramos, PF >= 1,20, SR/op >= 0,25 en entrenamiento y >= 0,35 en "
                  "walk-forward, con los DOS lados de expectativa positiva (F047 y F048, las dos de "
                  "sección RANGO, tuvieron un lado flojo; acá el lado lo decide quién absorbió, así que la "
                  "simetría es parte del reclamo). Exceso sobre entradas al azar del mismo lado dentro del "
                  "régimen lateral > +0,25% con p < 0,05 y en >= 6 de 8 monedas. Racha perdedora esperada "
                  "~ ln(280)/ln(1/0,54) ~ 9, y hasta ~15 porque las 8 monedas comparten el rango de BTC.",
    "refuta_si": "La mata que la rotación del tamaño no aporte: si la misma regla SIN la condición de "
                 "posicionamiento, o con el signo invertido (comprar el piso cuando el tamaño rotó a "
                 "corto), rinde lo mismo, entonces esto es F024 otra vez —operar el borde del rango sin "
                 "saber quién está del otro lado— y ya murió. La mata que un lado sea claramente negativo: "
                 "el mecanismo es simétrico por construcción y una asimetría grande significaría que lo "
                 "que paga es la deriva del período y no la absorción. La mata que el exceso sobre "
                 "entradas al azar en lateral tenga p >= 0,05, o que viva solo en BTC (la única moneda con "
                 "la serie desde 2020). La mata que las salidas por stop pasen de la mitad: el reclamo es "
                 "que más allá del extremo sondeado el tamaño sigue absorbiendo. Y la mata una racha "
                 "perdedora muy por encima de 15 con R medio negativo.",
    "tf": "1h",
    "calentamiento": 720,
    "variantes": [
        {"n_r": 72, "qp": 0.70, "tr": 1.0},
        {"n_r": 120, "qp": 0.70, "tr": 1.0},
        {"n_r": 72, "qp": 0.80, "tr": 1.0},
        {"n_r": 72, "qp": 0.70, "tr": 0.0},
    ],
}

VENT_POS = 48         # 2 días: el tiempo en que una posición de tamaño se construye y la serie lo muestra
NORMAL = 480          # 20 días: la rotación se juzga contra la propia historia de la moneda
SONDEO = 8            # ventana donde se busca el extremo que probó el borde
CONF_MIN, CONF_MAX = 2, 6    # el sondeo tiene que estar confirmado y seguir siendo reciente
BORDE = 0.20          # el quinto del rango que cuenta como "borde"
MED_VOL = 120
RR_MIN = 1.3
RR_MAX = 3.5
R_MIN, R_MAX = 0.8, 4.5
MIN_R_PCT = 0.008     # 0,12% de ida y vuelta <= 15% de R
MAX_B = 120           # 5 días: pasado eso ya no es el rango que se operó


def senales(df, n_r=72, qp=0.70, tr=1.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Lo de la barra i solo mira barras <= i."""
    h, l, c, vol = df["h"], df["l"], df["c"], df["vol"]
    a = atr(df)
    n_r = int(n_r)

    techo = h.rolling(n_r).max().shift(1)
    piso = l.rolling(n_r).min().shift(1)
    ancho = techo - piso
    rango_ok = ancho >= 2.0 * a

    # --- familia (b): la ROTACIÓN del tamaño (no su nivel), contra la escala de esta moneda
    rot = df["largos_top_posicion"].diff(VENT_POS)
    q_alto = rot.rolling(NORMAL).quantile(qp)
    q_bajo = rot.rolling(NORMAL).quantile(1.0 - qp)
    q_ext_alto = rot.rolling(NORMAL).quantile(0.85)
    q_ext_bajo = rot.rolling(NORMAL).quantile(0.15)
    compro = rot >= q_alto
    vendio = rot <= q_bajo

    # --- familia (a): el giro tras cierre (sondeo -> aguante -> giro)
    cuerpo = h - l
    giro_l = (c > h.shift(1)) & (cuerpo > 0) & ((c - l) >= 0.60 * cuerpo)
    giro_s = (c < l.shift(1)) & (cuerpo > 0) & ((h - c) >= 0.60 * cuerpo)

    largo = (rango_ok & compro & giro_l).to_numpy()
    corto = (rango_ok & vendio & giro_s).to_numpy()

    cv, hv, lv = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float)
    av, vv = a.to_numpy(float), vol.to_numpy(float)
    mvv = vol.rolling(MED_VOL).median().to_numpy(float)
    rtb = (df["tbuy"] / vol).where(vol > 0).to_numpy(float)
    tev, piv, anv = techo.to_numpy(float), piso.to_numpy(float), ancho.to_numpy(float)
    rov = rot.to_numpy(float)
    xav, xbv = q_ext_alto.to_numpy(float), q_ext_bajo.to_numpy(float)

    out = []
    for i in np.flatnonzero(largo | corto):
        i = int(i)
        if i < SONDEO or not (np.isfinite(av[i]) and av[i] > 0 and np.isfinite(mvv[i]) and mvv[i] > 0):
            continue
        es_largo = bool(largo[i])
        j0 = i - SONDEO + 1
        rango = hv[i] - lv[i]

        if es_largo:
            p = j0 + int(np.argmin(lv[j0:i + 1]))
            ext = lv[p]
            if not (CONF_MIN <= i - p <= CONF_MAX):
                continue
            if ext > piv[i] + BORDE * anv[i] or cv[i] > piv[i] + 0.5 * anv[i]:
                continue
            a_favor = np.isfinite(rtb[i]) and rtb[i] >= 0.52
            rot_ext = np.isfinite(xav[i]) and rov[i] >= xav[i]
            cierre_ok = rango > 0 and (cv[i] - lv[i]) >= 0.70 * rango
        else:
            p = j0 + int(np.argmax(hv[j0:i + 1]))
            ext = hv[p]
            if not (CONF_MIN <= i - p <= CONF_MAX):
                continue
            if ext < tev[i] - BORDE * anv[i] or cv[i] < tev[i] - 0.5 * anv[i]:
                continue
            a_favor = np.isfinite(rtb[i]) and rtb[i] <= 0.48
            rot_ext = np.isfinite(xbv[i]) and rov[i] <= xbv[i]
            cierre_ok = rango > 0 and (hv[i] - cv[i]) >= 0.70 * rango

        # calidad Q de ESTA señal: elige el colchón o descarta la entrada
        pts = 0
        pts += (hv[p] - lv[p]) >= 1.0 * av[i]        # el sondeo dejó mecha: alguien lo absorbió
        pts += vv[i] >= 1.2 * mvv[i]                 # el giro se pagó
        pts += cierre_ok
        pts += a_favor
        pts += rot_ext                               # la rotación fue extrema, no apenas alta
        if pts <= 1:
            continue
        colchon = 1.0 if pts >= 3 else 1.5

        if es_largo:
            sl = ext - colchon * av[i]
            riesgo = cv[i] - sl
            if riesgo <= 0 or not (R_MIN * av[i] <= riesgo <= R_MAX * av[i]) or riesgo < MIN_R_PCT * cv[i]:
                continue
            if tev[i] - cv[i] < RR_MIN * riesgo:
                continue                             # el borde opuesto no paga el riesgo
            tp = min(tev[i], cv[i] + RR_MAX * riesgo)
            lado = 1
        else:
            sl = ext + colchon * av[i]
            riesgo = sl - cv[i]
            if riesgo <= 0 or not (R_MIN * av[i] <= riesgo <= R_MAX * av[i]) or riesgo < MIN_R_PCT * cv[i]:
                continue
            if cv[i] - piv[i] < RR_MIN * riesgo:
                continue
            tp = max(piv[i], cv[i] - RR_MAX * riesgo)
            lado = -1

        out.append(Senal(i, lado, sl=float(sl), tp=float(tp),
                         trail=float(tr * riesgo) if tr > 0 else None,
                         max_barras=MAX_B, tag="F052_L" if es_largo else "F052_S"))
    return out
