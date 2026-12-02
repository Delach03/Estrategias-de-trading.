# -*- coding: utf-8 -*-
"""F082 — El metrónomo: entrar a favor de una ejecución programada mientras su cadencia dure,
comprando el retroceso seco que ella misma deja (1h, RANGO, los dos lados).

LA CANTIDAD NUEVA: LA DISPERSIÓN DEL VOLUMEN, NO SU NIVEL

Cuarenta y dos hipótesis de este laboratorio usaron volumen. Todas midieron su NIVEL: contra una
media, contra una mediana, contra el normal de su propia hora del día (F062). Ninguna midió su
REGULARIDAD, y la regularidad distingue dos cosas que el nivel confunde por completo:

    Una multitud reaccionando a una noticia: una barra enorme y diez chicas. Nivel medio alto,
    dispersión altísima.
    Una máquina ejecutando una orden grande: doce barras parecidas, todas algo por encima de lo
    normal. El mismo nivel medio, dispersión mínima.

La cantidad es `cadencia = media(vn) / desvío(vn)` sobre las últimas W barras, donde `vn` es el
volumen de la barra dividido por el volumen normal de ESA MISMA HORA DEL DÍA en esta moneda (la
mediana de sus últimas 14 apariciones). La normalización horaria se toma prestada de F062 y es
imprescindible: el volumen de 1h tiene una forma horaria marcadísima (03:00 UTC muerto, 14:00
vivo), y sin quitarla la «dispersión» que uno mide es el día, no el ejecutor. Lo nuevo no es la
normalización: es su DESVÍO.

Hace falta además `media(vn) >= 1`, porque una cadencia alta también la produce un mercado muerto y
parejo, que es exactamente lo contrario de lo que se busca.

EL MECANISMO: UN EJECUTOR PROGRAMADO NO TIENE OPINIÓN, TIENE SALDO

Quien tiene que vender el remanente de una quiebra, el inventario de un fondo que cierra, la
producción de una minera o el resultado de una herencia judicial no opera una idea: opera una
cantidad. Su algoritmo (TWAP, VWAP, participación constante) está diseñado para repartir esa cantidad
en el tiempo y minimizar el impacto, y ese diseño es justamente lo que lo delata: produce
PARTICIPACIÓN REGULAR, que es una huella que ningún trader discrecional deja. Mientras le quede
saldo va a seguir, no importa el precio, y la única información relevante sobre el próximo tramo es
que su flujo todavía no terminó.

Lo que se cobra no es una predicción de dirección: es la continuidad de un flujo cuya causa está
fuera del mercado.

POR QUÉ EL GATILLO ES EL RETROCESO SECO Y NO LA CONTINUACIÓN

Entrar en el empujón es comprarle el impacto al algoritmo: se paga el peor precio del tramo. El
algoritmo, además, no empuja todo el tiempo —pausa cuando la liquidez se le va— y esas pausas son
contra-movimientos SIN volumen: el precio vuelve un poco porque nadie lo sostiene, no porque haya
aparecido demanda. Esa es la entrada: un retroceso en el que `vn` está por debajo de lo normal, con
la cadencia todavía encendida. Es el «retest con volumen seco» del manual, y es también lo que
protege el costo de 0,12%: se entra a favor del flujo, con el extremo del retroceso pegado al stop.

QUIÉN PIERDE, EXACTAMENTE

1. **El ejecutor mismo, y sabe que pierde.** Paga el spread y su propio impacto, y acepta ese costo
   porque su alternativa (vender todo de una) es peor. No es un error que se pueda corregir: es el
   precio de la inmediatez repartida. Es la contraparte más confiable que hay, porque no cambia de
   opinión ni aprende.
2. **El que lee el retroceso seco como el final del movimiento.** Es la lectura estándar y es la
   correcta cuando el movimiento lo hizo una multitud: si el flujo se agotó, el retroceso es el
   principio de la vuelta. Acá la cadencia dice que el flujo no se agotó, y el que se pone del otro
   lado queda delante de un saldo que todavía tiene que salir.

POR QUÉ NO SE ARBITRA: para arbitrarlo habría que proveerle liquidez al algoritmo en el sentido
contrario a su flujo y aguantar hasta que termine, sin saber cuánto le queda. Eso es exactamente el
riesgo de inventario que el lado pasivo cobra con el spread, y cobrarlo no alcanza cuando el flujo es
unidireccional y dura días. Y el dato es público: el volumen por barra lo publica cualquiera. Lo que
no se calcula es su desvío relativo al perfil horario, porque todos los paneles muestran el nivel.

LOS DOS LADOS, Y POR QUÉ RANGO

La máquina puede estar vendiendo (remanentes, mineras, fondos que cierran) o comprando (programas de
tesorería, mandatos de acumulación). El lado lo decide el signo del tramo recorrido durante la
cadencia, nunca una etiqueta. Y va en RANGO por dos razones, no por conveniencia: (a) un ejecutor que
reparte su orden para no mover el precio produce, por construcción, un mercado que el régimen de 90
días ve como lateral mientras el precio absorbe su flujo; (b) el operador observó que dentro de las
temporalidades mayores lentas las menores forman sus propias tendencias cortas, y esto es exactamente
eso: una tendencia de uno a tres días dentro de un régimen quieto.

LO QUE NO ES

- NO es F045_rastro, que pide una RACHA de agresión del mismo signo con `oi` subiendo para inferir una
  orden madre. Esa huella es la de un especulador direccional que abre contratos y cruza el spread
  en una dirección. Un algoritmo de ejecución hace lo contrario: alterna pasivo y agresivo para
  minimizar impacto, no deja racha de agresión, y puede no tocar el `oi` (si el que vende es un
  tenedor de spot, los perpetuos solo reciben la cobertura). Acá no se mira ni la agresión ni el `oi`:
  se mira la regularidad del caudal.
- NO es F062_hora_fina, que usa el perfil horario para detectar la SORPRESA (una barra de volumen muy
  por encima del normal de su hora) y operar CONTRA el impacto. Acá el perfil horario es solo el
  denominador que limpia la estacionalidad, la cantidad es el desvío de la serie limpia, y se opera A
  FAVOR del flujo.
- NO es S1 ni un cruce de medias: la dirección no se toma del precio sino del tramo recorrido
  MIENTRAS la cadencia estaba encendida, y sin cadencia no hay señal. Si el resultado no depende de
  q_c, esto es momentum intradía puro y está muerto; es la primera línea de `refuta_si`.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F082_metronomo",
    "seccion": "RANGO",
    "mecanismo": (
        "Cantidad nueva: la DISPERSIÓN del volumen, no su nivel. Las 42 hipótesis de acá que usaron "
        "volumen midieron su nivel (contra una media, una mediana, o el normal de su propia hora en "
        "F062); ninguna midió su REGULARIDAD, y la regularidad distingue dos cosas que el nivel "
        "confunde: una multitud reaccionando a una noticia es una barra enorme y diez chicas (nivel "
        "medio alto, dispersión altísima), y una máquina ejecutando una orden grande son doce barras "
        "parecidas algo por encima de lo normal (el mismo nivel medio, dispersión mínima). La "
        "cantidad es cadencia = media(vn)/desvío(vn) sobre las últimas W barras, con vn = volumen de "
        "la barra sobre el volumen normal de ESA MISMA HORA DEL DÍA en esta moneda (mediana de sus "
        "últimas 14 apariciones). La normalización horaria se toma prestada de F062 y es "
        "imprescindible —el volumen de 1h tiene una forma horaria marcadísima, 03 UTC muerto y 14 "
        "vivo, y sin quitarla la dispersión que se mide es el día y no el ejecutor—: lo nuevo no es "
        "la normalización sino su desvío. Se exige además media(vn) >= 1, porque una cadencia alta "
        "también la produce un mercado muerto y parejo, que es lo contrario de lo que se busca. "
        "Mecanismo: quien tiene que vender el remanente de una quiebra, el inventario de un fondo que "
        "cierra, la producción de una minera o el resultado de una herencia no opera una idea, opera "
        "una cantidad; su algoritmo (TWAP, VWAP, participación constante) está diseñado para repartir "
        "esa cantidad en el tiempo minimizando impacto, y ese diseño lo delata porque produce "
        "participación REGULAR, una huella que ningún discrecional deja. Mientras le quede saldo "
        "sigue, no importa el precio, y la única información relevante sobre el próximo tramo es que "
        "su flujo no terminó: no se cobra una predicción de dirección sino la continuidad de un flujo "
        "cuya causa está fuera del mercado. El gatillo es el retroceso seco y no la continuación "
        "porque entrar en el empujón es comprarle el impacto al algoritmo al peor precio del tramo; "
        "el algoritmo pausa cuando la liquidez se le va y esas pausas son contra-movimientos SIN "
        "volumen (el precio vuelve porque nadie lo sostiene, no porque haya aparecido demanda), así "
        "que la entrada es un retroceso con vn por debajo de lo normal y la cadencia todavía "
        "encendida. Pierden (1) el ejecutor mismo, que sabe que pierde: paga el spread y su propio "
        "impacto y acepta ese costo porque vender todo de una es peor; no es un error corregible sino "
        "el precio de la inmediatez repartida, y es la contraparte más confiable que hay porque no "
        "cambia de opinión ni aprende; y (2) el que lee el retroceso seco como el final del "
        "movimiento, lectura estándar y correcta cuando el movimiento lo hizo una multitud, pero acá "
        "la cadencia dice que el flujo no se agotó y queda delante de un saldo que todavía tiene que "
        "salir. No se arbitra porque habría que proveerle liquidez al algoritmo en contra de su flujo "
        "y aguantar sin saber cuánto le queda, que es justo el riesgo de inventario que el spread no "
        "alcanza a pagar cuando el flujo es unidireccional y dura días; el volumen por barra es "
        "público pero su desvío relativo al perfil horario no se calcula, porque los paneles muestran "
        "el nivel. No es F045_rastro, que pide una RACHA de agresión del mismo signo con oi subiendo: "
        "esa es la huella de un especulador direccional que abre contratos y cruza el spread, y un "
        "algoritmo de ejecución hace lo contrario (alterna pasivo y agresivo, no deja racha, y puede "
        "no tocar el oi si el que vende es un tenedor de spot). No es F062, que usa el perfil horario "
        "para detectar la SORPRESA y operar CONTRA el impacto: acá el perfil es solo el denominador "
        "que limpia la estacionalidad y se opera A FAVOR. No es un cruce de medias: la dirección sale "
        "del tramo recorrido MIENTRAS la cadencia estaba encendida, y sin cadencia no hay señal."
    ),
    "regla": (
        "En 1h, sección RANGO, los dos lados. vn = vol / mediana del vol de la misma hora del día en "
        "sus últimas 14 apariciones (todas pasadas). Cadencia = media(vn)/desvío(vn) de las últimas W "
        "barras. Estado 'hay una máquina trabajando': cadencia >= su percentil q_c de las últimas 480 "
        "barras, Y media(vn) >= 1 (hay caudal de más, no un mercado muerto y parejo), Y el tramo "
        "recorrido en esas W barras es un movimiento real contra el ruido propio de la moneda "
        "(|c/c[-W] - 1| >= m_mov x (ATR/c) x raiz(W)); el signo de ese tramo fija el lado. Gatillo: "
        "una barra SECA en contra del flujo —vn <= u_seco, el precio por encima del de hace J barras "
        "y cuerpo al alza cuando la máquina vende; al revés cuando compra— y entrada en la apertura "
        "siguiente, con enfriamiento de 6 barras. Calidad Q por señal: el retroceso no se comió más "
        "de la mitad del tramo; tbuy/vol <= 0,60 en el rebote si la máquina vende (>= 0,40 si "
        "compra: ni el retroceso tiene agresión propia); (h-l)/vol >= su mediana de 20 (el retroceso "
        "es aire: mueve precio sin volumen); y la media de vn de las últimas 3 barras <= 1 (seca toda "
        "la pausa, no solo esta barra). Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; con 1, 1,5; con 0 "
        "no se entra. SL = AEL ∓ colchón x ATR con AEL = extremo de las J barras del retroceso ya "
        "cerradas (si se supera, el retroceso no era una pausa). Objetivo estructural: el extremo del "
        "tramo que la máquina ya recorrió (mínimo de las W barras si vende, máximo si compra), y "
        "trailing a k_tr veces el riesgo, que es lo más cerca que permite el motor de 'salir cuando "
        "la cadencia se rompe' (el motor solo acepta sl/tp/trail/max_barras: no hay salida por "
        "estado). Se rechaza si el objetivo no está a f_min veces el riesgo, si 1R < 0,6% (el stop se "
        "ensancha hasta ahí, nunca se achica) o si 1R > 6,0%. Vigencia 240 barras como interruptor."
    ),
    "prediccion": (
        "n entre 600 y 1.400 en entrenamiento LATERAL sumando las 8 monedas: 420 días laterales x 8 = "
        "3.360 días-moneda por ~0,25 señales por día-moneda (el estado está encendido ~25% del tiempo "
        "por construcción del percentil y la pausa seca con Q suficiente aparece ~una vez por día "
        "dentro de él). No usa derivados: cuentan los 4 años completos y las 8 monedas sin NaN. En "
        "walk-forward hay 221 días laterales x 8 = 1.768 días-moneda → n ~ 440, cómodo sobre C1 "
        "(100); la muestra es la razón de elegir RANGO y no VENTAS, donde el mismo mecanismo "
        "(remanentes, mineras, fondos que cierran) tiene su caso más puro pero solo 42 días bajistas "
        "de walk-forward. E > +0,30% neto por operación, PF >= 1,20, aciertos 40-46% con payoff ~1,6 "
        "R (R típico 1,0-2,0%, donde el 0,12% pesa 6-12% de R), SR/op >= 0,25. ~15-30 operaciones por "
        "moneda y año lateral, duración 10-50 h. Racha perdedora esperada ~ ln(1000)/ln(1/0,57) ~ 12, "
        "y hasta ~20 porque las 8 monedas comparten liquidez y los ejecutores grandes trabajan en "
        "varias a la vez. Exigencia sobre el ingrediente: el exceso sobre el nulo tiene que CRECER al "
        "endurecer q_c (0,80 mejor que 0,50) y la misma regla con el NIVEL de vn en lugar de la "
        "cadencia tiene que rendir menos; si no, la regularidad no agrega nada sobre el nivel y el "
        "laboratorio puede dejar de medir desvíos."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de q_c: ahí no hay ninguna máquina, hay momentum intradía a "
        "favor del tramo, que es un cruce de medias y está muerto (S1). La mata que la misma regla "
        "con media(vn) alta y sin el desvío rinda igual: la cantidad nueva sería un adorno y lo que "
        "informa es el volumen de siempre. La mata que convenga entrar en la barra de empuje en lugar "
        "del retroceso seco: querría decir que no hay ningún ejecutor repartiendo (si hubiera, "
        "comprarle el impacto sería el peor precio disponible) sino un movimiento de información, y "
        "entonces esto es momentum y ya se midió. La mata que el signo se invierta —que el retroceso "
        "seco sea mejor operado EN CONTRA del tramo—: ahí la lectura correcta es que la pausa sin "
        "volumen es agotamiento del flujo y no una pausa, y el mecanismo está dado vuelta. La mata "
        "que haga falta quitar el requisito media(vn) >= 1: significaría que lo que se está cobrando "
        "son mercados quietos y parejos, o sea nada. La mata que no dependa de W (si 12 barras rinde "
        "igual que 36, no se está midiendo una ejecución que dura sino la última vela). Y racha "
        "perdedora muy por encima de 20 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 1000,
    "variantes": [
        {"W": 36, "q_c": 0.50, "u_seco": 0.80, "m_mov": 0.8, "J": 6, "f_min": 1.2, "k_tr": 1.5},
        {"W": 36, "q_c": 0.80, "u_seco": 0.80, "m_mov": 0.8, "J": 6, "f_min": 1.2, "k_tr": 1.5},
        {"W": 72, "q_c": 0.50, "u_seco": 0.70, "m_mov": 0.8, "J": 8, "f_min": 1.2, "k_tr": 1.5},
        {"W": 36, "q_c": 0.50, "u_seco": 0.80, "m_mov": 0.8, "J": 6, "f_min": 1.2, "k_tr": 0.0},
    ],
}

D_PERFIL = 14     # apariciones pasadas de la misma hora del día que definen su normal
VENT_C = 480      # 20 días: la cadencia normal DE ESTA MONEDA
VENT_VOL = 20     # el filo normal de la moneda (rango por unidad de volumen)
ENFRIA = 6        # entre señales
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060    # más que esto no es una pausa del ejecutor: es el movimiento entero
MAX_B = 240       # 10 días: interruptor de emergencia, no una duración


def senales(df, W=36, q_c=0.50, u_seco=0.80, m_mov=0.8, J=6, f_min=1.2, k_tr=1.5):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # caudal limpio de estacionalidad horaria: el perfil es prestado de F062, lo nuevo es su desvío
    hora = (df["t"] // 3600000) % 24
    base_h = vol.groupby(hora).transform(
        lambda s: s.shift(1).rolling(D_PERFIL, min_periods=D_PERFIL - 3).median())
    vn = (vol / base_h).where(base_h > 0)

    media = vn.rolling(W, min_periods=W - 2).mean()
    desvio = vn.rolling(W, min_periods=W - 2).std()
    cadencia = (media / desvio).where(desvio > 0)
    corte = cadencia.rolling(VENT_C, min_periods=VENT_C // 3).quantile(q_c)

    tramo = c / c.shift(W) - 1.0
    real = tramo.abs() >= m_mov * (a / c) * np.sqrt(float(W))
    trabajando = (cadencia >= corte) & (media >= 1.0) & real

    seco = vn <= u_seco
    vende = trabajando & (tramo < 0) & seco & (c > c.shift(J)) & (c > o)
    compra = trabajando & (tramo > 0) & seco & (c < c.shift(J)) & (c < o)

    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    filo = ((h - l) / vol).where(vol > 0)
    filo_n = filo / filo.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)
    vn3 = vn.rolling(3, min_periods=3).mean()

    hv, lv, cv, av = (h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), a.to_numpy(float))
    tbv, fnv, v3v = ratio_tb.to_numpy(float), filo_n.to_numpy(float), vn3.to_numpy(float)
    vn_s, cp_s = vende.to_numpy(), compra.to_numpy()
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(vn_s | cp_s):
        i = int(i)
        if i < W + VENT_VOL or i - ult_i < ENFRIA:
            continue
        d = -1 if vn_s[i] else 1
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue

        extremo_b = lv[i - W + 1:i + 1].min()      # los dos extremos del tramo ya recorrido
        extremo_a = hv[i - W + 1:i + 1].max()
        inicio = cv[i - W]
        if not (np.isfinite(extremo_b) and np.isfinite(extremo_a) and np.isfinite(inicio)):
            continue
        if d < 0:
            pierna = inicio - extremo_b
            retro = (ci - extremo_b) / pierna if pierna > 0 else 1.0
            objetivo = extremo_b
        else:
            pierna = extremo_a - inicio
            retro = (extremo_a - ci) / pierna if pierna > 0 else 1.0
            objetivo = extremo_a

        q_cal = 0
        q_cal += 1 if retro <= 0.5 else 0                                      # la máquina sigue ahí
        q_cal += 1 if (tbv[i] <= 0.60 if d < 0 else tbv[i] >= 0.40) else 0     # la pausa no es demanda
        q_cal += 1 if (np.isfinite(fnv[i]) and fnv[i] >= 1.0) else 0           # es aire: precio sin volumen
        q_cal += 1 if (np.isfinite(v3v[i]) and v3v[i] <= 1.0) else 0           # seca toda la pausa
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        if d < 0:
            sl = hv[i - J:i + 1].max() + colchon * ai   # si se supera, no era una pausa
        else:
            sl = lv[i - J:i + 1].min() - colchon * ai
        if not np.isfinite(sl) or d * (ci - sl) <= 0:
            continue
        d1r = abs(sl - ci) / ci
        if d1r < MIN_1R:                                # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * MIN_1R)
        if d1r > MAX_1R:
            continue
        if d * (objetivo - ci) < f_min * d1r * ci:
            continue

        out.append(Senal(i, d, sl=float(sl), tp=float(objetivo),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F082"))
        ult_i = i
    return out
