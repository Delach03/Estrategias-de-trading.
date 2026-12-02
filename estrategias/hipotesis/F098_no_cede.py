# -*- coding: utf-8 -*-
"""F098 — La moneda que NO cae cuando BTC corrige, comprada en el giro de BTC
(1h, COMPRAS, solo largos).

LA CANTIDAD NUEVA: LA CAÍDA DE LA MONEDA DIVIDIDA POR LA CAÍDA DE BTC, EN LA MISMA VENTANA

    resistencia = (mínimo del cierre de la moneda / su cierre en el pico de BTC - 1)
                  ------------------------------------------------------------------
                  (mínimo del cierre de BTC        / el pico de BTC            - 1)

Las 97 hipótesis anteriores de esta casa miden cada moneda CONTRA SÍ MISMA: su precio, su volumen,
su agresión taker, su apalancamiento, su reloj. Ninguna usó las columnas `btc_*`. Y BTC explica
~74% del movimiento de las 8 monedas: eso significa que casi todo lo que se midió hasta hoy sobre
una altcoin es, en su mayor parte, una medición de BTC con ruido encima. Cuando una compra de
altcoin gana, el banco no puede distinguir si ganó la regla o si ganó BTC — y para eso existe C8,
que la compara contra compras al azar del mismo lado y del mismo régimen, y que mató a las 12
COMPRAS anteriores.

`resistencia` descuenta el factor común en vez de comprarlo. No pregunta «subió», pregunta «cuánto
de la caída común se comió». Vale 1 cuando la moneda cayó exactamente lo que cayó BTC, y 0 cuando
no cayó nada. La beta típica de estas 7 altcoins contra BTC está entre 1,0 y 1,4: lo NORMAL es
`resistencia > 1`. Pedir 0,45 es pedir un desvío grande del comportamiento normal del activo, no un
umbral arbitrario.

EL MECANISMO Y QUIÉN ESTÁ DEL OTRO LADO

Una corrección de BTC es un shock del factor común, y el flujo que la ejecuta es mecánico y ciego a
la moneda: liquidaciones en cuenta cruzada que venden toda la cartera, cestas y «alt index» que se
venden enteras, y market makers de altcoin que cubren su inventario vendiendo lo que tienen a mano.
Ese flujo vende la altcoin a un precio fijado por BTC, no por la altcoin.

Si al final de la corrección la moneda devolvió menos de la mitad de lo que devolvió BTC, una de
dos cosas pasó, y las dos sirven: o ese flujo mecánico ya terminó de salir (no queda oferta
obligada), o hubo alguien absorbiéndolo con una orden que no dependía del precio de BTC. En
cualquiera de los dos casos, cuando BTC gira, la oferta que tapaba a esta moneda no está. Del otro
lado quedan dos obligados: el que cubrió vendiendo la altcoin como proxy de BTC y ahora tiene que
recomprarla sin referencia de precio, y el vendedor en corto que entró con la corrección y ve que
su tesis -«todo cae con BTC»- no se cumplió en este activo.

POR QUÉ NO SE ARBITRA: porque el panel que todos miran es el precio en dólares, y en dólares esta
moneda está CAYENDO -por eso la lectura inmediata es «debilidad», igual que en BTC-. La fuerza solo
aparece al dividir por BTC y al anclar la medición en el PICO de BTC, no en una hora redonda ni en
el mínimo propio. Además, la forma limpia de cobrarlo es el par (largo altcoin / corto BTC), que es
delta-neutral: paga dos comisiones, dos funding y no empuja el precio en dólares. El que empuja es
el que recompra desnudo, y en régimen alcista a 90 días esa pata tiene la deriva a favor: por eso
esta hipótesis es COMPRAS y no un par.

LA SALIDA LA DEFINE BTC, NO UN MÚLTIPLO DE R

El objetivo es que la moneda recorra lo que BTC tiene que recuperar: `tp = c x (1 + |caída de
BTC|)`. Es estructural y sale del mecanismo: lo que se compró es la ausencia de oferta frente a un
factor común que vuelve. Para una moneda de beta > 1 es un objetivo CONSERVADOR (debería recorrer
beta veces esa caída). Y la geometría es la ventaja del setup: por construcción la moneda cayó
poco, así que el ancla estructural -el mínimo que dejó mientras BTC se desplomaba- está cerca; el
stop es corto justo porque la moneda resistió. Vigencia 96 barras: BTC recupera una corrección de
horas en días; si en cuatro días no la recuperó, el shock no era una corrección.

LO QUE NO ES

- NO es comprar el retroceso. El retroceso de la propia moneda es la condición que se DESCARTA:
  cuanto menos cayó, mejor la señal. F096 (n=629, E=-0,435%) compraba el pinchazo propio y es lo
  contrario de esto.
- NO es momentum entre monedas a 7 y 28 días (medido acá: no le gana al azar, p 0,12-0,24). Eso
  rankea retornos propios en días; acá no hay ranking (la regla ve UNA moneda), no hay retorno
  propio en la condición -puede ser negativo- y la ventana es la de UNA corrección de BTC.
- NO es S1 Donchian ni S6: no hay ruptura de nada. El gatillo ocurre con el precio por debajo de su
  propio máximo reciente.
- NO es F018_contracorriente ni un filtro de tendencia: no se mide la tendencia de nadie, se mide
  el reparto de UN shock entre dos activos.
- Para BTC mismo `resistencia` vale 1 por construcción y nunca hay señal: una moneda no puede ser
  fuerte contra sí misma. C9 se juzga sobre las 7 altcoins; está declarado en `prediccion`.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F098_no_cede",
    "seccion": "COMPRAS",
    "mecanismo": (
        "Cantidad nueva: la caida de la moneda DIVIDIDA por la caida de BTC en la misma ventana, "
        "anclada en el PICO de BTC. resistencia = (min cierre moneda / cierre de la moneda en el pico "
        "de BTC - 1) / (min cierre BTC / pico de BTC - 1). Las 97 hipotesis anteriores miden cada "
        "moneda contra si misma y ninguna uso las columnas btc_*, pero BTC explica ~74% del "
        "movimiento de las 8 monedas: casi todo lo medido hasta hoy sobre una altcoin es una "
        "medicion de BTC con ruido encima, y por eso las 12 COMPRAS anteriores murieron en C8 "
        "(comprar al azar en regimen alcista ya gana por la subida). resistencia descuenta el factor "
        "comun en vez de comprarlo: no pregunta si subio, pregunta cuanto de la caida comun se "
        "comio. Vale 1 si cayo lo mismo que BTC y 0 si no cayo nada; la beta tipica de estas "
        "altcoins es 1,0-1,4, asi que lo NORMAL es resistencia > 1 y pedir 0,45 es pedir un desvio "
        "grande del comportamiento propio del activo, no un umbral absoluto. Mecanismo: una "
        "correccion de BTC es un shock del factor comun y el flujo que la ejecuta es mecanico y "
        "ciego a la moneda -liquidaciones en cuenta cruzada que venden la cartera entera, cestas de "
        "alts que se venden enteras, y market makers de altcoin que cubren inventario vendiendo lo "
        "que tienen a mano-: vende la altcoin a un precio fijado por BTC, no por la altcoin. Si al "
        "final de esa correccion la moneda devolvio menos de la mitad que BTC, o ese flujo obligado "
        "ya termino de salir (no queda oferta) o alguien lo absorbio con una orden que no depende "
        "del precio de BTC; en los dos casos, cuando BTC gira, la oferta que tapaba a esta moneda no "
        "esta. Los obligados son dos: el que cubrio vendiendo la altcoin como proxy de BTC y tiene "
        "que recomprarla sin referencia de precio, y el corto que entro con la correccion con la "
        "tesis 'todo cae con BTC', que en este activo no se cumplio. No se arbitra porque el panel "
        "que todos miran es el precio en dolares, y en dolares la moneda esta CAYENDO: la lectura "
        "inmediata es debilidad, igual que en BTC, y la fuerza solo aparece al dividir por BTC y al "
        "anclar la medicion en el pico de BTC y no en una hora redonda ni en el minimo propio. "
        "Ademas la forma limpia de cobrarlo es el par largo-alt / corto-BTC, que es delta-neutral: "
        "paga dos comisiones y dos funding y no empuja el precio en dolares. El que lo empuja es el "
        "que recompra desnudo, y en regimen alcista esa pata tiene la deriva a favor: de ahi que sea "
        "COMPRAS y no un par. No es comprar el retroceso: el retroceso propio es justamente lo que "
        "se descarta (F096 compraba el pinchazo propio, n=629 E=-0,435%). No es momentum entre "
        "monedas a 7/28 dias (ya medido: no le gana al azar), que rankea retornos propios en dias: "
        "aca no hay ranking, el retorno propio de la condicion puede ser negativo y la ventana es la "
        "de UNA correccion de BTC. No es S1/S6: no hay ruptura y el gatillo ocurre con el precio por "
        "debajo de su propio maximo reciente."
    ),
    "regla": (
        "En 1h, seccion COMPRAS, solo largos, con el cierre del perpetuo BTCUSDT de la MISMA barra "
        "(btc_*). Con la barra i ya cerrada se mira la ventana de Wb = 24 barras: jmax = la barra "
        "donde BTC hizo su maximo cierre, jmin = donde hizo su minimo despues de jmax. (1) Hubo "
        "correccion de verdad: caida de BTC pico->valle <= -u_dd x sigma_BTC x raiz(span), con "
        "sigma_BTC = desvio de los retornos horarios de BTC de las ultimas 240 barras y span = i - "
        "jmax >= 3 barras. (2) La moneda resistio: resistencia = caida de la moneda desde el cierre "
        "de jmax / caida de BTC <= u_r = 0,45. (3) Gatillo tras cierre, el segundo movimiento y no "
        "el primero: BTC cierra por encima de sus 3 cierres previos (el factor comun giro), la "
        "moneda cierra arriba de su cierre anterior, y la barra del minimo ya paso (jmin < i). Largo "
        "en la apertura de i+1, enfriamiento 12 barras. Son dos condiciones, las dos de la familia "
        "precio -que el metodo cuenta como UNA- porque COMPRAS exige >= 150 operaciones y las 12 "
        "compras anteriores murieron por apilar filtros. Calidad Q por senal, 4 chequeos: "
        "resistencia <= 0,5 x u_r (apenas se movio), volumen >= su mediana de 20 (el giro ejecuto de "
        "verdad), tbuy/vol >= 0,55 (hay comprador taker en la barra del giro) y cierre en el tercio "
        "alto de su rango. Con 3-4 colchon 1,0 ATR, con 2 1,25, con 1 1,5, con 0 no se entra. SL = "
        "minimo mas bajo de la moneda entre jmax e i (el ancla que dejo mientras BTC se desplomaba) "
        "- colchon x ATR. Objetivo estructural: tp = c x (1 + |caida de BTC|), lo que BTC tiene que "
        "recuperar -conservador para una beta > 1-; se rechaza si no paga 1,1 veces el riesgo o si "
        "es menor a 0,6%. 1R dentro de [0,6%, 5,0%] (por debajo el stop se ensancha, nunca se "
        "achica). max_barras 96: BTC recupera una correccion de horas en dias; si en cuatro dias no, "
        "no era una correccion."
    ),
    "prediccion": (
        "n entre 250 y 700 en entrenamiento ALCISTA sumando las 7 altcoins, por encima del minimo de "
        "150 que pidio el operador. Cuenta: no usa derivados, asi que cuentan los 4 anos completos; "
        "616 dias alcistas x 7 monedas = 4.312 dias-moneda = ~103.000 barras. Una correccion de BTC "
        "de >= 1,2 sigma en el ultimo dia con giro al alza en la barra i ocurre en ~2-3% de las "
        "barras; de esas, resistencia <= 0,45 en ~15-20% (es la cola del comportamiento normal de "
        "una beta 1,0-1,4), y el enfriamiento, la Q y los filtros de 1R y objetivo descartan ~45%: "
        "~0,004 senales por barra. En walk-forward hay 285 dias alcistas x 7 = 1.995 dias-moneda -> "
        "n ~ 120-350, sobre C1 (100). E > +0,35% neto por operacion, PF >= 1,25, aciertos 46-54% con "
        "payoff ~1,4 R (R tipico 1,0-2,5%: el stop es corto porque la moneda resistio, y ahi el "
        "0,12% pesa 5-12% de R), SR/op >= 0,25. Duracion 8-50 h, ~12-25 operaciones por moneda y ano "
        "alcista. BTC NO genera senales por construccion (resistencia vale 1 contra si mismo): C9 se "
        "juzga sobre 7 monedas, y la hipotesis pide ganarle al nulo en >= 6 de esas 7. Racha "
        "perdedora esperada ~ ln(400)/ln(1/0,50) ~ 9, y hasta ~18 porque el gatillo es un evento de "
        "BTC y las 7 monedas senalan la MISMA hora: las rachas de esta hipotesis van a ser mas "
        "largas que las de una regla idiosincratica, y eso no es motivo para tocar parametros. "
        "Exigencia sobre el ingrediente: el exceso sobre el nulo tiene que CRECER cuando u_r baja a "
        "0,30 (variante 2), porque si la resistencia relativa informa, informa mas cuanto mas "
        "extrema es."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de u_r: con u_r = 2,0 esto es comprar cualquier giro de BTC "
        "en tendencia alcista, que es casi el nulo de C8, y si rinde lo mismo que con 0,45 entonces "
        "la fuerza relativa no informa nada y lo unico que se cobra es el rebote del factor comun. La "
        "mata que el signo se invierta -que convenga comprar la moneda que cayo MAS que BTC "
        "(resistencia > 1,3)-: querria decir que lo que paga es la reversion del exceso de caida y no "
        "la ausencia de oferta, y entonces la lectura correcta es la contraria y es otra hipotesis. La "
        "mata que no dependa de que BTC gire: si entrar en el fondo de la correccion (sin pedir los "
        "3 cierres al alza de BTC) rinde igual, lo que se mide no es el reparto de un shock comun. La "
        "mata que la mayoria salga por SL: el minimo que la moneda defendio mientras BTC caia mas el "
        "colchon tendria que contener si de verdad no hay oferta. La mata que el objetivo ligado a "
        "|caida de BTC| no se alcance mas seguido que un objetivo del mismo tamano puesto al azar: "
        "ahi la salida no esta midiendo la recuperacion de BTC. La mata que n no llegue a 150 en "
        "entrenamiento (el defecto que mato a las 12 COMPRAS anteriores). Y racha perdedora muy por "
        "encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 480,
    "variantes": [
        {"Wb": 24, "u_r": 0.45, "u_dd": 1.2},
        {"Wb": 24, "u_r": 0.30, "u_dd": 1.2},
    ],
}

NOMBRES_BTC = ("btc_c", "btc_close", "btc_cierre", "btc_precio", "c_btc")
VENT_SIG = 240     # 10 días: la hora NORMAL de BTC, nunca un umbral absoluto
VENT_VOL = 20      # el volumen normal de la moneda
SPAN_MIN = 3       # una corrección dura horas; una barra sola es ruido
GIRO = 3           # los cierres de BTC que el giro tiene que superar
F_MIN = 1.1        # lo que BTC debe recuperar tiene que pagar 1,1 veces el riesgo
TP_MIN = 0.006     # objetivo menor que esto y el 0,12% se lleva un quinto
MIN_1R = 0.006
MAX_1R = 0.050
MAX_B = 96         # 4 días: BTC recupera una corrección de horas en días
ENFRIA = 12


def _btc_cierre(df):
    """El cierre del perpetuo BTCUSDT en la MISMA barra. Es el único dato externo que esta
    hipótesis necesita: todo lo demás se deriva de él, para no depender de qué otras columnas
    `btc_*` existan. Si la moneda ES BTC, esta serie coincide con `c` y la resistencia vale 1."""
    for nom in NOMBRES_BTC:
        if nom in df.columns:
            s = pd.to_numeric(df[nom], errors="coerce")
            if s.notna().sum() > VENT_SIG:
                return s
    return None


def senales(df, Wb=24, u_r=0.45, u_dd=1.2):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy, derivados y btc_* (BTCUSDT en la misma barra).
    Todo lo que se dice en la barra i depende solo de barras <= i."""
    cb = _btc_cierre(df)
    if cb is None:
        return []

    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    Wb = int(Wb)

    rb = np.log(cb).diff()
    sig_b = rb.rolling(VENT_SIG, min_periods=VENT_SIG).std()

    cbv = cb.to_numpy(float)
    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, vlv, sbv = a.to_numpy(float), vol.to_numpy(float), sig_b.to_numpy(float)
    agv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)
    vmv = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1).to_numpy(float)

    # el gatillo: BTC cierra por encima de sus GIRO cierres previos y la moneda acompaña
    techo_giro = cb.rolling(GIRO, min_periods=GIRO).max().shift(1).to_numpy(float)
    gatillo = np.isfinite(techo_giro) & (cbv > techo_giro)
    gatillo[1:] = gatillo[1:] & (cv[1:] > cv[:-1])
    gatillo[0] = False

    ult_i = -10 ** 9
    out = []
    for i in np.flatnonzero(gatillo):
        i = int(i)
        if i < Wb or i - ult_i < ENFRIA:
            continue
        if not (np.isfinite(sbv[i]) and sbv[i] > 0 and np.isfinite(av[i]) and av[i] > 0):
            continue

        # el pico de BTC en la ventana y su valle POSTERIOR: una corrección, no una amplitud
        ini = i - Wb + 1
        jmax = ini + int(np.argmax(cbv[ini:i + 1]))
        span = i - jmax
        if span < SPAN_MIN:
            continue                                  # el pico es casi la barra actual: no corrigió
        jmin = jmax + int(np.argmin(cbv[jmax:i + 1]))
        if jmin >= i:
            continue                                  # el valle es la barra del gatillo: es el primero
        caida_b = cbv[jmin] / cbv[jmax] - 1.0
        if not (caida_b <= -float(u_dd) * sbv[i] * np.sqrt(span)):
            continue                                  # no fue una corrección, fue ruido de BTC

        # cuánto devolvió la moneda MIENTRAS BTC caía, anclado en el pico de BTC
        base_c = cv[jmax]
        if not (np.isfinite(base_c) and base_c > 0):
            continue
        caida_c = min(0.0, float(np.min(cv[jmax:i + 1])) / base_c - 1.0)
        resistencia = caida_c / caida_b
        if not (resistencia <= float(u_r)):
            continue

        ci, ai, rango = cv[i], av[i], hv[i] - lv[i]
        if not (np.isfinite(ci) and ci > 0 and np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        q_cal = 0
        q_cal += 1 if resistencia <= 0.5 * float(u_r) else 0    # apenas se movió
        q_cal += 1 if vlv[i] >= vmv[i] else 0                   # el giro ejecutó de verdad
        q_cal += 1 if agv[i] >= 0.55 else 0                     # hay comprador taker en el giro
        q_cal += 1 if (rango > 0 and (ci - lv[i]) / rango >= 0.66) else 0
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        ael = float(np.min(lv[jmax:i + 1]))      # lo que la moneda defendió mientras BTC se caía
        sl = ael - colchon * ai
        if not (np.isfinite(sl) and 0 < sl < ci):
            continue
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:                         # el colchón se ensancha, nunca se achica
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue

        dtp = -caida_b                           # lo que BTC tiene que recuperar
        if dtp < TP_MIN or dtp < F_MIN * d1r:
            continue

        out.append(Senal(i, 1, sl=float(sl), tp=float(ci * (1.0 + dtp)),
                         max_barras=MAX_B, tag="F098"))
        ult_i = i
    return out
