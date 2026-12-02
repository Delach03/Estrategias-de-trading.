# -*- coding: utf-8 -*-
"""F091 — El rango que recluta: cuántas VECES cambió de signo el alquiler adentro del rango, y
devolver el borde al que acaba de ser reclutado (1h, RANGO, los dos lados).

LA CANTIDAD NUEVA: EL NÚMERO DE VUELCOS DE SIGNO DEL FUNDING

    vuelcos = cuántas veces el funding cruzó de un lado al otro de su zona muerta en W_f barras

Catorce hipótesis de esta casa usaron funding y es uno de sus mejores ingredientes (10 de 14 le
ganaron al azar). Todas lo usaron como MAGNITUD: el nivel, su percentil, el cupón acumulado (F010,
F015, F048, F049, F053, F054, F057), su elasticidad al precio (F074), su producto con el interés
abierto (F080). Ninguna lo usó como CONTEO, y un conteo de cruces de signo no es una magnitud: es un
número de episodios, entero, adimensional, idéntico de escala en BTC y en ADA, sin percentilar nada.

Lo que cuenta no es cuánto se paga. Es cuántas veces cambió QUIÉN paga.

EL MECANISMO: UN RANGO ES UNA MÁQUINA DE RECLUTAR, Y SE VE EN EL ALQUILER

El signo del funding dice de qué lado está el apalancamiento neto: positivo, los largos pagan porque
el perpetuo cotiza arriba del índice, o sea que la demanda apalancada está comprada. Dentro de un
rango, ese signo es la radiografía de la multitud apalancada, y sus vuelcos cuentan una historia que
el nivel no cuenta:

    vuelcos ≈ 0: el apalancamiento se quedó de un solo lado todo el mes. Hay una cohorte estable,
    pagando sin moverse; eso es un sesgo estructural (es lo que midieron F010 y F053) y no dice nada
    sobre los bordes.
    vuelcos altos: la multitud apalancada se dio vuelta varias veces en pocos días. Se puso larga, se
    puso corta, se volvió a poner larga. Eso no lo hace una convicción: lo hace el precio. Es la
    firma de una población que PERSIGUE cada borde del rango, y cada persecución deja el inventario
    nuevo exactamente en el peor lugar posible, arriba o abajo.

El rango con vuelcos altos es un rango que viene reclutando, y que ya demostró —varias veces en el
último mes— que recluta. Esa es la propiedad que esta hipótesis explota: no «el rango va a aguantar»
(eso es una predicción sobre el precio) sino «esta población se va a volver a dar vuelta en el
borde», que es una predicción sobre un comportamiento que ya se repitió y que se puede contar.

EL LADO LO DECIDE EL DATO, NO LA ETIQUETA

En el borde de arriba, con el funding POSITIVO y pagando ahora, los que acaban de reclutarse están
largos: pagan alquiler, compraron la parte más cara del rango y su stop está debajo. Ahí se vende. En
el borde de abajo, con el funding NEGATIVO, el reclutado es el corto que vendió el piso y está
pagando por estarlo. Ahí se compra. Si el signo no acompaña al borde no hay señal, y eso es la mitad
del mecanismo: un borde superior con funding negativo es lo contrario —son cortos los que están
pagando, el reclutado está del otro lado— y venderlo ahí es ponerse del lado del que paga.

EL GATILLO: EL PINCHAZO QUE VUELVE, DESPUÉS DEL CIERRE

Con el estado encendido, la señal es una barra que ENTRA en la banda del borde (o lo perfora) y
CIERRA de vuelta adentro, en el tercio contrario de su propio rango. Es el segundo movimiento y no el
primero: el primer movimiento es la persecución del reclutado, el segundo es que no se sostuvo.

QUIÉN PIERDE, EXACTAMENTE

1. **El apalancado que se da vuelta en el borde.** Es la población que el conteo de vuelcos midió, y
   se midió en la serie de funding, no en una inferencia: para que el signo cruce, el posicionamiento
   neto del mercado tiene que haber cruzado. Pierde dos veces, y las dos son mecánicas: paga el
   alquiler desde el momento en que entra y paga el spread cada vez que se da vuelta. Dentro de un
   rango no hay ninguna tendencia que le pague eso.
2. **El que compra la ruptura del rango número N.** El manual del oficio dice que los rangos terminan
   rompiendo y que el enésimo toque es el que cede. Es cierto alguna vez; mientras no lo sea, es el
   que entrega la liquidez en el borde.

POR QUÉ NO SE ARBITRA: el funding es el dato más mirado de los perpetuos, pero se mira como número
—«está al 0,03%, los largos están pagando caro»— y los paneles muestran su nivel y su historial, no
la cuenta de sus cruces. Y para que la cuenta signifique algo hace falta la zona muerta relativa a la
escala de cada moneda: sin ella se cuentan cruces de ruido alrededor de cero, que son los que hacen
que el conteo crudo no sirva. Corregirlo exige además vender en el borde de arriba de un mercado que
no viene bajando, que es lo que nadie quiere hacer con la tendencia mayor indefinida.

LO QUE NO ES

- NO es F053_techo_rentado (la mejor de RANGO), F048 ni F010: ésas venden el techo cuando el NIVEL
  del alquiler es alto, o sea cuando hay UNA cohorte cargada y cara. Acá el nivel es irrelevante: un
  funding altísimo y estable da vuelcos = 0 y no da señal nunca, y un funding chico que cruza seis
  veces da señal. Son conjuntos casi disjuntos.
- NO es F074_sin_deuda (la elasticidad del alquiler al precio, una derivada) ni F080_factura (el
  producto funding x oi, un tamaño): las dos son cantidades continuas de la barra actual. Un conteo de
  episodios no tiene unidades ni valor instantáneo.
- NO es compresión (S6 muerta): se EXIGE que el rango sea ancho, ≥ 3 ATR. Un rango quieto queda
  afuera por construcción.
- NO es F088_franja ni F078: ésas miden la forma del rango (ancho de cierres, tiempo de residencia) y
  no miran el apalancamiento. Si el resultado no depende de `vuelcos`, esto es fadear los bordes de un
  rango, que es lo que hicieron 15 hipótesis de RANGO con exceso mediano −0,071%; es la primera línea
  de `refuta_si`.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F091_vaiven_rentado",
    "seccion": "RANGO",
    "mecanismo": (
        "Cantidad nueva: el número de VUELCOS de signo del funding, o sea cuántas veces cruzó de un "
        "lado al otro de su zona muerta en W_f barras. Las 14 hipótesis de acá que usaron funding (uno "
        "de sus mejores ingredientes, 10 de 14 le ganaron al azar) lo usaron todas como MAGNITUD: "
        "nivel, percentil, cupón acumulado (F010, F015, F048, F049, F053, F054, F057), elasticidad al "
        "precio (F074), producto con el interés abierto (F080). Ninguna lo usó como CONTEO, y un "
        "conteo de cruces de signo no es una magnitud: es un número de episodios, entero, "
        "adimensional, de idéntica escala en BTC y en ADA, sin percentilar nada. Lo que cuenta no es "
        "cuánto se paga: es cuántas veces cambió QUIÉN paga. El signo del funding dice de qué lado "
        "está el apalancamiento neto (positivo = el perpetuo cotiza arriba del índice y la demanda "
        "apalancada está comprada), así que dentro de un rango sus vuelcos son la radiografía de la "
        "multitud apalancada. Vuelcos ~ 0: el apalancamiento se quedó de un solo lado todo el mes, hay "
        "una cohorte estable pagando sin moverse, que es un sesgo estructural (lo que midieron F010 y "
        "F053) y no dice nada de los bordes. Vuelcos altos: la multitud se dio vuelta varias veces en "
        "pocos días -se puso larga, se puso corta, se volvió a poner larga- y eso no lo hace una "
        "convicción, lo hace el precio: es la firma de una población que PERSIGUE cada borde, y cada "
        "persecución deja inventario nuevo en el peor lugar posible. El rango con vuelcos altos es un "
        "rango que viene reclutando y que ya demostró varias veces en el último mes que recluta; la "
        "afirmación no es 'el rango va a aguantar' (una predicción sobre el precio) sino 'esta "
        "población se va a volver a dar vuelta en el borde', una predicción sobre un comportamiento "
        "que ya se repitió y que se puede contar. El lado lo decide el dato: en el borde de arriba con "
        "funding POSITIVO y pagando ahora, el recién reclutado está largo, compró la parte más cara "
        "del rango y su stop está debajo - se vende; en el borde de abajo con funding NEGATIVO el "
        "reclutado es el corto que vendió el piso - se compra. Si el signo no acompaña al borde no hay "
        "señal, y eso es la mitad del mecanismo: un borde superior con funding negativo es lo "
        "contrario (son los cortos los que pagan, el reclutado está del otro lado) y venderlo ahí es "
        "ponerse del lado del que paga. Pierden (1) el apalancado que se da vuelta en el borde, que es "
        "la población que el conteo midió en la serie de funding y no en una inferencia -para que el "
        "signo cruce, el posicionamiento neto del mercado tuvo que cruzar-, y que pierde dos veces de "
        "forma mecánica: paga alquiler desde que entra y paga el spread cada vez que se da vuelta, sin "
        "ninguna tendencia que le pague eso; y (2) el que compra la ruptura del rango número N porque "
        "el manual del oficio dice que el enésimo toque es el que cede, cierto alguna vez y mientras "
        "no lo sea es el que entrega la liquidez en el borde. No se arbitra porque el funding es el "
        "dato más mirado de los perpetuos pero se mira como número ('está al 0,03%, los largos pagan "
        "caro'): los paneles muestran nivel e historial, no la cuenta de sus cruces, y para que la "
        "cuenta signifique algo hace falta la zona muerta relativa a la escala de cada moneda, sin la "
        "cual se cuentan cruces de ruido alrededor de cero. No es F053/F048/F010 (venden el techo "
        "cuando el NIVEL del alquiler es alto, o sea cuando hay UNA cohorte cargada y cara; acá el "
        "nivel es irrelevante: un funding altísimo y estable da vuelcos = 0 y no da señal nunca, y un "
        "funding chico que cruza seis veces sí: son conjuntos casi disjuntos), no es F074 ni F080 "
        "(cantidades continuas de la barra actual; un conteo de episodios no tiene unidades ni valor "
        "instantáneo), no es compresión (se exige rango ancho, >= 3 ATR) y no es F088 ni F078, que "
        "miden la forma del rango y no miran el apalancamiento."
    ),
    "regla": (
        "En 1h, sección RANGO, los dos lados. Escala propia: esc = mediana de |funding| de las últimas "
        "480 barras; zona muerta = 0,25 x esc. Signo s = +1 si funding > zona muerta, -1 si < -zona "
        "muerta, y si está adentro se arrastra el último signo válido. vuelcos = cantidad de cambios "
        "de s en las últimas W_f barras (como el funding se publica cada 8 h, cada cruce se cuenta una "
        "sola vez). Estado: vuelcos >= v_min. Sin dato de funding no hay señal. Rango vigente: techo = "
        "máximo y piso = mínimo de las 120 barras ya cerradas (5 días), ancho = techo - piso, y se "
        "exige ancho >= 3 ATR (esto no es compresión: un rango quieto queda afuera). Gatillo arriba: "
        "la barra entra en la banda del borde (h >= techo - 0,15 x ancho), cierra de vuelta adentro (c "
        "<= techo) y en el tercio bajo de su propio rango, y el funding de esa barra es positivo y "
        "está pagando ahora (> zona muerta) - corto. Gatillo abajo, simétrico con funding negativo - "
        "largo. Enfriamiento de 8 barras. Calidad Q por señal, cuatro chequeos (en el corto): cierre "
        "en el cuarto bajo de su rango; volumen >= su mediana de 20 (alguien transfirió en el borde); "
        "tbuy/vol <= 0,45 (la venta cruzó el spread); y que el pinchazo haya PERFORADO el techo, o sea "
        "un barrido de verdad. Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; con 1, 1,5; con 0 no se "
        "entra. SL = AEL + colchón x ATR, con AEL = el máximo entre el extremo del pinchazo y el techo "
        "del rango: en reversión el stop va más allá del barrido, porque el motor para por TOQUE. "
        "Objetivo estructural: el borde opuesto del rango (piso + 0,15 x ancho), que es la medida del "
        "rango previo y el lugar donde la misma población se da vuelta otra vez. Se rechaza si el "
        "objetivo no está a 1,2 veces el riesgo, si 1R < 0,6% (el stop se ensancha hasta ahí, nunca se "
        "achica) o si 1R > 5%. max_barras 240 (10 días) como interruptor de emergencia: la vigencia es "
        "la del rango, y si el rango muere la operación se cierra por stop. Variante con trailing."
    ),
    "prediccion": (
        "n entre 250 y 700 en entrenamiento LATERAL sumando las 8 monedas. Cuenta: 420 días laterales "
        "x 8 = 3.360 días-moneda, de los que se pierden los anteriores a 2021-12 en las 7 monedas que "
        "no son BTC (no hay funding antes) y quedan ~2.100 utilizables x 24 = ~50.000 barras; el "
        "estado de vuelcos >= 2 está activo ~30% del tiempo, un pinchazo de borde con cierre adentro "
        "ocurre en ~4% de las barras, el signo del funding acompaña al borde en ~55% de los casos y "
        "entre la Q, el enfriamiento y los filtros de 1R y objetivo se descarta un 40% - ~0,16 señales "
        "por día-moneda. En walk-forward 221 días laterales x 8 = 1.768 días-moneda, todos con dato - "
        "n ~ 280, cómodo sobre C1 (100), que es la ventaja de hacer esto en RANGO y no en VENTAS. E > "
        "+0,30% neto por operación, PF >= 1,20, aciertos 45-52% con payoff ~1,3 R (R típico 1,0-2,0%, "
        "donde el 0,12% pesa 6-12% de R), SR/op >= 0,25. Duración esperada 10-60 h. ~15-25 operaciones "
        "por moneda y año lateral, repartidas entre los dos lados con mayoría de cortos, porque el "
        "funding de cripto es positivo más seguido que negativo (si los largos fueran la mayoría "
        "absoluta de la muestra -más de 85%- el conteo de vuelcos estaría midiendo otra cosa y habría "
        "que mirarlo). Racha perdedora esperada ~ ln(400)/ln(1/0,52) ~ 9, y hasta ~15 porque las 8 "
        "monedas comparten el régimen y el funding se mueve junto cuando el mercado entero se da "
        "vuelta. Exigencia sobre el ingrediente: el exceso sobre el nulo tiene que CRECER con v_min (3 "
        "mejor que 2), porque si el reclutamiento informa, informa más cuanto más veces se repitió."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de vuelcos: con v_min = 0 esto es fadear los bordes de un "
        "rango, que es lo que hicieron las 15 hipótesis de RANGO de esta casa con exceso mediano "
        "-0,071%, y entonces el conteo no agrega nada. La mata que no dependa de que el signo del "
        "funding acompañe al borde: si vender el techo rinde igual con funding negativo, el reclutado "
        "no es el que paga y el mecanismo es falso; eso se chequea solo porque la regla sin esa "
        "condición es otra hipótesis. La mata que el signo se invierta -que convenga comprar el techo "
        "en los rangos de muchos vuelcos-: querría decir que el vaivén del alquiler mide un mercado a "
        "punto de romper y que los vuelcos son el aviso de la ruptura, no del reclutamiento, y eso es "
        "otra hipótesis entera (y sería un hallazgo). La mata que no dependa de W_f: si contar los "
        "cruces de 7 días rinde igual que los de 14, no se está midiendo el comportamiento de una "
        "población sino el ruido del cruce de cero, y ahí el problema es la zona muerta. La mata que "
        "haya que sacar la exigencia de rango ancho: significaría que el resultado lo producen rangos "
        "quietos, o sea compresión, que ya está muerta (S6). La mata que la mayoría salga por SL con "
        "el objetivo del borde opuesto sin tocar: querría decir que el rango no contiene y que lo que "
        "los vuelcos anticipan es la ruptura. Y racha perdedora muy por encima de 15 con R medio "
        "negativo."
    ),
    "tf": "1h",
    "calentamiento": 900,
    "variantes": [
        {"v_min": 2, "W_f": 168, "k_tr": 0.0},
        {"v_min": 3, "W_f": 168, "k_tr": 0.0},
        {"v_min": 2, "W_f": 336, "k_tr": 0.0},
        {"v_min": 2, "W_f": 168, "k_tr": 1.0},
    ],
}

VENT_F = 480      # 20 días: la escala propia del alquiler de ESTA moneda
Z_MUERTA = 0.25   # zona muerta relativa: sin ella se cuentan cruces de ruido
N_R = 120         # el rango de los últimos 5 días
E_B = 0.15        # la banda del borde
M_R = 3.0         # el rango tiene que ser ancho: esto no es compresión
VENT_VOL = 20     # el volumen normal de la moneda
ENFRIA = 8
F_MIN = 1.2       # el borde opuesto tiene que pagar 1,2 veces el riesgo
MIN_1R = 0.006
MAX_1R = 0.050
MAX_B = 240       # 10 días: interruptor de emergencia, no una duración


def _vuelcos(fv, W_f):
    """Signo del funding con zona muerta propia de la moneda y cantidad de cambios de signo en las
    últimas W_f barras. Todo con barras <= i: la mediana y el conteo son rodantes hacia atrás."""
    f = pd.Series(fv)
    esc = f.abs().rolling(VENT_F, min_periods=VENT_F // 2).median().to_numpy(float)
    umb = Z_MUERTA * esc
    sv = np.where(np.isfinite(umb) & (fv > umb), 1.0,
                  np.where(np.isfinite(umb) & (fv < -umb), -1.0, np.nan))
    s = pd.Series(sv).ffill()
    prev = s.shift(1)
    cambio = (s.notna() & prev.notna() & (s != prev)).astype(float)
    vue = cambio.rolling(int(W_f)).sum().to_numpy(float)
    return s.to_numpy(float), umb, vue


def senales(df, v_min=2, W_f=168, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    vlv, av = vol.to_numpy(float), a.to_numpy(float)
    agv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)
    fv = df["funding"].to_numpy(float)

    sv, umb, vue = _vuelcos(fv, W_f)
    recluta = np.isfinite(vue) & (vue >= float(v_min))

    techo = h.rolling(N_R, min_periods=N_R).max().shift(1).to_numpy(float)
    piso = l.rolling(N_R, min_periods=N_R).min().shift(1).to_numpy(float)
    pos = ((c - l) / (h - l)).where(h > l, 0.5).to_numpy(float)
    vmv = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1).to_numpy(float)

    ult_i = -10 ** 9
    out = []
    for i in np.flatnonzero(recluta):
        i = int(i)
        if i - ult_i < ENFRIA:
            continue
        ci, ai, tc, ps = cv[i], av[i], techo[i], piso[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(tc) and np.isfinite(ps)):
            continue
        ancho = tc - ps
        if not (ancho > 0) or ancho < M_R * ai:     # rango ancho: no es compresión
            continue
        if not (np.isfinite(umb[i]) and umb[i] > 0):
            continue

        paga_largo = fv[i] > umb[i] and sv[i] > 0   # el reclutado está largo y paga AHORA
        paga_corto = fv[i] < -umb[i] and sv[i] < 0
        arriba = (hv[i] >= tc - E_B * ancho) and (ci <= tc) and (pos[i] <= 0.40)
        abajo = (lv[i] <= ps + E_B * ancho) and (ci >= ps) and (pos[i] >= 0.60)

        if arriba and paga_largo and not abajo:
            direc = -1
        elif abajo and paga_corto and not arriba:
            direc = 1
        else:
            continue

        q_cal = 0
        q_cal += 1 if (np.isfinite(vmv[i]) and vlv[i] >= vmv[i]) else 0   # hubo transferencia
        if direc < 0:
            q_cal += 1 if pos[i] <= 0.25 else 0
            q_cal += 1 if agv[i] <= 0.45 else 0
            q_cal += 1 if hv[i] > tc else 0                               # barrido de verdad
            ael = max(hv[i], tc)                    # el techo del rango o el extremo del pinchazo
            objetivo = ps + E_B * ancho
        else:
            q_cal += 1 if pos[i] >= 0.75 else 0
            q_cal += 1 if agv[i] >= 0.55 else 0
            q_cal += 1 if lv[i] < ps else 0
            ael = min(lv[i], ps)
            objetivo = tc - E_B * ancho
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        if direc < 0:
            sl = ael + colchon * ai                 # en reversión, más allá del barrido
            d1r = (sl - ci) / ci
            if d1r < MIN_1R:                        # el colchón se ensancha, nunca se achica
                d1r = MIN_1R
                sl = ci * (1.0 + d1r)
            if d1r > MAX_1R or (ci - objetivo) < F_MIN * d1r * ci:
                continue
        else:
            sl = ael - colchon * ai
            if not (sl > 0):
                continue
            d1r = (ci - sl) / ci
            if d1r < MIN_1R:
                d1r = MIN_1R
                sl = ci * (1.0 - d1r)
            if d1r > MAX_1R or (objetivo - ci) < F_MIN * d1r * ci:
                continue

        out.append(Senal(i, direc, sl=float(sl), tp=float(objetivo),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F091"))
        ult_i = i
    return out
