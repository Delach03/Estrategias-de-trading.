# -*- coding: utf-8 -*-
"""F083 — La varianza tiene DOS LADOS: vender el rebote cuya volatilidad fue toda de subida
(1h, VENTAS, solo cortos).

LA CANTIDAD NUEVA: LA VARIANZA REALIZADA PARTIDA POR SIGNO

Sesenta y siete hipótesis de este laboratorio usaron ATR. El ATR es SIMÉTRICO por construcción: no
distingue un tramo que se movió 6% subiendo de uno que se movió 6% bajando, ni uno que alternó. Las
que midieron dirección la midieron en el precio (el tramo, el signo, la estructura de máximos) o en
el flujo (`tbuy`), nunca en la VARIANZA. Y la varianza realizada se parte sin ambigüedad:

    rs_pos = Σ r_t²  sobre las barras con r_t > 0        («good volatility»)
    rs_neg = Σ r_t²  sobre las barras con r_t < 0        («bad volatility»)
    sesgo  = rs_pos / (rs_pos + rs_neg)        en las últimas W barras

Dos tramos con el mismo ATR y el mismo recorrido total pueden tener `sesgo` 0,85 o 0,45. Son dos
mercados distintos y ninguna hipótesis de acá los separó.

EL MECANISMO: QUIÉN FABRICA LA VARIANZA DE SUBIDA EN UN PERPETUO

Un `sesgo` muy alto significa que casi todo el movimiento cuadrático del tramo lo produjeron barras
VERDES: subidas rápidas y bajadas chicas y ordenadas. Eso no es una subida cualquiera, es el perfil
de la compra apalancada tardía. El que abre un largo con apalancamiento en un perpetuo tiene que
cruzar el spread (no puede esperar: lo que compra es la exposición, no el precio) y entra en tramos
de pocos minutos; el que vende para salir lo hace de a poco mientras aguanta. La asimetría de la
varianza es la huella de esa asimetría de apuro.

La literatura lo mide como hecho estadístico: la varianza semirrealizada POSITIVA predice retornos
futuros NEGATIVOS en cripto (Zhang & Zhao, 2023, *Good Volatility, Bad Volatility, and the Cross
Section of Cryptocurrency Returns*, Finance Research Letters; corroborado por Lee & Wang, 2024,
*Variance Decomposition and Cryptocurrency Return Prediction*, SSRN 4721415; el mismo signo aparece
en acciones desde Harvey & Siddique, 2000). Acá el mecanismo se puede nombrar con precisión porque
el instrumento es un perpetuo: la cohorte que fabricó esa varianza quedó larga con apalancamiento,
paga alquiler cada ocho horas y tiene su liquidación debajo. No hace falta que se equivoque de
dirección para perder: le alcanza con que el precio no siga subiendo.

POR QUÉ EL RÉGIMEN BAJISTA Y NO OTRO

Un rebote dentro de una tendencia bajista es el lugar donde esta cohorte es más pura y más frágil: no
hay flujo estructural de compra detrás sosteniéndola, y arriba quedan vendedores atrapados de más
arriba esperando para salir «a la par». Es la misma población que F064 intentó separar con el interés
abierto (oi sube = apalancamiento nuevo) y que F075 intentó cobrar midiendo el rendimiento del lado
pasivo. Las dos tuvieron el signo correcto (F064 5/8 monedas, F075 6/8 y p_nulo 0,06) y ninguna llegó
al Sharpe por operación: la cohorte estaba bien identificada y la medición era gruesa. El sesgo de la
varianza es una medición más fina del MISMO hecho y no necesita el `oi` —así que cuenta los cuatro
años completos de entrenamiento y las ocho monedas sin un solo NaN, mientras F064 trabajó con dos—.

EL GATILLO: LA ESTRUCTURA CORTA ROTA, NO EL MÁXIMO

El estado («este rebote lo fabricó una compra apalancada») no es una orden de entrar: mientras el
flujo siga empujando, el precio puede seguir subiendo semanas. El gatillo es el primer cierre que
rompe el mínimo de las últimas J barras, o sea el primer momento en que la compra que venía
sosteniendo cada retroceso NO apareció. Es el segundo movimiento y no el primero: el rebote fue el
primero.

QUIÉN PIERDE, EXACTAMENTE

1. **El largo apalancado que fabricó la varianza de subida.** No es un inversor equivocado sobre el
   activo: es alguien que alquiló exposición en la parte alta de un rebote dentro de una tendencia
   bajista. Su salida no depende de que cambie de opinión —depende del margen y del alquiler— y
   ocurre junto con la de los demás, porque todos compraron el mismo tramo de precio.
2. **El que compra el retroceso leyendo «subida con volatilidad» como fuerza.** La volatilidad alta
   en el tramo es real; lo que no vio es que toda está de un lado, que es justamente lo que dice que
   la subida la pagó alguien con apuro y no la sostiene nadie.

POR QUÉ NO SE ARBITRA: los retornos por barra son el dato más público que existe, pero la varianza
semirrealizada no está en ningún panel. Lo que los paneles muestran es la volatilidad (una raíz de la
SUMA de los dos lados) y el signo del tramo; los dos números pueden ser idénticos en un rebote
fabricado y en uno genuino. Y el que quisiera arbitrarlo tendría que vender rebotes en los que el
precio todavía sube, que es lo más incómodo que hay.

LO QUE NO ES

- NO es S3 (reversión Bollinger, muerta): no se mide ninguna distancia a una media ni ninguna banda.
  Un rebote puede estar lejísimo de su media con sesgo 0,5 (no hay señal) o pegado a ella con sesgo
  0,9 (hay señal).
- NO es F075_fade_fundido, que mide Σ(−r_t·r_{t−1}), o sea la AUTOCOVARIANZA: cuánto viene rindiendo
  proveer liquidez. Eso es una propiedad del ORDEN de los retornos y es invariante a su signo; acá el
  orden no importa en absoluto y lo único que importa es el signo. Dos series con la misma
  autocovariancia pueden tener sesgos opuestos.
- NO es F064_cobertura_seca ni F051: no se usa `oi` ni `funding` ni ninguna fracción de largos. La
  cohorte se infiere de la FORMA de la varianza del precio, no de su registro en los derivados.
- NO es momentum ni contra-momentum del tramo: el tramo tiene que ser positivo para que haya algo que
  vender, pero el que decide es el sesgo. Si el resultado no depende de q_s, esto es vender rebotes
  en tendencia bajista —que es media biblioteca— y está en `refuta_si`.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F083_semivarianza",
    "seccion": "VENTAS",
    "mecanismo": (
        "Cantidad nueva: la varianza realizada PARTIDA POR SIGNO. Las 67 hipótesis de acá que usaron "
        "ATR usaron una medida simétrica por construcción: no distingue un tramo que se movió 6% "
        "subiendo de uno que se movió 6% bajando. La dirección se midió siempre en el precio (el "
        "tramo, el signo, la estructura de máximos) o en el flujo (tbuy), nunca en la varianza. Acá "
        "sesgo = rs_pos/(rs_pos+rs_neg) sobre las últimas W barras, con rs_pos = suma de r_t² en las "
        "barras verdes y rs_neg lo mismo en las rojas: dos tramos con el mismo ATR y el mismo "
        "recorrido pueden tener sesgo 0,85 o 0,45, y son dos mercados distintos. Mecanismo: un sesgo "
        "muy alto dice que casi todo el movimiento cuadrático lo produjeron subidas rápidas con "
        "bajadas chicas y ordenadas, que es el perfil de la compra apalancada tardía —el que abre un "
        "largo apalancado en un perpetuo tiene que cruzar el spread porque lo que compra es la "
        "exposición y no el precio, y entra en tramos de minutos; el que vende para salir lo hace de "
        "a poco mientras aguanta—. La literatura lo mide como hecho: la varianza semirrealizada "
        "positiva predice retornos futuros negativos en cripto (Zhang & Zhao 2023, Finance Research "
        "Letters; Lee & Wang 2024, SSRN 4721415; el mismo signo en acciones desde Harvey & Siddique "
        "2000). En un perpetuo el mecanismo se puede nombrar: la cohorte que fabricó esa varianza "
        "quedó larga con apalancamiento, paga alquiler cada ocho horas y tiene su liquidación debajo, "
        "así que no necesita equivocarse de dirección para perder: le alcanza con que el precio no "
        "siga subiendo. Va en VENTAS porque un rebote dentro de una tendencia bajista es donde esa "
        "cohorte es más pura y más frágil (no hay flujo estructural de compra detrás y arriba quedan "
        "vendedores atrapados esperando salir a la par). Es la misma población que F064 separó con el "
        "oi y que F075 cobró midiendo el rendimiento del lado pasivo: las dos tuvieron el signo "
        "correcto (5/8 y 6/8 monedas, p_nulo 0,06 la segunda) y ninguna llegó al Sharpe por "
        "operación, o sea cohorte bien identificada con medición gruesa. El sesgo de la varianza mide "
        "lo mismo más fino y no necesita derivados: cuatro años completos y ocho monedas sin un NaN, "
        "contra los dos años de F064. Gatillo: el estado no es una orden de entrar —mientras el flujo "
        "empuje el precio puede subir semanas— sino el primer cierre que rompe el mínimo de las "
        "últimas J barras, el primer momento en que la compra que venía sosteniendo cada retroceso NO "
        "apareció (segundo movimiento; el rebote fue el primero). Pierden (1) el largo apalancado que "
        "fabricó la varianza de subida, cuya salida no depende de que cambie de opinión sino del "
        "margen y del alquiler, y ocurre junto con la de los demás porque todos compraron el mismo "
        "tramo de precio, y (2) el que compra el retroceso leyendo «subida con volatilidad» como "
        "fuerza: la volatilidad es real, lo que no vio es que está toda de un lado. No se arbitra "
        "porque los retornos por barra son el dato más público que existe pero la varianza "
        "semirrealizada no está en ningún panel: los paneles muestran la volatilidad (la raíz de la "
        "SUMA de los dos lados) y el signo del tramo, y los dos números son idénticos en un rebote "
        "fabricado y en uno genuino. No es S3 (no hay bandas ni distancia a una media: un rebote "
        "puede estar lejísimo de su media con sesgo 0,5 y pegado a ella con sesgo 0,9). No es F075, "
        "que mide la AUTOCOVARIANZA Σ(−r_t·r_t−1), una propiedad del ORDEN de los retornos invariante "
        "a su signo: acá el orden no importa y solo importa el signo, y dos series con la misma "
        "autocovarianza pueden tener sesgos opuestos. No es F064 ni F051: no se usa oi, funding ni "
        "fracciones de largos; la cohorte se infiere de la FORMA de la varianza del precio."
    ),
    "regla": (
        "En 1h, sección VENTAS, solo cortos. r = variación porcentual del cierre. sesgo = suma de r² "
        "en las barras positivas sobre la suma de r² de todas, en las últimas W barras. Estado «este "
        "rebote lo fabricó una compra apalancada»: sesgo >= su percentil q_s de las últimas 480 "
        "barras de la propia moneda (nunca un umbral absoluto: cada moneda tiene su asimetría), Y el "
        "tramo de W barras es positivo, Y es un movimiento real contra el ruido propio de la moneda "
        "(c/c[-W] - 1 >= u_leg x (ATR/c) x raíz(W)) —si no hay rebote no hay nada que vender—. "
        "Gatillo: el primer cierre que rompe el mínimo de las J barras anteriores con el estado "
        "encendido; corto en la apertura siguiente, con enfriamiento de 8 barras. Calidad Q por "
        "señal, cuatro chequeos: el cierre quedó en el tercio inferior del rango de su barra; vol >= "
        "su mediana de 20 (el quiebre tuvo gente); tbuy/vol <= 0,45 (lo rompió venta agresiva, no "
        "ausencia de compra); y el volumen medio de la pierna del rebote <= su mediana de 20 (el "
        "rebote se hizo sin participación, como corresponde a un tramo empujado por apalancamiento y "
        "no por flujo). Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; con 1, 1,5; con 0 no se entra. "
        "SL = AEL + colchón x ATR, con AEL = máximo de las J barras del tramo roto ya cerradas: si lo "
        "supera, la compra volvió a aparecer y la tesis está mal. Objetivo estructural: el origen de "
        "la pierna (mínimo de las W barras), recortado a TP_MAX veces el riesgo para que sea "
        "alcanzable, y se rechaza la señal si no llega a f_min veces el riesgo. 1R se ensancha hasta "
        "0,6% si queda más chico (nunca se achica) y se rechaza arriba de 6%. Vigencia 240 barras (10 "
        "días) como interruptor: el alquiler que exprime a la cohorte se cobra tres veces por día."
    ),
    "prediccion": (
        "n entre 450 y 900 en entrenamiento BAJISTA sumando las 8 monedas: 334 días bajistas x 8 = "
        "2.672 días-moneda por ~0,22 señales por día-moneda (el estado está encendido ~20-25% del "
        "tiempo por construcción del percentil y el quiebre de la estructura corta con Q suficiente "
        "aparece aproximadamente una vez por día dentro de él). No usa derivados: cuentan los cuatro "
        "años y las ocho monedas sin NaN. En walk-forward hay 42 días bajistas x 8 = 336 días-moneda "
        "→ n ~ 75-110, en el límite de C1 (100), y por eso la regla tiene un solo filtro además del "
        "gatillo: cada condición extra en VENTAS es un riesgo directo de no llegar a la muestra. E > "
        "+0,40% neto por operación (contra +0,372% de F075 y +0,140% de F079, las dos del mismo "
        "régimen), PF >= 1,30, aciertos 42-48% con payoff ~1,7 R (R típico 1,2-2,5%, donde el 0,12% "
        "pesa 5-10% de R), SR/op >= 0,25. Duración esperada 15-50 h; ~10-18 operaciones por moneda y "
        "año bajista. Racha perdedora esperada ~ ln(600)/ln(1/0,55) ~ 11, y hasta ~18 porque las ocho "
        "monedas comparten el régimen y el mismo tipo de cohorte apalancada. Exigencia sobre el "
        "ingrediente: el exceso sobre el nulo tiene que CRECER al endurecer q_s (0,85 mejor que 0,65) "
        "y tiene que ser mayor que el de la misma regla midiendo el tramo o el ATR en lugar del "
        "sesgo; si no, partir la varianza no agrega nada."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de q_s: con q_s bajo esto es vender el quiebre de la "
        "estructura corta de un rebote en tendencia bajista, que es media biblioteca de esta casa "
        "(F047, F053, F075, F079) y no agrega nada. La mata que el sesgo ALTO rinda peor que el sesgo "
        "bajo: querría decir que la varianza de subida es información (compra real que sigue) y no "
        "apuro apalancado, y entonces el mecanismo está dado vuelta —es la hipótesis contraria y "
        "habría que escribirla así, no retocar umbrales—. La mata que el resultado no dependa de W: "
        "si 24 barras rinde igual que 72, no se está midiendo la varianza de un rebote sino el signo "
        "de las últimas velas. La mata que la mayoría de las operaciones muera en SL: el máximo de "
        "las J barras más el colchón debería contener mientras el rebote se deshace; si no contiene, "
        "el quiebre de la estructura corta llega demasiado temprano y el gatillo es el equivocado. La "
        "mata que n no llegue a 100 en walk-forward, que es fracaso de muestra de la sección y no del "
        "mecanismo (el mismo sesgo existe en RANGO, donde hay 221 días laterales). Y racha perdedora "
        "muy por encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 800,
    "variantes": [
        {"W": 48, "q_s": 0.75, "u_leg": 0.8, "J": 8, "f_min": 1.2, "k_tr": 0.0},
        {"W": 48, "q_s": 0.85, "u_leg": 0.8, "J": 8, "f_min": 1.2, "k_tr": 0.0},
        {"W": 72, "q_s": 0.75, "u_leg": 0.8, "J": 10, "f_min": 1.2, "k_tr": 0.0},
        {"W": 48, "q_s": 0.75, "u_leg": 0.8, "J": 8, "f_min": 1.2, "k_tr": 1.5},
    ],
}

VENT_S = 480      # 20 días: la asimetría NORMAL de la varianza DE ESTA MONEDA
VENT_VOL = 20     # el volumen normal de la moneda
ENFRIA = 8        # entre señales
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060    # más que esto no es el quiebre de un rebote: es el movimiento entero
TP_MAX = 3.0      # el origen de la pierna, recortado para que el objetivo sea alcanzable
MAX_B = 240       # 10 días: interruptor, no una duración


def senales(df, W=48, q_s=0.75, u_leg=0.8, J=8, f_min=1.2, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # la varianza realizada, partida por el signo del retorno de cada barra
    r = c.pct_change()
    rs_pos = (r.clip(lower=0.0) ** 2).rolling(W, min_periods=W - 4).sum()
    rs_neg = (r.clip(upper=0.0) ** 2).rolling(W, min_periods=W - 4).sum()
    total = rs_pos + rs_neg
    sesgo = (rs_pos / total).where(total > 0)
    corte = sesgo.rolling(VENT_S, min_periods=VENT_S // 3).quantile(q_s).shift(1)

    tramo = c / c.shift(W) - 1.0
    pierna_real = tramo >= u_leg * (a / c) * np.sqrt(float(W))
    fabricado = (sesgo >= corte) & (tramo > 0) & pierna_real

    # el primer cierre que rompe el mínimo de las J barras anteriores: la compra no apareció
    piso_corto = l.rolling(J, min_periods=J).min().shift(1)
    gatillo = (fabricado & (c < piso_corto)).to_numpy()

    vmed = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    hv, lv, cv, av = (h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), a.to_numpy(float))
    vlv, vmv, tbv = vol.to_numpy(float), vmed.to_numpy(float), ratio_tb.to_numpy(float)
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(gatillo):
        i = int(i)
        if i < W + VENT_VOL or i - ult_i < ENFRIA:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        origen = lv[i - W + 1:i + 1].min()        # el precio desde el que arrancó el rebote
        if not np.isfinite(origen) or origen >= ci:
            continue

        rango = hv[i] - lv[i]
        pierna_vol = vlv[i - W + 1:i + 1]
        q_cal = 0
        q_cal += 1 if rango > 0 and (ci - lv[i]) <= 0.33 * rango else 0   # cerró en el tercio bajo
        q_cal += 1 if vlv[i] >= vmv[i] else 0                             # el quiebre tuvo gente
        q_cal += 1 if tbv[i] <= 0.45 else 0                               # lo rompió venta agresiva
        q_cal += 1 if np.nanmean(pierna_vol) <= vmv[i] else 0             # el rebote no tuvo flujo
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        ael = hv[i - J:i + 1].max()               # si lo supera, la compra volvió a aparecer
        sl = ael + colchon * ai
        if not np.isfinite(sl) or sl <= ci:
            continue
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:                          # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue

        dtp = min((ci - origen) / ci, TP_MAX * d1r)
        if dtp < f_min * d1r:                     # el viaje no paga el riesgo
            continue

        out.append(Senal(i, -1, sl=float(sl), tp=float(ci * (1.0 - dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F083"))
        ult_i = i
    return out
