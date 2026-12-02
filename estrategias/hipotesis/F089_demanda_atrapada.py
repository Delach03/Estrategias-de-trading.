# -*- coding: utf-8 -*-
"""F089 — La multitud que compra la caída: vender el quiebre del piso corriente cuando el censo de
cuentas viene SUMANDO largos contra el precio (1h, VENTAS, solo cortos).

LA CANTIDAD NUEVA: LA CORRELACIÓN ENTRE EL FLUJO DE LA MULTITUD Y EL PRECIO

    rho = corr( Δlargos_cuentas , Δlog c )   sobre las últimas W barras

Diez hipótesis de esta casa usaron `largos_cuentas` y todas lo midieron de una de dos formas: como
NIVEL o percentil (F017, F044, F063, F067, F074) o como DELTA, la velocidad con que sube o baja
(F029–F033, y la candidata de la fuente de cascadas). Las dos preguntan CUÁNTO largo hay. Ninguna
preguntó la pregunta de segundo orden, que es la única que describe un comportamiento:

    ¿esta multitud, HOY, compra cuando el precio baja o cuando el precio sube?

Es una correlación, no una magnitud: es adimensional, está acotada en [−1, 1] y es comparable entre
monedas sin normalizar nada, que es justo el problema que tienen el nivel y el delta (cada moneda
tiene su escala y su sesgo de largos, y por eso las diez anteriores tuvieron que percentilarlo todo).

LOS DOS SIGNOS SON DOS POBLACIONES DISTINTAS, NO DOS INTENSIDADES

`rho > 0`: la multitud persigue. Compra arriba y vende abajo. Cuando el precio cae, ella CIERRA; su
flujo acompaña al precio y se autolimita, porque el que vende en la caída ya no tiene nada que
perder abajo. No deja inventario atrapado: lo liquida solo.

`rho < 0`: la multitud promedia a la baja. Cada tramo de caída la encuentra AGREGANDO: el censo de
cuentas en largo sube mientras el precio baja. Esto es el efecto disposición de Odean medido
directamente en el dato, no inferido: el que pierde no realiza, y además duplica. El resultado es un
inventario que crece exactamente donde pierde, con precio medio de entrada por encima del precio
actual y, en perpetuos, con un precio de liquidación DEBAJO del precio actual. Ese inventario no se
puede sostener con una decisión: su cierre es contable y automático.

EL MECANISMO: EL FLUJO FORZADO ES CONTINUACIÓN, Y SE OPERA ANTES, NO DESPUÉS

La fuente de cascadas de este laboratorio dice dos cosas que acá se toman en serio. La primera es
que el flujo obligado de una liquidación no es reversión sino CONTINUACIÓN: el que es liquidado
vende, y vende abajo. La segunda es que reaccionar a la cascada ya empezada llega tarde — el 87,8%
del flujo forzado pasa en 30 minutos y en barras de 1 h no se llega (eso mató a F001 y a F060, que
compraron el agotamiento). La consecuencia correcta no es «no se puede operar la cascada» sino que
hay que estar posicionado ANTES, y para eso no hace falta predecir la cascada: hace falta identificar
la CONFIGURACIÓN que la hace posible, que es un inventario grande, apalancado y bajo el agua.
`rho < 0` mide exactamente esa configuración, y la mide mientras se está construyendo.

EL GATILLO: EL PISO QUE MIRA CUALQUIERA, NO UN PIVOTE RARO

Con el estado encendido, la señal es el primer CIERRE por debajo del mínimo de las 12 barras ya
cerradas. Es a propósito el nivel más banal y más mirado que existe: el piso del medio día. No se
elige por sutileza, se elige porque es donde está la cola de órdenes de protección de la cohorte que
el `rho` acaba de describir, y porque ocurre seguido (la sección VENTAS tiene 42 días bajistas en
walk-forward y un gatillo raro no llega a C1 ni con el mejor mecanismo: F046 n=20, F056 n=3).

QUIÉN PIERDE, EXACTAMENTE

1. **El promediador apalancado.** No es una figura retórica: es la población que el `rho` negativo
   cuenta, cuenta por cuenta, en el dato de Binance. Su pérdida no es un error de pronóstico sino
   una restricción de margen, y por eso no puede elegir el momento ni el precio de su salida. Cuando
   el precio pierde el piso, su broker vende por él, a mercado, contra el mismo libro delgado.
2. **El que lee «muchas cuentas en largo» como piso.** Es la lectura contraria estándar y en esta
   casa ya se midió que no sirve sola (F017, F063, F067). Falla porque el nivel no distingue una
   multitud larga que viene ganando —que es un piso, porque está cómoda— de una que viene promediando
   hacia abajo, que es combustible. Esta hipótesis sostiene que la diferencia entre las dos es el
   signo de `rho` y que es la razón de los 0 R de esa familia.

POR QUÉ NO SE ARBITRA: el dato es público y gratis, pero el panel de cualquier exchange muestra el
NIVEL del ratio largo/corto en una aguja, y a lo sumo su serie. Para ver el comportamiento hay que
guardar dos series y cruzarlas, y el número resultante no se publica en ninguna parte. Además, la
corrección exige vender debajo de un soporte reciente mientras la mayoría de las cuentas está
comprando ahí, que es la operación con peor reputación del oficio.

LO QUE NO ES

- NO es F017 ni F063 ni F067: ésos son niveles y percentiles del censo; acá el nivel no se mira. Una
  moneda con 80% de cuentas largas y `rho > 0` no da señal nunca.
- NO es F029–F033 ni la candidata H1 de la fuente de cascadas, que miden la VELOCIDAD de acumulación
  (Δ contra su propio desvío). Una multitud puede acumular rapidísimo persiguiendo una subida: eso es
  Δ grande con `rho` positivo y es la configuración opuesta. El signo no está en el delta.
- NO es F001 ni F060: no se espera la cascada ni su agotamiento. Se entra con el inventario todavía
  vivo, en el primer quiebre, y la cascada —si viene— es el pago, no la señal.
- NO es S1 ni el Donchian: el quiebre de 12 barras por sí solo es lo que el nulo de C8 va a hacer. Si
  el resultado no depende de `rho`, esto es un Donchian corto en tendencia bajista y está muerto; es
  la primera línea de `refuta_si`.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F089_demanda_atrapada",
    "seccion": "VENTAS",
    "mecanismo": (
        "Cantidad nueva: rho = corr(Δlargos_cuentas, Δlog c) sobre las últimas W barras, una pregunta "
        "de segundo orden sobre el censo de cuentas. Las diez hipótesis de acá que usaron "
        "largos_cuentas lo midieron como NIVEL o percentil (F017, F044, F063, F067, F074) o como "
        "DELTA, su velocidad (F029-F033); las dos preguntan CUÁNTO largo hay. Ninguna preguntó si esa "
        "multitud compra cuando el precio baja o cuando sube, que es lo único que describe un "
        "comportamiento. Es una correlación: adimensional, acotada en [-1,1] y comparable entre "
        "monedas sin normalizar, que es el problema que tienen el nivel y el delta. Los dos signos son "
        "dos poblaciones, no dos intensidades. rho > 0 es la multitud que persigue: compra arriba y "
        "CIERRA en la caída, su flujo se autolimita y no deja inventario atrapado porque lo liquida "
        "sola. rho < 0 es la multitud que promedia a la baja: cada tramo de caída la encuentra "
        "agregando, el censo de cuentas largas sube mientras el precio cae. Es el efecto disposición "
        "de Odean medido directo en el dato y no inferido: el que pierde no realiza y además duplica. "
        "Deja un inventario que crece donde pierde, con precio medio de entrada por encima del precio "
        "actual y, en perpetuos, precio de liquidación DEBAJO; ese inventario no se cierra por una "
        "decisión sino por el margen. La fuente de cascadas de esta casa dice que el flujo forzado es "
        "CONTINUACIÓN y que reaccionar a la cascada en barras de 1h llega tarde (87,8% del flujo en 30 "
        "min: mató a F001 y F060, que compraron el agotamiento). La consecuencia no es que no se pueda "
        "operar, es que hay que estar posicionado ANTES, y para eso no hay que predecir la cascada "
        "sino identificar la CONFIGURACIÓN que la habilita: un inventario grande, apalancado y bajo el "
        "agua. rho < 0 mide esa configuración mientras se construye. Pierden (1) el promediador "
        "apalancado, que no es una figura retórica sino la población que rho cuenta cuenta por cuenta, "
        "y cuya pérdida es una restricción de margen y no un error de pronóstico, así que no elige ni "
        "el momento ni el precio de su salida: cuando se pierde el piso, su broker vende por él a "
        "mercado contra el mismo libro delgado; y (2) el que lee 'muchas cuentas en largo' como piso, "
        "la lectura contraria estándar que en esta casa ya dio 0 R sola (F017, F063, F067) porque el "
        "nivel no distingue una multitud larga que viene ganando -que sí es un piso, porque está "
        "cómoda- de una que viene promediando hacia abajo, que es combustible: la diferencia entre las "
        "dos es el signo de rho. No se arbitra porque el panel de cualquier exchange muestra el NIVEL "
        "del ratio largo/corto en una aguja y a lo sumo su serie; para ver el comportamiento hay que "
        "guardar dos series y cruzarlas, y ese número no se publica en ninguna parte. No es F017/F063/"
        "F067 (niveles: acá una moneda con 80% de cuentas largas y rho > 0 no da señal nunca), no es "
        "F029-F033 ni la candidata H1 de la fuente de cascadas (la VELOCIDAD de acumulación: una "
        "multitud puede acumular rapidísimo persiguiendo una subida, que es delta grande con rho "
        "positivo, la configuración opuesta; el signo no está en el delta) y no es F001 ni F060 "
        "(no se espera la cascada ni su agotamiento: se entra con el inventario vivo y la cascada, si "
        "viene, es el pago y no la señal)."
    ),
    "regla": (
        "En 1h, sección VENTAS, solo cortos. Estado: rho = corr(Δlargos_cuentas, Δlog c) de las "
        "últimas W barras tiene que ser NEGATIVA (el signo es el mecanismo, no se negocia) y estar "
        "además por debajo de su percentil q_rho de las últimas 720 barras de la propia moneda (lo más "
        "promediadora que estuvo esta multitud en 30 días). Sin dato de largos_cuentas no hay señal. "
        "Gatillo: el primer CIERRE por debajo del mínimo de las 12 barras ya cerradas -el piso del "
        "medio día, el nivel más mirado que existe, elegido por frecuencia y porque ahí está la cola "
        "de protecciones de la cohorte- - corto en la apertura siguiente; se re-arma con cada quiebre "
        "nuevo, con 6 barras de enfriamiento. Calidad Q por señal, cuatro chequeos: tbuy/vol de la "
        "barra <= 0,45 (el quiebre lo hizo venta que cruzó el spread, no retiro de compra); cierre en "
        "el tercio bajo de su propio rango; volumen >= su mediana de 20 (hubo transferencia); y "
        "desplazamiento del quiebre >= 0,5 ATR contra el cierre anterior (movimiento líquido: sin eso "
        "el ancla no sirve). Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; con 1, 1,5; con 0 no se "
        "entra. SL = AEL + colchón x ATR, con AEL = el último máximo de swing CONFIRMADO (pivote de 3 "
        "barras a cada lado, que existe recién en j+3) de las últimas 72 barras; si no hay pivote "
        "confirmado reciente por encima del precio, no hay entrada. Objetivo estructural: extensión "
        "f_ext del tramo quebrado, tp = piso - f_ext x (AEL - piso), que es la medida de la pierna que "
        "va del último techo al piso que se acaba de perder. Se rechaza si el objetivo no está a 1,0 "
        "veces el riesgo, si 1R < 0,6% (el stop se ensancha hasta ahí, nunca se achica) o si 1R > 7%. "
        "max_barras 240 (10 días) como interruptor de emergencia, no como duración: la posición vive "
        "lo que dure el desarme del inventario. Variante con trailing."
    ),
    "prediccion": (
        "n entre 350 y 900 en entrenamiento BAJISTA sumando las 8 monedas. Cuenta: 334 días bajistas "
        "x 8 = 2.672 días-moneda, de los que se pierden los anteriores a 2021-12 en las 7 monedas que "
        "no son BTC (los derivados no existen antes), así que quedan ~1.900 utilizables x 24 = ~45.000 "
        "barras; el estado promediador está activo ~30% del tiempo por construcción del percentil, un "
        "PRIMER cierre debajo del piso de 12 barras ocurre en ~10% de las barras de un régimen "
        "bajista y entre la Q, el enfriamiento y los filtros de 1R y objetivo se descarta la mitad - "
        "~0,36 señales por día-moneda. En walk-forward hay 42 días bajistas x 8 = 336 días-moneda, "
        "todos con dato - n ~ 120: ajustado, apenas sobre C1 (100), y es LA razón de que el gatillo "
        "sea el piso de 12 barras y no un pivote y de que q_rho arranque en 0,30 y no en 0,10; es el "
        "único riesgo estructural que esta hipótesis no puede resolver con mecanismo y si cae por eso, "
        "cae por la sección. E > +0,35% neto por operación con el azar de la sección ya descontado "
        "(vender al azar en bajista ya gana), PF >= 1,20, aciertos 40-46% con payoff ~1,7 R (R típico "
        "1,5-3,5%, donde el 0,12% pesa 3-8% de R), SR/op >= 0,25. ~60-100 operaciones por moneda y año "
        "bajista. Racha perdedora esperada ~ ln(600)/ln(1/0,57) ~ 11, y hasta ~20 porque las 8 "
        "monedas comparten el régimen y el censo se mueve junto. Exigencia sobre el ingrediente: el "
        "exceso sobre el nulo tiene que CRECER al endurecer q_rho (0,15 mejor que 0,30), aunque la "
        "variante dura tenga menos muestra, porque si el comportamiento de la multitud informa, "
        "informa más cuanto más "
        "promediadora está."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de q_rho ni del signo de rho: con el estado siempre "
        "encendido esto es vender el quiebre del mínimo de 12 barras en tendencia bajista, o sea un "
        "Donchian corto, que es casi literalmente el nulo de C8 y ya murió como S1. La mata que el "
        "signo se invierta -que convenga vender cuando rho es POSITIVO-: querría decir que lo que "
        "importa es la multitud que persigue y no la que promedia, y entonces el mecanismo es "
        "agotamiento de momentum y no inventario atrapado, que es otra hipótesis y hay que escribirla "
        "entera, no retocar el umbral. La mata que no dependa de W: si correlacionar 3 días rinde "
        "igual que correlacionar 10, no se está midiendo un comportamiento sino el ruido de la "
        "diferencia de dos series. La mata que las operaciones mueran por SL cerca de la entrada: el "
        "quiebre del piso con un inventario atrapado debajo no debería devolverse por encima del "
        "último techo confirmado, y si se devuelve, el inventario no estaba atrapado o la cohorte del "
        "censo no es la que mueve el precio (es el 60% minorista de Binance y puede ser demasiado "
        "chica: ése es el riesgo real del mecanismo). La mata que n no llegue a 100 en walk-forward, "
        "que sería un fracaso de muestra de la sección y no del mecanismo: el mismo rho existe en "
        "RANGO y en COMPRAS con el signo dado vuelta. Y racha perdedora muy por encima de 20 con R "
        "medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 900,
    "variantes": [
        {"W": 72, "q_rho": 0.30, "f_ext": 1.618, "k_tr": 0.0},
        {"W": 72, "q_rho": 0.15, "f_ext": 1.618, "k_tr": 0.0},
        {"W": 168, "q_rho": 0.30, "f_ext": 1.618, "k_tr": 0.0},
        {"W": 72, "q_rho": 0.30, "f_ext": 1.618, "k_tr": 1.5},
    ],
}

VENT_R = 720      # 30 días: lo normal de rho EN ESTA MONEDA
VENT_VOL = 20     # el volumen normal de la moneda
P_ROMP = 12       # el piso del medio día: el nivel que mira cualquiera
K_PIV = 3         # pivote confirmado recién en j+3
M_AEL = 72        # el ancla tiene que ser reciente: sin AEL no hay entrada
ENFRIA = 6
F_MIN = 1.0       # el objetivo tiene que pagar al menos el riesgo
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.070
MAX_B = 240       # 10 días: interruptor de emergencia, no una duración


def _corr_movil(x, y, W):
    """Correlación de Pearson de las últimas W barras, calculada solo con los pares donde las dos
    series tienen dato. Para la barra i entran las barras i-W+1..i: nada depende del futuro."""
    ok = np.isfinite(x) & np.isfinite(y)
    xs = pd.Series(np.where(ok, x, 0.0))
    ys = pd.Series(np.where(ok, y, 0.0))
    cnt = pd.Series(ok.astype(float)).rolling(W).sum().to_numpy(float)
    sx = xs.rolling(W).sum().to_numpy(float)
    sy = ys.rolling(W).sum().to_numpy(float)
    sxx = (xs * xs).rolling(W).sum().to_numpy(float)
    syy = (ys * ys).rolling(W).sum().to_numpy(float)
    sxy = (xs * ys).rolling(W).sum().to_numpy(float)
    n = np.where(np.isfinite(cnt) & (cnt > 0), cnt, 1.0)
    vx = sxx - sx * sx / n
    vy = syy - sy * sy / n
    cxy = sxy - sx * sy / n
    den = np.sqrt(np.where((vx > 0) & (vy > 0), vx * vy, 1.0))
    val = cxy / den
    hay = np.isfinite(cnt) & (cnt >= 0.6 * W) & (vx > 0) & (vy > 0) & np.isfinite(val)
    return np.where(hay, val, np.nan)


def _pivote_alto(hv, k):
    """Índice del último máximo de swing CONFIRMADO disponible en cada barra. El pivote en j se
    confirma al cerrar j+k, así que en la barra i solo se evalúa j = i-k: sin lookahead."""
    n = hv.size
    idx = np.full(n, -1, dtype=np.int64)
    ult = -1
    for i in range(n):
        j = i - k
        if j - k >= 0:
            seg = hv[j - k:j + k + 1]
            if np.isfinite(seg).all() and hv[j] >= seg.max():
                ult = j
        idx[i] = ult
    return idx


def senales(df, W=72, q_rho=0.20, f_ext=1.618, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    vlv, av = vol.to_numpy(float), a.to_numpy(float)
    agv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)
    lcv = df["largos_cuentas"].to_numpy(float)

    lp = np.log(np.where(cv > 0, cv, np.nan))
    r = np.concatenate(([np.nan], np.diff(lp)))
    dlc = np.concatenate(([np.nan], np.diff(lcv)))

    rho = _corr_movil(dlc, r, int(W))
    corte = (pd.Series(rho).rolling(VENT_R, min_periods=VENT_R // 2)
             .quantile(q_rho).to_numpy(float))
    # el signo es el mecanismo; el percentil solo elige los casos extremos de ESTA moneda
    estado = np.isfinite(rho) & np.isfinite(corte) & (rho < 0.0) & (rho <= corte)

    piso = l.rolling(P_ROMP).min().shift(1).to_numpy(float)
    debajo = np.isfinite(piso) & (cv < piso)
    rompe = np.zeros(cv.size, dtype=bool)
    rompe[1:] = debajo[1:] & ~debajo[:-1]          # primer cierre debajo del piso corriente

    pos = ((c - l) / (h - l)).where(h > l, 0.5).to_numpy(float)
    vmv = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1).to_numpy(float)
    idx_h = _pivote_alto(hv, K_PIV)

    ult_i = -10 ** 9
    out = []
    for i in np.flatnonzero(estado & rompe):
        i = int(i)
        if i < K_PIV + 2 or i - ult_i < ENFRIA:
            continue
        ci, ai, niv = cv[i], av[i], piso[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue

        j = int(idx_h[i])                          # ancla estructural confirmada
        if j < 0 or i - j > M_AEL:
            continue
        ael = hv[j]
        if not (np.isfinite(ael) and ael > ci and ael > niv):
            continue

        q_cal = 0
        q_cal += 1 if agv[i] <= 0.45 else 0                    # el quiebre lo hizo venta agresiva
        q_cal += 1 if pos[i] <= 0.33 else 0                    # y cerró abajo de su propio rango
        q_cal += 1 if (np.isfinite(vmv[i]) and vlv[i] >= vmv[i]) else 0   # hubo transferencia
        q_cal += 1 if (ci - cv[i - 1]) <= -0.5 * ai else 0     # movimiento líquido: el ancla sirve
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        sl = ael + colchon * ai
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:                           # el colchón se ensancha, nunca se achica
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue

        tp = niv - f_ext * (ael - niv)             # extensión de la pierna quebrada
        if not (tp > 0) or (ci - tp) < F_MIN * d1r * ci:
            continue

        out.append(Senal(i, -1, sl=float(sl), tp=float(tp),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F089"))
        ult_i = i
    return out
