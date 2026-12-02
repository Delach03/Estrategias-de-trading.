# -*- coding: utf-8 -*-
"""F097 — Partir en dos la hoja de resultados del que provee liquidez: operar el impulso del lado que
SÍ se devuelve, cuando el otro lado no se devuelve (1h, RANGO, los dos lados).

LA CANTIDAD NUEVA: LA AUTOCOVARIANZA REPARTIDA POR EL SIGNO DEL IMPULSO ANTERIOR

F075_fade_fundido midió por primera vez el resultado del otro lado: `fade = Σ(−r_t·r_{t−1})/Σ(r_t²)`,
el P&L normalizado de fadear cada hora. Pasó C1, C2, C4, C5, C6 y C9 con PF 1,24 y le ganó al azar en
6 de 8 monedas; murió en C3 (SR por operación 0,080 contra 0,25) y en C8 (p = 0,06). Un número solo,
chico y positivo. El defecto que el MECANISMO ya predecía —no un ajuste encontrado mirando el
entrenamiento— es que `fade` suma dos negocios distintos en una sola cuenta:

    pago_arriba = Σ(−r_t·r_{t−1}) / Σ(r_{t−1}²)   contando solo las barras con r_{t−1} > 0
    pago_abajo  = Σ(−r_t·r_{t−1}) / Σ(r_{t−1}²)   contando solo las barras con r_{t−1} < 0
    asim        = pago_arriba − pago_abajo

Absorber una subida y absorber una caída son dos oficios: dejan inventario de signo opuesto, los
hace gente distinta y los paga el mercado por separado. El promedio de los dos es el número menos
informativo posible, porque un mercado con `fade = 0` puede ser (i) simétrico y aburrido —nada se
devuelve de ningún lado— o (ii) un mercado donde cada subida se devuelve completa y cada caída
sigue de largo, que es lo contrario de aburrido y tiene lado. F075 no podía distinguirlos y por eso
su ventaja quedó diluida: operaba el mismo gatillo en los dos casos.

LO QUE MIDE LA ASIMETRÍA: INVENTARIO DE UN SOLO LADO

`asim > 0` dice: en esta moneda, en las últimas W horas, pararse del lado vendedor de los impulsos
alcistas COBRÓ, y pararse del lado comprador de los impulsos bajistas NO. Esa es la huella de un
administrador de inventario de un solo lado —alguien con posición para reducir, no para rotar—:
tiene oferta repuesta arriba y no tiene nada abajo. Las dos mitades de la medición son necesarias y
ninguna sobra: el lado que paga identifica la oferta, y el lado que NO paga confirma que no hay un
proveedor simétrico, o sea que no es un mercado tranquilo con rebotes en las dos puntas (que es el
caso en que fadear cualquier cosa funciona y no hace falta esta hipótesis). `asim < 0` es el espejo
exacto, con la demanda repuesta abajo.

Esto es una pregunta sobre la DIRECCIÓN, no sobre la magnitud, y por eso no es F083_semivarianza:
esa partió por signo los retornos AL CUADRADO (Σr_t² según el signo de r_t), que es una medida de
tamaño sin dependencia serial; acá lo que se parte es el PRODUCTO CRUZADO de barras consecutivas,
que es lo único que dice si el movimiento se devuelve. Dos tramos con semivarianzas idénticas pueden
tener `asim` de signos opuestos, y al revés.

EL MECANISMO Y QUIÉN PIERDE

En régimen lateral el dinero se hace con el que confunde un empujón con una tendencia. Esta
hipótesis solo opera cuando el tramo declaró que sus empujones de un lado se devuelven y los del
otro no, y entonces vende el empujón alcista (o compra el bajista) en la barra en que ocurre.
Pierden dos:

1. **El que persigue el impulso.** Compra con `tbuy/vol` alto la hora que sube —y el chequeo de Q lo
   exige, porque su presencia es la condición de que haya alguien del otro lado ejecutando pasivo—.
   Lo que compró en este tramo se devuelve: está documentado en la mitad de arriba de la medición.
2. **El contrarian simétrico.** Fadea las dos puntas por igual porque mide su negocio con un solo
   número (eso es `fade`, eso es cualquier Bollinger). En un tramo asimétrico gana de un lado y lo
   devuelve del otro, y su resultado neto es el que publicó F075: positivo, chico, indistinguible
   del azar.

POR QUÉ NO SE ARBITRA: la autocorrelación de los retornos horarios es la estadística más vieja del
oficio y cualquiera la calcula; repartirla por el signo del impulso anterior y exigir que los dos
lados tengan masa de varianza suficiente ya no es una línea de planilla, y el resultado contradice
la intuición dominante («el mercado revierte» o «el mercado tiene momentum», un solo adjetivo para
las dos direcciones). Además lo que pide hacer —vender impulsos alcistas comprados con agresión, con
el stop encima del impulso— se siente exactamente como ponerse delante de un tren.

LA SALIDA: LA DEVOLUCIÓN, QUE ES UN PRECIO Y ES CORTA

La afirmación es «este impulso se devuelve», no «el mercado va a caer». El objetivo es por lo tanto
la BASE del impulso: el mínimo de las J barras de la pierna. Eso hace una operación de geometría
casi 1:1 (riesgo = la punta del impulso más el colchón; premio = la base), y ahí está el punto: la
rentabilidad tiene que venir del ACIERTO, no del payoff. Es deliberado y es la lección aritmética de
F075 y de las otras VENTAS de esta casa, que acertaron 30-45% con payoff 2 y no pudieron llegar al
Sharpe por operación de C3: con dos resultados posibles, el Sharpe por operación es
[p·w−(1−p)·l] / [√(p(1−p))·(w+l)], y un 34% de aciertos con payoff 2 da 0,04 mientras que un 58% con
payoff 1 da 0,16 y un 62% da 0,24. La única forma de acercarse a 0,25 es un objetivo modesto con
acierto alto, y la única manera honesta de pedir acierto alto es que la afirmación sea corta. Nadie
en esta casa probó esa geometría todavía. Vigencia 48 barras: un impulso que no se devolvió en dos
días no fue absorbido, y lo que había era tendencia.

LO QUE NO ES

- NO es F075 (de la que deriva): ahí la cantidad es un promedio único comparado con su percentil,
  la sección es VENTAS, el gatillo es romper el mínimo de k horas —el segundo movimiento, a favor
  del quiebre— y la salida es trailing sin objetivo. Acá la cantidad tiene lado, la sección es RANGO
  con los dos lados, el gatillo es el impulso mismo en contra, y la salida es un precio a 1R.
- NO es S3 (reversión Bollinger H1, negativa aun bruta) ni ninguna reversión por desvío: no se mide
  ninguna distancia a ninguna media, y un impulso lejos de la media no se opera si el tramo no
  declaró asimetría. Con `u = 0` esto ES una reversión simétrica de una hora y está muerta: primera
  línea de `refuta_si`.
- NO es F035_rebalanceo (razón entre volatilidades de dos horizontes: niveles, no dependencia
  serial) ni F088_franja (ancho de cierres contra ancho de extremos, simétrico y sin lado).
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F097_fade_partido",
    "seccion": "RANGO",
    "deriva_de": "F075_fade_fundido",
    "mecanismo": (
        "Cantidad nueva: la autocovarianza repartida por el SIGNO DEL IMPULSO ANTERIOR. F075 midio por "
        "primera vez el resultado del otro lado con fade = suma(-r_t x r_{t-1}) / suma(r_t^2), el P&L "
        "normalizado de fadear cada hora: paso C1, C2, C4, C5, C6 y C9 con PF 1,24 y le gano al azar en "
        "6 de 8 monedas, y murio en C3 (SR por operacion 0,080 contra 0,25) y en C8 (p = 0,06). Un "
        "numero solo, chico y positivo. El defecto que el MECANISMO ya predecia -no un ajuste "
        "encontrado mirando el entrenamiento- es que fade suma dos negocios distintos en una sola "
        "cuenta: pago_arriba = suma(-r_t x r_{t-1})/suma(r_{t-1}^2) contando solo las barras con "
        "r_{t-1} > 0, pago_abajo lo mismo con r_{t-1} < 0, y asim = pago_arriba - pago_abajo. Absorber "
        "una subida y absorber una caida son dos oficios: dejan inventario de signo opuesto, los hace "
        "gente distinta y los paga el mercado por separado. El promedio de los dos es el numero menos "
        "informativo posible, porque un mercado con fade = 0 puede ser simetrico y aburrido (nada se "
        "devuelve de ningun lado) o un mercado donde cada subida se devuelve completa y cada caida "
        "sigue de largo, que es lo contrario de aburrido y TIENE LADO. F075 no podia distinguirlos y "
        "operaba el mismo gatillo en los dos casos: por eso su ventaja quedo diluida. asim > 0 dice que "
        "en esta moneda, en las ultimas W horas, pararse del lado vendedor de los impulsos alcistas "
        "COBRO y pararse del lado comprador de los impulsos bajistas NO: es la huella de un "
        "administrador de inventario de un solo lado -alguien con posicion para reducir, no para "
        "rotar-, con oferta repuesta arriba y nada abajo. Las dos mitades son necesarias: el lado que "
        "paga identifica la oferta y el lado que NO paga confirma que no hay proveedor simetrico, o sea "
        "que no es un mercado tranquilo con rebotes en las dos puntas, que es el caso en que fadear "
        "cualquier cosa funciona y esta hipotesis no hace falta. asim < 0 es el espejo exacto. Es una "
        "pregunta sobre la DIRECCION y no sobre la magnitud, y por eso no es F083, que partio por signo "
        "los retornos AL CUADRADO (una medida de tamano sin dependencia serial): aca se parte el "
        "PRODUCTO CRUZADO de barras consecutivas, lo unico que dice si el movimiento se devuelve, y dos "
        "tramos con semivarianzas identicas pueden tener asim de signos opuestos. Mecanismo: en regimen "
        "lateral el dinero se hace con el que confunde un empujon con una tendencia; esta hipotesis "
        "opera solo cuando el tramo declaro que sus empujones de un lado se devuelven y los del otro no, "
        "y entonces vende el empujon alcista (o compra el bajista) en la barra en que ocurre. Pierden "
        "(1) el que persigue el impulso, que compra con tbuy/vol alto la hora que sube -y la Q lo exige, "
        "porque su presencia es la condicion de que haya alguien pasivo del otro lado ejecutando- y "
        "cuyo precio se devuelve, documentado en la mitad de arriba de la medicion; y (2) el contrarian "
        "simetrico, que fadea las dos puntas por igual porque mide su negocio con un solo numero (eso es "
        "fade, eso es cualquier Bollinger) y en un tramo asimetrico gana de un lado y lo devuelve del "
        "otro, con el resultado que publico F075: positivo, chico, indistinguible del azar. No se "
        "arbitra porque la autocorrelacion horaria es la estadistica mas vieja del oficio y cualquiera "
        "la calcula, pero repartirla por el signo del impulso anterior y exigir masa de varianza en los "
        "dos lados ya no es una linea de planilla, y el resultado contradice la intuicion dominante "
        "('el mercado revierte' o 'el mercado tiene momentum', un solo adjetivo para las dos "
        "direcciones); ademas lo que pide hacer -vender impulsos alcistas comprados con agresion, con "
        "el stop encima del impulso- se siente como ponerse delante de un tren. No es F075 (promedio "
        "unico contra su percentil, seccion VENTAS, gatillo de ruptura a favor y salida por trailing "
        "sin objetivo: aca la cantidad tiene lado, la seccion es RANGO con los dos lados, el gatillo es "
        "el impulso mismo en contra y la salida es un precio a 1R). No es S3 ni ninguna reversion por "
        "desvio: no se mide distancia a ninguna media y un impulso lejos de la media no se opera si el "
        "tramo no declaro asimetria. No es F035 (niveles de volatilidad en dos horizontes) ni F088."
    ),
    "regla": (
        "En 1h, seccion RANGO, los dos lados. Estado: con r = log(c/c[-1]) sobre las ultimas W = 168 "
        "barras se calculan pago_arriba = suma(-r_t x r_{t-1}) / suma(r_{t-1}^2) sobre las barras cuyo "
        "r_{t-1} > 0 y pago_abajo igual con r_{t-1} < 0, y asim = pago_arriba - pago_abajo. Se exige "
        "que cada lado tenga al menos el 25% de la varianza de la ventana (si un lado aporta cuatro "
        "barras, la asimetria es un artefacto y no hay senal). Si asim >= +u el tramo devuelve lo que "
        "sube y no lo que baja -> se opera CORTO; si asim <= -u, LARGO. Gatillo con la barra ya "
        "cerrada, que es el impulso mismo: para el corto, el cierre es el mas alto de las ultimas J = 6 "
        "barras y esta a >= 0,8 ATR por encima del minimo de esas 6 (hay una pierna, no una barra "
        "quieta); para el largo, el espejo. Enfriamiento 8 barras. Calidad Q por senal, cuatro "
        "chequeos: cierre en el 40% superior de su propio rango en cortos (60% inferior en largos), o "
        "sea se vende arriba del impulso y no despues de que giro; volumen >= su mediana de 20; "
        "tbuy/vol >= 0,55 en cortos y <= 0,45 en largos (la pierna la hizo agresion del lado "
        "equivocado: esa es la poblacion a la que se le devuelve el precio); y pierna >= 1,2 ATR "
        "(impulso grande = mejor precio para el pasivo). Con 3-4 de 4 colchon 1,0 ATR, con 2 1,25, con "
        "1 1,5, con 0 no se entra. SL = punta del impulso +- colchon x ATR, con la punta = maximo (o "
        "minimo) de las J barras: por fuera de la pierna, porque el motor para por TOQUE. Objetivo "
        "estructural: la BASE del impulso, el minimo (o maximo) de las mismas J barras -la afirmacion "
        "es que ESTE impulso se devuelve, no que el mercado va a caer-. Se rechaza si la base no paga "
        "f_min = 1,0 veces el riesgo, si 1R < 0,6% o si 1R > 4%. max_barras 48: un impulso que no se "
        "devolvio en dos dias no fue absorbido, lo que habia era tendencia. Variante con trailing."
    ),
    "prediccion": (
        "n entre 500 y 1.400 en entrenamiento LATERAL sumando las 8 monedas. Cuenta: 420 dias laterales "
        "x 8 = 3.360 dias-moneda x 24 = ~80.000 barras, todas utilizables porque la cantidad se calcula "
        "solo con cierres (no usa derivados: 4 anos completos, 8 monedas, sin NaN); el gatillo (cierre "
        "mas alto de 6 barras con pierna >= 0,8 ATR) ocurre en ~12% de las barras, el estado |asim| >= "
        "0,12 con el lado correcto esta activo ~25% del tiempo, y entre el enfriamiento, la Q y los "
        "filtros de 1R y f_min se descarta ~45%: ~0,016 senales por barra. En walk-forward 221 dias "
        "laterales x 8 = 1.768 dias-moneda -> n ~ 300-700, muy comodo sobre C1 (100). Reparto esperado "
        "entre lados: 40-60% de cortos; si un lado se lleva mas del 90% de la muestra, asim esta "
        "midiendo la deriva del mercado y no una asimetria de absorcion, y hay que mirarlo. GEOMETRIA "
        "DECLARADA, que es el punto de esta hipotesis: aciertos 55-62% con payoff ~1,05 R (R tipico "
        "0,8-1,8%, donde el 0,12% pesa 7-15% de R, el precio de pedir un objetivo corto), E > +0,20% "
        "neto por operacion, PF >= 1,25, SR/op >= 0,22. Duracion esperada 4-30 h. ~25-40 operaciones "
        "por moneda y ano lateral. Racha perdedora esperada ~ ln(800)/ln(1/0,42) ~ 8, y hasta ~13 "
        "porque las 8 monedas comparten el regimen. Exigencia sobre el ingrediente: el exceso sobre el "
        "nulo tiene que CRECER con u (0,18 mejor que 0,12), y el exceso de ESTA tiene que superar al de "
        "F075 (+0,22% por operacion) con menos varianza; si no, partir el numero no sirvio."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de u: con u = 0 esto es una reversion simetrica de una hora, "
        "que es S3 (Bollinger H1, negativa aun bruta) y el nulo de C8 por construccion. La mata que "
        "rinda igual usando el fade TOTAL de F075 en vez de la diferencia entre los dos lados: ahi "
        "partir el numero no agrega nada, la hipotesis se reduce a su madre y la idea de los dos "
        "oficios distintos es falsa. La mata que rinda igual usando SOLO pago_arriba (sin exigir que "
        "pago_abajo sea bajo): eso significaria que el lado que no se devuelve es decorativo y que no "
        "hace falta ningun inventario de un solo lado, solo reversion. La mata que el acierto quede "
        "debajo del 52%: con payoff 1,05 y 0,12% de costo eso es expectativa negativa, y como la "
        "geometria es deliberada no se arregla alargando el objetivo -seria otra hipotesis-. La mata "
        "que el signo se invierta -que convenga COMPRAR el impulso alcista cuando asim > 0-: querria "
        "decir que el lado que se devuelve es el que tiene continuacion y que la medicion esta leyendo "
        "el pasado de la serie al reves. La mata que no dependa de W (si 1 dia rinde igual que 7, no hay "
        "ningun administrador de inventario, hay ruido) ni de la exigencia de masa de varianza en los "
        "dos lados (si sacarla no cambia nada, lo que se cobra son asimetrias calculadas con cuatro "
        "barras). La mata que la mayoria salga por SL: el stop esta por fuera de la punta de la pierna, "
        "y si la pierna se extiende mas alla sistematicamente lo que habia era desplazamiento y no "
        "absorcion. Y racha perdedora muy por encima de 13 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 600,
    "variantes": [
        {"W": 168, "u": 0.12, "k_tr": 0.0},
        {"W": 168, "u": 0.18, "k_tr": 0.0},
        {"W": 336, "u": 0.12, "k_tr": 0.0},
        {"W": 168, "u": 0.12, "k_tr": 1.0},
    ],
}

J_IMP = 6         # la pierna: el impulso que se devuelve o no
G_MIN = 0.8       # tamaño mínimo de la pierna en ATR: sin pierna no hay nada que devolver
G_Q = 1.2         # pierna grande: mejor precio para el que ejecuta pasivo
MASA = 0.25       # fracción mínima de la varianza de la ventana en CADA lado
VENT_VOL = 20     # el volumen normal de la moneda
F_MIN = 1.0       # la base del impulso tiene que pagar el riesgo: geometría ~1:1, a propósito
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.040    # la devolución de una pierna de 6 horas no es un movimiento de semanas
ENFRIA = 8
MAX_B = 48        # 2 días: si no se devolvió, no fue absorción, fue tendencia


def _asimetria(cruz_a, var_a, cruz_b, var_b, i, W):
    """pago_arriba - pago_abajo en la barra i, con las barras i-W+1..i y ninguna posterior. Devuelve
    NaN si un lado no aporta al menos MASA de la varianza de la ventana: una asimetría calculada con
    cuatro barras de un lado es un artefacto. Se suma el tramo exacto y no un acumulado de toda la
    serie, para que el número con el calentamiento sea el mismo que con los seis años."""
    if i < W:
        return np.nan
    j = i - W + 1
    den_a, den_b = var_a[j:i + 1].sum(), var_b[j:i + 1].sum()
    total = den_a + den_b
    if not (total > 0) or den_a < MASA * total or den_b < MASA * total:
        return np.nan
    return cruz_a[j:i + 1].sum() / den_a - cruz_b[j:i + 1].sum() / den_b


def senales(df, W=168, u=0.12, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    W = int(W)

    # el producto cruzado de barras consecutivas y la varianza, separados por el signo del impulso
    # ANTERIOR: dos negocios distintos, dos cuentas distintas
    r = np.log(c / c.shift(1))
    rp = r.shift(1)
    cruz, var = -(r * rp), rp * rp
    sube, baja = rp > 0, rp < 0
    cruz_a = cruz.where(sube, 0.0).to_numpy(float)
    var_a = var.where(sube, 0.0).to_numpy(float)
    cruz_b = cruz.where(baja, 0.0).to_numpy(float)
    var_b = var.where(baja, 0.0).to_numpy(float)

    punta_alta = h.rolling(J_IMP, min_periods=J_IMP).max()
    punta_baja = l.rolling(J_IMP, min_periods=J_IMP).min()
    cierre_max = c.rolling(J_IMP, min_periods=J_IMP).max()
    cierre_min = c.rolling(J_IMP, min_periods=J_IMP).min()

    rango = h - l
    pos = ((c - l) / rango).where(rango > 0, 0.5)
    vmed = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)
    ag = (tbuy / vol).where(vol > 0, 0.5)

    cv, av = c.to_numpy(float), a.to_numpy(float)
    pav, pbv = punta_alta.to_numpy(float), punta_baja.to_numpy(float)
    cxv, cnv = cierre_max.to_numpy(float), cierre_min.to_numpy(float)
    posv, vlv, vmv, agv = (pos.to_numpy(float), vol.to_numpy(float),
                           vmed.to_numpy(float), ag.to_numpy(float))

    # la pierna, medida en ATR, en las dos direcciones
    vale = np.isfinite(av) & (av > 0)
    pierna_up = np.full(cv.size, np.nan)
    pierna_dn = np.full(cv.size, np.nan)
    np.divide(cv - pbv, av, out=pierna_up, where=vale)
    np.divide(pav - cv, av, out=pierna_dn, where=vale)
    gat_corto = (cv >= cxv) & (pierna_up >= G_MIN)      # el cierre más alto de la pierna
    gat_largo = (cv <= cnv) & (pierna_dn >= G_MIN)

    ult_i = -10 ** 9
    out = []
    for i in np.flatnonzero(gat_corto | gat_largo):
        i = int(i)
        if i - ult_i < ENFRIA:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and ci > 0 and np.isfinite(ai) and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue
        asim = _asimetria(cruz_a, var_a, cruz_b, var_b, i, W)   # el estado, donde hay gatillo
        if not np.isfinite(asim):
            continue
        if gat_corto[i] and asim >= float(u):
            direc = -1
        elif gat_largo[i] and asim <= -float(u):
            direc = 1
        else:
            continue

        q_cal = 1 if vlv[i] >= vmv[i] else 0                  # alguien transfirió en la pierna
        if direc < 0:
            q_cal += 1 if posv[i] >= 0.60 else 0              # se vende arriba, no después del giro
            q_cal += 1 if agv[i] >= 0.55 else 0               # la pierna la hizo compra agresiva
            q_cal += 1 if pierna_up[i] >= G_Q else 0
            objetivo, punta = pbv[i], pav[i]                  # la base y la punta de la pierna
        else:
            q_cal += 1 if posv[i] <= 0.40 else 0
            q_cal += 1 if agv[i] <= 0.45 else 0
            q_cal += 1 if pierna_dn[i] >= G_Q else 0
            objetivo, punta = pav[i], pbv[i]
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)
        if not (np.isfinite(objetivo) and np.isfinite(punta)):
            continue

        if direc < 0:
            sl = punta + colchon * ai        # por fuera de la pierna: el motor para por toque
            if not (sl > ci) or objetivo >= ci:
                continue
            d1r = (sl - ci) / ci
            if d1r < MIN_1R:                 # el colchón se ensancha, nunca se achica
                d1r = MIN_1R
                sl = ci * (1.0 + d1r)
            if d1r > MAX_1R or (ci - objetivo) < F_MIN * d1r * ci:
                continue
        else:
            sl = punta - colchon * ai
            if not (0 < sl < ci) or objetivo <= ci:
                continue
            d1r = (ci - sl) / ci
            if d1r < MIN_1R:
                d1r = MIN_1R
                sl = ci * (1.0 - d1r)
            if d1r > MAX_1R or (objetivo - ci) < F_MIN * d1r * ci:
                continue

        out.append(Senal(i, direc, sl=float(sl), tp=float(objetivo),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F097"))
        ult_i = i
    return out
