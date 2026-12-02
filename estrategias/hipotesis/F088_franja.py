# -*- coding: utf-8 -*-
"""F088 — El rango con dueño: los cierres viven en una franja angosta y las mechas van lejos; se opera
el primer cierre que se escapa de la franja SIN volumen (1h, RANGO, los dos lados).

LA CANTIDAD NUEVA: EL ANCHO DE LOS CIERRES CONTRA EL ANCHO DE LOS EXTREMOS

Las 15 hipótesis de RANGO de esta casa definieron el rango con el máximo y el mínimo móviles (o con
el VWAP, o con el volumen por precio) y todas usaron UN solo ancho. Hay dos, y su cociente es una
cantidad que nadie calculó:

    forma = (máx(c) − mín(c))  /  (máx(h) − mín(l))        en las últimas W barras

El numerador es dónde el mercado ACORDÓ cerrar; el denominador, hasta dónde el precio LLEGÓ. El
cociente es adimensional, está acotado en (0, 1] y es comparable entre monedas sin normalizar nada,
porque es una forma y no una magnitud.

    forma ≈ 0,9: los cierres abarcan casi todo lo que el precio recorrió. Nadie devolvió nada. Es una
    caminata que pasa lateral, y sus bordes no son niveles: son el último lugar donde estuvo.
    forma baja: el precio fue mucho más lejos de lo que terminó aceptando, repetidas veces y en los
    dos sentidos. Cada excursión fue devuelta. Eso no lo hace el azar: lo hace un inventario.

EL MECANISMO: LA DIFERENCIA ENTRE UN RANGO Y UNA PAUSA

Un rango con `forma` baja es la huella de alguien que está proveyendo liquidez con tamaño en los dos
bordes y cobrando el spread entre medio. No es una inferencia sobre intenciones: es la única manera
de que el precio vaya repetidamente más allá de la franja de cierres y vuelva. Ese alguien tiene
inventario, y el inventario es un compromiso —no puede dejar de defender sin realizar la pérdida del
lado donde está cargado—. Mientras siga ahí, cada excursión vuelve.

Un rango con `forma` alta es otra cosa completamente: una pausa sin dueño, donde los bordes no están
defendidos por nadie y romperlos no cuesta nada. Para las 15 RANGO anteriores (7 de 15 contra el
azar, exceso mediano −0,071%) los dos casos eran el mismo rango, y operarlos con la misma regla es
promediar una ventaja con su contraria. Esta hipótesis sostiene que ésa es la razón del −0,071%, y la
cantidad que los separa es la que falta.

EL GATILLO: UN ESCAPE SIN VOLUMEN ES UN ESCAPE QUE NADIE PAGÓ

Con el estado encendido, la señal es el primer CIERRE fuera de la franja. No un pinchazo con cierre
adentro (eso ya es F053 y F085): un cierre afuera, que es el momento en que el dueño del rango está
contablemente mal y el manual de todo el mundo dice que hay ruptura.

La condición que decide de qué lado está la contraparte es el volumen: el dueño de un rango se rinde
cuando lo obligan, y para obligarlo hace falta cantidad. Un cierre fuera de la franja hecho con menos
volumen que el normal de la moneda no lo obligó nadie —es el precio deslizándose por falta de oferta
propia, no una transferencia de inventario—, y el dueño todavía está ahí con el mismo compromiso.
Con volumen, no hay señal: ahí es exactamente cuando hay que dejarlo pasar.

POR QUÉ RANGO Y LOS DOS LADOS: la forma del rango no tiene signo. El inventario que se defiende
arriba es el mismo que se defiende abajo —es un creador de mercado, no un alcista ni un bajista— y el
lado lo decide cuál borde se escapó.

QUIÉN PIERDE, EXACTAMENTE

1. **El que compra la ruptura de un rango que tenía dueño.** Lo que ve es correcto: el precio cerró
   por encima de todos los cierres de las últimas W horas. Lo que no ve es que lo hizo sin que nadie
   pagara por ello, así que no hay ninguna transferencia de inventario detrás; su stop queda debajo
   del borde, dentro de la zona de mechas que el dueño del rango ya recorrió varias veces.
2. **El sistema automático de rupturas.** Es la parte mecánica y la razón de que esto se repita: hay
   programas que compran cuando el precio supera el máximo de N horas, y no distinguen la ruptura que
   alguien tuvo que pagar de la que ocurrió porque nadie estaba mirando. El 0 R del Donchian de esta
   casa (S1) es el promedio de las dos.

POR QUÉ NO SE ARBITRA: el dato está a la vista —son los mismos cierres y las mismas mechas que todos
miran— pero la herramienta estándar no da el cociente: un indicador de rango entrega el máximo y el
mínimo, y nadie dibuja la franja de los CIERRES al lado. Y corregirlo exige vender rupturas, que es
la operación con la peor fama del oficio y la que ningún manual recomienda.

LO QUE NO ES

- NO es compresión (S6 muerta, «lo quieto sigue quieto»): se EXIGE que el ancho de los extremos sea
  grande (>= m_r ATR). Un rango quieto queda afuera por construcción. Lo angosto es la franja de
  cierres DENTRO de un rango ancho, que es la condición opuesta a la compresión.
- NO es F078_techo_habitado, que mide el TIEMPO de residencia en una mitad del rango. Acá no se mide
  tiempo: se miden dos anchos. Un rango puede tener la residencia perfectamente repartida y `forma`
  0,9, o pasarla toda arriba con `forma` 0,5.
- NO es F053 ni F085 ni la familia del barrido: no se pide que el precio pinche y vuelva DENTRO de la
  misma barra. Acá el cierre queda AFUERA —es el caso que esas hipótesis descartan— y lo que lo
  califica es la ausencia de volumen.
- NO es F071_area_valor (volumen por precio) ni F082_metronomo (dispersión del volumen): la cantidad
  central es puramente geométrica y el volumen entra solo en el gatillo.
- Si el resultado no depende de `forma`, esto es vender rupturas de rango sin volumen, y es la
  primera línea de `refuta_si`.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F088_franja",
    "seccion": "RANGO",
    "mecanismo": (
        "Cantidad nueva: el ancho de los CIERRES contra el ancho de los EXTREMOS. Las 15 hipótesis de "
        "RANGO de acá definieron el rango con el máximo y el mínimo móviles (o con el VWAP, o con el "
        "volumen por precio) y todas usaron UN solo ancho; hay dos, y su cociente no lo calculó nadie: "
        "forma = (máx(c) - mín(c)) / (máx(h) - mín(l)) en las últimas W barras. El numerador es dónde "
        "el mercado ACORDÓ cerrar y el denominador hasta dónde el precio LLEGÓ; el cociente es "
        "adimensional, está acotado en (0,1] y es comparable entre monedas sin normalizar nada porque "
        "es una forma y no una magnitud. Con forma ~0,9 los cierres abarcan casi todo lo recorrido: "
        "nadie devolvió nada, es una caminata que pasa lateral y sus bordes no son niveles sino el "
        "último lugar donde estuvo. Con forma baja el precio fue mucho más lejos de lo que terminó "
        "aceptando, repetidas veces y en los dos sentidos: cada excursión fue devuelta, y eso no lo "
        "hace el azar, lo hace un inventario. Mecanismo: un rango con forma baja es la huella de "
        "alguien proveyendo liquidez con tamaño en los dos bordes y cobrando el spread entre medio —no "
        "es una inferencia sobre intenciones, es la única manera de que el precio vaya repetidamente "
        "más allá de la franja de cierres y vuelva— y ese alguien tiene inventario, que es un "
        "compromiso: no puede dejar de defender sin realizar la pérdida del lado donde está cargado, "
        "así que mientras siga ahí cada excursión vuelve. Un rango con forma alta es otra cosa: una "
        "pausa sin dueño, con bordes que nadie defiende y que romper no cuesta nada. Para las 15 RANGO "
        "anteriores (7 de 15 contra el azar, exceso mediano -0,071%) los dos casos eran el mismo "
        "rango, y operarlos con la misma regla es promediar una ventaja con su contraria: esta "
        "hipótesis sostiene que ésa es la razón de ese -0,071% y que forma es la cantidad que los "
        "separa. Gatillo: con el estado encendido, el primer CIERRE fuera de la franja; no un pinchazo "
        "con cierre adentro (eso ya es F053 y F085) sino un cierre afuera, que es el momento en que el "
        "dueño del rango está contablemente mal y el manual de todo el mundo dice que hay ruptura. La "
        "condición que decide de qué lado está la contraparte es el volumen: el dueño de un rango se "
        "rinde cuando lo obligan y para obligarlo hace falta cantidad, así que un cierre fuera de la "
        "franja hecho con menos volumen que el normal de la moneda no lo obligó nadie —es el precio "
        "deslizándose por falta de oferta propia, no una transferencia de inventario— y el dueño sigue "
        "ahí con el mismo compromiso; con volumen no hay señal, ahí hay que dejarlo pasar. Los dos "
        "lados porque la forma del rango no tiene signo: el inventario que se defiende arriba es el "
        "mismo que se defiende abajo (es un creador de mercado, no un alcista ni un bajista) y el lado "
        "lo decide cuál borde se escapó. Pierden (1) el que compra la ruptura de un rango que tenía "
        "dueño: lo que ve es correcto, el precio cerró por encima de todos los cierres de las últimas "
        "W horas, pero lo hizo sin que nadie pagara por ello, así que no hay transferencia de "
        "inventario detrás y su stop queda debajo del borde, dentro de la zona de mechas que el dueño "
        "ya recorrió varias veces, y (2) el sistema automático de rupturas, que es la parte mecánica y "
        "la razón de que se repita: hay programas que compran cuando el precio supera el máximo de N "
        "horas y no distinguen la ruptura que alguien tuvo que pagar de la que ocurrió porque nadie "
        "estaba mirando —el 0 R del Donchian de esta casa (S1) es el promedio de las dos—. No se "
        "arbitra porque el dato está a la vista (los mismos cierres y las mismas mechas que todos "
        "miran) pero la herramienta estándar no da el cociente: un indicador de rango entrega el "
        "máximo y el mínimo y nadie dibuja la franja de los CIERRES al lado; y corregirlo exige vender "
        "rupturas, la operación con peor fama del oficio. No es compresión (S6 muerta, lo quieto sigue "
        "quieto): se EXIGE que el ancho de los extremos sea grande (>= m_r ATR), un rango quieto queda "
        "afuera por construcción, y lo angosto es la franja de cierres DENTRO de un rango ancho, que "
        "es la condición opuesta a la compresión. No es F078, que mide el TIEMPO de residencia en una "
        "mitad del rango: acá no se mide tiempo sino dos anchos, y un rango puede tener la residencia "
        "repartida con forma 0,9 o pasarla toda arriba con forma 0,5. No es F053 ni F085 ni la familia "
        "del barrido: no se pide que el precio pinche y vuelva DENTRO de la misma barra —acá el cierre "
        "queda AFUERA, que es el caso que esas hipótesis descartan— y lo que lo califica es la "
        "ausencia de volumen. No es F071 ni F082: la cantidad central es puramente geométrica."
    ),
    "regla": (
        "En 1h, sección RANGO, los dos lados, todo con barras cerradas. Franja de cierres de las W "
        "barras anteriores: alta = máximo de los cierres, baja = mínimo, centro = su promedio. Rango "
        "de extremos de las mismas W barras: techo = máximo de los máximos, piso = mínimo de los "
        "mínimos. forma = (alta - baja)/(techo - piso). Estado «rango con dueño»: forma <= su "
        "percentil q_f de las últimas 480 barras de la propia moneda Y forma <= 0,90 (tope absoluto: "
        "el cociente es adimensional, así que el tope tiene sentido sin normalizar; el percentil "
        "garantiza que el estado exista en cada moneda), Y techo - piso >= m_r x ATR —un rango ancho "
        "en extremos: si no lo es esto sería compresión, que ya se midió muerta—. Gatillo: el primer "
        "cierre fuera de la franja (c > alta → corto, c < baja → largo) hecho con volumen <= u_v x su "
        "mediana de 240 barras: nadie pagó por sacar al dueño del rango. Entrada en la apertura "
        "siguiente, enfriamiento de 6 barras. Calidad Q por señal, cuatro chequeos: el rango de la "
        "barra del escape <= 1,2 ATR (no es expansión; una vela grande es desplazamiento y "
        "desplazamiento es ruptura de verdad); el flujo taker no acompaña al escape (tbuy/vol <= 0,55 "
        "en el escape hacia arriba, >= 0,45 hacia abajo: subió por retiro de oferta y no por compra "
        "agresiva); el cierre quedó a menos de 0,5 ATR del borde de la franja (escape marginal, no una "
        "decisión); y el volumen medio de las W barras >= su mediana de 240 (el rango fue negociado: "
        "un rango sin volumen no tiene dueño, tiene desinterés). Con 3-4 de 4, colchón 1,0 ATR; con 2, "
        "1,25; con 1, 1,5; con 0 no se entra. SL = extremo de la barra del escape ∓ colchón x ATR, que "
        "queda justo más allá del rango de extremos que el dueño ya defendió: si el precio llega ahí, "
        "el inventario se transfirió y la tesis está refutada; el colchón va más allá de la mecha "
        "porque el motor para por toque. Objetivo estructural: el centro de la franja, el precio donde "
        "el dueño del rango vive (pedir el borde opuesto es pedir que deshaga el inventario dos "
        "veces); se rechaza la señal si no está a f_min veces el riesgo, que es lo que descarta las "
        "franjas demasiado angostas para pagar el stop. 1R se ensancha hasta 0,6% si queda más chico "
        "(nunca se achica) y se rechaza arriba de 6%. Vigencia 96 barras (4 días) como interruptor: un "
        "dueño que en cuatro días no devolvió el precio a su franja dejó de ser el dueño."
    ),
    "prediccion": (
        "n entre 300 y 700 en entrenamiento LATERAL sumando las 8 monedas: 420 días laterales x 8 = "
        "3.360 días-moneda x 24 h = 80.640 barras-moneda, por ~0,8% (15% de barras con un cierre fuera "
        "de la franja de W x 25% del percentil de forma x ~35% con volumen bajo y rango ancho), menos "
        "el enfriamiento de 6 barras —que recorta mucho, porque los escapes vienen en racimo— y los "
        "rechazos por geometría. No usa derivados: cuentan los cuatro años de entrenamiento y las ocho "
        "monedas sin un solo NaN. En walk-forward 221 x 8 = 1.768 días-moneda → n ~ 160-370, cómodo "
        "sobre C1 (100). E > +0,40% neto por operación, PF >= 1,30, aciertos 48-55% con payoff ~1,4 R "
        "(R típico 0,9-2,0%, donde el 0,12% pesa 6-13% de R), SR/op >= 0,25. Reparto de salidas: TP "
        "por encima del 45%, porque el objetivo es corto y está dentro de la zona que el precio ya "
        "recorrió varias veces. Duración esperada 4-30 h; ~10-18 operaciones por moneda y año lateral, "
        "repartidas parecido entre los dos lados. Racha perdedora esperada ~ ln(500)/ln(1/0,48) ~ 8, y "
        "hasta ~15 porque las ocho monedas comparten el régimen y rompen juntas. Exigencia sobre el "
        "ingrediente: el exceso sobre el nulo tiene que CRECER al bajar q_f (los rangos de cierres más "
        "angostos mejor que los medianos) y tiene que ser mayor que el de la misma regla sin el filtro "
        "de forma; y el reparto por lado tiene que ser parecido, porque el mecanismo no tiene signo."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de forma: con q_f alto esto es vender rupturas de rango sin "
        "volumen, que es S1 dado vuelta, y entonces la cantidad nueva es un adorno y el -0,071% de las "
        "15 RANGO no era un promedio de dos poblaciones. La mata que forma BAJA rinda peor que forma "
        "alta: querría decir que las mechas largas con cierres apretados no son un inventario "
        "defendiendo sino el preludio de un movimiento —el libro se vacía antes de romper— y entonces "
        "el mecanismo está dado vuelta; es la hipótesis contraria y hay que escribirla así, no retocar "
        "umbrales. La mata que no dependa de u_v: si el escape con volumen alto rinde igual, el "
        "volumen no mide ninguna transferencia de inventario y lo único que queda es revertir "
        "cualquier cierre fuera de la franja. La mata que el lado largo y el corto se separen mucho: "
        "la forma del rango no tiene signo, así que una asimetría fuerte dice que lo que se cobra es "
        "el sesgo de dirección del régimen. La mata que más del 45% de las operaciones muera en SL: "
        "ahí el primer cierre afuera es el momento en que el dueño se rinde —el riesgo central de esta "
        "hipótesis— y el gatillo es demasiado temprano; habría que esperar el regreso a la franja, que "
        "es otra hipótesis. La mata que convenga estirar la vigencia más allá de 96 barras: si rinde "
        "mejor aguantando semanas, no es un inventario defendiendo un rango, es reversión a la media de "
        "largo plazo. Y racha perdedora muy por encima de 15 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 700,
    "variantes": [
        {"W": 48, "q_f": 0.25, "m_r": 3.0, "u_v": 0.90, "f_min": 1.2, "k_tr": 0.0},
        {"W": 48, "q_f": 0.15, "m_r": 3.0, "u_v": 0.90, "f_min": 1.2, "k_tr": 0.0},
        {"W": 72, "q_f": 0.25, "m_r": 3.0, "u_v": 0.90, "f_min": 1.2, "k_tr": 0.0},
        {"W": 48, "q_f": 0.25, "m_r": 3.0, "u_v": 0.90, "f_min": 1.2, "k_tr": 1.5},
    ],
}

VENT_F = 480        # 20 días: cuál es la forma NORMAL del rango de ESTA moneda
VENT_V = 240        # 10 días: el volumen normal de la moneda
TOPE_F = 0.90       # por encima de esto los cierres abarcan todo lo recorrido: no hay dueño
EXP_MAX = 1.2       # barra del escape más grande que esto: desplazamiento, o sea ruptura de verdad
U_TB = 0.55         # el escape no lo acompañó flujo agresivo
BORDE_MAX = 0.5     # escape marginal: el cierre quedó pegado al borde de la franja
ENFRIA = 6          # entre señales: los escapes vienen en racimo
MIN_1R = 0.006      # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060      # más que esto no es el borde de una franja de cierres
MAX_B = 96          # 4 días: un dueño que no devolvió el precio a su franja dejó de ser el dueño


def senales(df, W=48, q_f=0.25, m_r=3.0, u_v=0.90, f_min=1.2, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # los dos anchos del mismo rango: dónde se acordó cerrar y hasta dónde llegó el precio
    alta = c.rolling(W, min_periods=W).max().shift(1)
    baja = c.rolling(W, min_periods=W).min().shift(1)
    techo = h.rolling(W, min_periods=W).max().shift(1)
    piso = l.rolling(W, min_periods=W).min().shift(1)
    extremos = techo - piso
    forma = ((alta - baja) / extremos).where(extremos > 0)

    corte_f = forma.rolling(VENT_F, min_periods=VENT_F // 3).quantile(q_f).shift(1)
    amplio = extremos >= m_r * a                   # rango ancho: no es compresión
    con_dueno = (forma <= corte_f) & (forma <= TOPE_F) & amplio

    vmed = vol.rolling(VENT_V, min_periods=VENT_V).median().shift(1)
    seco = vol <= u_v * vmed                       # nadie pagó por sacar al dueño del rango
    arriba = con_dueno & seco & (c > alta)
    abajo = con_dueno & seco & (c < baja)

    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    hv, lv, cv, av = (h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), a.to_numpy(float))
    altv, bajv = alta.to_numpy(float), baja.to_numpy(float)
    vlv, vmv, tbv = vol.to_numpy(float), vmed.to_numpy(float), ratio_tb.to_numpy(float)
    ar, ab = arriba.to_numpy(), abajo.to_numpy()
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(ar | ab):
        i = int(i)
        if i < VENT_V + W or i - ult_i < ENFRIA:
            continue
        d = -1 if ar[i] else 1
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue
        if not (np.isfinite(altv[i]) and np.isfinite(bajv[i])):
            continue

        centro = 0.5 * (altv[i] + bajv[i])         # el precio donde vive el dueño del rango
        borde = altv[i] if d < 0 else bajv[i]

        rango = hv[i] - lv[i]
        q_cal = 0
        q_cal += 1 if rango <= EXP_MAX * ai else 0                  # no es desplazamiento
        q_cal += 1 if (tbv[i] <= U_TB if d < 0 else tbv[i] >= 1.0 - U_TB) else 0
        q_cal += 1 if abs(ci - borde) <= BORDE_MAX * ai else 0      # escape marginal
        q_cal += 1 if np.nanmean(vlv[i - W + 1:i + 1]) >= vmv[i] else 0   # el rango fue negociado
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        ael = hv[i] if d < 0 else lv[i]            # el extremo del escape, más allá de la mecha
        sl = ael - d * colchon * ai
        if not np.isfinite(sl) or d * (ci - sl) <= 0:
            continue
        d1r = abs(sl - ci) / ci
        if d1r < MIN_1R:                           # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * MIN_1R)
        if d1r > MAX_1R:
            continue

        if d * (centro - ci) < f_min * d1r * ci:   # la franja es demasiado angosta para pagar el stop
            continue

        out.append(Senal(i, d, sl=float(sl), tp=float(centro),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F088"))
        ult_i = i
    return out
