# -*- coding: utf-8 -*-
"""F092 — El mapa de APALANCAMIENTO por precio: dónde se abrieron los contratos, quién los abrió, y
devolverle el precio a esa banda cuando su cohorte sale a la par (1h, RANGO, los dos lados).

LA CANTIDAD NUEVA: EL INTERÉS ABIERTO REPARTIDO POR PRECIO

    banda* = la banda de precio (1 de K del tramo de W barras) que acumuló la mayor parte del
             CRECIMIENTO del interés abierto; su dueño lo dice la agresión taker de esas mismas barras

Diecinueve hipótesis de esta casa usaron `oi`. Todas lo midieron en el TIEMPO: el delta de la barra,
su percentil, su racha, su rotación contra el volumen, su stock, el precio medio de la cohorte
entera (F077). Ninguna lo repartió por PRECIO, y el dato lo permite porque cada barra trae a la vez
su precio y sus contratos nuevos. F071_area_valor repartió el VOLUMEN por precio y F081_mapa_agresion
repartió la AGRESIÓN; esto reparte el APALANCAMIENTO, que es la única de las tres cantidades que
sobrevive a la barra: el volumen es un flujo que ya pasó, la agresión es una propiedad de ese flujo,
y el interés abierto es un STOCK que sigue ahí mañana, con nombre, margen y precio de entrada.

Un mapa de volumen dice dónde se negoció. Un mapa de apalancamiento dice dónde VIVE alguien.

EL MECANISMO: LA SALIDA A LA PAR

El efecto disposición (Odean 1998, y las dos fuentes conductuales que dejó el operador) dice que el
que está perdiendo no vende: espera. Y espera un precio en particular, el único que conoce y que no
le exige admitir nada: el de su entrada. Esa espera no es una opinión sobre el mercado, es una
promesa que se hizo a sí mismo, y cuando el precio vuelve ahí la cumple.

Para operar eso hacen falta dos cosas que hasta ahora nadie tuvo juntas acá:

1. SABER DÓNDE ENTRÓ. El precio de entrada de una cohorte no se publica, pero el crecimiento del
   interés abierto sí, barra por barra: los contratos que se abrieron mientras el precio estaba en
   una banda se abrieron A ESE PRECIO. Si en las W barras del tramo el 30% o 40% de los contratos
   nuevos apareció en una sola banda de las K, hay una cohorte concentrada con un precio común.
2. SABER DE QUÉ LADO ESTÁ. Cada contrato tiene un largo y un corto, así que el `oi` solo no dice el
   lado. Lo dice quién cruzó el spread para abrirlo: el que paga el spread es el direccional
   apurado, y el que se lo cobra es el que provee liquidez y después se cubre. Si en las barras de la
   banda la fracción taker compradora estuvo por arriba de 0,5, los contratos nuevos de esa banda los
   abrió un COMPRADOR; si estuvo por debajo, un VENDEDOR.

Con las dos cosas, la señal es geométrica y no necesita ninguna predicción sobre el precio: la banda
cargada de largos queda ARRIBA del precio después de una caída, y cuando el precio vuelve a subir
hasta ella aparece la oferta de los que vuelven a estar a la par. La banda cargada de cortos queda
ABAJO después de una subida, y cuando el precio baja hasta ella aparece la demanda de los cortos que
vuelven a estar a la par. El lado lo decide el dato —de qué lado estaba el agresor y de qué lado
quedó el precio—, nunca la etiqueta de la sección.

QUIÉN PIERDE, EXACTAMENTE

1. **El atrapado que sale a la par y cree que eso es gratis.** No es gratis: estuvo semanas
   financiando la posición y sale justo donde su oferta se junta con la de todos los que entraron en
   la misma banda, porque todos tienen el mismo precio de referencia. Su orden no compite con el
   mercado: compite con sus pares. Es la contraparte de esta hipótesis y no es una inferencia de
   velas: está en el stock de contratos.
2. **El que compra el retest leyendo el mapa de volumen.** La banda de alto volumen y la banda de
   alto apalancamiento se parecen y se confunden; la primera se lee como «soporte/resistencia con
   interés» y la segunda es un depósito de inventario que tiene que salir. Compra ahí esperando que
   el nivel aguante y le vende la cohorte entera.

POR QUÉ NO SE ARBITRA: el `oi` se publica como una curva en el tiempo y todos los paneles lo muestran
así (sube, baja, hizo máximo). Para repartirlo por precio hay que guardar las dos series juntas y
recomponer el tramo, y para saber el lado hay que cruzarlo con la agresión taker de las MISMAS barras
—un tercer dato—. Y después hay que vender un rebote que todavía sube, o comprar una caída que
todavía baja, que es lo que el que tiene la posición en esa banda no puede hacer por definición.

LO QUE NO ES

- NO es F077_coste_cohorte: ahí el `oi` construye UN precio promedio de toda la cohorte abierta, un
  número por barra. Acá no hay promedio: hay una distribución y se usa su MODA, que es otra cosa —un
  promedio entre dos depósitos separados cae en el medio, donde no vive nadie.
- NO es F071_area_valor (volumen por precio) ni F081_mapa_agresion (agresión por precio): el volumen
  y la agresión son flujos de una barra que ya terminó; el interés abierto es el stock que quedó. Las
  tres se calculan parecido y afirman cosas distintas.
- NO es F009/F007/F064 (delta de `oi` contra el precio en el tiempo): ahí el `oi` es un flujo
  contemporáneo. Acá importa DÓNDE se abrió, hace al menos un día, y el gatillo es que el precio
  vuelva ahí. Un mismo delta de `oi` puede dar banda arriba o banda abajo y señales opuestas.
- NO es compresión ni ruptura: se exige que el precio se haya ALEJADO al menos 1 ATR de la banda y
  haya vuelto. Si el resultado no depende de la concentración de la banda (q_c), esto es fadear
  retests, que es lo que hicieron 16 hipótesis de RANGO con exceso mediano -0,071%: primera línea de
  `refuta_si`.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F092_banda_cautiva",
    "seccion": "RANGO",
    "mecanismo": (
        "Cantidad nueva: el CRECIMIENTO del interés abierto repartido por PRECIO. Las 19 hipótesis de "
        "acá que usaron oi lo midieron en el tiempo (delta de la barra, percentil, racha, rotación "
        "contra volumen, stock, y en F077 el precio medio de toda la cohorte); ninguna lo repartió por "
        "precio, y el dato lo permite porque cada barra trae juntos su precio y sus contratos nuevos. "
        "Se divide el tramo de W barras en K bandas, se acumula en cada una el oi que ENTRÓ mientras "
        "el precio estaba ahí, y se toma la banda modal. F071 repartió el volumen por precio y F081 la "
        "agresión; el apalancamiento es la única de las tres cantidades que sobrevive a la barra: el "
        "volumen es un flujo que ya pasó, la agresión una propiedad de ese flujo, y el oi es un STOCK "
        "que mañana sigue ahí, con margen y precio de entrada. Un mapa de volumen dice dónde se "
        "negoció; un mapa de apalancamiento dice dónde VIVE alguien. El mecanismo es la salida a la "
        "par: el efecto disposición (Odean 1998, dos de las fuentes del operador) dice que el que "
        "pierde no vende, espera, y espera el único precio que no le exige admitir nada, el de su "
        "entrada; eso no es una opinión sino una promesa, y cuando el precio vuelve ahí la cumple. "
        "Para operarlo hacen falta dos cosas que nunca estuvieron juntas acá: (1) saber dónde entró, "
        "que lo da la concentración del oi nuevo en una banda (si el 30-40% de los contratos nuevos "
        "del tramo apareció en una sola banda de K, hay una cohorte con precio común), y (2) saber de "
        "qué lado está, que el oi solo no dice porque cada contrato tiene un largo y un corto: lo dice "
        "quién cruzó el spread para abrirlo, porque el que paga el spread es el direccional apurado y "
        "el que lo cobra provee liquidez y se cubre. Fracción taker compradora > 0,5 en las barras de "
        "la banda: los abrió un comprador; < 0,5: un vendedor. Con las dos cosas la señal es "
        "geométrica y no predice nada: la banda cargada de largos queda ARRIBA del precio después de "
        "una caída y cuando el precio vuelve aparece la oferta de los que están otra vez a la par; la "
        "banda cargada de cortos queda ABAJO después de una subida y ahí aparece la demanda. El lado "
        "lo decide el dato (de qué lado estaba el agresor, de qué lado quedó el precio), no la "
        "etiqueta. Pierden (1) el atrapado que sale a la par creyendo que es gratis: financió la "
        "posición durante semanas y sale justo donde su oferta se junta con la de todos los que "
        "entraron en la misma banda, porque comparten el precio de referencia -no compite con el "
        "mercado, compite con sus pares-, y es una contraparte leída en el stock de contratos y no en "
        "las velas; y (2) el que compra el retest leyendo el mapa de VOLUMEN, que se parece al de "
        "apalancamiento y se confunde: el primero se lee como 'nivel con interés' y el segundo es un "
        "depósito de inventario que tiene que salir. No se arbitra porque el oi se publica y se mira "
        "como curva en el tiempo; repartirlo por precio exige guardar las dos series juntas y "
        "recomponer el tramo, saber el lado exige cruzarlo con la agresión de las MISMAS barras, y "
        "después hay que vender un rebote que todavía sube o comprar una caída que todavía baja, que "
        "es justo lo que el que vive en esa banda no puede hacer. No es F077 (ahí el oi da UN precio "
        "promedio de toda la cohorte; acá se usa la MODA de una distribución, y un promedio entre dos "
        "depósitos cae en el medio, donde no vive nadie), no es F071 ni F081 (flujos de una barra "
        "terminada contra un stock que quedó) y no es F009/F007/F064 (delta de oi contra el precio en "
        "el tiempo: acá importa DÓNDE se abrió hace al menos un día y que el precio vuelva ahí; un "
        "mismo delta puede dar banda arriba o abajo y señales opuestas)."
    ),
    "regla": (
        "En 1h, sección RANGO, los dos lados. Para la barra i se toma el tramo de las últimas W barras "
        "(240 = 10 días), se define con su máximo y su mínimo, se parte en K = 6 bandas iguales y cada "
        "barra aporta a la banda de su precio típico (h+l+c)/3 su CRECIMIENTO de oi (solo los deltas "
        "positivos: los contratos que entraron). banda* = la de mayor acumulado; se exige que tenga al "
        "menos la fracción q_c del total (0,22 contra 1/6 = 0,167 del reparto uniforme) y que el 80% de "
        "las barras del tramo tengan dato de oi; sin dato no hay señal. También se exige que el tramo "
        "haya sido de apalancamiento activo: su crecimiento total >= la mediana de los últimos 20 días "
        "de ESTA moneda. Dueño de la banda: agresión = suma de tbuy / suma de vol de las barras de la "
        "banda; >= 0,53 la armaron compradores, <= 0,47 vendedores, en el medio no hay señal. Edad: el "
        "centro de masa del oi de la banda tiene que estar al menos 24 barras atrás (la cohorte tiene "
        "que haber tenido tiempo de quedar atrapada). Gatillo, con la barra cerrada: la barra TOCA la "
        "banda (su rango se cruza con ella) viniendo de afuera - para el corto, el mínimo desde que se "
        "formó la cohorte estuvo >= 1 ATR por debajo del piso de la banda (los largos de la banda "
        "están bajo el agua), el cierre queda dentro o debajo de la banda y en el 45% bajo de su propio "
        "rango; simétrico y al revés para el largo. Enfriamiento 12 barras. Calidad Q por señal, "
        "cuatro chequeos (en el corto): cierre en el tercio bajo de su rango; tbuy/vol <= 0,48 (la "
        "salida se ejecuta contra la oferta); volumen >= su mediana de 20 (hay transferencia de "
        "verdad); y que el máximo de la barra no haya superado el techo de la banda en más de 0,25 ATR "
        "(la banda contuvo). Con 3-4 de 4 colchón 1,0 ATR, con 2 1,25, con 1 1,5, con 0 no se entra. "
        "SL = máximo(extremo de la barra, techo de la banda) + colchón x ATR en el corto: más allá de "
        "la banda, porque el motor para por TOQUE y el borde del depósito es lo que invalida la tesis. "
        "Objetivo estructural: el extremo desde el que el precio volvió (el mínimo del tramo desde que "
        "se formó la cohorte en el corto), que es el origen del movimiento que la puso a la par. Se "
        "rechaza si el objetivo no paga f_min = 1,2 veces el riesgo, si 1R < 0,6% (el stop se ensancha "
        "hasta ahí, nunca se achica) o si 1R > 5%. max_barras 240 como interruptor de emergencia."
    ),
    "prediccion": (
        "n entre 220 y 600 en entrenamiento LATERAL sumando las 8 monedas. Cuenta: 420 días laterales "
        "x 8 = 3.360 días-moneda, de los que se caen los anteriores a 2021-12 en las 7 monedas que no "
        "son BTC (no hay oi) y quedan ~2.100 x 24 = ~50.000 barras; el tramo tiene apalancamiento "
        "activo y banda concentrada en ~35% de las barras, el toque de la banda viniendo de >= 1 ATR "
        "afuera pasa en ~4%, el dueño queda identificado en ~60% de los casos y entre Q, enfriamiento "
        "y los filtros de 1R y objetivo se descarta ~40%; con una sola posición por moneda y duración "
        "media de 20-50 h quedan ~0,15 señales por día-moneda. En walk-forward 221 días laterales x 8 "
        "= 1.768 días-moneda, todos con dato, n ~ 250: cómodo sobre C1 (100), y por eso esto va en "
        "RANGO y no en VENTAS. E > +0,35% neto por operación, PF >= 1,20, aciertos 44-52% con payoff "
        "~1,4 R (R típico 1,0-2,0%, donde el 0,12% pesa 6-12% de R), SR/op >= 0,25. ~12-20 operaciones "
        "por moneda y año lateral, repartidas entre los dos lados con mayoría de cortos (el "
        "apalancamiento nuevo de cripto lo abren compradores más seguido que vendedores); si saliera "
        "más del 85% de un solo lado, el mapa estaría midiendo el sesgo taker estructural y no una "
        "cohorte, y habría que mirarlo. Racha perdedora esperada ~ ln(350)/ln(1/0,53) ~ 9, y hasta ~15 "
        "porque las 8 monedas comparten régimen y el apalancamiento se arma en todas a la vez. "
        "Exigencia sobre el ingrediente: el exceso sobre el nulo tiene que CRECER con q_c (0,30 mejor "
        "que 0,22), porque si el depósito informa, informa más cuanto más concentrado está."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de q_c: con q_c = 0 la banda modal es casi cualquier banda y "
        "esto queda en fadear retests, que es lo que hicieron 16 hipótesis de RANGO de esta casa con "
        "exceso mediano -0,071%; si rinde igual, el reparto del oi por precio no agrega nada. La mata "
        "que no dependa del dueño: si vender la banda rinde lo mismo cuando la armaron VENDEDORES (o "
        "sea cuando los atrapados son los cortos y deberían comprar), entonces la agresión no "
        "identifica el lado y la mitad del mecanismo es falsa. La mata que no dependa de la edad: si "
        "con cohortes de 2 horas rinde igual que con cohortes de días, no hay nadie esperando la par y "
        "lo que se está operando es un retest cualquiera. La mata que el signo se invierta -que "
        "convenga COMPRAR la banda de largos cuando el precio vuelve-: querría decir que el depósito "
        "es demanda latente que defiende su nivel y no oferta que escapa, que es la lectura de "
        "soporte, y entonces el mapa hay que leerlo al revés (sería un hallazgo y es otra hipótesis). "
        "La mata que la mayoría salga por SL con el objetivo sin tocar: el borde de la banda más el "
        "colchón tendría que contener mientras la cohorte sale, y si no contiene es que en la banda no "
        "había inventario atrapado sino convicción. La mata que haya que subir K a 15 o 20 para que "
        "funcione: con bandas finísimas el argmax es ruido de muestreo. Y racha perdedora muy por "
        "encima de 15 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 900,
    "variantes": [
        {"W": 240, "q_c": 0.22, "f_min": 1.2, "k_tr": 0.0},
        {"W": 240, "q_c": 0.30, "f_min": 1.2, "k_tr": 0.0},
        {"W": 360, "q_c": 0.22, "f_min": 1.2, "k_tr": 0.0},
        {"W": 240, "q_c": 0.22, "f_min": 1.2, "k_tr": 1.0},
    ],
}

K_B = 6           # las bandas del tramo: con muchas más, el argmax es ruido de muestreo
VENT_OI = 480     # lo normal del crecimiento de apalancamiento EN ESTA MONEDA (20 días)
MIN_DATO = 0.80   # fracción mínima de barras del tramo con dato de oi
EDAD_MIN = 24     # la cohorte necesita un día para quedar atrapada
M_AGR = 0.03      # margen alrededor de 0,5 para decir quién cruzó el spread
V_LEJOS = 48      # prefiltro: el precio tuvo que haber estado lejos de donde está
VENT_VOL = 20
ENFRIA = 12
MIN_1R = 0.006
MAX_1R = 0.050
MAX_B = 240       # 10 días: interruptor de emergencia, no una duración


def senales(df, W=240, q_c=0.22, f_min=1.2, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    W = int(W)

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    vlv, tbv, av = vol.to_numpy(float), tbuy.to_numpy(float), a.to_numpy(float)
    tip = ((h + l + c) / 3.0).to_numpy(float)
    pos = ((c - l) / (h - l)).where(h > l, 0.5).to_numpy(float)
    agv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)
    vmv = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1).to_numpy(float)

    oiv = df["oi"].to_numpy(float)
    doi = np.diff(oiv, prepend=np.nan)
    hay = np.isfinite(doi)
    cre = np.where(hay & (doi > 0.0), doi, 0.0)          # solo el apalancamiento que ENTRA
    cre_tr = pd.Series(cre).rolling(W, min_periods=W).sum().to_numpy(float)
    cob = pd.Series(hay.astype(float)).rolling(W, min_periods=W).mean().to_numpy(float)
    norm = (pd.Series(cre_tr).rolling(VENT_OI, min_periods=VENT_OI // 2)
            .median().shift(1).to_numpy(float))

    alto_l = h.rolling(V_LEJOS, min_periods=V_LEJOS).max().to_numpy(float)
    bajo_l = l.rolling(V_LEJOS, min_periods=V_LEJOS).min().to_numpy(float)

    activo = (np.isfinite(cre_tr) & np.isfinite(norm) & (cre_tr >= norm) & (cre_tr > 0)
              & np.isfinite(cob) & (cob >= MIN_DATO) & np.isfinite(av) & (av > 0))
    lejos = (((alto_l - cv) >= av) | ((cv - bajo_l) >= av))   # el precio volvió de algún lado

    ult_i = -10 ** 9
    out = []
    for i in np.flatnonzero(activo & lejos):
        i = int(i)
        if i < W + V_LEJOS or i - ult_i < ENFRIA:
            continue
        ini = i - W + 1
        techo, piso = hv[ini:i + 1].max(), lv[ini:i + 1].min()
        paso = (techo - piso) / K_B
        if not (np.isfinite(paso) and paso > 0):
            continue

        cre_w = cre[ini:i + 1]
        idx = np.clip(((tip[ini:i + 1] - piso) / paso).astype(int), 0, K_B - 1)
        dep = np.bincount(idx, weights=cre_w, minlength=K_B)
        tot = dep.sum()
        if not (tot > 0):
            continue
        j = int(np.argmax(dep))
        if dep[j] < q_c * tot:                 # sin concentración no hay cohorte con precio común
            continue
        bajo_b, alto_b = piso + j * paso, piso + (j + 1) * paso

        m = (idx == j) & (cre_w > 0.0)
        if not m.any():
            continue
        vb = vlv[ini:i + 1][m].sum()
        if not (vb > 0):
            continue
        ag_b = tbv[ini:i + 1][m].sum() / vb   # quién pagó el spread para abrir esos contratos

        kk = np.flatnonzero(m).astype(float)
        ww = cre_w[m]
        edad = i - (ini + float((kk * ww).sum() / ww.sum()))   # centro de masa del depósito
        if edad < EDAD_MIN:
            continue
        desde = max(ini, i - int(edad))
        bajo_d, alto_d = lv[desde:i + 1].min(), hv[desde:i + 1].max()

        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and ci > 0 and np.isfinite(vmv[i]) and vmv[i] > 0):
            continue
        if not (lv[i] <= alto_b and hv[i] >= bajo_b):          # la barra tiene que TOCAR la banda
            continue

        largos_cautivos = (ag_b >= 0.5 + M_AGR) and (bajo_d <= bajo_b - ai)
        cortos_cautivos = (ag_b <= 0.5 - M_AGR) and (alto_d >= alto_b + ai)
        if largos_cautivos and ci <= alto_b and pos[i] <= 0.45:
            direc, ael, objetivo = -1, max(hv[i], alto_b), bajo_d
        elif cortos_cautivos and ci >= bajo_b and pos[i] >= 0.55:
            direc, ael, objetivo = 1, min(lv[i], bajo_b), alto_d
        else:
            continue

        q_cal = 0
        q_cal += 1 if vlv[i] >= vmv[i] else 0                  # hubo transferencia, no vacío
        if direc < 0:
            q_cal += 1 if pos[i] <= 0.33 else 0
            q_cal += 1 if agv[i] <= 0.48 else 0                # la salida se come la oferta
            q_cal += 1 if hv[i] <= alto_b + 0.25 * ai else 0   # la banda contuvo
        else:
            q_cal += 1 if pos[i] >= 0.67 else 0
            q_cal += 1 if agv[i] >= 0.52 else 0
            q_cal += 1 if lv[i] >= bajo_b - 0.25 * ai else 0
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        if direc < 0:
            sl = ael + colchon * ai
            if not (sl > ci):
                continue
            d1r = (sl - ci) / ci
            if d1r < MIN_1R:                   # el colchón se ensancha, nunca se achica
                d1r = MIN_1R
                sl = ci * (1.0 + d1r)
            if d1r > MAX_1R or (ci - objetivo) < f_min * d1r * ci:
                continue
        else:
            sl = ael - colchon * ai
            if not (0.0 < sl < ci):
                continue
            d1r = (ci - sl) / ci
            if d1r < MIN_1R:
                d1r = MIN_1R
                sl = ci * (1.0 - d1r)
            if d1r > MAX_1R or (objetivo - ci) < f_min * d1r * ci:
                continue

        out.append(Senal(i, direc, sl=float(sl), tp=float(objetivo),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F092"))
        ult_i = i
    return out
