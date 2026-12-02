# -*- coding: utf-8 -*-
"""F078 — En qué mitad del rango VIVIÓ el precio, y quién se apalancó ahí: operar el cruce del medio,
no los extremos (1h, RANGO, los dos lados).

LA CANTIDAD NUEVA: EL TIEMPO DE RESIDENCIA, NO UN PRECIO

Las 12 hipótesis de RANGO de este laboratorio definieron el rango con `rolling` max/min (F024, F047,
F052, F053, F068, F076), con el VWAP (F069) o con la distribución de volumen por precio (F071), y
TODAS operaron en los extremos: barrido, reclamo, ruptura. Esta mide algo que no es un precio:

    ocupacion = fracción de las últimas R_occ barras que CERRARON en la mitad superior del rango

Es el tiempo de residencia. Un rango donde el precio pasó el 80% del último tramo pegado al techo sin
romperlo no es lo mismo que uno donde lo visitó dos veces: en el primero, cada hora que pasó arriba
alguien tuvo que estar vendiendo ahí para que el precio no suba, y todo el que compró en ese tramo
compró CARO respecto del rango. El tiempo convierte "el precio está arriba" en "la oferta aguantó
`R_occ` horas", que es una afirmación sobre quién absorbe.

EL MECANISMO: LA MITAD HABITADA ES LA MITAD DONDE SE CARGÓ EL LADO QUE VA A PERDER

Dos condiciones, de dos familias:

- (a) **precio/tiempo**: el precio vivió en una mitad del rango (`ocupacion >= u` arriba, o
  `<= 1−u` abajo).
- (b) **apalancamiento**: el `oi` CRECIÓ en ese mismo tramo, más que lo que suele crecer en esta
  moneda (percentil `q_oi` de su propia historia). Hay contratos nuevos, y por (a) se sabe a qué
  altura del rango se abrieron.

Juntas identifican una cohorte con nombre y precio de entrada: el que se apalancó en la mitad
habitada. Y el precio de entrada es el peor que ofrecía el rango, porque el tiempo de residencia
garantiza que el promedio de esa cohorte está pegado al extremo que no se rompió.

EL GATILLO ES EL MEDIO DEL RANGO, Y ESO ES NUEVO ACÁ

Cuando el precio cruza el punto medio ALEJÁNDOSE de la mitad que habitó, la cohorte entera pasa a
pérdida al mismo tiempo. Es el primer momento en que la pérdida es de todos a la vez; los demás
niveles de un rango (el techo, el piso) son donde la gente ENTRA, y el medio es donde descubre lo que
le pasó. El flujo que sigue no es informado ni voluntario: es el que reduce exposición porque el
precio medio de su posición quedó del otro lado, y tiene medio rango de camino libre hasta el extremo
opuesto, que es el objetivo estructural de la operación.

Es también la respuesta a la pregunta del operador —cuándo un rango es acumulación y cuándo es
distribución— sin ponerle la etiqueta de antemano: el LADO lo decide el dato. Techo habitado con
`oi` creciendo → distribución → el cruce del medio hacia abajo es corto. Piso habitado con `oi`
creciendo → acumulación → el cruce del medio hacia arriba es largo. La regla no sabe qué va a pasar;
sabe dónde se cargó el apalancamiento.

QUIÉN PIERDE, EXACTAMENTE

1. **El que se apalancó en la mitad habitada.** Compró arriba porque "lleva días sosteniendo" (o
   vendió abajo por lo mismo). Es la cohorte cuyo `oi` creció y cuyo precio medio está contra el
   extremo que no se rompió.
2. **El operador de rango mecánico.** Compra el piso y vende el techo sin distinguir un rango
   habitado arriba de uno habitado abajo. Su operación es correcta la mayoría de las veces y
   catastrófica cuando el rango se resuelve, y se resuelve en el sentido contrario al lado cargado.
   Esta hipótesis le vende el piso justo cuando él lo compra.

POR QUÉ NO SE ARBITRA: el tiempo de residencia no se ve en un gráfico de velas, donde todas las
barras ocupan el mismo ancho sin importar lo que pasó; se ve contando. Y el cruce del medio no es un
nivel que nadie mire: no hay orden, no hay stop, no hay alerta en el medio de un rango. Ponerse del
otro lado es operar los extremos, que es lo que hace todo el mundo.

LO QUE NO ES

- NO es F071_area_valor: esa busca el precio de MÁS volumen y opera su borde. Acá no interviene el
  volumen por precio y el nivel operado es la mitad geométrica del rango, que puede caer en una zona
  de poco negocio.
- NO es F069_equilibrio (VWAP × alquiler) ni F077 (coste de la cohorte ponderado por `Δoi⁺`): esos
  construyen un precio de coste; acá el precio es trivial (el medio) y lo que se mide es el TIEMPO.
- NO es F052_relevo_rango, que lee el nivel de `largos_top_posicion`. Acá el posicionamiento entra
  solo como crecimiento del `oi` y lo que lo hace informativo es dónde vivió el precio mientras
  crecía.
- NO es ninguna ruptura: la operación se abre DENTRO del rango, contra el extremo habitado, y su
  objetivo es el otro extremo. Si el rango se rompe en el sentido de la operación, mejor; no es
  necesario.

RIESGO DE MUESTRA, DECLARADO: usa `oi`, que arranca en 2021-12 en 7 de las 8 monedas, así que de los
420 días LATERALES del entrenamiento quedan ~210 útiles. El walk-forward (221 días laterales, con
`oi` completo) es la mitad holgada de la muestra.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F078_techo_habitado",
    "seccion": "RANGO",
    "mecanismo": (
        "Cantidad nueva: el TIEMPO DE RESIDENCIA en una mitad del rango, no un precio. Las 12 "
        "hipótesis de RANGO de acá definieron el rango con rolling max/min, con el VWAP o con la "
        "distribución de volumen por precio, y todas operaron en los EXTREMOS (barrido, reclamo, "
        "ruptura). Esta mide ocupacion = fracción de las últimas R_occ barras que cerraron en la mitad "
        "superior del rango. Un rango donde el precio pasó el 80% del tramo pegado al techo sin "
        "romperlo no es lo mismo que uno donde lo visitó dos veces: en el primero, cada hora arriba "
        "alguien tuvo que estar vendiendo para que no suba, y todo el que compró en ese tramo compró "
        "caro respecto del rango. El tiempo convierte 'el precio está arriba' en 'la oferta aguantó "
        "R_occ horas', que es una afirmación sobre quién absorbe. Segunda condición, de otra familia: "
        "el oi CRECIÓ en ese mismo tramo más de lo que suele crecer en esta moneda (percentil q_oi de "
        "su propia historia), o sea hay contratos nuevos y por la ocupación se sabe a qué altura del "
        "rango se abrieron. Juntas identifican una cohorte con precio de entrada, y el peor que "
        "ofrecía el rango. El gatillo es el MEDIO del rango y eso no se usó acá: cuando el precio "
        "cruza el punto medio alejándose de la mitad que habitó, la cohorte entera pasa a pérdida al "
        "mismo tiempo. Los extremos del rango son donde la gente ENTRA; el medio es donde descubre lo "
        "que le pasó. El flujo que sigue no es informado ni voluntario —reduce exposición porque su "
        "precio medio quedó del otro lado— y tiene medio rango de camino libre hasta el extremo "
        "opuesto, que es el objetivo. El lado lo decide el dato y no la etiqueta: techo habitado con "
        "oi creciendo es distribución y el cruce del medio hacia abajo es corto; piso habitado con oi "
        "creciendo es acumulación y el cruce hacia arriba es largo. Pierden (1) el que se apalancó en "
        "la mitad habitada, que entró porque 'lleva días sosteniendo', y (2) el operador de rango "
        "mecánico, que compra el piso y vende el techo sin distinguir un rango habitado arriba de uno "
        "habitado abajo: acierta casi siempre y pierde todo cuando el rango se resuelve del lado "
        "cargado. No se arbitra porque el tiempo de residencia no se ve en un gráfico de velas, donde "
        "todas las barras tienen el mismo ancho: se ve contando; y porque en el medio de un rango no "
        "hay órdenes ni stops ni alertas de nadie. No es F071 (el precio de más volumen y su borde; "
        "acá el nivel es la mitad geométrica y puede caer en una zona de poco negocio), no es F069 ni "
        "F077 (esos construyen un precio de coste; acá el precio es trivial y lo medido es el tiempo), "
        "no es F052 (ahí el nivel es largos_top_posicion), y no es una ruptura: se abre DENTRO del "
        "rango, contra el extremo habitado."
    ),
    "regla": (
        "En 1h (RANGO, los dos lados). Rango: techo = máximo y piso = mínimo de las R barras cerradas "
        "previas; medio = (techo+piso)/2. Se exige que sea un rango operable: amplitud >= 4 ATR (media "
        "vuelta hasta el extremo opuesto tiene que pagar el 0,12%) y amplitud <= 60% del piso (si no, "
        "no es un rango, es una expansión). Estado: ocupacion = fracción de las R_occ barras previas "
        "que cerraron sobre el medio. Apalancamiento: oi/oi de hace R_occ barras − 1 >= su cuantil "
        "q_oi de 600 barras. CORTO si ocupacion >= u (vivió arriba) y el cierre cruza el medio hacia "
        "abajo (cerró debajo con el cierre previo encima). LARGO si ocupacion <= 1−u y el cierre cruza "
        "el medio hacia arriba. Enfriamiento de 12 barras. Calidad Q por señal (4 condiciones, "
        "espejadas por lado): volumen >= su mediana de 20, tbuy/vol <= 0,45 en corto (>= 0,55 en "
        "largo), cierre en el tercio del rango de la barra en el sentido de la señal, y |c−o| >= 0,7 "
        "ATR (el cruce tuvo desplazamiento: hay AEL). Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; con "
        "1, 1,5; con 0 no se entra. SL = AEL ∓ colchón·ATR con AEL = máximo (corto) o mínimo (largo) "
        "de las 12 barras cerradas previas: el último máximo/mínimo local de la mitad que se abandona. "
        "Objetivo estructural: el extremo OPUESTO del rango (piso en corto, techo en largo). Se "
        "rechaza si el objetivo no está a f_min veces el riesgo, si 1R < 0,6% (se ensancha hasta ahí, "
        "nunca se achica) o si 1R > 7,0%. Vigencia 480 barras (20 días): si en 20 días el rango no "
        "entregó el otro extremo, el rango ya no es el mismo. Una variante agrega trailing."
    ),
    "prediccion": (
        "n entre 120 y 300 en entrenamiento LATERAL sumando las 8 monedas: ~0,07 señales por moneda y "
        "día lateral con dato de oi (el cruce del medio con las dos condiciones puestas pasa una vez "
        "cada dos semanas por moneda), y de los 420 días laterales del entrenamiento quedan ~210 "
        "útiles porque el oi arranca en 2021-12 en 7 de las 8 monedas → ~210 × 8 × 0,07 ≈ 120, más lo "
        "que aporte BTC desde 2020-09. En walk-forward hay 221 días laterales con oi completo → n ~ "
        "125, sobre el mínimo de C1 (100). E > +0,45% neto por operación, PF >= 1,30, aciertos 48-55% "
        "con payoff ~1,3 R (R típico 1,5-4%, donde el 0,12% pesa 3-8% de R), SR/op >= 0,25. ~2-4 "
        "operaciones por moneda y año lateral: es poco, y es deliberado (el estado dura días, no "
        "horas). Reparto esperado de lados: más cortos que largos, porque el oi crece más fácil con el "
        "precio arriba. Racha perdedora esperada ~ ln(200)/ln(1/0,5) ~ 8, y hasta ~14 porque las 8 "
        "monedas comparten el rango de BTC y cruzan el medio el mismo día. Exigencia sobre el "
        "ingrediente: el exceso sobre el nulo tiene que CRECER con u (0,80 mejor que 0,70 mejor que "
        "0,60); si es plano, el tiempo de residencia no mide nada y esto es un cruce de media móvil."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de u: ahí no se está cobrando la ocupación de una mitad sino "
        "un cruce del centro del rango, que es un cruce de media móvil disfrazado y está muerto (S1). "
        "La mata que quitar la condición de oi no cambie nada: sin cohorte apalancada cargada en la "
        "mitad habitada no hay nadie obligado a reducir y la tesis se cae. La mata que el signo se "
        "invierta —que el techo habitado se resuelva hacia ARRIBA— porque entonces el tiempo pegado al "
        "techo es absorción de OFERTA y no distribución, y lo correcto es comprar la ruptura (que es "
        "F076 y también se midió). La mata que un lado sea rentable y el otro no: el mecanismo es "
        "simétrico por construcción y una asimetría grande querría decir que lo que se cobra es la "
        "dirección del mercado y no la cohorte. La mata que la mayoría salga por SL antes de recorrer "
        "medio rango: querría decir que el cruce del medio es ruido y que la cohorte no reduce. Y "
        "racha perdedora muy por encima de 14 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 900,
    "variantes": [
        {"R": 240, "R_occ": 120, "u": 0.70, "q_oi": 0.60, "f_min": 1.0, "k_tr": 0.0},
        {"R": 240, "R_occ": 120, "u": 0.80, "q_oi": 0.60, "f_min": 1.0, "k_tr": 0.0},
        {"R": 360, "R_occ": 168, "u": 0.70, "q_oi": 0.50, "f_min": 1.0, "k_tr": 0.0},
        {"R": 240, "R_occ": 120, "u": 0.70, "q_oi": 0.60, "f_min": 1.0, "k_tr": 1.0},
    ],
}

VENT_PCT = 600    # 25 días: lo que el oi de ESTA moneda suele crecer, nunca un umbral absoluto
VENT_VOL = 20     # el volumen normal de la moneda
V_AEL = 12        # el último extremo local de la mitad que se abandona
AMP_MIN = 4.0     # amplitud mínima del rango en ATR: media vuelta tiene que pagar el 0,12%
AMP_MAX = 0.60    # más amplio que esto no es un rango
ENFRIA = 12       # entre señales
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.070    # más que esto no es media vuelta de rango
MAX_B = 480       # 20 días: si el rango no entregó el otro extremo, ya no es el mismo rango


def senales(df, R=240, R_occ=120, u=0.70, q_oi=0.60, f_min=1.0, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy, oi = (df["o"], df["h"], df["l"], df["c"],
                                 df["vol"], df["tbuy"], df["oi"])
    a = atr(df, 14)

    techo = h.rolling(R, min_periods=R).max().shift(1)
    piso = l.rolling(R, min_periods=R).min().shift(1)
    medio = (techo + piso) / 2.0
    amp = techo - piso

    # el TIEMPO que el precio vivió en la mitad de arriba: no un precio, una fracción de horas
    ocupa = (c > medio).rolling(R_occ, min_periods=R_occ).mean().shift(1)

    # y mientras vivía ahí, entró apalancamiento nuevo: la cohorte tiene precio de entrada
    d_oi = oi / oi.shift(R_occ) - 1.0
    carga = d_oi >= d_oi.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q_oi).shift(1)

    sano = (amp >= AMP_MIN * a) & (amp <= AMP_MAX * piso)
    baja = (c < medio) & (c.shift(1) >= medio.shift(1))     # cruce del medio hacia abajo
    sube = (c > medio) & (c.shift(1) <= medio.shift(1))

    corto = sano & carga & baja & (ocupa >= u)
    largo = sano & carga & sube & (ocupa <= 1.0 - u)

    vmed = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    ov, hv, lv, cv = o.to_numpy(float), h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, tev, piv = a.to_numpy(float), techo.to_numpy(float), piso.to_numpy(float)
    vlv, vmv, tbv = vol.to_numpy(float), vmed.to_numpy(float), ratio_tb.to_numpy(float)
    cv_s, lg_s = corto.to_numpy(), largo.to_numpy()
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(cv_s | lg_s):
        i = int(i)
        if i < R + R_occ or i - ult_i < ENFRIA:
            continue
        d = -1 if cv_s[i] else 1
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        rango = hv[i] - lv[i]
        q_cal = 0
        q_cal += 1 if vlv[i] >= vmv[i] else 0                    # el cruce tuvo gente
        if d < 0:
            q_cal += 1 if tbv[i] <= 0.45 else 0                  # lo hizo venta agresiva
            q_cal += 1 if rango > 0 and (ci - lv[i]) <= 0.33 * rango else 0
            q_cal += 1 if (ov[i] - ci) >= 0.7 * ai else 0        # desplazamiento: hay AEL
        else:
            q_cal += 1 if tbv[i] >= 0.55 else 0
            q_cal += 1 if rango > 0 and (hv[i] - ci) <= 0.33 * rango else 0
            q_cal += 1 if (ci - ov[i]) >= 0.7 * ai else 0
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        if d < 0:
            ael = hv[i - V_AEL + 1:i + 1].max()     # el último máximo local de la mitad de arriba
            sl = ael + colchon * ai
            objetivo = piv[i]
        else:
            ael = lv[i - V_AEL + 1:i + 1].min()
            sl = ael - colchon * ai
            objetivo = tev[i]
        if not (np.isfinite(sl) and np.isfinite(objetivo)):
            continue
        if d < 0 and sl <= ci:
            continue
        if d > 0 and sl >= ci:
            continue

        d1r = abs(sl - ci) / ci
        if d1r < MIN_1R:                            # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * d1r)
        if d1r > MAX_1R:
            continue

        tp = None
        if f_min > 0:
            if d * (objetivo - ci) <= 0:            # el otro extremo ya quedó del lado de atrás
                continue
            if abs(objetivo - ci) < f_min * abs(sl - ci):
                continue
            tp = float(objetivo)

        out.append(Senal(i, d, sl=float(sl), tp=tp,
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F078"))
        ult_i = i
    return out
