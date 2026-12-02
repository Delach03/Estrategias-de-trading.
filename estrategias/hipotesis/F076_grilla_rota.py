# -*- coding: utf-8 -*-
"""F076 — El rango que explota es el RUIDOSO, no el quieto: la grilla que se queda sin margen
(1h, RANGO, el lado lo declara la salida).

EL HALLAZGO QUE ESTA HIPÓTESIS TOMA EN SERIO

Lo único que este laboratorio midió como real sobre la compresión es que NO anticipa nada: "lo quieto
sigue quieto" (y S6, compresión→ruptura, está muerta). Eso suele leerse como "las rupturas de rango no
sirven". Esta hipótesis propone otra lectura: se midió el rango equivocado. Un rango quieto y un rango
ruidoso se ven iguales en el gráfico —dos semanas de lateral— y son opuestos en flujo:

    - Rango QUIETO: poco negocio, pocas vueltas. No se acumuló inventario de nadie. Cuando el precio
      se va, no hay nada que se desarme. Es el que se midió, y por eso no explota.
    - Rango RUIDOSO: el precio recorrió la banda de punta a punta muchas veces con un volumen muy
      por encima de lo normal de la moneda, y terminó donde empezó. Todo ese negocio lo intermedió
      alguien que compró abajo y vendió arriba sin opinión direccional.

LAS DOS CANTIDADES, QUE SON UNA SOLA IDEA

    giro   = volumen de las W horas / (volumen normal de la moneda antes del rango · W)
    cruces = cuántas veces el cierre cambió de lado respecto del CENTRO de la banda en esas W horas

`cruces` no se calculó nunca acá: las once hipótesis de RANGO definieron el rango con máximos y
mínimos móviles —los dos precios donde menos negocio hubo— y ninguna contó las TRAVESÍAS. Juntas
miden una sola cosa: cuánto le pagó ese rango al que lo intermedió. Y eso importa porque el capital
va donde le pagan: un rango que lleva días pagándole al proveedor mecánico (el bot de grilla, el
creador de mercado, el vendedor de volatilidad) tiene cada vez MÁS capital desplegado adentro,
porque esa es la reflexividad de cualquier estrategia que funciona.

QUIÉN PIERDE, Y POR QUÉ SU FLUJO ES OBLIGADO Y NO OPCIONAL

El que intermedia un rango es estructuralmente corto de volatilidad y su inventario es una función
mecánica del precio: en el piso de la banda está comprado todo lo que vendió el camino de bajada, en
el techo está vendido todo el camino de subida. Su inventario es MÁXIMO Y DE UN SOLO LADO exactamente
en el borde, que es el único sitio donde el precio puede irse. Mientras el precio vuelve, cobra. El
día que no vuelve, tiene lo contrario de lo que el mercado está haciendo, en el tamaño más grande que
tuvo nunca, y con un límite —el stop de la grilla, el límite de inventario de la mesa, la llamada de
margen— que no es una opinión que se pueda sostener: es una orden a mercado en el sentido de la
ruptura. Y encima del proveedor está el que vendió el techo o compró el piso "porque es un rango",
cuyos stops están juntos del otro lado del borde.

Por eso la ruptura de un rango ruidoso y la de un rango quieto no son el mismo evento: en la primera
hay un vendedor (o comprador) obligado del tamaño de todo el negocio que se hizo adentro; en la
segunda no hay nadie.

POR QUÉ NO SE ARBITRA

Porque la lectura corriente de "mucho volumen y el precio no se mueve" es ABSORCIÓN: alguien grande
está del otro lado, el que empuja se gasta, y hay que operar en contra. Es la lectura de F003, F016,
F061 y F065, y es correcta DENTRO del rango: todo el que empuja ahí adentro pierde, y eso es
precisamente lo que acumula el inventario. Esta hipótesis dice que la misma medida se invierte en el
borde: lo que adentro era una pared, afuera es un inventario cargado que tiene que salir. Para cobrarlo
hay que comprar lo que se viene reabsorbiendo hace una semana, que es lo que nadie quiere hacer.
(F061 midió la lectura de reversión con esta materia prima en RANGO y dio E=−0,286% con p_nulo 0,68:
evidencia débil, pero del signo que esta inversión predice.)

LO QUE NO ES

- NO es S6 (compresión→ruptura) ni S1: la condición es la CONTRARIA de la compresión. Un rango
  estrecho y tranquilo no genera señal acá, por construcción. Si el resultado no empeora al bajar
  `giro` y `m_c`, esta hipótesis ES S1 y está muerta; está en `refuta_si`.
- NO es F071_area_valor (distribución de volumen por precio, buscando el precio que nadie aceptó):
  acá no se pondera volumen por precio ni se busca una moda; se cuenta cuántas veces el precio cruzó
  el centro y cuánto negocio hubo en total.
- NO es F044_censo, que reconstruye a qué precio entró el apalancamiento con el `oi`: esto no usa
  ningún derivado (4 años completos, sin NaN) y la cohorte que identifica no es la apalancada
  direccional sino la que provee liquidez sin opinión.
- NO es F013_rejilla, que usaba la grilla de Fibonacci como convención de dónde deja la gente las
  órdenes: acá la grilla no es un dibujo, es la posición mecánica de quien intermedia la banda.

EL LADO LO DECLARA EL PRECIO, nunca la etiqueta: si el cierre sale por arriba de la banda, el
inventario cargado es corto y hay que comprar; si sale por abajo, es largo y hay que vender. La
hipótesis no sabe si el rango era acumulación o distribución y no necesita saberlo.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F076_grilla_rota",
    "seccion": "RANGO",
    "mecanismo": (
        "Lo único medido como real acá sobre la compresión es que no anticipa nada ('lo quieto sigue "
        "quieto', S6 muerta). La lectura corriente de eso es que las rupturas de rango no sirven; "
        "esta hipótesis propone que se midió el rango equivocado. Un rango quieto y uno ruidoso se "
        "ven iguales en el gráfico y son opuestos en flujo: en el quieto hubo poco negocio y pocas "
        "vueltas, nadie acumuló inventario y cuando el precio se va no hay nada que se desarme; en el "
        "ruidoso el precio recorrió la banda de punta a punta muchas veces con volumen muy por encima "
        "de lo normal de la moneda y terminó donde empezó, y todo ese negocio lo intermedió alguien "
        "que compró abajo y vendió arriba sin opinión direccional. Se mide con dos números que son "
        "una sola idea: giro = volumen de las W horas sobre el volumen normal de la moneda antes del "
        "rango, y cruces = cuántas veces el cierre cambió de lado respecto del CENTRO de la banda. "
        "cruces no se calculó nunca acá: las once hipótesis de RANGO definieron el rango con máximos "
        "y mínimos móviles, los dos precios donde menos negocio hubo, y ninguna contó las travesías. "
        "Juntas miden cuánto le pagó el rango al que lo intermedió, y eso importa porque el capital va "
        "donde le pagan: un rango que lleva días pagándole al proveedor mecánico (bot de grilla, "
        "creador de mercado, vendedor de volatilidad) tiene cada vez más capital desplegado adentro. "
        "Quien intermedia es estructuralmente corto de volatilidad y su inventario es una función "
        "mecánica del precio: en el piso está comprado todo lo que vendió bajando, en el techo "
        "vendido todo lo que compró subiendo. Su inventario es máximo y de un solo lado exactamente "
        "en el borde, el único sitio donde el precio puede irse. Mientras vuelve, cobra; el día que "
        "no vuelve tiene lo contrario de lo que el mercado hace, en el tamaño más grande que tuvo, y "
        "con un límite —stop de la grilla, límite de inventario, llamada de margen— que no es una "
        "opinión sostenible sino una orden a mercado en el sentido de la ruptura. Encima están los "
        "stops juntos del que vendió el techo o compró el piso 'porque es un rango'. No se arbitra "
        "porque la lectura corriente de 'mucho volumen y el precio no se mueve' es absorción y manda "
        "operar en contra (F003, F016, F061, F065): es correcta ADENTRO del rango —todo el que empuja "
        "ahí pierde, y eso es justamente lo que acumula el inventario— y se invierte en el borde, "
        "donde lo que era pared es inventario cargado que tiene que salir. F061 midió la lectura de "
        "reversión con esta materia prima en RANGO: E=−0,286%, p_nulo 0,68, evidencia débil pero del "
        "signo que esta inversión predice. No es S6 ni S1: la condición es la CONTRARIA de la "
        "compresión y un rango estrecho y tranquilo no genera señal por construcción. No es F071, que "
        "pondera volumen por precio buscando una moda. No es F044, que reconstruye con oi a qué "
        "precio entró el apalancamiento direccional: acá no hay derivados y la cohorte es la que "
        "provee liquidez sin opinión."
    ),
    "regla": (
        "En 1h (RANGO, los dos lados; el lado lo declara la salida). Banda de las W barras previas: "
        "techo = máximo, piso = mínimo, centro = su promedio. Estado del rango, tres medidas de una "
        "sola idea: (1) terminó donde empezó, |c − c[-W]| <= 0,5 · (techo − piso); (2) giro = "
        "suma(vol, W) / (mediana de vol de 480 barras tomada antes del rango · W) >= g; (3) cruces = "
        "cambios de signo de (cierre − centro) en las W barras >= m_c. Gatillo: el cierre sale de la "
        "banda por más de 0,25 ATR → largo si sale por arriba, corto si sale por abajo, en la "
        "apertura siguiente. Calidad Q por señal: volumen >= 1,5 su mediana de 20, desplazamiento "
        "|c−o| >= 0,8 ATR en el sentido de la salida, cierre en el tercio del rango de la barra que "
        "corresponde al lado, y tbuy/vol >= 0,55 (largo) o <= 0,45 (corto). Con 3-4 de 4, colchón "
        "1,0 ATR; con 2, 1,25; con 1, 1,5; con 0 no se entra. AEL = el último extremo local de 12 "
        "barras cerradas del lado contrario (mínimo si es largo, máximo si es corto); SL = AEL ∓ "
        "colchón·ATR; si 1R queda debajo de 0,6% el stop se ensancha hasta ahí (nunca se achica) y si "
        "pasa de 6,0% no se entra. TP = la medida del rango proyectada desde "
        "el borde roto (borde ± (techo − piso)), acotada a [1,2R, 3,0R]; vigencia max_b; enfriamiento "
        "de 24 barras para no cobrar dos veces el mismo rango; una variante con trailing."
    ),
    "prediccion": (
        "n entre 350 y 800 en entrenamiento LATERAL sumando las 8 monedas (~0,15 señales por moneda y "
        "día lateral x 420 días x 8; no usa derivados, así que cuenta los 4 años completos), y n ~ 250 "
        "en walk-forward (221 días laterales x 8), con margen sobre C1 en los dos tramos. E > +0,40% "
        "neto por operación, PF >= 1,25, aciertos 36-44% con payoff ~2,0 R (R típico 1,2-2,5%, donde "
        "el 0,12% pesa 5-10% de R), SR/op >= 0,22. Los DOS lados positivos y de tamaño parecido: el "
        "mecanismo del inventario es simétrico y si solo gana el corto lo que se cobra es el sesgo de "
        "largos del minorista, que es otra hipótesis y ya falló. Exigencia sobre el ingrediente: el "
        "exceso sobre el nulo tiene que CRECER con g y con m_c (la variante g=1,8 / m_c=10 mejor que "
        "g=1,3 / m_c=6); si es plano, no hay inventario y es una ruptura más. Racha perdedora "
        "esperada ~ ln(600)/ln(1/0,60) ~ 12, y hasta ~20 porque las 8 monedas rompen el mismo rango "
        "el mismo día."
    ),
    "refuta_si": (
        "La mata que el exceso no crezca con g ni con m_c: ahí no se está cobrando el inventario del "
        "que intermedió el rango sino la ruptura de un extremo de W barras, que es S1 Donchian y S6 y "
        "están muertas. La mata que rinda IGUAL o mejor en los rangos de giro bajo: eso confirmaría "
        "que lo que importa es la geometría de la banda y no el negocio que se hizo adentro, y "
        "entonces no hay cohorte. La mata que las salidas por SL pasen del 55%: querría decir que el "
        "borde roto se reabsorbe igual que siempre, o sea que el proveedor tenía capacidad de reponer "
        "y la lectura de absorción (F003, F016, F061, F065) también vale en el borde; en ese caso lo "
        "correcto es fadear la ruptura y el mecanismo está invertido. La mata que solo funcione un "
        "lado. Y racha perdedora muy por encima de 20 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 700,
    "variantes": [
        {"W": 72, "g": 1.3, "m_c": 6, "max_b": 120, "k_tr": 0.0},
        {"W": 120, "g": 1.3, "m_c": 8, "max_b": 120, "k_tr": 0.0},
        {"W": 72, "g": 1.8, "m_c": 10, "max_b": 120, "k_tr": 0.0},
        {"W": 72, "g": 1.3, "m_c": 6, "max_b": 96, "k_tr": 1.5},
    ],
}

VENT_BASE = 480   # 20 días: el volumen normal de la moneda, tomado ANTES del rango
VENT_VOL = 20     # el volumen normal inmediato, para la calidad de la barra de salida
E_Q = 0.5         # "terminó donde empezó": el desplazamiento neto, en alturas de banda
M_SAL = 0.25      # cuánto hay que salirse de la banda para que sea una salida y no un roce
V_AEL = 12        # el último extremo local del lado contrario
ENFRIA = 24       # el mismo rango no se cobra dos veces
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060
TP_MIN = 1.2
TP_MAX = 3.0


def senales(df, W=72, g=1.3, m_c=6, max_b=120, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # la banda vigente, sin la barra que la está dejando
    techo = h.rolling(W).max().shift(1)
    piso = l.rolling(W).min().shift(1)
    alto = techo - piso
    centro = 0.5 * (techo + piso)

    # terminó donde empezó: el rango es un rango
    quieto = (c - c.shift(W)).abs() <= E_Q * alto
    # cuánto negocio hubo adentro, contra lo normal de la moneda ANTES del rango
    vbase = vol.rolling(VENT_BASE, min_periods=VENT_BASE // 2).median().shift(W)
    giro = vol.rolling(W).sum() / (vbase * W)
    # cuántas veces el precio cruzó el centro: las travesías que le pagaron al que intermedió
    lado_c = np.sign(c - centro).fillna(0.0)
    cruce = (lado_c.ne(lado_c.shift(1)) & lado_c.ne(0.0)
             & lado_c.shift(1).ne(0.0)).astype(float)
    cruces = cruce.rolling(W).sum()

    ruidoso = quieto & (giro >= g) & (cruces >= m_c)
    sube = c > techo + M_SAL * a          # el inventario cargado es corto: hay que comprar
    baja = c < piso - M_SAL * a           # el inventario cargado es largo: hay que vender
    cand = ruidoso & (sube | baja)

    ov, hv, lv, cv = o.to_numpy(float), h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, tv, pv = a.to_numpy(float), techo.to_numpy(float), piso.to_numpy(float)
    vmed = vol.rolling(VENT_VOL).median().shift(1)
    vlv, vmv = vol.to_numpy(float), vmed.to_numpy(float)
    tbv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)
    sv = sube.to_numpy()
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(cand.to_numpy()):
        i = int(i)
        if i < W + V_AEL or i - ult_i < ENFRIA:
            continue
        d = 1 if sv[i] else -1
        ci, ai = cv[i], av[i]
        ti, pi = tv[i], pv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(ti) and np.isfinite(pi) and ti > pi):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        rango = hv[i] - lv[i]
        desde_borde = (ci - lv[i]) if d > 0 else (hv[i] - ci)
        q_cal = 0
        q_cal += 1 if vlv[i] >= 1.5 * vmv[i] else 0                        # la salida tuvo gente
        q_cal += 1 if d * (ci - ov[i]) >= 0.8 * ai else 0                  # desplazamiento: hay AEL
        q_cal += 1 if rango > 0 and desde_borde >= 0.67 * rango else 0     # cerró en su tercio
        q_cal += 1 if (tbv[i] >= 0.55 if d > 0 else tbv[i] <= 0.45) else 0  # quién cruzó el spread
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        # el último extremo local del lado contrario, todo en barras ya cerradas
        ael = lv[i - V_AEL:i + 1].min() if d > 0 else hv[i - V_AEL:i + 1].max()
        sl = ael - d * colchon * ai
        if not np.isfinite(sl):
            continue
        d1r = d * (ci - sl) / ci
        if d1r < MIN_1R:                   # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * d1r)
        if d1r > MAX_1R:
            continue

        # la medida del rango, proyectada desde el borde que se rompió
        objetivo = (ti + (ti - pi)) if d > 0 else (pi - (ti - pi))
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, d * (objetivo - ci) / ci))
        out.append(Senal(i, d, sl=float(sl), tp=float(ci * (1.0 + d * dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F076"))
        ult_i = i
    return out
