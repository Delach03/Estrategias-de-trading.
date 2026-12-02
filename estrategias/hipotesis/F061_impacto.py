# -*- coding: utf-8 -*-
"""F061 — Mucha agresión, ningún precio: el impacto como huella del que absorbe
(1h, RANGO, los dos lados).

LA CANTIDAD: FLUJO SOBRE RESULTADO, NO LA FORMA DE LA VELA

El precio es lo que cuesta mover el precio. Si en seis horas el flujo taker neto está entre el 25%
más vendedor de la propia historia de la moneda y el precio NO BAJA, alguien del otro lado absorbió
toda esa oferta con órdenes pasivas: no es una opinión sobre la vela, es una medición de impacto
(la lambda de Kyle, cociente entre desbalance de flujo y resultado de precio). Esa es la diferencia
con los dos intentos previos de absorción del laboratorio: F003_absorcion y F023_tragado la midieron
como FORMA de una vela (envolvente, mecha, cuerpo) y F023 terminó entre las cinco peores (exceso
-0,572%, 33% de aciertos). La forma de una vela es una proxy pobre de un cociente; acá se calcula el
cociente, sobre una ventana de varias barras y contra la historia de la propia moneda.

QUIÉN PIERDE

El vendedor agresivo. Cruzar el spread durante seis horas y no conseguir precio es el peor resultado
posible para quien ejecuta a mercado: pagó el spread completo, pagó comisión de taker, y terminó con
la misma posición a precio idéntico. Esa cohorte es casi siempre forzada o impaciente (liquidación,
stop, cierre de inventario, cobertura), y cuando deja de llegar no queda nadie que necesite vender a
ese precio: el libro se queda con la oferta pasiva retirada y el precio se va solo. Del otro lado,
el que absorbió tiene una posición grande que defiende exactamente ese nivel.

POR QUÉ EN RANGO Y LOS DOS LADOS

Esto es, literalmente, lo que el operador llama acumulación y distribución: en el piso del rango la
absorción es de oferta (largo), en el techo es de demanda (corto), y cuál de las dos es se ve en la
barra, nunca en la etiqueta. El régimen LATERAL es el único donde no hay tendencia mayor que preste
retorno, así que el nulo de entradas al azar del mismo lado rinde ~0 y lo que se mida es la ventaja.

EL GATILLO ES EL SEGUNDO MOVIMIENTO: la absorción sola no se opera (el absorbedor puede estar
comprando durante días). Se espera a que una vela CIERRE fuera del rango de la ventana absorbida
—arriba del máximo para el largo— con la agresión ya del lado que gana. Ahí el precio ya no
encuentra oferta al nivel defendido.

EL STOP LO DICE EL MECANISMO: el extremo de la ventana de absorción es el nivel que el absorbedor
defendió; si lo pierde, no había absorbedor, había un retraso. Colchón 1,0 o 1,5 ATR según la Q, y
el motor para por toque: por eso el colchón va más allá del extremo, no en él.

SIN DERIVADOS, A PROPÓSITO: `oi`, `funding` y los `largos_*` empiezan en 2021-12 para 7 de las 8
monedas, así que una idea que los use tiene ~2 años de entrenamiento. Esta usa solo precio y `tbuy`,
que están desde 2020-01: se juzga con el doble de historia y con el ingrediente más común del
laboratorio (tbuy, 18 hipótesis) medido de una forma que ninguna usó.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F061_impacto",
    "seccion": "RANGO",
    "mecanismo": (
        "Mide impacto, no forma de vela: si en w horas el desbalance taker neto está en el cuantil "
        "q_f más vendedor de la propia historia de la moneda y el precio NO baja (resultado dentro "
        "de e_imp ATR), alguien absorbió toda esa oferta con órdenes pasivas. Es el cociente entre "
        "flujo y resultado —lambda de Kyle— y es lo que separa esta hipótesis de F003_absorcion y "
        "F023_tragado, que midieron absorción como forma de una vela (envolvente, mecha) y "
        "terminaron una de ellas entre las cinco peores del laboratorio. Quien pierde es el "
        "vendedor agresivo: cruzó el spread seis horas, pagó comisión de taker y terminó con la "
        "misma posición al mismo precio; esa cohorte es forzada o impaciente (liquidación, stop, "
        "cierre de inventario) y cuando deja de llegar no queda nadie obligado a vender a ese "
        "precio, mientras el que absorbió tiene tamaño que defiende el nivel. En el piso del rango "
        "la absorción es de oferta (largo) y en el techo de demanda (corto): es la acumulación y la "
        "distribución del operador, decidida por la barra y no por la etiqueta. No se arbitra "
        "porque la identidad y el tamaño del absorbedor no son públicos: la única huella es el "
        "cociente flujo/impacto, y el retorno está en el agotamiento de la oferta, que solo se "
        "cobra esperando el segundo movimiento. Usa solo precio y tbuy (desde 2020-01) y por eso "
        "se juzga con el doble de entrenamiento que una idea con derivados."
    ),
    "regla": (
        "En 1h (RANGO, los dos lados). (a) Absorción, en una ventana de w barras: desbalance taker "
        "= suma(2*tbuy - vol) / suma(vol) <= su cuantil q_f de los últimos 20 días (oferta agresiva "
        "extrema), el retorno de esas w barras >= -e_imp ATR (no consiguió precio) y la ventana "
        "está en el tercio bajo del rango de n_r barras. Gatillo (segundo movimiento): dentro de "
        "las q_rec barras siguientes, la primera vela que CIERRA por encima del máximo de la "
        "ventana con tbuy/vol >= 0,50 -> largo en la apertura siguiente. Espejo exacto para el "
        "corto en el tercio alto. Calidad Q por señal (volumen de la ventana contra su mediana de "
        "10 días, cuerpo del gatillo en ATR, dónde cerró la vela, tbuy/vol a favor): con 3-4 de 4, "
        "colchón 1,0 ATR; con 2, colchón 1,5 ATR; con 1 o menos no se entra. Stop: extremo de la "
        "ventana absorbida (AEL, barras cerradas) ∓ colchón; rechazo si 1R > 6%. TP en la mitad del "
        "rango, acotado a [1,3R, 3,0R]; vigencia max_b barras; una variante con trailing."
    ),
    "prediccion": (
        "n entre 300 y 800 en entrenamiento LATERAL sumando las 8 monedas (~0,25 señales por moneda "
        "y día entre los dos lados; sin derivados usa los 4 años, y en walk-forward LATERAL hay 221 "
        "días x 8 monedas, de sobra para C1). E > +0,30% neto por operación, PF >= 1,20, aciertos "
        "42-48% con payoff ~1,6 R (R típico 1,2-2,5%, donde el 0,12% pesa 5-10% de R), SR/op >= "
        "0,18. Los dos lados tienen que dar el mismo signo con muestra parecida: el mecanismo es "
        "simétrico y si solo funciona uno, lo que se cobró fue el sesgo del tramo. El exceso tiene "
        "que crecer al endurecer e_imp (menos impacto permitido = absorción más limpia). Racha "
        "perdedora esperada ~ ln(500)/ln(1/0,55) ~ 10, y hasta ~17 porque las 8 monedas comparten "
        "el rango."
    ),
    "refuta_si": (
        "La mata que el E sea igual sin la condición de impacto (si alcanza con el desbalance "
        "extremo, lo que se cobra es reversión de flujo, ya probada en F023 y negativa). La mata "
        "que el E no mejore al exigir menos impacto: ahí el cociente no mide a ningún absorbedor. "
        "La mata la asimetría fuerte entre lados con muestra parecida. La mata que el SL se coma "
        "más del 50% de las salidas: querría decir que el extremo de la ventana no lo defiende "
        "nadie y que la 'absorción' era simplemente una pausa antes de seguir. Y racha perdedora "
        "muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 600,
    "variantes": [
        {"w": 6, "q_f": 0.25, "e_imp": 0.6, "n_r": 48, "q_rec": 6, "max_b": 72, "k_tr": 0.0},
        {"w": 8, "q_f": 0.25, "e_imp": 0.6, "n_r": 48, "q_rec": 6, "max_b": 72, "k_tr": 0.0},
        {"w": 6, "q_f": 0.15, "e_imp": 0.4, "n_r": 36, "q_rec": 4, "max_b": 72, "k_tr": 0.0},
        {"w": 6, "q_f": 0.25, "e_imp": 0.6, "n_r": 48, "q_rec": 6, "max_b": 48, "k_tr": 1.2},
    ],
}

VENT_PCT = 480      # 20 días: el desbalance taker NORMAL de esta moneda
VENT_VOL = 240      # 10 días: su volumen normal, para la Q
BORDE = 0.35        # tercio bajo / tercio alto del rango vigente
PIERCE = 0.15       # se admite que la ventana pinche un poco el borde, no que lo pierda
MIN_1R = 0.006
MAX_1R = 0.060
TP_MIN = 1.3
TP_MAX = 3.0


def senales(df, w=6, q_f=0.25, e_imp=0.6, n_r=48, q_rec=6, max_b=72, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # (a) desbalance taker de la ventana contra su propia historia
    neto = (2.0 * tbuy - vol).rolling(w).sum()
    bruto = vol.rolling(w).sum()
    desb = (neto / bruto).where(bruto > 0)
    q_bajo = desb.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q_f).shift(1)
    q_alto = desb.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(1.0 - q_f).shift(1)

    # el resultado de precio de esas mismas w horas, en ATR: el denominador del impacto
    result = c / c.shift(w) - 1.0
    tope = e_imp * (a / c)

    # dónde está la ventana dentro del rango vigente
    techo = h.rolling(n_r).max().shift(1)
    piso = l.rolling(n_r).min().shift(1)
    sitio = ((c - piso) / (techo - piso)).where(techo > piso)

    # mucha oferta agresiva y el precio no baja, en el piso del rango -> absorben oferta
    ofer = ((desb <= q_bajo) & (result >= -tope)
            & (sitio <= BORDE) & (sitio >= -PIERCE))
    # mucha demanda agresiva y el precio no sube, en el techo -> absorben demanda
    dema = ((desb >= q_alto) & (result <= tope)
            & (sitio >= 1.0 - BORDE) & (sitio <= 1.0 + PIERCE))

    rel_vol = bruto / (w * vol.rolling(VENT_VOL, min_periods=VENT_VOL // 2).median())
    cuerpo = (c - o) / a
    pos = ((c - l) / (h - l)).where(h > l, 0.5)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    cv, hv, lv, av = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float), a.to_numpy(float)
    tv, pv = techo.to_numpy(float), piso.to_numpy(float)
    rvv, cuv = rel_vol.to_numpy(float), cuerpo.to_numpy(float)
    psv, tbv = pos.to_numpy(float), ratio_tb.to_numpy(float)
    n = len(cv)

    cand = ([(int(j), 1) for j in np.flatnonzero(ofer.to_numpy())]
            + [(int(j), -1) for j in np.flatnonzero(dema.to_numpy())])
    cand.sort()
    ultimo_i = -1
    out = []

    for j, d in cand:
        if j <= ultimo_i:
            continue
        j0 = max(0, j - w + 1)
        ael = lv[j0:j + 1].min() if d > 0 else hv[j0:j + 1].max()   # el nivel que defendió
        salto = hv[j0:j + 1].max() if d > 0 else lv[j0:j + 1].min()  # el techo de la absorción
        medio = 0.5 * (tv[j] + pv[j])
        if not (np.isfinite(ael) and np.isfinite(salto) and np.isfinite(medio)):
            continue
        for i in range(j + 1, min(j + q_rec, n - 1) + 1):
            if (cv[i] <= salto) if d > 0 else (cv[i] >= salto):
                continue                 # la oferta absorbida todavía no se agotó
            if not ((tbv[i] >= 0.50) if d > 0 else (tbv[i] <= 0.50)):
                break                    # se fue sin la agresión del lado que gana: no es la tesis
            ci, ai = cv[i], av[i]
            if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
                break

            q = 0
            q += 1 if rvv[j] >= 1.2 else 0                                  # hubo oferta de verdad
            q += 1 if abs(cuv[i]) >= 0.8 else 0                             # gatillo con cuerpo
            q += 1 if (psv[i] >= 0.6 if d > 0 else psv[i] <= 0.4) else 0    # dónde cerró
            q += 1 if (tbv[i] >= 0.55 if d > 0 else tbv[i] <= 0.45) else 0  # agresión a favor
            if q <= 1:
                break
            colchon = 1.0 if q >= 3 else 1.5

            sl = ael - colchon * ai if d > 0 else ael + colchon * ai
            d1r = abs(ci - sl) / ci
            if d1r < MIN_1R:
                d1r = MIN_1R
                sl = ci * (1.0 - d * MIN_1R)
            if d1r > MAX_1R:
                break
            dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, d * (medio - ci) / ci))
            out.append(Senal(i, d, sl=float(sl), tp=float(ci * (1.0 + d * dtp)),
                             trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                             max_barras=int(max_b), tag="F061"))
            ultimo_i = i
            break
    return out
