"""F010 — Renta pagada sin entrega: el que tuvo razón en el precio y perdió plata igual.

En un perpetuo hay dos resultados distintos para la misma posición: el del PRECIO y el del CARRY.
Un largo que aguantó siete días con el funding al 0,05% cada 8 h pagó ~1% de alquiler. Si en esos
siete días el precio subió 0,3%, ese largo TUVO RAZÓN y perdió plata. Esa es la situación que busca
esta hipótesis, y es un hecho contable, no una opinión: `funding` dice exactamente cuánto se pagó y
el precio dice exactamente cuánto se cobró.

Por qué ese estado tiene consecuencia mecánica: la posición que sangra por carry no se cierra por
convicción —la tesis sigue viva, el precio le dio la razón— se cierra por ARITMÉTICA. El alquiler se
devenga cada 8 h, sin pausa, independiente del precio, y come el margen: el apalancado ve el
colateral bajando con el gráfico a favor. Esa decepción es la que vacía el lado cargado, y el que
sale así sale a mercado y de golpe, no a límite y escalonado, porque lo que lo expulsó fue un costo
que no para. La liquidación clásica necesita un movimiento adverso; esta no necesita ninguno.

Quién pierde: el que entró a un perpetuo caro de alquiler mirando el gráfico y no la planilla de
costos. Es el mismo error que describe el carry de divisas, con la diferencia de que acá el costo lo
publica el exchange cada 8 h y nadie lo mira en términos acumulados.

Por qué no se arbitra: exige llevar la contabilidad del alquiler moneda por moneda (una integral,
no un nivel), exige mirar el carry y el precio JUNTOS —cada uno por separado no dice nada— y la
operación que resulta es incómoda: vender un mercado que viene subiendo, o comprar uno que viene
bajando, sin ningún disparador de precio que la justifique.

Diferencia con F007, que usó `funding` y no pasó: F007 mira el NIVEL del funding en su percentil
(un estado instantáneo: "está caro") más el `oi` como prueba de que el lado sigue entero. Acá el
nivel del funding es irrelevante: lo que se mide es la INTEGRAL del alquiler contra el retorno
realizado del mismo tramo, es decir el P&L neto del tenedor. Un funding altísimo durante una subida
del 15% no genera señal (esos largos ganan plata y aguantan); un funding moderado durante dos
semanas planas sí la genera. Esa condición es casi ortogonal a la de F007.

Simetría exacta: con `renta` = alquiler acumulado (positivo = pagan los largos) y `ret` = retorno
del tramo, el neto del largo es ret − renta y el del corto es −ret + renta. Entonces
`sangra = renta − ret` es UNA serie: positiva grande = sangran los largos, negativa grande = sangran
los cortos (funding negativo, los cortos pagan). No hace falta una regla por lado.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F010_renta",
    "mecanismo": "En un perpetuo el resultado del PRECIO y el del CARRY son dos cosas distintas y el "
                 "exchange publica las dos. Un largo que pagó 1% de funding en una semana mientras el "
                 "precio subía 0,3% tuvo razón y perdió plata. Esa posición no se cierra por convicción "
                 "(la tesis sigue viva) sino por aritmética: el alquiler se devenga cada 8 h, no para, no "
                 "depende del precio y come el margen; el que sale así sale a mercado y de golpe. La "
                 "liquidación clásica necesita un movimiento adverso, esta no necesita ninguno. Pierde el "
                 "que entró a un perpetuo caro de alquiler mirando el gráfico y no la planilla de costos. "
                 "No se arbitra porque exige la INTEGRAL del alquiler por moneda contra el retorno "
                 "realizado del mismo tramo (cada dato por separado no dice nada) y la operación es "
                 "incómoda: vender lo que sube sin disparador de precio. Distinto de F007, que miraba el "
                 "NIVEL del funding: acá un funding altísimo en una subida del 15% NO da señal.",
    "regla": "En 4h: alquiler acumulado de n barras (media del funding por la cantidad de períodos de 8 h) "
             "menos el retorno del mismo tramo = sangría del largo; si cruza por primera vez su percentil "
             "q de 180 barras, vale al menos 0,25 ATR (supera el costo) y el precio NO cayó en el tramo "
             "-> corto en la apertura siguiente; el caso espejo (funding negativo, precio que no subió, "
             "sangran los cortos) -> largo. Objetivo 2 ATR, stop 1,5 ATR, vigencia 24 barras.",
    "prediccion": "E > +0,35% neto por operación en las 8 monedas en ambos tramos, con acierto 40-50% y "
                  "R:R 1,33, y exceso sobre entradas al azar de igual dirección y duración > +0,25% en al "
                  "menos 6 de las 8 monedas: el mecanismo es contable, no de mercado. Los dos lados "
                  "positivos, con el lado corto más numeroso (el funding positivo es el estado habitual "
                  "del perpetuo de cripto, así que el lado que paga alquiler casi siempre es el largo).",
    "refuta_si": "La expectativa no cae al sacar la condición de precio (si disparar solo con alquiler "
                 "acumulado alto rinde igual, entonces lo que opera es el NIVEL del funding y esto es F007 "
                 "otra vez, ya refutada). También la mata que gane el lado contrario -el que sangra por "
                 "carry es el que tiene razón y hay que acompañarlo- o que el exceso sobre el nulo sea <= 0 "
                 "en más de 3 monedas, que querría decir que no hay un mecanismo común de financiamiento "
                 "sino un rasgo de alguna moneda suelta.",
    "tf": "4h",
    "calentamiento": 450,
    "variantes": [{"n": 42, "q": 0.85},
                  {"n": 42, "q": 0.92},
                  {"n": 21, "q": 0.85},
                  {"n": 63, "q": 0.85}],
}

VENTANA_PCT = 180       # 30 días de 4h: cuán extrema es la sangría para ESTA moneda
HORAS_BARRA = 4         # la barra del tf
HORAS_PERIODO = 8       # el funding se liquida casi siempre cada 8 h
F_MIN = 0.25            # el alquiler pagado tiene que valer >= 0,25 ATR: ~3 veces el costo ida y vuelta
TP_K, SL_K = 2.0, 1.5   # el vaciamiento del lado que sangra contra la invalidación
MAX_BARRAS = 24         # 4 días: si en 4 días no se vació, el tenedor tolera el alquiler
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, n, q):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, largos_*, funding (NaN donde no hay dato).

    Todo con barras <= i. Sin dato de funding las comparaciones dan False y no hay señal."""
    c = df["c"]
    a = atr(df)
    periodos = n * HORAS_BARRA / HORAS_PERIODO                  # cuántos cobros entran en el tramo
    renta = df["funding"].rolling(n, min_periods=n // MIN_P).mean() * periodos
    ret = c / c.shift(n) - 1.0
    sangra = renta - ret                                        # P&L neto del largo, dado vuelta
    material = sangra.abs() >= F_MIN * a / c                    # en unidades de la propia moneda
    alto = sangra.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1)
    bajo = sangra.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(1 - q).shift(1)
    # el largo tuvo razón en el precio (ret >= 0) y perdió plata igual: paga más alquiler del que cobra
    pagan_largos = (sangra >= alto) & material & (ret >= 0)
    pagan_cortos = (sangra <= bajo) & material & (ret <= 0)
    # solo el cruce: el evento es que la sangría llegue al extremo, no que siga ahí
    corto = pagan_largos & ~pagan_largos.shift(1, fill_value=False)
    largo = pagan_cortos & ~pagan_cortos.shift(1, fill_value=False)
    cv, av = c.to_numpy(float), a.to_numpy(float)
    out = [Senal(int(i), -1, sl=float(cv[i] + SL_K * av[i]), tp=float(cv[i] - TP_K * av[i]),
                 max_barras=MAX_BARRAS, tag="F010")
           for i in np.flatnonzero(corto.to_numpy())]
    out += [Senal(int(i), 1, sl=float(cv[i] - SL_K * av[i]), tp=float(cv[i] + TP_K * av[i]),
                  max_barras=MAX_BARRAS, tag="F010")
            for i in np.flatnonzero(largo.to_numpy())]
    return sorted(out, key=lambda s: s.i)
