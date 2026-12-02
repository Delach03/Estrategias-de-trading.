"""F036 — Cuánto pesa cada cuenta del lado cargado: el tamaño medio por posición, que es una identidad.

Binance publica dos series del MISMO grupo (los top traders) medidas de dos maneras distintas:
`largos_top_posicion` = la fracción del TAMAÑO que está en largo, y `largos_top_cuentas` = la
fracción de las CUENTAS que está en largo. Nadie usó la segunda en este laboratorio. Cruzadas dan un
número que no es una heurística sino una identidad contable exacta:

    con P = fracción del tamaño en largo y C = fracción de las cuentas en largo,
    tamaño medio del largo / tamaño medio del corto = [P/(1-P)] / [C/(1-C)]

y su logaritmo es logit(P) − logit(C). Si el 70% del tamaño está en largo pero sólo el 50% de las
cuentas, cada cuenta larga pesa el doble que cada cuenta corta. Eso NO es sentimiento ni consenso:
es la distribución del tamaño por cabeza, es decir cuán CONCENTRADA está la exposición de cada lado.

Por qué la concentración decide, y no el nivel del posicionamiento (que es lo que ya se probó y
falló en F007, F008, F015 y toda la familia F017): una exposición difusa —muchas cuentas chicas del
mismo lado— se deshace a goteo, cada una contra su propio stop, en precios distintos, y el libro la
absorbe. La misma exposición concentrada en pocas cuentas grandes se deshace en una sola orden a
mercado que es más grande que el libro, y además es la que no PUEDE salir sin mover el precio en
contra de sí misma: su propia salida ejecuta el resto de su salida. Mismo posicionamiento, mecánica
de desarme completamente distinta. Las dos series son necesarias y ninguna sola alcanza.

Dirección: a favor del desarme, no en contra. La fuente (`liquidations - Stylized Model of the
Squeeze and Retail Averaging Down Cascade`) sostiene que el flujo obligado de una cohorte atrapada no
es reversión sino CONTINUACIÓN, porque las liquidaciones se concentran en una banda angosta por
delante del precio y actúan como imán. Acá eso se usa solamente para fijar el signo: con los largos
concentrados y el precio ya cayendo contra ellos, se va corto; con los cortos concentrados y el
precio ya subiendo contra ellos, se va largo.

Hacen falta las dos cosas juntas y por eso el disparador es el precio y la condición es el dato: la
concentración puede durar semanas sin consecuencia (nadie está obligado a nada mientras el precio
coopera), y el movimiento adverso sin concentración es el flush difuso de siempre, que el libro
digiere. Lo que se opera es el momento en que el precio entra en la cola de un rango de k días
MIENTRAS la exposición del lado herido está concentrada.

Quién pierde: la cuenta grande apalancada que es más grande que el libro y que, cuando tiene que
salir, paga el precio de su propio tamaño. No se arbitra porque exige combinar dos series publicadas
por separado en un cociente de odds, normalizarlo contra la historia propia de cada moneda (cada una
tiene su escala y su sesgo de largos) y aceptar que la mayor parte del tiempo no dice nada.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F036_concentracion",
    "mecanismo": "Binance publica del MISMO grupo de top traders la fracción del TAMAÑO en largo "
                 "(largos_top_posicion) y la fracción de las CUENTAS en largo (largos_top_cuentas, que "
                 "nadie usó acá todavía). Cruzadas dan una identidad contable exacta: tamaño medio del "
                 "largo sobre tamaño medio del corto = [P/(1-P)]/[C/(1-C)], cuyo log es logit(P)-logit(C). "
                 "Eso no mide sentimiento: mide cuán CONCENTRADA está la exposición de cada lado. Y la "
                 "concentración, no el nivel del posicionamiento (lo ya refutado en F007, F008, F015 y la "
                 "familia F017), es lo que decide la mecánica del desarme: una exposición difusa se "
                 "deshace a goteo, cada cuenta contra su stop en un precio distinto, y el libro la "
                 "absorbe; la misma exposición en pocas cuentas grandes se deshace en una orden a mercado "
                 "más grande que el libro, y es la que no puede salir sin mover el precio contra sí misma "
                 "(su salida ejecuta el resto de su salida). Pierde la cuenta grande apalancada que es más "
                 "grande que el libro y paga el precio de su propio tamaño. El signo lo fija la fuente "
                 "(el flujo obligado de una cohorte atrapada es continuación, no reversión): largos "
                 "concentrados + precio cayendo contra ellos -> corto, y el espejo -> largo. No se "
                 "arbitra porque exige combinar dos series publicadas por separado en un cociente de odds, "
                 "normalizarlo contra la historia propia de cada moneda y aceptar que casi siempre no dice "
                 "nada.",
    "regla": "En 1d: conc = logit(largos_top_posicion) − logit(largos_top_cuentas). Si conc está en el "
             "percentil q de sus últimas vent lecturas (largos concentrados) Y el cierre ENTRA ese día en "
             "el cuartil bajo del rango de k días -> corto; si conc está en el percentil 1−q (cortos "
             "concentrados) Y el cierre entra en el cuartil alto del rango de k días -> largo. Objetivo "
             "2,5 ATR, stop 1,5 ATR, vigencia 7 barras.",
    "prediccion": "E > +0,80% neto por operación sumando las 8 monedas en LOS DOS tramos, con acierto "
                  "35-45% y R:R 1,67 (la cascada sobre-pasa y después se absorbe: hay que cobrarla con "
                  "objetivo, no dejarla correr), y exceso sobre entradas al azar de igual dirección y "
                  "duración > +0,50% en al menos 6 de 8 monedas. Los dos lados positivos, con el corto más "
                  "numeroso porque el sesgo estructural del perpetuo es el largo. Muestra chica y "
                  "declarada de antemano: los derivados arrancan 2021-12 en 7 de las 8 monedas, así que en "
                  "1d hay ~2 años de entrenamiento y espero 100-200 operaciones, no más.",
    "refuta_si": "La expectativa no cae al reemplazar conc por el NIVEL de largos_top_posicion solo "
                 "(mismo disparador de precio, misma geometría): si el nivel rinde igual, no es "
                 "concentración, es posicionamiento, y eso ya está refutado. También la mata que gane el "
                 "lado contrario —que el movimiento adverso contra el lado concentrado REVIERTA en vez de "
                 "continuar, con lo que la fuente está equivocada en el signo— o que el exceso sobre el "
                 "nulo sea ≤ 0: ahí lo único que se estaría cobrando es entrar en la cola de un rango de k "
                 "días, que es S1/S6 dado vuelta y ya murió.",
    "tf": "1d",
    "calentamiento": 250,
    "variantes": [{"vent": 90, "q": 0.85, "k": 5},
                  {"vent": 90, "q": 0.92, "k": 5},
                  {"vent": 45, "q": 0.85, "k": 5},
                  {"vent": 90, "q": 0.85, "k": 10}],
    "fuente": "_fuentes/liquidations - Stylized Model of the Squeeze and Retail Averaging Down Cascade.txt",
}

COLA = 0.25             # el cuartil del rango de k días donde el lado herido ya está en problemas
TP_K, SL_K = 2.5, 1.5   # la cascada sobre-pasa y se absorbe: se cobra con objetivo
MAX_BARRAS = 7          # el desarme de una cuenta grande se resuelve en días, no en semanas
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def _logit(x):
    """log(x/(1-x)) sólo donde la fracción es válida; afuera NaN y las comparaciones dan False."""
    y = x.where((x > 0.0) & (x < 1.0))
    return np.log(y / (1.0 - y))


def senales(df, vent, q, k):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, largos_* y funding (NaN donde no hay dato).

    Todo con barras <= i. Sin dato de posicionamiento no hay señal."""
    c, h, l = df["c"], df["h"], df["l"]
    a = atr(df)
    # log del tamaño medio del largo sobre el del corto, entre los top traders: identidad, no proxy
    conc = _logit(df["largos_top_posicion"]) - _logit(df["largos_top_cuentas"])
    alto = conc.rolling(vent, min_periods=vent // MIN_P).quantile(q).shift(1)
    bajo = conc.rolling(vent, min_periods=vent // MIN_P).quantile(1.0 - q).shift(1)

    techo, piso = h.rolling(k).max(), l.rolling(k).min()
    pos = ((c - piso) / (techo - piso)).where(techo > piso)
    # el disparador es el INGRESO a la cola: ahí empieza el desarme, no mientras ya está adentro
    entra_abajo = (pos <= COLA) & (pos.shift(1) > COLA)
    entra_arriba = (pos >= 1.0 - COLA) & (pos.shift(1) < 1.0 - COLA)
    corto = (conc >= alto) & entra_abajo          # largos concentrados, precio cayendo contra ellos
    largo = (conc <= bajo) & entra_arriba         # cortos concentrados, precio subiendo contra ellos

    cv, av = c.to_numpy(float), a.to_numpy(float)
    out = [Senal(int(i), -1, sl=float(cv[i] + SL_K * av[i]), tp=float(cv[i] - TP_K * av[i]),
                 max_barras=MAX_BARRAS, tag="F036")
           for i in np.flatnonzero(corto.to_numpy())]
    out += [Senal(int(i), 1, sl=float(cv[i] - SL_K * av[i]), tp=float(cv[i] + TP_K * av[i]),
                  max_barras=MAX_BARRAS, tag="F036")
            for i in np.flatnonzero(largo.to_numpy())]
    return sorted(out, key=lambda s: s.i)
