"""F017 — Promediar a la baja: la multitud sumando largos mientras el precio cae.

El efecto disposición (Odean 1998; Grinblatt y Han 2005) es uno de los hallazgos más replicados de
las finanzas del comportamiento: el minorista vende temprano lo que gana y aguanta —y agranda— lo
que pierde. Binance publica justo el dato que hace falta para verlo pasar: `largos_cuentas` es la
fracción de TODAS las cuentas que está en largo, es decir una medida por cabezas, dominada por la
cuenta chica.

El estado que busco es la DIVERGENCIA entre el signo del precio y el signo de esa rotación:

- El precio cayó varios ATR en el tramo y la fracción de cuentas en largo SUBIÓ. No es que entraron
  compradores informados: entró la cuenta que promedia a la baja. Cada una de esas cuentas tiene
  ahora un precio promedio de entrada POR ENCIMA del precio actual.
- El espejo: el precio subió varios ATR y la fracción de cuentas en largo BAJÓ. Vendieron el
  ganador temprano y una parte se puso directamente en contra. Esas cuentas quedaron con su entrada
  POR DEBAJO del precio actual.

Las dos cosas crean el mismo objeto: una cohorte numerosa, apalancada y bajo el agua, con su precio
de referencia agrupado en una zona estrecha. Y eso tiene dos consecuencias mecánicas que empujan al
precio EN LA DIRECCIÓN EN QUE YA VENÍA, no en contra:

1. Arriba (para el caso bajista) hay oferta de alivio: la venta de los que llegan al punto de
   equilibrio y salen agradecidos. Cada rebote se encuentra con ese techo de órdenes, así que el
   rebote muere y la tendencia se reanuda.
2. Abajo hay margen: la cuenta chica tiene como colateral casi exclusivamente la posición, y la
   posición la promedió, así que su liquidación está MÁS CERCA que antes de promediar. La
   continuación no necesita vendedores nuevos, le alcanza con el motor de liquidación.

Quién pierde: el que promedia a la baja con apalancamiento, que es la operación que el minorista
hace más seguido y la que lo saca del mercado.

Por qué no se arbitra: hay que leer el dato como FLUJO y cruzado con el precio. El nivel de
`largos_cuentas` no sirve (cada moneda tiene su sesgo estructural: hay monedas 70% largas siempre) y
mirarlo solo tampoco: lo que informa es la discrepancia de signos entre la rotación de las cuentas y
el tramo de precio. Y la operación es antipática: vender lo que ya cayó, comprar lo que ya subió,
sin ningún disparador de precio y contra la mitad de la literatura de reversión.

Qué NO es. F008 comparaba el NIVEL de dos cohortes entre sí (plata contra cabezas) y operaba del
lado de la plata; acá hay una sola cohorte, se mide su CAMBIO y la referencia es el precio, no la
otra cohorte. No es momentum de precio (muerto en este laboratorio en 7 y 28 días entre monedas): sin
la divergencia de posicionamiento no hay señal, el tramo de precio solo da la dirección y la escala.
No es F006: ahí la agresión taker era el flujo visible de quien podía esperar; acá el flujo es el de
quien no elige cuándo sale.

Nota de muestra: `largos_cuentas` arranca en 2021-12 para las 7 alts (2020-09 para BTC), así que el
entrenamiento efectivo son ~2 años y no 4.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F017_promediar",
    "mecanismo": "El efecto disposición (Odean 1998; Grinblatt y Han 2005) dice que el minorista vende "
                 "temprano lo que gana y agranda lo que pierde, y largos_cuentas (fracción de TODAS las "
                 "cuentas en largo, por cabezas, dominada por la cuenta chica) permite verlo pasar. El "
                 "estado es la divergencia de signos: el precio cayó varios ATR y la fracción de cuentas en "
                 "largo SUBIÓ (promediaron a la baja), o el precio subió y la fracción BAJÓ (vendieron el "
                 "ganador y se pusieron en contra). Las dos crean una cohorte numerosa, apalancada, bajo el "
                 "agua y con su precio de referencia agrupado. Consecuencias mecánicas, ambas a favor de la "
                 "dirección previa: arriba hay oferta de alivio (los que salen al llegar al punto de "
                 "equilibrio) que mata cada rebote, y abajo hay margen (promediar acerca la liquidación, no "
                 "la aleja), así que la continuación no necesita vendedores nuevos: le alcanza el motor de "
                 "liquidación. Pierde el que promedia a la baja apalancado. No se arbitra porque el dato "
                 "hay que leerlo como FLUJO y cruzado con el precio (el nivel no sirve: cada moneda tiene "
                 "su sesgo estructural de largos) y porque hay que vender lo que ya cayó. Distinto de F008, "
                 "que comparaba NIVELES de dos cohortes entre sí.",
    "regla": "En 4h: si el precio se movió al menos 1,5 ATR en n barras y la rotación de largos_cuentas del "
             "mismo tramo fue de signo CONTRARIO al del precio y en magnitud por encima de su percentil q "
             "de 180 barras -> entrada en la apertura siguiente A FAVOR del tramo de precio; stop 2 ATR, "
             "trailing 2 ATR, vigencia 30 barras.",
    "prediccion": "E > +0,35% neto por operación en las 8 monedas en ambos tramos, con acierto 35-45% y "
                  "ganadoras al menos el doble de grandes que las perdedoras (el trailing cobra el "
                  "vaciamiento completo de la cohorte), y exceso sobre entradas al azar de igual dirección y "
                  "duración > +0,25% en al menos 6 de las 8 monedas. El lado corto más numeroso y mejor: "
                  "promediar a la baja en una caída es mucho más frecuente que ponerse corto en una subida.",
    "refuta_si": "La expectativa no cae al quitar la condición de signo (si sirve cualquier rotación grande "
                 "de las cuentas, lo que opera es un sentimiento y no una cohorte atrapada) o al quitar la "
                 "condición de precio. También la mata que gane el lado contrario, es decir que convenga "
                 "acompañar a la multitud que promedia: querría decir que la cuenta chica compra el pozo con "
                 "razón y el efecto disposición no deja overhang explotable. Y que el exceso sobre el nulo "
                 "sea <= 0 en más de 3 monedas, que haría de esto un rasgo de alguna moneda y no un sesgo de "
                 "comportamiento.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"n": 12, "q": 0.85},
                  {"n": 12, "q": 0.92},
                  {"n": 6, "q": 0.85},
                  {"n": 24, "q": 0.85}],
}

VENTANA_PCT = 180       # 30 días de 4h: cuán grande es la rotación para ESTA moneda
MOV_MIN = 1.5           # el tramo tiene que haberlos dejado bajo el agua de verdad, medido en ATR
K_SL = 2.0              # el vaciamiento de una cohorte tarda días: el stop no puede ser de intradía
K_TRAIL = 2.0           # no hay objetivo conocido (el overhang se agota, no apunta a un precio)
MAX_BARRAS = 30         # 5 días: si la cohorte aguantó una semana, no estaba tan apretada
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, n, q):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, largos_*, funding (NaN donde no hay dato).

    Todo con barras <= i. Sin dato de las cuentas las comparaciones dan False y no hay señal."""
    c = df["c"]
    a = atr(df)
    multitud = df["largos_cuentas"]
    rota = multitud - multitud.shift(n)                     # cuántas cuentas netas se pasaron a largo
    corte = rota.abs().rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1)
    tramo = c - c.shift(n)
    material = tramo.abs() >= MOV_MIN * a                   # el movimiento tiene que doler
    # promediaron a la baja: el precio cayó y la multitud SUMÓ largos -> la caída sigue
    pozo = (tramo < 0) & (rota >= corte) & material
    # vendieron el ganador y se pusieron en contra: el precio subió y la multitud RESTÓ largos
    techo = (tramo > 0) & (rota <= -corte) & material
    lado = np.zeros(len(df), dtype=int)
    # solo el cruce: el evento es que la cohorte se forme, no que siga formada
    lado[(pozo & ~pozo.shift(1, fill_value=False)).to_numpy()] = -1
    lado[(techo & ~techo.shift(1, fill_value=False)).to_numpy()] = 1
    cv, av = c.to_numpy(float), a.to_numpy(float)
    return [Senal(int(i), int(lado[i]), sl=float(cv[i] - lado[i] * K_SL * av[i]),
                  trail=float(K_TRAIL * av[i]), max_barras=MAX_BARRAS, tag="F017")
            for i in np.flatnonzero(lado)]
