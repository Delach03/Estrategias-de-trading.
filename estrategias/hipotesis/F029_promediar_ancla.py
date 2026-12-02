"""F029 — El precio de equilibrio de la cohorte como invalidación (rama de F017_promediar).

Madre: F017_promediar. Entrenamiento 2020-23: n=1005, E=+0,118%, PF=1,07, acierto 38%
(ganancia media +4,563%, pérdida media -2,608%, dura 43 h), p_nulo 0,08, 6/8 monedas sobre el
nulo. Falla C2 y C8: hay algo, pero la ventaja por operación es demasiado chica para separarse
de entradas al azar de igual dirección y duración.

QUÉ CAMBIA Y POR QUÉ
F017 argumenta su mecanismo sobre un precio que nunca calcula. Su tesis es que la cohorte que
promedió a la baja queda "con su precio de referencia agrupado en una zona estrecha", y que de
ahí salen las dos fuerzas: la oferta de alivio justo en ese precio (el que llega al punto de
equilibrio y sale agradecido) y el margen que se acerca por debajo. Pero después opera con un
stop de 2 ATR, una distancia de volatilidad que no tiene ninguna relación con dónde está ese
precio de equilibrio. El resultado es que F017 entra igual cuando el equilibrio de la cohorte
está a 0,2 ATR (no hay techo de alivio que cobrar: la cohorte sale a la par con el primer
suspiro) que cuando está a 3 ATR, y se deja sacar por ruido en operaciones cuya tesis seguía
intacta, o aguanta operaciones donde la tesis ya murió porque el precio recuperó el equilibrio.

Esta rama calcula el precio. `largos_cuentas` es una fracción de cuentas, así que sus INCREMENTOS
barra a barra son la entrada neta de cuentas nuevas a ese lado, y el precio típico de la barra es
el precio al que entraron. El promedio de los precios típicos del tramo, PONDERADO por el
incremento de cada barra, estima el punto de equilibrio de la cohorte que se formó en ese tramo:

    ancla_alta = sum(inc+ * precio_tipico) / sum(inc+)   sobre las n barras del tramo

donde `inc+` son los incrementos positivos (cuentas que se sumaron al largo mientras el precio
caía). El espejo usa los incrementos negativos: las cuentas que soltaron el largo —o se dieron
vuelta— mientras el precio subía, cuyo precio de referencia queda POR DEBAJO del mercado.

Dos consecuencias, las dos pedidas por el mecanismo de antemano, no elegidas mirando resultados:

1. FILTRO: solo hay overhang que cobrar si el equilibrio de la cohorte está lejos del precio.
   Se exige que la distancia al ancla sea >= 1 ATR. Si la cohorte está casi a la par, el techo de
   órdenes de alivio está pegado al mercado y no hay recorrido entre nosotros y él.
2. INVALIDACIÓN: el stop deja de ser una distancia de volatilidad y pasa a ser el ancla (más un
   colchón de 0,5 ATR). Ahí y solo ahí muere la tesis: si el precio recupera el equilibrio de la
   cohorte, la oferta de alivio se absorbió sin frenar al precio, las cuentas atrapadas salieron
   a la par en vez de ser liquidadas, y el combustible que justificaba la continuación no existe.
   Es el único precio del eje donde el argumento económico se vuelve falso.

Nótese que el stop así definido es ADAPTATIVO al estado de la cohorte y no a la volatilidad: una
cohorte muy bajo el agua da un stop lejano (hay mucho que recuperar antes de que la tesis falle)
y una cohorte apenas tocada ni entra. La distancia resultante nunca baja de 1,5 ATR, así que no
es un stop de intradía disfrazado.

Qué NO es. No es F012_inventario: ahí el nivel salía del volumen transado por precio (de todos
los participantes, sin saber de qué lado) y se operaba contra el nodo; acá el nivel sale del
posicionamiento de UNA cohorte identificada por su sesgo de comportamiento, se opera a favor del
tramo y el nivel es la invalidación, no el objetivo. No es F013_rejilla: el ancla no es un escalón
convencional conocido por todos, es el promedio de entrada de quien está atrapado. Tampoco es
F027/F028: no toca el funding ni dimensiona por volatilidad esperada.

La entrada (tramo >= 1,5 ATR, rotación de signo contrario por encima de su percentil q de 180
barras, n y q en la misma grilla que la madre) queda EXACTAMENTE como en F017 a propósito: así
cualquier diferencia es atribuible a la invalidación y al filtro de overhang, no a otro ajuste.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F029_promediar_ancla",
    "deriva_de": "F017_promediar",
    "mecanismo": "F017 argumenta con un precio que nunca calcula: dice que la cohorte que promedió a la "
                 "baja queda con su punto de equilibrio agrupado en una zona estrecha, que ahí está la "
                 "oferta de alivio (el que sale a la par) y que abajo está el margen, pero después invalida "
                 "con 2 ATR, una distancia de volatilidad sin relación con ese precio. Esta rama lo calcula: "
                 "los INCREMENTOS de largos_cuentas son la entrada neta de cuentas a ese lado y el precio "
                 "típico de cada barra es el precio al que entraron, así que el promedio de precios típicos "
                 "del tramo ponderado por esos incrementos estima el punto de equilibrio de la cohorte "
                 "(espejo con los incrementos negativos: las cuentas que soltaron el largo mientras el "
                 "precio subía quedan con su referencia por debajo del mercado). De ahí salen dos cosas que "
                 "el mecanismo pedía de antemano: (1) solo hay overhang que cobrar si el equilibrio está "
                 "lejos, se exige >= 1 ATR de distancia, porque una cohorte casi a la par tiene su techo de "
                 "órdenes pegado al mercado; (2) el stop pasa a ser el ancla + 0,5 ATR, el único precio "
                 "donde el argumento se vuelve falso: si el mercado recupera el equilibrio de la cohorte, "
                 "la oferta de alivio se absorbió sin frenar nada, los atrapados salieron a la par en lugar "
                 "de ser liquidados y el combustible de la continuación no existe. Pierde el que promedió a "
                 "la baja apalancado, igual que en la madre. No se arbitra porque hay que reconstruir el "
                 "precio de entrada de una cohorte a partir de una serie de fracciones de cuentas y operar "
                 "a favor de lo que ya se movió. Distinto de F012 (nodo de volumen, sin saber de qué lado "
                 "está cada uno, y como objetivo) y de F013 (escalón convencional conocido por todos).",
    "regla": "En 4h: igual entrada que F017 (tramo de n barras >= 1,5 ATR y rotación de largos_cuentas de "
             "signo contrario por encima de su percentil q de 180 barras) más la exigencia de que el ancla "
             "ponderada de la cohorte esté a >= 1 ATR del precio; entrada en la apertura siguiente a favor "
             "del tramo, stop EN el ancla + 0,5 ATR del lado adverso, trailing 2 ATR, vigencia 30 barras.",
    "prediccion": "La mitad de las operaciones de la madre, con el doble de ventaja por operación: "
                  "E > +0,30% neto y PF >= 1,18 en las 8 monedas, acierto parecido o algo menor que el 38% "
                  "de F017 (el filtro de overhang no cambia la frecuencia de acierto, agranda la ganancia "
                  "disponible) y relación ganancia/pérdida media por encima de 2,0 contra el 1,75 de la "
                  "madre. Exceso sobre entradas al azar de igual dirección y duración > +0,25% con p < 0,05 "
                  "y >= 6 de 8 monedas por encima del nulo.",
    "refuta_si": "La expectativa no mejora respecto de la madre al cambiar la invalidación, o mejora igual "
                 "con el ancla reemplazada por un stop de la MISMA distancia media pero fijo en ATR: eso "
                 "diría que lo que ayudó fue agrandar el stop y no el nivel, y que el punto de equilibrio de "
                 "la cohorte no es un precio especial. También la mata que las salidas por stop en el ancla "
                 "sean tan caras como las de 2 ATR de F017 (el precio recupera el equilibrio y sigue de "
                 "largo: la oferta de alivio no existe) o que exigir >= 1 ATR de distancia al ancla no "
                 "cambie la expectativa de las que quedan.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"n": 12, "q": 0.85},
                  {"n": 12, "q": 0.92},
                  {"n": 6, "q": 0.85},
                  {"n": 24, "q": 0.85}],
}

VENTANA_PCT = 180       # 30 días de 4h: cuán grande es la rotación para ESTA moneda (igual que la madre)
MOV_MIN = 1.5           # el tramo tiene que haberlos dejado bajo el agua de verdad, medido en ATR
D_MIN = 1.0             # sin esta distancia al equilibrio de la cohorte no hay overhang que cobrar
B_SL = 0.5              # colchón sobre el ancla: el alivio se descarga alrededor del nivel, no en el tick
K_TRAIL = 2.0           # igual que la madre: el overhang se agota, no apunta a un precio
MAX_BARRAS = 30         # igual que la madre
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, n, q):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, largos_*, funding (NaN donde no hay dato).

    Todo con barras <= i. Sin dato de las cuentas el ancla queda NaN y no hay señal."""
    c = df["c"]
    a = atr(df)
    multitud = df["largos_cuentas"]
    rota = multitud - multitud.shift(n)
    corte = rota.abs().rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1)

    # Precio de referencia de la cohorte: precio típico de cada barra ponderado por las cuentas
    # que se sumaron (o que se fueron) en esa barra. Mismo conjunto de barras en numerador y
    # denominador, así que los huecos del dato no sesgan el promedio, solo lo adelgazan.
    tipico = (df["h"] + df["l"] + df["c"]) / 3.0
    paso = multitud.diff()
    minimo = max(3, n // 2)
    suma = paso.clip(lower=0)
    peso_alto = suma.rolling(n, min_periods=minimo).sum()
    ancla_alta = (suma * tipico).rolling(n, min_periods=minimo).sum() / peso_alto.where(peso_alto > 0)
    resta = (-paso).clip(lower=0)
    peso_bajo = resta.rolling(n, min_periods=minimo).sum()
    ancla_baja = (resta * tipico).rolling(n, min_periods=minimo).sum() / peso_bajo.where(peso_bajo > 0)

    tramo = c - c.shift(n)
    material = tramo.abs() >= MOV_MIN * a
    # el equilibrio de la cohorte tiene que estar lejos: ahí está el techo (o el piso) de alivio
    hay_techo = (ancla_alta - c) >= D_MIN * a
    hay_piso = (c - ancla_baja) >= D_MIN * a
    pozo = (tramo < 0) & (rota >= corte) & material & hay_techo
    techo = (tramo > 0) & (rota <= -corte) & material & hay_piso

    lado = np.zeros(len(df), dtype=int)
    lado[(pozo & ~pozo.shift(1, fill_value=False)).to_numpy()] = -1
    lado[(techo & ~techo.shift(1, fill_value=False)).to_numpy()] = 1

    av = a.to_numpy(float)
    arriba, abajo = ancla_alta.to_numpy(float), ancla_baja.to_numpy(float)
    salida = []
    for i in np.flatnonzero(lado):
        dire = int(lado[i])
        # la tesis muere donde la cohorte deja de estar bajo el agua, no a x ATR del precio
        nivel = arriba[i] + B_SL * av[i] if dire < 0 else abajo[i] - B_SL * av[i]
        salida.append(Senal(int(i), dire, sl=float(nivel), trail=float(K_TRAIL * av[i]),
                            max_barras=MAX_BARRAS, tag="F029"))
    return salida
