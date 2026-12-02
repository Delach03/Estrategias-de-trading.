"""F019 — El diseño de la fuente: payoff 1,5 fijo, acierto 40-60%, y el único filtro que la fuente declara.

La fuente (Albert Tost, StrategyQuant) no entrega ni un indicador: entrega un DISEÑO repetido y un
modo de fallo. El diseño: ruptura de un extremo de n velas intradía, stop corto, objetivo 1,5 veces
el stop, salida por tiempo, mismo riesgo por activo, 40-60% de acierto ("de 60 a 80 de win rate a
largo plazo no es tan rentable"), y la pérdida dura ~2 h contra ~5 h la ganancia. El modo de fallo lo
dice él, textual: "lo que me rompe más es cuando ranguea; cuando ranguea tengo falsas rupturas. Si va
para abajo me da igual, no me entra en estrategias".

Eso es exactamente la hipótesis que este laboratorio NO probó. S1 (Donchian H4) rompía sin condicionar
nada. S6 entraba después de COMPRESIÓN, es decir, justo en el régimen que la fuente señala como el que
la mata. Acá la condición es la contraria: solo se opera la ruptura cuando el ATR de la moneda está
por encima del percentil q de su propio ATR de los últimos 90 días. No se anticipa ninguna explosión
(este laboratorio midió que lo quieto sigue quieto): se exige que la moneda YA se esté moviendo, y eso
es lo único que se midió como predecible acá (magnitud, IC 0,25-0,58 con el rango reciente).

Lo que la asimetría pide no es dirección, es recorrido: condicional a que el borde se perfore, que el
precio haga 1,5R antes que 1R. Con acierto 45% eso da E = 0,45*1,5 - 0,55 = +0,12R por operación, y
ahí está la traducción obligada de la fuente a este mercado:

    en H1 de cripto 1 ATR(14) vale 0,3-0,6% del precio, el costo ida y vuelta es 0,12%, o sea 20-40%
    de 1 R. +0,12R de bruto no paga eso: el H1 literal de la fuente es negativo por aritmética, no
    por falta de ventaja. En el oro en CFD que opera la fuente el mismo costo es ~5% de 1 R.

Única desviación declarada: 4h con stop de k=2 ATR, para que R quede en ~2% del precio y el costo
vuelva a ser ~6% de R, la proporción en la que vive el diseño original. Todo lo demás es literal:
ruptura de 20 velas, payoff 1,5 fijo (no trailing: la fuente fija el objetivo), salida por tiempo a
las 12 barras (2 días, el equivalente a su "ganadora ~5 h" en una barra 6 veces más larga), los dos
lados con el mismo riesgo.

Quién pierde: el que vendió el borde del rango de n barras esperando que aguantara otra vez — su stop
queda del otro lado del borde y se ejecuta a mercado, sin mirar precio — y el apalancado que se cargó
dentro del rango, cuya salida la manda el motor de liquidación. Esa es la misma gente que la fuente
describe perdiendo cuando el mercado ranguea, con los roles invertidos.

Por qué no se arbitra: hay que aceptar ~55% de operaciones perdedoras con un stop de 2 ATR y cobrar
todo el resultado en el 45% restante, y hay que medir "se está moviendo" contra la escala de cada
moneda y no contra un umbral absoluto. Es un perfil que casi nadie tolera y que no se puede copiar
sin la referencia propia de cada activo.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F019_payoff",
    "mecanismo": "La fuente documenta una industria que genera millones de sistemas de ruptura intradía "
                 "con stop corto y payoff 1,5, y declara su único modo de fallo: 'lo que me rompe es "
                 "cuando ranguea, ahí tengo falsas rupturas'. El diseño no predice dirección: pide que, "
                 "CONDICIONAL a que el borde de n barras se perfore, el precio recorra 1,5R antes que 1R. "
                 "Eso es una apuesta sobre MAGNITUD, lo único que este laboratorio midió como predecible "
                 "(IC 0,25-0,58), y por eso el filtro no es de compresión sino el inverso: solo se opera "
                 "con el ATR de la moneda por encima del percentil q de su propio ATR de 90 días. Pierde "
                 "el que vendió el borde esperando que el rango aguantara (su stop queda del otro lado y "
                 "lo ejecuta el mercado, sin mirar precio) y el apalancado cargado dentro del rango, cuya "
                 "salida la manda el motor de liquidación. No se arbitra porque exige aceptar ~55% de "
                 "perdedoras con stop de 2 ATR y medir el régimen contra la escala propia de cada moneda. "
                 "No es S1 (no condicionaba nada) ni S6 (entraba en compresión, el régimen que la fuente "
                 "señala como el que la mata). Desviación declarada de la fuente: 4h y stop de 2 ATR en "
                 "vez de H1 y 1 ATR, porque en H1 el costo de 0,12% es 20-40% de 1R y +0,12R de bruto no "
                 "lo paga; en 4h con 2 ATR el costo vuelve a ser ~6% de R, la proporción del diseño "
                 "original en CFD de oro.",
    "regla": "En 4h: si el ATR previo está por encima del percentil q de su propio ATR de 540 barras "
             "(90 días) y el cierre perfora por primera vez el máximo (mínimo) de las n barras previas, "
             "largo (corto) en la apertura siguiente; stop k ATR, objetivo 1,5 k ATR, cierre por tiempo a "
             "las 12 barras.",
    "prediccion": "E > +0,15% neto por operación en las 8 monedas, en entrenamiento y en walk-forward, "
                  "con acierto entre 36% y 48%, ganadora media al menos 1,4 veces la perdedora media, "
                  "costo/|bruto| <= 8% y exceso sobre entradas al azar de igual dirección y duración "
                  "positivo en al menos 6 monedas. Los dos lados positivos: la condición es simétrica y "
                  "nada en el mecanismo prefiere un lado.",
    "refuta_si": "El acierto queda por debajo de 33%: con payoff 1,5 la aritmética ya es negativa "
                 "(0,33*1,5-0,67 = -0,17R) y el borde no aporta recorrido. También la mata que la "
                 "expectativa no baje al quitar el filtro de ATR (el filtro sería inerte y esto es S1 otra "
                 "vez) y que no le gane a entradas al azar de igual dirección y duración: eso diría que "
                 "todo el resultado es el movimiento del régimen y no la ruptura.",
    "tf": "4h",
    "calentamiento": 760,      # 540 del percentil + la ventana de ruptura + holgura del ATR
    "variantes": [{"n": 20, "q": 0.40, "k": 2.0},
                  {"n": 20, "q": 0.40, "k": 2.5},
                  {"n": 42, "q": 0.40, "k": 2.0},
                  {"n": 20, "q": 0.60, "k": 2.0}],
    "fuente": "_fuentes/De 0 a GESTIONAR MILLONES en trading usando IA y StrategyQuant  Albert Tost.txt",
}

VENTANA_PCT = 540       # 90 días de 4h: el "ranguea / no ranguea" medido contra la propia moneda
RR = 1.5                # payoff fijado por diseño, no por resultado: es lo que la fuente repite
MAX_BARRAS = 12         # 2 días: su "ganadora ~5 h" en una barra 6 veces más larga


def senales(df, n, q, k):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados. Todo lo de la barra i depende de barras <= i.

    Solo precio: no usa derivados, así que tiene los 4 años de entrenamiento enteros."""
    c = df["c"]
    a = atr(df)
    ap = a.shift(1)                                              # el régimen ANTES de la barra que rompe
    piso = ap.rolling(VENTANA_PCT, min_periods=VENTANA_PCT).quantile(q)
    movido = ap >= piso                                          # ventana completa: señal idéntica con
    techo = df["h"].rolling(n).max().shift(1)                     # calentamiento o con toda la historia
    suelo = df["l"].rolling(n).min().shift(1)
    sube = (c > techo) & ~(c.shift(1) > techo.shift(1))           # primera perforación del borde
    cae = (c < suelo) & ~(c.shift(1) < suelo.shift(1))
    lado = np.zeros(len(df), dtype=int)
    lado[(movido & sube).to_numpy()] = 1
    lado[(movido & cae).to_numpy()] = -1
    cv, av = c.to_numpy(float), a.to_numpy(float)
    return [Senal(int(i), int(lado[i]),
                  sl=float(cv[i] - lado[i] * k * av[i]),
                  tp=float(cv[i] + lado[i] * RR * k * av[i]),
                  max_barras=MAX_BARRAS, tag="F019")
            for i in np.flatnonzero(lado)]
