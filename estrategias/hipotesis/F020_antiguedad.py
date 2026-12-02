"""F020 — Cuánto tiempo aguantó el nivel: la antigüedad como medida del flujo obligado que espera detrás.

La única afirmación de la fuente sobre niveles que no es vaga es esta, textual: "si yo busco una rotura
de un máximo, no es lo mismo hacerlo de las últimas 20 velas, 20 horas, que un máximo de una semana;
siempre es más fuerte de una semana". Y la acompaña con su propia evidencia operativa: el portfolio
que armó con rupturas "más reactivas, de menos velas" le dio una curva en sierra (gana mucho, pierde
mucho, gana mucho) y los que rompen niveles fuertes le dieron las curvas lineales. Eso es un
ordenamiento, no un indicador: dice que dos rupturas idénticas en el gráfico valen distinto según
cuánto tiempo llevaba puesto el nivel que se rompe.

El mecanismo lo convierte en algo medible. Un precio que viene conteniendo al mercado desde hace
días acumuló tres cosas que un techo de 20 horas no tiene: (a) órdenes límite de salida de quien
quedó atrapado arriba y quiere salir a la par, (b) stops de los cortos que se abrieron contra ese
techo durante todos esos días, y (c) precios de liquidación del apalancamiento que se cargó por
debajo mientras el techo aguantaba. Las dos últimas son flujo OBLIGADO: cuando el precio los alcanza
se ejecutan a mercado, sin mirar precio y sin que nadie opine nada. La cantidad de ese flujo crece con
el tiempo que el nivel estuvo vigente, porque es el tiempo durante el cual se fue formando. Por eso se
mide directamente la ANTIGÜEDAD del extremo roto: cuántas barras pasaron desde que ese máximo (mínimo)
quedó puesto.

Quién pierde: el corto que vendió el techo de la semana porque aguantó las veces anteriores y cuyo
stop lo ejecuta el motor, no él; y el apalancado cargado debajo del nivel, liquidado por la misma
cascada. Por qué no se arbitra: la antigüedad del nivel no está en ningún indicador estándar — hay
que mirar en qué barra DENTRO de la ventana quedó el extremo, no cuánto vale — y la ventaja dura las
pocas horas en que el flujo obligado se descarga, así que exige entrar cuando la ruptura todavía
parece una más.

Qué NO es: no es compresión -> explosión (refutado acá: lo quieto sigue quieto). No se anticipa nada
ni se pide rango estrecho ni ATR bajo; la señal no existe hasta que el nivel ya se rompió, y lo único
que se afirma es que CONDICIONAL a la ruptura, el flujo que espera detrás es mayor si el nivel es
viejo. Tampoco es F011: ahí la discriminación venía del oi y de la cohorte de largos (y solo hay dato
desde 2021-12); acá es la estructura temporal del precio, con los 4 años de entrenamiento enteros.

Se mantiene el H1 de la fuente, que es su temporalidad declarada, porque el nivel es el mismo nivel
y el stop anclado al borde roto (k ATR por dentro) ya da R ~1% del precio: el costo de 0,12% queda
en ~11% de R, no en el 25-40% que hundiría a un stop de 1 ATR en H1. La ganancia no se fija: la
fuente dice "cuando pierdes la pierdes rápido y cuando ganas las dejas correr", y una cascada de
flujo obligado no tiene objetivo conocido, así que se acompaña con trailing.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F020_antiguedad",
    "mecanismo": "La fuente afirma que romper el máximo de una semana 'siempre es más fuerte' que romper "
                 "el de las últimas 20 velas, y su propia operativa lo acompaña (sus rupturas de pocas "
                 "velas dieron curva en sierra; las de niveles fuertes, curvas lineales). El mecanismo: un "
                 "precio que contuvo al mercado durante días acumuló órdenes límite de salida, stops de "
                 "los cortos abiertos contra él y precios de liquidación del apalancamiento cargado "
                 "debajo; los dos últimos son flujo OBLIGADO que se ejecuta a mercado sin mirar precio, y "
                 "su cantidad crece con el tiempo que el nivel estuvo vigente. Entonces se mide la "
                 "ANTIGÜEDAD del extremo roto: en qué barra de la ventana quedó puesto, no cuánto vale. "
                 "Pierde el corto que vendió el techo porque aguantó las veces anteriores (su stop lo "
                 "ejecuta el motor) y el apalancado liquidado por la misma cascada. No se arbitra porque "
                 "la antigüedad no está en ningún indicador estándar y la ventaja dura las pocas horas de "
                 "la descarga. No es compresión->explosión: no se pide rango estrecho ni ATR bajo y la "
                 "señal no existe hasta que el nivel ya se rompió. No es F011: ahí discriminaba el oi y la "
                 "cohorte de largos; acá, estructura temporal de precio, con los 4 años enteros.",
    "regla": "En 1h: si el cierre perfora por primera vez el máximo (mínimo) de las n barras previas y ese "
             "extremo quedó puesto hace al menos e barras, largo (corto) en la apertura siguiente; stop k "
             "ATR por dentro del nivel roto, trailing k ATR, cierre por tiempo a las 48 barras.",
    "prediccion": "E > +0,30% neto por operación en las 8 monedas, en entrenamiento y en walk-forward, con "
                  "acierto 30-42% y ganadora media al menos el doble de la perdedora (el trailing cobra la "
                  "descarga completa), y exceso sobre entradas al azar de igual dirección y duración "
                  "positivo en al menos 6 monedas. Las mismas rupturas con extremo joven (antigüedad < e) "
                  "deben rendir claramente menos: eso es lo que se está midiendo.",
    "refuta_si": "La expectativa no cae al relajar e hasta aceptar extremos jóvenes: entonces la "
                 "antigüedad no mide nada y esto es S1/Donchian otra vez, ya refutada. También la mata que "
                 "E <= 0, que no le gane al azar de igual dirección y duración, o que el exceso sea "
                 "negativo en más de 3 monedas.",
    "tf": "1h",
    "calentamiento": 420,      # 240 de la ventana más larga + holgura del ATR
    "variantes": [{"n": 168, "e": 72, "k": 3.0},
                  {"n": 168, "e": 120, "k": 3.0},
                  {"n": 240, "e": 72, "k": 3.0},
                  {"n": 168, "e": 72, "k": 4.0}],
    "fuente": "_fuentes/De 0 a GESTIONAR MILLONES en trading usando IA y StrategyQuant  Albert Tost.txt",
}

MAX_BARRAS = 48         # 2 días: el flujo obligado se descarga o no estaba


def _antiguedad(serie, n, buscar_max):
    """Barras transcurridas desde que quedó puesto el extremo de la ventana de n barras.

    argmax/argmin dan la PRIMERA aparición del extremo dentro de la ventana, que es justo lo que hace
    falta: desde esa barra el nivel no fue superado, porque es el extremo de la ventana."""
    pos = serie.rolling(n).apply(np.argmax if buscar_max else np.argmin, raw=True)
    return n - 1 - pos


def senales(df, n, e, k):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados. Todo lo de la barra i depende de barras <= i."""
    c, h, l = df["c"], df["h"], df["l"]
    a = atr(df)
    techo = h.rolling(n).max().shift(1)                          # el nivel vigente al cerrar i-1
    suelo = l.rolling(n).min().shift(1)
    vejez_techo = _antiguedad(h, n, True).shift(1)               # cuánto aguantó ese nivel
    vejez_suelo = _antiguedad(l, n, False).shift(1)
    sube = (c > techo) & ~(c.shift(1) > techo.shift(1))          # primera perforación
    cae = (c < suelo) & ~(c.shift(1) < suelo.shift(1))
    lado = np.zeros(len(df), dtype=int)
    lado[(sube & (vejez_techo >= e)).to_numpy()] = 1
    lado[(cae & (vejez_suelo >= e)).to_numpy()] = -1
    av, tv, sv = (x.to_numpy(float) for x in (a, techo, suelo))
    borde = np.where(lado > 0, tv, sv)                           # stop anclado al nivel, no a la entrada
    return [Senal(int(i), int(lado[i]),
                  sl=float(borde[i] - lado[i] * k * av[i]),
                  trail=float(k * av[i]), max_barras=MAX_BARRAS, tag="F020")
            for i in np.flatnonzero(lado)]
