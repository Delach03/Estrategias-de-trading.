"""F030 — Promediar es INSISTIR, y la fracción de cuentas sube también cuando se va el otro lado.

Rama de F017_promediar. Entrenamiento 2020-23 de la madre: n=1005, E=+0,118%, PF=1,07,
acierto 38%, p_nulo 0,08, 6/8 monedas. Falla C2 y C8.

QUÉ CAMBIA Y POR QUÉ — dos problemas de MEDICIÓN de la madre, los dos del mismo origen.

F017 detecta la cohorte con un solo número: la rotación de `largos_cuentas` entre la barra i-n y
la barra i, exigida grande para esa moneda (percentil 0,85 de 180 barras). Ese número tiene dos
defectos que no son de calibración sino de qué está midiendo.

1. `largos_cuentas` es un COCIENTE (cuentas en largo / cuentas con posición). Sube por dos razones
   económicamente opuestas: porque entraron cuentas nuevas al largo (numerador: es la cohorte que
   promedia a la baja, que es la que queremos) o porque se fueron las cuentas del lado corto
   (denominador: los cortos cerraron con ganancia durante la caída, que es el efecto disposición
   del OTRO lado y no deja a nadie atrapado). Las dos dan la misma rotación positiva y F017 las
   trata igual. Lo que las separa es el interés abierto: si entra apalancamiento NUEVO, el oi
   crece; si lo que pasó es que un lado cerró, el oi no crece. Esta rama exige que el oi haya
   crecido en el mismo tramo y más de lo normal para esa moneda (contra la mediana de sus propios
   crecimientos de n barras en 180 barras), tanto para el caso bajista como para el alcista: en
   los dos, el lado que queda atrapado se está CONSTRUYENDO, y construirlo abre contratos.
2. Un salto puntual no es promediar. El efecto disposición que documenta Odean (1998) es una
   conducta REPETIDA: el minorista agrega en cada nuevo mínimo, no una vez. Y de eso depende lo
   único que hace explotable al overhang: que los precios de entrada queden APILADOS a lo largo
   del tramo en vez de concentrados en una barra. Una rotación de un solo salto puede ser un dato
   mal publicado, una liquidación del otro lado o una noticia; doce barras de la multitud sumando
   largos mientras el precio baja no puede ser otra cosa que promediar a la baja.

Entonces la medición cambia de MAGNITUD a PERSISTENCIA: en vez de pedir que la rotación acumulada
esté en el percentil alto, se cuenta en cuántas de las últimas n barras el precio cerró más abajo
Y la fracción de cuentas en largo subió (espejo: el precio cerró más arriba y la fracción bajó), y
se pide que eso haya pasado en al menos m de las n barras. Es otra forma de mirar la MISMA cohorte
—no otro dato de posicionamiento, no otro activo, no otra temporalidad— y predice algo distinto:
la madre premia el tamaño de la rotación, esta premia su terquedad.

Por qué la persistencia debería ser mejor señal que la magnitud: la fuerza que explota el
mecanismo es la densidad de puntos de equilibrio en el camino del precio, no cuántas cuentas hay.
Una cohorte que se formó insistiendo en diez barras distintas deja oferta de alivio distribuida en
todo el tramo (cada rebote choca con otro grupo llegando a la par) y deja a cada cuenta con el
margen más cerca que la anterior. Una que entró de golpe deja un solo nivel que el precio salta.

El resto queda igual que F017 a propósito (tramo >= 1,5 ATR, entrada a favor del tramo, stop 2 ATR,
trailing 2 ATR, vigencia 30 barras): la diferencia tiene que ser atribuible a cómo se mide la
cohorte, no a la salida. No toca funding (F027), ni dimensiona por volatilidad esperada (F028), ni
compara cohortes entre sí (F008): el oi acá no es señal de dirección, es la prueba de que la
rotación del cociente fue gente entrando y no gente yéndose.

Nota de muestra: `oi` y `largos_cuentas` arrancan en 2020-09 para BTC y 2021-12 para las 7 alts.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F030_promediar_insistencia",
    "deriva_de": "F017_promediar",
    "mecanismo": "Dos defectos de MEDICIÓN de F017, no de calibración. (1) largos_cuentas es un cociente: "
                 "sube porque entran cuentas nuevas al largo (la cohorte que promedia a la baja, la que "
                 "queremos) o porque se van las del lado corto que cerraron con ganancia (el efecto "
                 "disposición del otro lado, que no deja a nadie atrapado). F017 las trata igual; lo que las "
                 "separa es el interés abierto, porque el apalancamiento nuevo abre contratos y un cierre "
                 "no. Se exige entonces que el oi haya crecido en el tramo y más que lo normal de esa moneda "
                 "(mediana de sus propios crecimientos de n barras en 180), en los dos casos: el lado que "
                 "queda atrapado se está construyendo. (2) Promediar es una conducta REPETIDA (Odean 1998): "
                 "el minorista agrega en cada nuevo mínimo, y de eso depende lo único explotable, que los "
                 "precios de equilibrio queden apilados a lo largo del tramo y no en una sola barra. Por eso "
                 "la medición pasa de MAGNITUD a PERSISTENCIA: en cuántas de las últimas n barras el precio "
                 "cerró más abajo Y la fracción de cuentas en largo subió (espejo arriba), exigiendo al "
                 "menos m de n. Una cohorte formada insistiendo deja oferta de alivio distribuida en todo el "
                 "tramo —cada rebote choca con otro grupo llegando a la par— y cada cuenta con su "
                 "liquidación más cerca que la anterior; una que entró de golpe deja un solo nivel que el "
                 "precio saltea. Pierde el que promedia a la baja apalancado, igual que la madre. No se "
                 "arbitra porque hay que leer el cociente como flujo, desambiguarlo con el oi y operar a "
                 "favor de lo que ya cayó. El oi acá no da dirección (eso fue F009 y F011): prueba que la "
                 "rotación fue gente entrando y no gente yéndose.",
    "regla": "En 4h: si el tramo de n barras movió >= 1,5 ATR, en al menos m de esas n barras el precio "
             "bajó mientras largos_cuentas subía (espejo para el alcista), y el oi creció en el tramo por "
             "encima de la mediana de sus crecimientos de n barras en 180 barras -> entrada en la apertura "
             "siguiente a favor del tramo; stop 2 ATR, trailing 2 ATR, vigencia 30 barras.",
    "prediccion": "Menos operaciones que la madre y más limpias: n entre 250 y 600 en las 8 monedas con "
                  "E > +0,35% neto y PF >= 1,20, acierto 35-45% y ganancia media al menos el doble de la "
                  "pérdida media. Exceso sobre entradas al azar de igual dirección y duración > +0,30% con "
                  "p < 0,05 y >= 6 de 8 monedas sobre el nulo. Las descartadas por el filtro de oi (rotación "
                  "grande sin apalancamiento nuevo) deberían tener expectativa <= 0: son el otro lado "
                  "cerrando, no una cohorte atrapada.",
    "refuta_si": "Exigir crecimiento de oi no cambia la expectativa: querría decir que la rotación del "
                 "cociente ya era entrada de cuentas nuevas y que la ambigüedad numerador/denominador no "
                 "existe en los datos. También la mata que contar barras de insistencia rinda igual o peor "
                 "que la magnitud acumulada de la madre con la misma muestra (el apilado de precios de "
                 "entrada no agrega nada sobre el tamaño de la cohorte), o que la expectativa caiga al subir "
                 "m, que es lo contrario de lo que predice el mecanismo: más terquedad, más overhang.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"n": 12, "m": 7},
                  {"n": 12, "m": 5},
                  {"n": 18, "m": 10},
                  {"n": 8, "m": 5}],
}

VENTANA_MED = 180       # 30 días de 4h: qué es un crecimiento de oi normal para ESTA moneda
MOV_MIN = 1.5           # el tramo tiene que haberlos dejado bajo el agua de verdad, medido en ATR
K_SL = 2.0              # igual que la madre
K_TRAIL = 2.0           # igual que la madre
MAX_BARRAS = 30         # igual que la madre
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, n, m):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, largos_*, funding (NaN donde no hay dato).

    Todo con barras <= i. Sin dato las comparaciones dan False: las barras sin publicación no
    cuentan como insistencia y sin oi no hay señal."""
    c = df["c"]
    a = atr(df)
    multitud = df["largos_cuentas"]
    paso = multitud.diff()
    minimo = max(3, n // 2)

    # Terquedad: cuántas barras del tramo la multitud sumó largos mientras el precio cerraba abajo.
    suma_contra = ((c < c.shift(1)) & (paso > 0)).rolling(n, min_periods=minimo).sum()
    resta_contra = ((c > c.shift(1)) & (paso < 0)).rolling(n, min_periods=minimo).sum()

    # Apalancamiento NUEVO: el lado que queda atrapado se construye, y construirlo abre contratos.
    oi = df["oi"]
    crece = oi / oi.shift(n) - 1.0
    normal = crece.rolling(VENTANA_MED, min_periods=VENTANA_MED // MIN_P).median().shift(1)
    nuevo = (crece > 0.0) & (crece > normal)

    tramo = c - c.shift(n)
    material = tramo.abs() >= MOV_MIN * a
    pozo = (tramo < 0) & (suma_contra >= m) & material & nuevo
    techo = (tramo > 0) & (resta_contra >= m) & material & nuevo

    lado = np.zeros(len(df), dtype=int)
    # solo el cruce: el evento es que la cohorte termine de formarse, no que siga formada
    lado[(pozo & ~pozo.shift(1, fill_value=False)).to_numpy()] = -1
    lado[(techo & ~techo.shift(1, fill_value=False)).to_numpy()] = 1
    cv, av = c.to_numpy(float), a.to_numpy(float)
    return [Senal(int(i), int(lado[i]), sl=float(cv[i] - lado[i] * K_SL * av[i]),
                  trail=float(K_TRAIL * av[i]), max_barras=MAX_BARRAS, tag="F030")
            for i in np.flatnonzero(lado)]
