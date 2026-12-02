"""F031 — Lo que tiene que ser extremo no es la rotación: es el libro atrapado contra el flujo.

Rama de F017_promediar. Entrenamiento 2020-23 de la madre: n=1005, E=+0,118%, PF=1,07,
acierto 38%, p_nulo 0,08, 6/8 monedas. Falla C2 y C8.

QUÉ CAMBIA Y POR QUÉ
F017 pone todo el peso del estado en una sola exigencia: que la rotación de las cuentas sea GRANDE
para esa moneda (percentil 0,85 de 180 barras). Eso supone que una cohorte grande mueve el precio,
y es justamente el paso que el mecanismo no tiene derecho a dar. El overhang de los que llegan a la
par y las liquidaciones de los que promediaron no empujan el precio por ser muchos: empujan si lo
que tienen que deshacer es grande comparado con el flujo que puede absorberlo. Esa es la lección de
la literatura de impacto de mercado (Kyle 1985; Almgren y Chriss 2000): el costo —y por lo tanto el
desplazamiento— de liquidar una posición depende del tamaño de la posición MEDIDO EN UNIDADES DE
FLUJO, no en unidades absolutas. Diez mil cuentas atrapadas en un libro que rota todos los días no
mueven nada; las mismas diez mil en un libro que necesitaría una semana de volumen para darse
vuelta son una cascada esperando el disparador.

Así que esta rama invierte dónde está la exigencia:

- La rotación de `largos_cuentas` solo tiene que tener el SIGNO contrario al tramo de precio. Sigue
  siendo la firma del efecto disposición (compraron la caída / vendieron la subida), pero deja de
  pedirse extrema. Es la condición cualitativa: existe una cohorte del lado equivocado.
- Lo que tiene que ser extremo es la CARGA: cuánto libro abierto hay comparado con el flujo que lo
  puede absorber. Se mide sin unidades, como pide la asimetría de escala entre monedas:

      carga = (oi / mediana_180(oi)) / (volumen_medio_30b / mediana_180(volumen_medio_30b))

  es decir el interés abierto respecto de su propio nivel normal, dividido por el flujo reciente
  respecto de SU nivel normal. Carga alta = el libro creció más que la capacidad de absorberlo.
  Cualquier factor constante de unidades se cancela, y cada moneda se compara consigo misma.
- Y la carga tiene que haber CRECIDO durante el mismo tramo (carga de hoy > carga de n barras
  atrás): lo que atrapa gente es un libro que se infló mientras el precio iba en contra, no un
  libro que ya venía inflado y se está desarmando solo.

Esto es una afirmación distinta de la de la madre y contrastable contra ella: F017 dice "cuando
muchas cuentas se pasan al lado equivocado, la tendencia sigue"; F031 dice "cuando hay cuentas del
lado equivocado y el libro que deben deshacer es grande contra el flujo del momento, la tendencia
sigue — y cuántas sean es casi indiferente". Si F031 funciona con la rotación apenas de signo, la
variable que importaba nunca fue el percentil de la rotación.

Qué NO es. No es F007_sobrecarga: ahí el oi servía para saber si el lado cargado ya se había
purgado y la señal la daba el funding en percentil alto. No es F009 ni F011: el oi no da dirección
ni mide combustible por su cambio en barras recientes, y no hay ruptura de rango. No es F005_quietud
ni el radar de magnitud: el volumen entra como DENOMINADOR de capacidad de absorción, no como
predictor de rango (y el laboratorio ya midió que la compresión no anticipa explosión, lo cual es
irrelevante acá: no se predice movimiento, se predice quién no puede salir sin pagarlo).

La salida queda igual que en F017 (stop 2 ATR, trailing 2 ATR, vigencia 30 barras) para que la
diferencia sea atribuible a dónde está puesta la exigencia.

Nota de muestra y de calentamiento: `oi` y `largos_cuentas` arrancan en 2020-09 (BTC) y 2021-12
(las 7 alts). El percentil de la carga necesita 180 barras de una serie que a su vez necesita su
mediana de 180 y su media de 30, así que el calentamiento tiene que cubrir ~420 barras: se fija 700.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F031_promediar_carga",
    "deriva_de": "F017_promediar",
    "mecanismo": "F017 exige que la rotación de largos_cuentas sea GRANDE para la moneda y supone que una "
                 "cohorte grande mueve el precio. Ese es el paso que el mecanismo no tiene derecho a dar: el "
                 "overhang de los que llegan a la par y las liquidaciones de los que promediaron no empujan "
                 "por ser muchos, empujan si lo que deben deshacer es grande contra el flujo que puede "
                 "absorberlo (Kyle 1985; Almgren y Chriss 2000: el desplazamiento de liquidar depende del "
                 "tamaño medido en unidades de flujo). Diez mil cuentas atrapadas en un libro que rota todos "
                 "los días no mueven nada; las mismas en un libro que necesita una semana de volumen para "
                 "darse vuelta son una cascada esperando disparador. Entonces se invierte la exigencia: la "
                 "rotación de las cuentas solo necesita el SIGNO contrario al tramo de precio (existe una "
                 "cohorte del lado equivocado, firma del efecto disposición) y lo que tiene que ser extremo "
                 "es la CARGA, sin unidades: oi respecto de su mediana de 180 barras dividido por el volumen "
                 "medio de 30 barras respecto de SU mediana de 180, es decir cuánto creció el libro contra "
                 "cuánto creció la capacidad de absorberlo, cada moneda contra sí misma. Además la carga "
                 "tiene que haber crecido durante el mismo tramo: lo que atrapa gente es un libro que se "
                 "infló mientras el precio iba en contra, no uno que ya venía inflado y se desarma solo. "
                 "Afirmación contrastable contra la madre: si esto funciona con la rotación apenas de signo, "
                 "el percentil de la rotación nunca fue la variable que importaba. Distinto de F007 (el oi "
                 "para saber si el lado cargado se purgó, con el funding dando la señal) y de F009/F011 (el "
                 "oi como dirección o como combustible de una ruptura). El volumen entra como denominador de "
                 "capacidad de absorción, no como predictor de rango.",
    "regla": "En 4h: si el tramo de n barras movió >= 1,5 ATR, la rotación de largos_cuentas tiene signo "
             "contrario al tramo, y la carga (oi relativo a su mediana de 180 barras sobre volumen medio de "
             "30 barras relativo a la suya) está por encima de su percentil q de 180 barras y creció durante "
             "el tramo -> entrada en la apertura siguiente a favor del tramo; stop 2 ATR, trailing 2 ATR, "
             "vigencia 30 barras.",
    "prediccion": "E > +0,35% neto por operación y PF >= 1,20 en las 8 monedas con n entre 300 y 800, "
                  "acierto 35-45% y ganancia media al menos el doble de la pérdida media. Exceso sobre "
                  "entradas al azar de igual dirección y duración > +0,30% con p < 0,05 y >= 6 de 8 monedas "
                  "sobre el nulo. Y la predicción que la distingue de la madre: la expectativa tiene que "
                  "subir al subir q (más carga, más impacto al deshacerla) y quedar casi igual si se le "
                  "agrega de vuelta el percentil alto de rotación de F017.",
    "refuta_si": "La expectativa no cambia con q, o es igual a la de la madre: eso diría que la carga contra "
                 "el flujo no agrega nada sobre el tamaño de la rotación y que el impacto de mercado no es "
                 "el canal. También la mata que la carga alta funcione sin la condición de signo de la "
                 "rotación (sería un filtro de régimen de apalancamiento, no una cohorte atrapada: cualquier "
                 "dirección serviría) o que el resultado se dé vuelta al exigir que la carga haya CAÍDO en "
                 "el tramo, que es lo contrario de lo que predice el mecanismo.",
    "tf": "4h",
    "calentamiento": 700,
    "variantes": [{"n": 12, "q": 0.80},
                  {"n": 12, "q": 0.90},
                  {"n": 6, "q": 0.80},
                  {"n": 24, "q": 0.80}],
}

VENTANA_NORMAL = 180    # 30 días de 4h: qué es un libro y un flujo normales para ESTA moneda
VENTANA_FLUJO = 30      # 5 días: el flujo que de verdad está disponible para absorber el libro
MOV_MIN = 1.5           # el tramo tiene que haberlos dejado bajo el agua de verdad, medido en ATR
K_SL = 2.0              # igual que la madre
K_TRAIL = 2.0           # igual que la madre
MAX_BARRAS = 30         # igual que la madre
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, n, q):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, largos_*, funding (NaN donde no hay dato).

    Todo con barras <= i. Sin oi la carga queda NaN y no hay señal."""
    c = df["c"]
    a = atr(df)
    multitud = df["largos_cuentas"]
    rota = multitud - multitud.shift(n)

    # Carga sin unidades: el libro contra su normal, dividido por el flujo contra el suyo.
    oi = df["oi"]
    libro_normal = oi.rolling(VENTANA_NORMAL, min_periods=VENTANA_NORMAL // MIN_P).median()
    flujo = df["vol"].rolling(VENTANA_FLUJO, min_periods=VENTANA_FLUJO // MIN_P).mean()
    flujo_normal = flujo.rolling(VENTANA_NORMAL, min_periods=VENTANA_NORMAL // MIN_P).median()
    libro = oi / libro_normal.where(libro_normal > 0)
    capacidad = flujo / flujo_normal.where(flujo_normal > 0)
    carga = libro / capacidad.where(capacidad > 0)
    corte = carga.rolling(VENTANA_NORMAL, min_periods=VENTANA_NORMAL // MIN_P).quantile(q).shift(1)
    # el libro se infló MIENTRAS el precio iba en contra: no es un libro viejo desarmándose
    apretado = (carga >= corte) & (carga > carga.shift(n))

    tramo = c - c.shift(n)
    material = tramo.abs() >= MOV_MIN * a
    # la rotación solo aporta el signo: existe una cohorte del lado equivocado
    pozo = (tramo < 0) & (rota > 0) & material & apretado
    techo = (tramo > 0) & (rota < 0) & material & apretado

    lado = np.zeros(len(df), dtype=int)
    lado[(pozo & ~pozo.shift(1, fill_value=False)).to_numpy()] = -1
    lado[(techo & ~techo.shift(1, fill_value=False)).to_numpy()] = 1
    cv, av = c.to_numpy(float), a.to_numpy(float)
    return [Senal(int(i), int(lado[i]), sl=float(cv[i] - lado[i] * K_SL * av[i]),
                  trail=float(K_TRAIL * av[i]), max_barras=MAX_BARRAS, tag="F031")
            for i in np.flatnonzero(lado)]
