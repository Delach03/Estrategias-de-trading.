"""F033 — Cuando la cohorte se va, el techo se va con ella (rama de F017_promediar).

Rama de F017_promediar. Entrenamiento 2020-23 de la madre: n=1005, E=+0,118%, PF=1,07,
acierto 38%, p_nulo 0,08, 6/8 monedas sobre el nulo. Falla C2 y C8.

QUÉ CAMBIA Y POR QUÉ
La madre usa media afirmación de la fuente. Toma de Grinblatt y Han que la cohorte de largos bajo
el agua tapa los rebotes y sostiene la caída, y deja afuera la otra mitad, que es el hallazgo 5 de
Baltzer, Jank y Smajlbegovic (2015) tal como lo dice la transcripción: "a sudden surge in forced
selling of loser assets (capitulation) PREDICTS A REVERSAL of the momentum strategy". El overhang no
dura para siempre: tiene un final, y ese final tiene signo contrario. F017 no tiene ninguna noción
de agotamiento — entra cuando la cohorte SE FORMA y aguanta 30 barras a ciegas, así que está
necesariamente del lado corto durante la descarga, que es el momento en que la fuente dice que el
signo se da vuelta.

Esta rama mide la MISMA cohorte con el MISMO dato, pero su desaparición en lugar de su formación.
`largos_cuentas` es una fracción de cuentas, por cabezas: si la cohorte que venía creciendo mientras
el precio caía se desploma desde su pico reciente, esas cuentas ya no están. Y si en el mismo tramo
el interés abierto se encogió fuerte para esa moneda, no es que rotaron de lado: el libro cerró. Una
caída de cuentas en largo con contracción del libro imprimiendo un mínimo nuevo es la lectura
mecánica más directa de "surge in forced selling of loser assets" que estos datos permiten.

EL ARGUMENTO NO ES EL DE F001 NI EL DE F009, Y ESO IMPORTA, porque las dos midieron comprar el
vaciamiento y las dos dieron negativo (F001 E=-0,342%; F009 E=-0,378% con p_nulo 0,99 y 0/8
monedas). Lo que ellas afirmaban es que el flujo vendedor OBLIGADO se agota y entonces el precio
rebota por falta de oferta forzada: eso está refutado en este laboratorio y no lo vuelvo a afirmar.
Lo que afirma F033 es otra cosa y se mide con otro dato: lo que desaparece no es el vendedor de
hoy, es el TECHO de mañana. Mientras la cohorte está atrapada hay una pared de órdenes de alivio
esperando arriba —el propio mecanismo de la madre— y cualquier rebote choca con ella. Cuando esas
cuentas salen (voluntariamente a pérdida o liquidadas), el eje de precios por encima queda LIBRE, y
el mismo flujo comprador que antes no movía nada ahora recorre sin resistencia. Ni F001 ni F009
podían ver esto: medían el flujo (liquidaciones, interés abierto), no QUIÉN QUEDÓ. La fracción de
cuentas en largo es el único dato de la serie que dice quién queda, y es exactamente el dato con el
que la madre construyó su mecanismo.

De ahí las tres condiciones, todas pedidas por el mecanismo antes de ver nada:
1. Tuvo que haber overhang: el precio cayó en el tramo de v barras y la fracción de cuentas en largo
   creció durante ese tramo. Sin cohorte construida no hay techo que quitar y esto sería reversión
   de volatilidad genérica (muerta en S3).
2. La cohorte se descarga de golpe: la caída de la fracción desde su pico de v barras está en el
   percentil q de su propia historia de 180 barras. La fuente califica de SÚBITA a la capitulación,
   no de grande a la construcción: por eso el extremo se exige acá y no en el paso 1 (y F031 ya
   mostró que exigir extrema la construcción no era el camino).
3. El libro se encogió: el cambio de `oi` en las últimas 3 barras está en el percentil bajo
   simétrico de su propia historia. Esto separa cierres de rotación: si las cuentas se dieran vuelta
   en lugar de irse, el oi no caería.
Y la barra tiene que imprimir el mínimo de las v barras: la descarga se reconoce porque el precio
hizo el extremo, no porque el dato se movió solo.

Solo LARGOS, y eso también lo pide la fuente, no el entrenamiento: el hallazgo 4 de Baltzer es la
asimetría del lado perdedor ("momentum continuation is particularly strong among LOSING assets where
retail investors are trapped underwater") y el hallazgo 5 habla de forced selling de losers. El
espejo (cortos capitulando en una subida) no está en la fuente y además es el lado flaco en cripto.

Salida: stop bajo el mínimo de la barra de descarga menos 0,5 ATR —el único precio donde la tesis es
falsa, porque si el forzado perfora el extremo que acaba de imprimir, la cohorte no terminó de
salir— y trailing de 2 ATR con vigencia de 30 barras, igual que la madre. El trailing acá es además
lo que la PARTE 3 de la fuente recomienda explícitamente para no cortar temprano la deriva.

Qué NO es. No es F009_desagote: ahí la señal era el percentil de purga del oi sobre un libro cargado
con el oi frenando, en 1h, sin ninguna cohorte identificada y con objetivo al 0,618 del tramo; acá
la señal es la fuga de las CUENTAS que la madre venía siguiendo, el oi es corroboración de que
cerraron y no rotaron, y no hay objetivo. No es F001 (no mira cascadas ni intenta absorber flujo
obligado). No es F029/F030/F031: esas tres cambian cómo se detecta la cohorte al formarse; esta mide
su final y opera el otro lado. No toca funding (F027) ni volatilidad esperada (F028).

Nota de muestra: `oi` y `largos_cuentas` arrancan en 2020-09 (BTC) y 2021-12 (las 7 alts); la
descarga es un evento raro, así que la muestra es el riesgo principal frente a C1.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F033_promediar_descarga",
    "deriva_de": "F017_promediar",
    "fuente": "_fuentes/Conductual Disposition Effect Odean Momentum Lecture.txt",
    "mecanismo": "F017 usa media afirmación de la fuente: que la cohorte de largos bajo el agua tapa los "
                 "rebotes, y deja afuera el hallazgo 5 de Baltzer et al. (2015), 'a sudden surge in forced "
                 "selling of loser assets (capitulation) predicts a reversal of the momentum strategy'. La "
                 "madre no tiene noción de agotamiento: entra cuando la cohorte se forma y aguanta 30 barras "
                 "a ciegas, así que está corta durante la descarga, que es cuando la fuente dice que el "
                 "signo se da vuelta. Esta rama mide la MISMA cohorte con el MISMO dato, pero su "
                 "desaparición: largos_cuentas es una fracción por cabezas, y si la cohorte que creció "
                 "mientras el precio caía se desploma desde su pico reciente y además el interés abierto se "
                 "encogió fuerte para esa moneda, esas cuentas no rotaron de lado: cerraron. El argumento NO "
                 "es el de F001 ni el de F009 (comprar el vaciamiento porque el flujo obligado se agota: eso "
                 "ya se midió negativo acá y no lo repito). Lo que desaparece no es el vendedor de hoy, es "
                 "el TECHO de mañana: mientras la cohorte está atrapada hay una pared de órdenes de alivio "
                 "esperando arriba —el propio mecanismo de la madre— y todo rebote choca con ella; cuando "
                 "esas cuentas salen, el eje de precios por encima queda libre y el mismo flujo comprador "
                 "recorre sin resistencia. F001 y F009 medían el flujo (liquidaciones, oi) y no podían ver "
                 "quién QUEDÓ; la fracción de cuentas en largo es el único dato que lo dice. Solo largos, "
                 "por la asimetría del lado perdedor que declara el hallazgo 4 de la misma fuente. Pierde el "
                 "que compró el techo creyendo que la cohorte seguía sosteniendo la oferta.",
    "regla": "En 4h, solo largos: si en las últimas v barras el precio cayó y la fracción de cuentas en "
             "largo había crecido, y en esta barra esa fracción cayó desde su pico de v barras una magnitud "
             "en el percentil q de su propia historia de 180 barras, el cambio de oi de las últimas 3 barras "
             "está en el percentil bajo simétrico de la suya y la barra imprime el mínimo de las v barras -> "
             "largo en la apertura siguiente; stop 0,5 ATR bajo ese mínimo, trailing 2 ATR, vigencia 30 "
             "barras.",
    "prediccion": "Evento raro: n entre 120 y 350 en las 8 monedas (el riesgo principal es C1 en el "
                  "walk-forward) con E > +0,50% neto y PF >= 1,30, acierto 40-50% y ganancia media al menos "
                  "el doble de la pérdida media, porque el precio recorre el tramo que la cohorte tapaba. "
                  "Exceso sobre entradas al azar de igual dirección y duración > +0,40% con p < 0,05 y >= 6 "
                  "de 8 monedas sobre el nulo: tiene que ganarle a comprar al azar, no al mercado.",
    "refuta_si": "Quitar la condición 1 (que la cohorte se hubiera construido durante la caída) no cambia la "
                 "expectativa: entonces esto no es la descarga de un overhang sino reversión de volatilidad "
                 "genérica, ya negativa en S3. También la mata que quitar la contracción de oi no cambie nada "
                 "(la fuga del cociente era rotación y no cierre), que las operaciones mueran por el stop "
                 "bajo el mínimo de la descarga más seguido que por trailing (el forzado no había terminado: "
                 "sería F001 otra vez, y entonces la capitulación en cripto se sigue a sí misma y la "
                 "generalización desde acciones alemanas no se traslada) o que la expectativa sea mejor con q "
                 "bajo, es decir con fugas chicas: la fuente califica de SÚBITA a la capitulación, y si "
                 "cualquier salida de cuentas sirve, lo que se está operando es un rebote cualquiera.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"v": 18, "q": 0.90},
                  {"v": 18, "q": 0.95},
                  {"v": 30, "q": 0.90},
                  {"v": 12, "q": 0.90}],
}

VENTANA_PCT = 180       # 30 días de 4h: qué es una fuga súbita y una contracción de libro para ESTA moneda
J_OI = 3                # 12 h: la ventana en que se reconoce que el libro se encogió, no una barra sola
K_SL = 0.5              # bajo el extremo que acaba de imprimir el forzado: ahí la tesis es falsa
K_TRAIL = 2.0           # igual que la madre; la fuente pide trailing para no cortar la deriva
MAX_BARRAS = 30         # igual que la madre
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, v, q):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, largos_*, funding (NaN donde no hay dato).

    Todo con barras <= i. Sin dato de cuentas o de oi las comparaciones dan False y no hay señal."""
    c, l, oi = df["c"], df["l"], df["oi"]
    a = atr(df)
    multitud = df["largos_cuentas"]
    minimo = max(3, v // MIN_P)

    # 1. Hubo overhang: el precio cayó en el tramo y la fracción de cuentas en largo creció en él.
    pico = multitud.shift(1).rolling(v, min_periods=minimo).max()
    construyo = (c < c.shift(v)) & (pico > multitud.shift(v))

    # 2. La cohorte se descarga de golpe: la fuga desde el pico, grande para la propia moneda.
    fuga = pico - multitud
    corte = fuga.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1)

    # 3. El libro se encogió: cerraron, no rotaron de lado.
    previo = oi.shift(J_OI)
    purga = ((oi - previo) / previo).where(previo > 0)
    piso = purga.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(1.0 - q).shift(1)

    # y el precio imprimió el extremo acá: la descarga se reconoce en el mínimo, no en el dato solo.
    extremo = l <= l.rolling(v).min()

    cap = construyo & (fuga >= corte) & (purga < 0) & (purga <= piso) & extremo
    # solo el cruce: la descarga es un evento, no un estado que se sostiene
    nuevo = (cap & ~cap.shift(1, fill_value=False)).to_numpy()

    lv, av = l.to_numpy(float), a.to_numpy(float)
    return [Senal(int(i), 1, sl=float(lv[i] - K_SL * av[i]), trail=float(K_TRAIL * av[i]),
                  max_barras=MAX_BARRAS, tag="F033")
            for i in np.flatnonzero(nuevo)]
