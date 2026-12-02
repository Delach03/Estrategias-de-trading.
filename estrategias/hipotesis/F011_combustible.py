"""F011 — De qué lado está el combustible: apalancamiento nuevo y la ruptura que lo alcanza.

Una ruptura de rango no tiene ninguna propiedad por sí misma (S1 Donchian murió, y bien). Lo que
cambia todo es si del otro lado del borde hay o no un precio donde el motor de liquidación se
enciende. Eso no se deduce del gráfico, pero sí de dos datos que publica el exchange:

- `oi` en monedas sube fuerte en n barras = se abrieron posiciones NUEVAS apalancadas, y se abrieron
  a los precios de esas n barras. Sus liquidaciones quedan agrupadas a cierta distancia de ahí,
  porque todas se tomaron en la misma zona.
- `largos_cuentas` (la fracción de TODAS las cuentas en largo, que es la multitud, la cohorte
  liquidable) dice de qué lado se abrieron. Si la multitud rotó a largo mientras el libro crecía, el
  combustible está DEBAJO de la zona. Si rotó a corto, está ARRIBA.

Entonces la ruptura del borde hacia donde está el combustible no es una ruptura cualquiera: es una
ruptura que, si avanza un poco más, va a recibir órdenes de venta (o de compra) que el motor manda a
mercado sin mirar precio y que no dependen de que nadie opine nada. La ruptura del borde OPUESTO no
tiene nada detrás, y no se opera. El mismo patrón de precio, dos estados del libro completamente
distintos: esa es la discriminación que a S1 le faltaba.

Quién pierde: el apalancado que entró tarde en la zona de construcción y cuya salida la ejecuta el
motor de liquidación, no él. Además el que le puso el stop al lado, por la misma razón.

Por qué no se arbitra: hay que medir el crecimiento del libro contra la escala de cada moneda (el
`oi` en monedas no es comparable entre monedas ni en el tiempo), hay que cruzarlo con la rotación de
la cohorte liquidable, y hay que comprar/vender el borde justo cuando la ruptura todavía parece
falsa. Y el combustible se agota: la ventaja dura las pocas barras de la cascada, no más.

Qué NO es: no es compresión de volatilidad esperando explosión (refutado en este laboratorio: lo
quieto sigue quieto). Acá no hay ninguna condición de rango estrecho ni de ATR bajo; lo que se
acumula es APALANCAMIENTO, no quietud, y no se anticipa la ruptura: se la acompaña una vez ocurrida.
Tampoco es F009, que operaba el oi DERRUMBÁNDOSE (cascada ya terminada, entrada a contramano): acá
el oi SUBE y la entrada va con la ruptura, antes de que la cascada ocurra.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F011_combustible",
    "mecanismo": "Una ruptura de rango no vale nada sola (S1 murió). Lo que decide es si del otro lado del "
                 "borde hay un precio donde se enciende el motor de liquidación, y eso lo dicen dos datos: "
                 "el oi en monedas subiendo fuerte en n barras = posiciones nuevas apalancadas abiertas a "
                 "los precios de esa zona, con sus liquidaciones agrupadas; y largos_cuentas (la multitud, "
                 "la cohorte liquidable) diciendo de qué lado se abrieron. Si la multitud rotó a largo "
                 "mientras el libro crecía, el combustible está DEBAJO. Romper hacia el combustible es "
                 "romper hacia órdenes que el motor manda a mercado sin mirar precio; romper el borde "
                 "opuesto no tiene nada detrás y no se opera. Pierde el apalancado que entró tarde en la "
                 "zona y cuya salida la ejecuta el motor, no él. No se arbitra porque exige normalizar el "
                 "crecimiento del libro contra la escala de cada moneda, cruzarlo con la rotación de la "
                 "cohorte liquidable y tomar el borde cuando la ruptura todavía parece falsa. No es "
                 "compresión->explosión (no hay condición de rango estrecho: lo que se acumula es "
                 "apalancamiento) ni F009 (ahí el oi se derrumbaba y se entraba a contramano).",
    "regla": "En 4h: cambio del oi en n barras por encima de su percentil q de 180 barras (libro creciendo) "
             "y rotación de largos_cuentas en esas n barras mayor en magnitud que su mediana histórica; si "
             "la multitud rotó a LARGO y el cierre perfora por primera vez el mínimo de las n barras -> "
             "corto; si rotó a CORTO y supera el máximo -> largo. Entrada en la apertura siguiente, stop "
             "0,75 ATR del lado interno del borde roto, trailing 1,25 ATR, vigencia 12 barras.",
    "prediccion": "E > +0,40% neto por operación en las 8 monedas en ambos tramos, con acierto 35-45% y "
                  "ganadoras al menos el doble de grandes que las perdedoras (el trailing cobra la cascada "
                  "completa), y exceso sobre entradas al azar de igual dirección y duración > +0,25% en al "
                  "menos 6 de las 8 monedas. Los dos lados positivos, con el corto más numeroso: la "
                  "multitud de cripto rota a largo mucho más seguido que a corto.",
    "refuta_si": "Las rupturas del borde OPUESTO al combustible rinden lo mismo: entonces el oi y la "
                 "rotación no discriminan nada y esto es S1 otra vez, ya refutada. También la mata que la "
                 "expectativa no caiga al sacar la condición de crecimiento del libro (sería momentum de "
                 "ruptura puro), que gane el lado contrario (querría decir que el apalancamiento nuevo es "
                 "defensa del borde y no combustible) o que el exceso sobre el nulo sea <= 0 en más de 3 "
                 "monedas.",
    "tf": "4h",
    "calentamiento": 450,
    "variantes": [{"n": 24, "q": 0.85},
                  {"n": 24, "q": 0.92},
                  {"n": 12, "q": 0.85},
                  {"n": 48, "q": 0.85}],
}

VENTANA_PCT = 180       # 30 días de 4h: la escala de crecimiento del libro propia de la moneda
K_SL = 0.75             # del lado interno del borde: volver a la zona es que el combustible no prendió
K_TRAIL = 1.25          # la cascada no tiene objetivo conocido; se acompaña y se protege
MAX_BARRAS = 12         # 2 días: el combustible se consume rápido o no estaba
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, n, q):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, largos_*, funding (NaN donde no hay dato).

    Todo con barras <= i. Sin dato de oi ni de las cuentas no hay señal (NaN compara False)."""
    c, oi, multitud = df["c"], df["oi"], df["largos_cuentas"]
    a = atr(df)
    previo = oi.shift(n)
    crece = ((oi - previo) / previo).where(previo > 0)           # apalancamiento nuevo, en fracción
    corte = crece.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1)
    giro = multitud - multitud.shift(n)                          # qué lado abrió ese apalancamiento
    umbral = giro.abs().rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).median().shift(1)
    libro = crece >= corte
    techo = df["h"].rolling(n).max().shift(1)                    # bordes de la zona de construcción
    piso = df["l"].rolling(n).min().shift(1)
    cae = (c < piso) & ~(c.shift(1) < piso.shift(1))             # primera perforación del borde
    sube = (c > techo) & ~(c.shift(1) > techo.shift(1))
    lado = np.zeros(len(df), dtype=int)
    lado[(libro & (giro >= umbral) & cae).to_numpy()] = -1       # abrieron largos: combustible abajo
    lado[(libro & (giro <= -umbral) & sube).to_numpy()] = 1      # abrieron cortos: combustible arriba
    av, tv, pv = (x.to_numpy(float) for x in (a, techo, piso))
    borde = np.where(lado < 0, pv, tv)
    return [Senal(int(i), int(lado[i]), sl=float(borde[i] - lado[i] * K_SL * av[i]),
                  trail=float(K_TRAIL * av[i]), max_barras=MAX_BARRAS, tag="F011")
            for i in np.flatnonzero(lado)]
