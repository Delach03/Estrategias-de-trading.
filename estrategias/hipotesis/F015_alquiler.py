"""F015 — La tendencia que paga el otro lado: ir con el precio cuando el que paga carry es el que pierde.

En un perpetuo hay un dato que no existe en ningún otro mercado: cada 8 h el exchange publica QUIÉN
le está pagando a quién por estar posicionado. Y hay un estado del mundo que combina las dos únicas
cosas que fuerzan una salida:

1. **El precio se mueve en una dirección de forma sostenida** (tendencia larga de n barras, y
   tendencialidad alta —el recorrido neto es una fracción grande del recorrido total, no un
   zigzag—). La tendencialidad es medible y es distinta de la magnitud: dice si el movimiento fue
   un camino o un ruido del mismo tamaño.
2. **El funding acumulado de ese mismo tramo está en el extremo que cobra al lado perdedor.** Precio
   subiendo con funding acumulado en el percentil bajo de la propia moneda (y <= 0) = los cortos
   pagan mientras el precio les va en contra. Precio bajando con funding en el percentil alto (y
   > 0) = los largos pagan mientras el precio les va en contra.

Esa conjunción es la definición operativa de un squeeze en curso. Quién pierde del otro lado: el
posicionado a contramano que pierde por precio Y paga alquiler por esperar. Es la contraparte más
frágil que se puede identificar con datos públicos, porque las dos pérdidas se suman y ninguna de
las dos para sola: el margen se consume por los dos lados a la vez, y su salida la ejecuta el motor
de liquidación o un stop, no una decisión. Nosotros, además, estamos del lado que COBRA el funding
mientras espera: el tiempo no cuesta, rinde.

Por qué no se arbitra: son dos gremios distintos que no se cruzan. El seguidor de tendencia
condiciona en precio y no mira el funding; el que opera carry condiciona en funding y es
estructuralmente neutral al precio (por eso vende la tendencia). Nadie espera la CONJUNCIÓN, que es
justo donde el carry deja de ser una renta y pasa a ser el reloj de una liquidación. Y hay que
aceptar entrar tarde, con el movimiento ya hecho y a la vista de todos.

Qué aprendí de lo ya juzgado, y por qué esto no es lo mismo:
- F007_sobrecarga operó CONTRA el lado que paga (vendía con funding en percentil alto), sin mirar la
  dirección del precio: E +0,152%, cortos +0,177%. F010_renta mostró el matiz que faltaba: el que
  capitula no es el que paga, es el que paga Y no cobra por precio ("tuvo razón y perdió plata").
  Esta hipótesis se queda con esa parte del diagnóstico y la lleva al caso más fuerte —el que paga y
  TAMPOCO tiene razón— y entonces el trade se invierte: no se le vende al apiñado, se va a favor del
  precio que lo está liquidando. Mismo dato, lectura opuesta.
- No es S5 (funding como filtro de una señal de precio, que no cambió nada): acá el funding no
  filtra, define el sentido de la operación. Un tramo con la misma tendencia y el funding en el
  percentil CONTRARIO no se opera en ninguna dirección.
- No es S1 ni TSMOM: no hay ruptura de canal ni retorno a m días como señal; la tendencia sola no
  habilita nada, y cuando habilita no es porque siga sino porque alguien tiene que cerrar.

Nota de muestra: usa `funding`, así que vive sobre ~2 años de entrenamiento (BTC desde 2020-09, el
resto desde 2021-12) y no sobre los cuatro. No se le agregan condiciones de `oi` por eso: cada
filtro extra sobre derivados cuesta muestra que no se puede recuperar.
"""
from estrategias.catalogo import atr, efficiency_ratio
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F015_alquiler",
    "mecanismo": "El perpetuo publica cada 8 h quién paga a quién por estar posicionado. Hay un estado que "
                 "junta las dos únicas cosas que fuerzan una salida: el precio moviéndose sostenido en una "
                 "dirección (tendencia de n barras con tendencialidad alta: el recorrido neto es fracción "
                 "grande del total, no un zigzag) y el funding acumulado de ese mismo tramo en el extremo "
                 "que le cobra al lado que pierde. Precio arriba con funding acumulado en percentil bajo y "
                 "<= 0: los cortos pagan mientras pierden. Precio abajo con funding en percentil alto y > 0: "
                 "los largos pagan mientras pierden. Es la definición operativa de un squeeze en curso: la "
                 "contraparte pierde por precio Y paga alquiler por esperar, las dos pérdidas se suman, "
                 "ninguna para sola y su salida la ejecuta el motor de liquidación o un stop, no una "
                 "decisión. Nosotros cobramos el funding mientras esperamos: el tiempo rinde. No se arbitra "
                 "porque son dos gremios que no se cruzan: el de tendencia mira precio y no funding, el de "
                 "carry mira funding y es neutral al precio (por eso vende la tendencia); nadie espera la "
                 "conjunción. Corrige el diagnóstico de F007 (vendía al que paga, sin mirar precio) con el "
                 "hallazgo de F010 (el que capitula es el que paga Y no cobra por precio): acá el que paga "
                 "tampoco tiene razón, así que se va A FAVOR del precio que lo liquida. No es S5: el funding "
                 "no filtra, define el sentido; con el funding en el percentil contrario no se opera.",
    "regla": "En 4h: con el retorno de n barras positivo y >= 2 ATR, el efficiency ratio de m barras por "
             "encima de su percentil 0,70 de 180 barras, el cierre a no más de 3 ATR de la media de n barras "
             "y el funding acumulado de m barras <= 0 y por debajo de su percentil 1-q de 180 barras -> "
             "largo en la apertura siguiente, stop y trailing 2,5 ATR, vigencia 30 barras; simétrico y corto "
             "con retorno negativo y funding acumulado > 0 por encima de su percentil q. Se entra solo en la "
             "primera barra en que el estado se cumple.",
    "prediccion": "E > +0,45% neto por operación en las 8 monedas en ambos tramos, con acierto 35-45% y "
                  "ganadoras al menos el doble que las perdedoras (el trailing cobra la cola del squeeze), y "
                  "exceso sobre entradas al azar de igual dirección y duración > +0,30%: la ventaja NO puede "
                  "venir de la dirección, que en este laboratorio no se predice, tiene que venir de la "
                  "identidad de la contraparte. El funding a favor debería sumar del orden de +0,1% por día "
                  "de tenencia. Los dos lados positivos; los largos más numerosos (el funding negativo es "
                  "más raro, pero la tendencia alcista es más frecuente en la muestra).",
    "refuta_si": "El mismo filtro de tendencia y tendencialidad SIN la condición de funding rinde igual: "
                 "entonces esto es momentum de tendencia, ya refutado en S1 y en el momentum entre monedas, "
                 "y el funding no aporta. También la mata que las operaciones con el funding en el percentil "
                 "CONTRARIO (tendencia contra la que paga) rindan lo mismo o mejor —el signo del mecanismo "
                 "sería arbitrario—, o que el exceso sobre el nulo sea <= 0: ahí estaríamos cobrando beta de "
                 "tendencia y no la fragilidad de nadie.",
    "tf": "4h",
    "calentamiento": 500,
    "variantes": [{"n": 120, "m": 30, "q": 0.80},
                  {"n": 120, "m": 30, "q": 0.90},
                  {"n": 60, "m": 30, "q": 0.80},
                  {"n": 120, "m": 15, "q": 0.80}],
}

VENTANA_PCT = 180       # 30 días de 4h: la escala de funding y de tendencialidad propias de la moneda
Q_ER = 0.70             # "esto es un camino, no un zigzag", en la escala de esta moneda
TEND_MIN = 2.0          # el tramo tiene que doler: menos de 2 ATR en n barras no liquida a nadie
ESTIRA = 3.0            # no se compra el blow-off: lejos de la media el squeeze ya ocurrió
K_TRAIL = 2.5           # el squeeze no tiene objetivo conocido: se acompaña y se protege
MAX_BARRAS = 30         # 5 días: el alquiler lo paga el otro, pero la tesis no es eterna
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, n, m, q):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, funding, largos_* (NaN donde no hay dato).

    Todo lo de la barra i depende de barras <= i. Las comparaciones con NaN dan False, así que sin
    dato de funding no sale señal."""
    c = df["c"]
    a = atr(df)
    tramo = (c - c.shift(n)) / a                                 # la tendencia larga, en ATR
    camino = efficiency_ratio(c, m)                              # tendencialidad del tramo reciente
    recto = camino >= camino.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P
                                     ).quantile(Q_ER).shift(1)
    estiro = (c - c.rolling(n).mean()) / a                       # cuánto se adelantó a su propia media
    # lo que el lado perdedor pagó durante el tramo (la tasa se repite entre liquidaciones: lo que
    # se compara es su percentil propio, no el costo exacto en moneda)
    pagado = df["funding"].rolling(m, min_periods=max(2, m // MIN_P)).sum()
    alto = pagado.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1)
    bajo = pagado.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(1 - q).shift(1)
    # largo: sube y los cortos pagan; corto: baja y los largos pagan
    sube = (tramo >= TEND_MIN) & recto & (estiro <= ESTIRA) & (pagado <= 0) & (pagado <= bajo)
    baja = (tramo <= -TEND_MIN) & recto & (estiro >= -ESTIRA) & (pagado > 0) & (pagado >= alto)
    lado = np.zeros(len(df), dtype=int)
    # solo la primera barra del estado: el evento es que la conjunción aparezca
    lado[(sube & ~sube.shift(1, fill_value=False)).to_numpy()] = 1
    lado[(baja & ~baja.shift(1, fill_value=False)).to_numpy()] = -1
    cv, av = c.to_numpy(float), a.to_numpy(float)
    return [Senal(int(i), int(lado[i]), sl=float(cv[i] - lado[i] * K_TRAIL * av[i]),
                  trail=float(K_TRAIL * av[i]), max_barras=MAX_BARRAS, tag="F015")
            for i in np.flatnonzero(lado)]
