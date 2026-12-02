"""F021 — La clase del activo decide el signo: el mismo desplazamiento se compra o se vende según a quién
pague el flujo en esa moneda.

La fuente no tiene indicadores, pero tiene una decisión de diseño que repite y que acá nunca se probó:
"si voy a índices o oro busco tendenciales, breakouts; si me voy más a Forex, intento buscar más mean
reversion", y la acompaña con la consecuencia estadística: "si hace más reversión tienes un win rate
más alto, pero un RR más negativo". O sea: la misma maquinaria (entrada por desplazamiento, stop corto,
salida por tiempo) apuntada en direcciones OPUESTAS según el activo, y con payoff distinto en cada
caso. Él clasifica por clase de activo y a mano. La ficha de la fuente propone la lectura mecánica
(lectura B): clasificar por la persistencia de los retornos de la propia serie en una ventana larga.

Por qué importa acá: este laboratorio mató momentum (S1, momentum entre monedas) y mató reversión
(S3 Bollinger, reversión a 1 día) — pero mató a cada una aplicada SIEMPRE. La afirmación de la fuente
es que ninguna de las dos es una propiedad del mercado: son dos estados distintos del flujo, y el
error es aplicar la misma entrada a todo. Eso es contenido nuevo respecto de lo refutado, y es
falsable con una condición dura: las dos mitades tienen que ganar por separado.

El mecanismo. Un desplazamiento de d ATR en m barras es, en los dos estados, flujo que ya ocurrió; lo
que cambia es quién queda obligado a operar después:

- Estado persistente: el desplazamiento es el rastro de órdenes grandes troceadas y de apalancamiento
  que se agrega en la dirección del movimiento. Lo que viene después es más de ese mismo flujo, que es
  obligado (adds programados, coberturas, liquidaciones del lado contrario). Pierde el que revierte.
- Estado de ida y vuelta: el desplazamiento lo empujaron los stops y las entradas de la propia
  multitud de sistemas mecánicos intradía que la fuente documenta — millones generados, decenas en
  vivo por operador, todos entrando en los mismos extremos con stops a ~1 ATR. Esas entradas son
  órdenes a mercado que hay que llenar y sus stops quedan inmediatamente detrás. Quien provee el otro
  lado toma inventario y lo devuelve cuando el precio vuelve al equilibrio. Pierde el que entró
  tarde en el impulso: literalmente el caso que la fuente describe ("entra el DAX en largos, baja de
  golpe, entra en cortos, los dos se van a SL").

El efficiency ratio de la moneda en los 15 días ANTERIORES al desplazamiento (medido contra su propia
distribución de 90 días, porque cada moneda tiene su escala) dice cuál de los dos estados viene
pagando. Y el payoff se fija distinto en cada mitad, como dice la fuente: 1,5R con acierto bajo del
lado tendencial, 0,75R con acierto alto del lado de reversión.

Por qué no se arbitra: exige cambiar de signo sobre el mismo patrón, que es lo que ningún sistema
suelto hace y lo que ningún operador discrecional tolera (la mitad de las operaciones contradice a la
otra mitad), y exige la referencia de persistencia propia de cada moneda, no un umbral común.

Qué NO es: no es F006 (ahí el ER servía para exigir desplazamiento BAJO con flujo taker alto, buscando
la orden troceada; acá el desplazamiento es alto por construcción y el ER no filtra: elige el signo).
No es F018 (ahí la tendencia larga y el retroceso corto se comparaban con oi; acá no hay derivados).
No es un filtro de fase que solo deja pasar una mitad: las dos mitades operan.
"""
from estrategias.catalogo import atr, efficiency_ratio
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F021_clase",
    "mecanismo": "La fuente apunta la MISMA maquinaria en direcciones opuestas según el activo "
                 "('tendenciales en oro e índices, mean reversion en Forex') y declara la consecuencia: "
                 "la reversión da acierto alto con peor RR. Este laboratorio mató momentum (S1) y "
                 "reversión (S3) por separado, pero cada una aplicada SIEMPRE. Mecanismo: un "
                 "desplazamiento de d ATR es flujo que ya ocurrió; lo que cambia es quién queda obligado "
                 "después. En estado persistente lo que sigue es más del mismo flujo obligado (adds, "
                 "coberturas, liquidación del lado contrario) y pierde el que revierte. En estado de ida "
                 "y vuelta el desplazamiento lo empujaron las entradas y los stops de la propia multitud "
                 "de sistemas mecánicos intradía que la fuente documenta (todos en los mismos extremos, "
                 "stops a ~1 ATR): son órdenes a mercado que hay que llenar y que vuelven, y pierde el "
                 "que entró tarde en el impulso ('entra el DAX largo, baja de golpe, entra corto, los dos "
                 "a SL'). El efficiency ratio de los 15 días ANTERIORES al movimiento, contra la propia "
                 "distribución de 90 días de esa moneda, dice cuál de los dos estados viene pagando, y el "
                 "payoff se fija distinto en cada mitad (1,5R tendencial, 0,75R reversión). No se arbitra "
                 "porque exige cambiar de signo sobre el mismo patrón y la referencia propia de cada "
                 "moneda. No es F006 (ahí el ER exigía desplazamiento BAJO; acá elige el signo).",
    "regla": "En 4h: si el desplazamiento de m barras alcanza por primera vez d ATR y el efficiency ratio "
             "de las 90 barras previas al movimiento está por encima del percentil q de su propio "
             "historial de 540 barras, entrar EN la dirección del desplazamiento con objetivo 1,5 veces "
             "el stop; si está por debajo, entrar CONTRA con objetivo 0,75 veces el stop. Stop 2 ATR, "
             "entrada en la apertura siguiente, cierre por tiempo a las 12 barras.",
    "prediccion": "E > +0,15% neto por operación en las 8 monedas, en entrenamiento y en walk-forward, con "
                  "las DOS mitades positivas por separado: la tendencial con acierto 35-45% y la de "
                  "reversión con acierto por encima de 58% (es lo que pide un payoff de 0,75). Exceso "
                  "sobre entradas al azar de igual dirección y duración positivo en al menos 6 monedas.",
    "refuta_si": "Una de las dos mitades es negativa o una sola carga con todo el resultado: entonces no "
                 "hay clasificación, hay una de las dos ideas ya refutadas sobreviviendo por submuestra. "
                 "También la mata que invertir el criterio (tendencial donde decía reversión y al revés) "
                 "rinda igual o mejor — el ER no discriminaría nada — y que no le gane a entradas al azar "
                 "de igual dirección y duración.",
    "tf": "4h",
    "calentamiento": 720,      # 540 del percentil + 90 del ER + el corrimiento de m + holgura
    "variantes": [{"m": 6, "d": 2.0, "q": 0.50},
                  {"m": 6, "d": 2.5, "q": 0.50},
                  {"m": 12, "d": 2.0, "q": 0.50},
                  {"m": 6, "d": 2.0, "q": 0.40}],
    "fuente": "_fuentes/De 0 a GESTIONAR MILLONES en trading usando IA y StrategyQuant  Albert Tost.txt",
}

VENTANA_ER = 90         # 15 días de 4h: la persistencia reciente de la moneda
VENTANA_PCT = 540       # 90 días: contra qué se llama alta o baja esa persistencia, por moneda
K_SL = 2.0              # R ~2% del precio: el costo de 0,12% queda en ~6% de R
RR_TEND = 1.5           # el payoff que la fuente repite para su lado tendencial
RR_REV = 0.75           # su lado de reversión: "win rate más alto, pero RR más negativo"
MAX_BARRAS = 12


def senales(df, m, d, q):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados. Todo lo de la barra i depende de barras <= i.

    Solo precio: ventana completa en el percentil, así que la última señal sale igual con el
    calentamiento que con toda la historia."""
    c = df["c"]
    a = atr(df)
    desp = (c - c.shift(m)) / a                                  # el movimiento, en ATR de la moneda
    nuevo = ~(desp.abs().shift(1) >= d)                          # primera barra que alcanza el umbral
    persistencia = efficiency_ratio(c, VENTANA_ER)
    corte = persistencia.rolling(VENTANA_PCT, min_periods=VENTANA_PCT).quantile(q)
    clase, limite = persistencia.shift(m), corte.shift(m)        # el estado ANTES del desplazamiento
    tend, rango = clase >= limite, clase < limite
    arriba, abajo = nuevo & (desp >= d), nuevo & (desp <= -d)
    lado = np.zeros(len(df), dtype=int)
    lado[(arriba & tend).to_numpy()] = 1                         # persistente: con el movimiento
    lado[(abajo & tend).to_numpy()] = -1
    lado[(arriba & rango).to_numpy()] = -1                       # ida y vuelta: contra el movimiento
    lado[(abajo & rango).to_numpy()] = 1
    rr = np.where(tend.to_numpy(), RR_TEND, RR_REV)
    cv, av = c.to_numpy(float), a.to_numpy(float)
    return [Senal(int(i), int(lado[i]),
                  sl=float(cv[i] - lado[i] * K_SL * av[i]),
                  tp=float(cv[i] + lado[i] * rr[i] * K_SL * av[i]),
                  max_barras=MAX_BARRAS,
                  tag="F021T" if rr[i] == RR_TEND else "F021R")
            for i in np.flatnonzero(lado)]
