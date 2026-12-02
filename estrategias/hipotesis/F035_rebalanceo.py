"""F035 — Exposición = objetivo / volatilidad: el flujo que decide la volatilidad y no el precio.

Hay una regla de dimensionamiento que es universal y que nadie discute: arriesgar una fracción fija
del capital con el stop puesto a una distancia proporcional a la volatilidad. "Riesgo 1% con stop de
2 ATR" es exactamente exposición ∝ 1/volatilidad, y es el default de todo curso, todo bot y todo
mandato de volatilidad objetivo (risk parity, los productos estructurados, los vaults, y también el
motor de riesgo del exchange, que sube los requisitos de margen y baja el apalancamiento máximo de
los tramos cuando la volatilidad sube).

La consecuencia es un flujo OBLIGADO cuya dirección no depende del precio sino de la volatilidad:

- La volatilidad realizada CAE respecto de la que fijó la posición vigente -> todos esos tenedores
  están sub-expuestos para su propio mandato y tienen que COMPRAR, aunque el precio ya haya subido.
- La volatilidad realizada SUBE -> están sobre-expuestos y tienen que VENDER, aunque crean que el
  precio va a subir.

Quién pierde: el propio tenedor de la regla, y lo sabe. Compra cuando ya está barato el riesgo (o
sea tarde) y vende cuando ya está caro (o sea en el peor precio), porque su mandato es la
volatilidad, no el precio. Acepta ese costo a cambio de un presupuesto de riesgo estable. El que le
provee el inventario cobra por hacerlo, y esa prima es la hipótesis.

Por qué no se arbitra: el flujo no es un evento sino un goteo de días o semanas (se rebalancea por
bandas de tolerancia, no en continuo), así que para cobrarlo hay que cargar riesgo de precio varios
días sin ningún disparador de precio que lo justifique; y la señal es contraintuitiva en la mitad de
los casos: comprar un mercado que se quedó quieto después de subir, vender uno que se agitó.

Lo que esto SÍ usa del único hallazgo real del laboratorio: la MAGNITUD se predice (IC 0,25-0,58 con
el rango reciente relativo al normal de la moneda), la dirección no. Acá la magnitud no se usa para
apostar al recorrido —eso fue F005_quietud, que murió— se usa como variable de ESTADO que determina
la dirección del flujo de un tercero. El precio no entra en la decisión en ningún lugar: la señal es
función únicamente del camino de la volatilidad. Eso es lo que la hace ortogonal a todo lo juzgado
hasta hoy y lo que hace que C8 (nulo de igual dirección y duración) sea un test limpio del
mecanismo.

La banda de tolerancia es parte del mecanismo, no un filtro de calibración: un mandato de
volatilidad objetivo no rebalancea por desvíos chicos, y si no rebalancea no hay flujo que cobrar.
Y el stop es la invalidación exacta del mecanismo, no un límite de pérdida: una excursión adversa
grande sube la volatilidad realizada y DA VUELTA el flujo que se estaba cobrando.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F035_rebalanceo",
    "mecanismo": "Arriesgar una fracción fija con stop proporcional a la volatilidad ('1% con stop de 2 "
                 "ATR') es exposición ∝ 1/volatilidad, y es el default de todo bot, todo curso, los "
                 "mandatos de volatilidad objetivo y el propio motor de riesgo del exchange, que sube el "
                 "margen y baja el apalancamiento máximo cuando la volatilidad sube. Eso genera un flujo "
                 "obligado cuya dirección la fija la VOLATILIDAD y no el precio: si la volatilidad "
                 "realizada cae respecto de la que fijó la posición vigente, toda esa gente queda "
                 "sub-expuesta y tiene que comprar aunque el precio ya haya subido; si sube, queda "
                 "sobre-expuesta y tiene que vender aunque crea que va a subir. Pierde el propio tenedor "
                 "de la regla, que compra tarde y vende en el peor precio porque su mandato es la "
                 "volatilidad, no el precio, y acepta ese costo por tener presupuesto de riesgo estable; "
                 "cobra el que le provee inventario. No se arbitra porque el flujo es un goteo de días "
                 "(se rebalancea por bandas de tolerancia, no en continuo) y hay que cargar riesgo de "
                 "precio sin disparador de precio. Distinto de F005_quietud: ahí la volatilidad baja "
                 "servía para apostar a un recorrido chico; acá el precio NO entra en la decisión, la "
                 "dirección sale solamente del camino de la volatilidad.",
    "regla": "En 1d: razón entre la volatilidad realizada de m días y la de L días (desvío de los retornos "
             "log). Si esa razón entra por primera vez en el percentil q de sus propias 250 lecturas y "
             "además está fuera de la banda de tolerancia del 15% -> largo si la razón está ABAJO (la "
             "volatilidad se comprimió: hay que comprar exposición) y corto si está ARRIBA (se expandió: "
             "hay que venderla). Stop 3 ATR (una excursión así da vuelta el flujo), sin objetivo, "
             "vigencia 10 barras: lo que tarda el rebalanceo.",
    "prediccion": "E > +0,60% neto por operación sumando las 8 monedas en LOS DOS tramos, con 10 días de "
                  "tenencia (donde el movimiento típico es 8-12%: el costo es ~1% del bruto, como pasó en "
                  "F025 que es la única 1d probada) y exceso sobre entradas al azar de igual dirección y "
                  "duración > +0,40% con p < 0,05 en al menos 6 de 8 monedas. Asimetría esperada y "
                  "declarada de antemano: el lado LARGO (compresión de volatilidad) rinde más que el "
                  "corto, porque la compra obligada se estira en semanas mientras la venta obligada se "
                  "ejecuta dentro del propio pico de volatilidad y ya está en el precio cuando la medición "
                  "de m días la registra. Positiva en los tres regímenes de BTC: la señal no tiene sesgo "
                  "de dirección propio.",
    "refuta_si": "El lado largo NO le gana al nulo de igual dirección y duración: ese es el lado donde el "
                 "mecanismo es más fuerte y si ahí no hay nada, no hay flujo de rebalanceo, hay beta de "
                 "mercado tranquilo. También la mata que la expectativa no cambie al sacar la banda de "
                 "tolerancia (si rebalanceos chicos rinden igual, no es un mandato lo que opera), que el "
                 "resultado dependa de la razón contra el percentil y desaparezca contra el nivel 1 (sería "
                 "un artefacto de la normalización y no un estado), o que las salidas por stop se coman "
                 "todo: eso significaría que la volatilidad que dispara la señal es la misma que invalida "
                 "la posición y que el estado no es estable ni por diez días.",
    "tf": "1d",
    "calentamiento": 600,
    "variantes": [{"m": 10, "L": 60, "q": 0.15},
                  {"m": 10, "L": 60, "q": 0.25},
                  {"m": 5, "L": 60, "q": 0.15},
                  {"m": 20, "L": 120, "q": 0.15}],
}

VENTANA = 250           # un año: cuán extrema es la razón para ESTA moneda, sin umbrales absolutos
BANDA = 0.15            # la banda de tolerancia del mandato: abajo de eso nadie rebalancea
KSL = 3.0               # el stop ES la invalidación: esa excursión sube la vol y da vuelta el flujo
MAX_BARRAS = 10         # el rebalanceo se estira días, no se ejecuta en una barra


def senales(df, m, L, q):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados. Todo lo que decide la barra i usa barras <= i.

    No se mira el precio en ningún lado salvo para construir la volatilidad y la geometría del stop."""
    c = df["c"]
    a = atr(df)
    lr = np.log(c / c.shift(1))
    vol_corta = lr.rolling(m).std()                     # la volatilidad de ahora
    vol_base = lr.rolling(L).std()                      # la que fijó la exposición vigente
    razon = vol_corta / vol_base

    bajo = razon.rolling(VENTANA).quantile(q).shift(1)
    alto = razon.rolling(VENTANA).quantile(1.0 - q).shift(1)
    # sub-expuesto (hay que comprar) y sobre-expuesto (hay que vender), ya fuera de la banda
    comprime = (razon <= bajo) & (razon <= 1.0 - BANDA)
    expande = (razon >= alto) & (razon >= 1.0 + BANDA)
    # solo el ingreso al estado: el flujo lo dispara el cruce de la banda, no seguir del otro lado
    largo = comprime & ~comprime.shift(1, fill_value=False)
    corto = expande & ~expande.shift(1, fill_value=False)

    cv, av = c.to_numpy(float), a.to_numpy(float)
    out = [Senal(int(i), 1, sl=float(cv[i] - KSL * av[i]), max_barras=MAX_BARRAS, tag="F035")
           for i in np.flatnonzero(largo.to_numpy())]
    out += [Senal(int(i), -1, sl=float(cv[i] + KSL * av[i]), max_barras=MAX_BARRAS, tag="F035")
            for i in np.flatnonzero(corto.to_numpy())]
    return sorted(out, key=lambda s: s.i)
