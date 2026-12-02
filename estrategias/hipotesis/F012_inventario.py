"""F012 — Dónde quedó el inventario: la oferta de los que quieren salir empatados.

El volumen no se reparte parejo en el eje de precios: hay un precio donde cambió de manos mucho más
inventario que en el resto (el nodo de alto volumen). Ese precio no es un dibujo: es el lugar donde
una cantidad desproporcionada de participantes tiene su punto de empate.

La asimetría que hace operable eso está documentada desde hace décadas como efecto de disposición
(Shefrin y Statman; Grinblatt y Han lo convirtieron en una predicción de retornos): las ganancias se
realizan rápido y las pérdidas se aguantan hasta recuperar. La consecuencia es que, cuando el precio
se fue del nodo y vuelve semanas o días después, los que estaban en GANANCIA ya cerraron en el
camino, y los que quedan son los que están en pérdida esperando el empate. Volver al nodo desde
abajo es entregarle el empate a una cola de largos atrapados que vende; volver desde arriba es
entregárselo a una cola de cortos atrapados que compra. En un perpetuo el efecto es más fuerte que
en cualquier otro mercado porque el atrapado además pagó funding todo ese tiempo y tiene el margen
comprometido: no quiere un buen precio, quiere salir.

Quién pierde: el que aguantó la pérdida hasta el empate. Su flujo es insensible al precio (le da lo
mismo salir un poco peor, lo que quiere es salir a cero) y, a diferencia de casi cualquier otro
flujo, está LOCALIZADO: sabemos a qué precio aparece. Del otro lado, quien se lo lleva está
cobrando por proveer la liquidez exactamente donde más se la necesita.

Por qué no se arbitra: hay que estimar la distribución del volumen por precio moneda por moneda y
mantenerla (nadie publica eso), el nodo es aproximado, y la operación consiste en vender una
recuperación o comprar una caída justo cuando el gráfico se ve mejor/peor. Y la ventaja se agota: si
el precio atraviesa el nodo, el inventario ya fue absorbido y no hay nada que cobrar.

Qué NO es: los setups de nivel del operador (TECHO_MAYOR, SPRING, UPTHRUST) dieron bruto ~0 R en
10.231 casos, y eran niveles elegidos por su FORMA (extremos de swing). Acá el nivel lo elige el
VOLUMEN, que es lo único que mide cuánto inventario hay atrapado; la forma del precio no entra en la
decisión. Tampoco es reversión de banda tipo S3: no se mide distancia a una media ni exceso de
volatilidad, se mide distancia a un lugar donde pasó dinero. Usa solo OHLCV, así que tiene las cuatro
años de entrenamiento completos y no los dos de los derivados.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F012_inventario",
    "mecanismo": "El volumen no se reparte parejo en el eje de precios: hay un precio donde cambió de manos "
                 "mucho más inventario (nodo de alto volumen) y donde, por lo tanto, una cantidad "
                 "desproporcionada de participantes tiene su punto de empate. Por el efecto de disposición "
                 "(Shefrin-Statman; Grinblatt-Han) las ganancias se realizan rápido y las pérdidas se "
                 "aguantan hasta recuperar: cuando el precio vuelve al nodo, los que estaban en ganancia ya "
                 "cerraron y quedan los atrapados esperando el empate. Volver al nodo desde abajo es "
                 "entregarle el empate a largos atrapados que venden; desde arriba, a cortos atrapados que "
                 "compran. En un perpetuo pesa más porque el atrapado además pagó funding y tiene el margen "
                 "comprometido: no quiere buen precio, quiere salir. Su flujo es insensible al precio y, "
                 "raro entre los flujos, está LOCALIZADO. No se arbitra porque hay que estimar y mantener "
                 "la distribución de volumen por precio de cada moneda (nadie la publica), el nodo es "
                 "aproximado y hay que vender la recuperación. Distinto de los setups de nivel del operador "
                 "(bruto ~0 R en 10.231 casos): ahí el nivel lo elegía la FORMA del precio, acá el VOLUMEN.",
    "regla": "En 4h: una vez por día UTC se arma el perfil de volumen de las últimas w barras en b cubetas "
             "de precio y se toma la cubeta de más volumen como nodo; si el precio estuvo a más de 1,5 ATR "
             "por DEBAJO del nodo en las últimas 10 barras, nunca por encima, y ahora cierra a menos de "
             "0,5 ATR del nodo por primera vez -> corto en la apertura siguiente, objetivo el mínimo de la "
             "excursión, stop 1 ATR por encima del nodo, vigencia 18 barras; el caso espejo desde arriba, "
             "largo.",
    "prediccion": "E > +0,30% neto por operación en las 8 monedas en ambos tramos, con acierto 40-50% y "
                  "R:R cerca de 1,5, y exceso sobre entradas al azar de igual dirección y duración > "
                  "+0,20% en al menos 6 de las 8 monedas (el efecto de disposición no es un rasgo de una "
                  "moneda). Los dos lados positivos y de tamaño parecido: la asimetría es entre ganadores y "
                  "perdedores, no entre compradores y vendedores.",
    "refuta_si": "Niveles elegidos al azar a la misma distancia rinden igual que el nodo de volumen: "
                 "entonces lo que opera es reversión genérica a una distancia (negativa aun bruta en S3) y "
                 "el inventario no estaba informando nada. También la mata que gane el lado contrario -el "
                 "nodo sería un imán que se atraviesa, no una pared- o que el objetivo se alcance menos "
                 "seguido que el stop pegado al nodo, que querría decir que el empate no genera oferta "
                 "suficiente para devolver el precio.",
    "tf": "4h",
    "calentamiento": 500,
    "variantes": [{"w": 180, "b": 24},
                  {"w": 180, "b": 36},
                  {"w": 120, "b": 24},
                  {"w": 240, "b": 24}],
}

MS_DIA = 86400000       # el perfil se recalcula en la primera barra de cada día UTC
TOL = 0.5               # "llegó al nodo": el nodo es aproximado, la zona de empate también
LEJOS = 1.5             # cuánto se tuvo que ir para que los ganadores ya hayan cerrado
K_VUELTA = 10           # la excursión reciente: ~2 días de 4h
RECORRIDO = 1.0         # al objetivo le tiene que quedar >= 1 ATR: si no, no paga el 0,12%
K_SL = 1.0              # atravesar el nodo es que el inventario atrapado ya fue absorbido
MAX_BARRAS = 18         # 3 días: la cola de empate se descarga o no estaba


def senales(df, w, b):
    """df: t (ms), o, h, l, c, vol, tbuy (volumen comprador taker). Todo con barras <= i."""
    c, h, l = df["c"], df["h"], df["l"]
    a = atr(df)
    nodo = pd.Series(_nodos(df, w, b), index=c.index).ffill()
    d = (c - nodo) / a                                          # distancia al nodo, en ATR y con signo
    cerca = d.abs() <= TOL
    toca = cerca & ~cerca.shift(1, fill_value=False)             # primera llegada, no la permanencia
    venia_abajo = (d <= -LEJOS).astype(float).rolling(K_VUELTA).max().shift(1) > 0
    venia_arriba = (d >= LEJOS).astype(float).rolling(K_VUELTA).max().shift(1) > 0
    minimo = l.rolling(K_VUELTA + 1).min()                       # el extremo de la excursión
    maximo = h.rolling(K_VUELTA + 1).max()
    # excursión de un solo lado: si el precio estuvo lejos de los dos, no hay cola de empate clara
    corto = toca & venia_abajo & ~venia_arriba & ((c - minimo) >= RECORRIDO * a)
    largo = toca & venia_arriba & ~venia_abajo & ((maximo - c) >= RECORRIDO * a)
    av, nv, mnv, mxv = (x.to_numpy(float) for x in (a, nodo, minimo, maximo))
    out = [Senal(int(i), -1, sl=float(nv[i] + K_SL * av[i]), tp=float(mnv[i]),
                 max_barras=MAX_BARRAS, tag="F012")
           for i in np.flatnonzero(corto.to_numpy())]
    out += [Senal(int(i), 1, sl=float(nv[i] - K_SL * av[i]), tp=float(mxv[i]),
                  max_barras=MAX_BARRAS, tag="F012")
            for i in np.flatnonzero(largo.to_numpy())]
    return sorted(out, key=lambda s: s.i)


def _nodos(df, w, b):
    """Precio de la cubeta de más volumen de las w barras ANTERIORES a cada barra.

    Se recalcula en la primera barra de cada día UTC (el mapa de inventario no cambia barra a barra)
    y el día se decide por el timestamp, no por la posición: cortar la serie no corre la fase."""
    precio = ((df["h"] + df["l"] + df["c"]) / 3).to_numpy(float)
    volumen = df["vol"].to_numpy(float)
    dia = df["t"].to_numpy() // MS_DIA
    out = np.full(len(precio), np.nan)
    for i in range(w, len(precio)):
        if dia[i] == dia[i - 1]:
            continue
        px, vu = precio[i - w:i], volumen[i - w:i]
        if not (np.isfinite(px).all() and np.isfinite(vu).all() and vu.sum() > 0):
            continue
        lo, hi = px.min(), px.max()
        if not hi > lo:
            continue
        ancho = (hi - lo) / b
        cubeta = np.minimum(((px - lo) / ancho).astype(int), b - 1)
        j = int(np.bincount(cubeta, weights=vu, minlength=b).argmax())
        out[i] = lo + (j + 0.5) * ancho
    return out
