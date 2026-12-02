"""F024 — El quiebre que falla, SOLO cuando no hay tendencia que lo rescate (especialista lateral).

Este laboratorio ya midió el patrón de falso quiebre en versión mecánica (los SPRING y UPTHRUST del
operador): bruto ≈ 0 R en 10.231 operaciones. Un 0 con esa muestra no significa "no hay nada": una
muestra así de grande con media cero es, casi siempre, la suma de dos poblaciones de signo opuesto.
La hipótesis es exactamente cuál es la variable que las separa, y es la única parte nueva acá.

El borde de un rango es el único lugar del eje de precios donde se sabe qué órdenes hay esperando:
los stops de quien operó el rango y las órdenes de ruptura de quien opera a favor. Las dos son
órdenes a mercado disparadas por precio, o sea flujo obligado. Cuando el precio asoma más allá del
borde, ese flujo se ejecuta; cuando vuelve a cerrar adentro en la misma barra, el registro es
inequívoco: el flujo obligado se ejecutó Y NO ALCANZÓ. Lo que había más allá del borde era una
cantidad finita de órdenes, no un comienzo.

Qué pasa después depende de algo que no está en el gráfico de la moneda: si hay o no un flujo LENTO
empujando en la misma dirección. Ese flujo (asignación, acumulación, mandatos que se trabajan por
días) no mira el borde del rango ni se interrumpe por un cierre adentro; si existe, vuelve al día
siguiente y el falso quiebre era el primer intento de un quiebre real. Si no existe, el borde queda
con las órdenes gastadas, el que compró la ruptura queda con inventario arriba del rango y su propio
stop —abajo, adentro del rango— es el combustible del viaje hasta el otro borde, que es donde hay
límites esperando.

Por eso esta hipótesis es ESPECIALISTA de régimen lateral y no un filtro más: lo que decide no es
una propiedad de la moneda sino el estado del flujo lento de toda la clase de activo, que es lo que
mide el régimen de BTC a 90 días. En régimen alcista o bajista la misma barra es la antesala de un
quiebre y hay que perder plata con ella; en lateral es el final de la historia. Un 0 R promedio es
lo que se espera de mezclar las dos.

Quién pierde: el que dejó la orden de ruptura o el stop pegado al borde del rango (no elige ni
precio ni momento) y, sobre todo, el que compró el quiebre y se queda sin nadie empujando.

Por qué no se arbitra: el patrón es el más conocido del análisis técnico (todo el mundo lo ve) y
promedia 0, así que el que lo prueba sin condicionar lo abandona. Condicionarlo exige aceptar que
una estrategia esté APAGADA la mitad del tiempo, que es justamente lo que no se tolera cuando se
quiere operar todos los días.

Lo que agrego además del régimen, y por qué el mecanismo lo pide:
- El rango tiene que ser un rango de verdad: efficiency ratio del cierre de n barras <= e. Si el
  precio viene recorriendo, el "borde" es solo el último máximo de una subida y no hay órdenes
  apiladas defendiéndolo.
- El rango tiene que medir al menos 2,5·ATR: el objetivo es el otro borde, y tiene que valer mucho
  más que el 0,12% de costo.
- El asomo tiene que ser material (>= 0,25·ATR más allá del borde): si no pasó el borde, no disparó
  nada y no hay flujo gastado.
- El cierre tiene que volver adentro pero CERCA del borde (<= 0,6·ATR por debajo): así el stop queda
  corto. El objetivo es el borde opuesto con un 15% de margen —al extremo no te llenan— y no 1R ni
  el nivel roto, que es como se probó la versión mecánica que dio 0.
"""
from estrategias.catalogo import atr, efficiency_ratio
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F024_falla",
    "mecanismo": "El borde de un rango es el único lugar del eje de precios donde se sabe qué órdenes "
                 "esperan: los stops del que operó el rango y las órdenes de ruptura del que opera a favor, "
                 "las dos a mercado y disparadas por precio, o sea flujo obligado. Si el precio asoma más "
                 "allá del borde y vuelve a cerrar adentro en la misma barra, el registro es inequívoco: "
                 "ese flujo se ejecutó Y NO ALCANZÓ; lo que había era una cantidad finita de órdenes, no un "
                 "comienzo. Lo que pasa después depende de si hay un flujo LENTO empujando en la misma "
                 "dirección (asignación, acumulación, mandatos de días): ese flujo no mira el borde y "
                 "vuelve mañana, y entonces el falso quiebre era el primer intento de un quiebre real. Si "
                 "no existe, el borde queda gastado, el que compró la ruptura tiene inventario arriba del "
                 "rango y su propio stop es el combustible del viaje al otro borde, donde hay límites "
                 "esperando. Por eso es ESPECIALISTA lateral: la variable que decide no es de la moneda "
                 "sino el estado del flujo lento de toda la clase de activo, que es lo que mide el régimen "
                 "de BTC a 90 días. Este laboratorio midió el patrón SIN condicionar: bruto ≈0 R en 10.231 "
                 "operaciones, que es exactamente lo que se espera al promediar las dos poblaciones de "
                 "signo opuesto. Pierde el que dejó orden de ruptura o stop pegado al borde y el que compró "
                 "el quiebre y se quedó sin nadie empujando. No se arbitra porque el patrón es el más "
                 "conocido del análisis técnico, promedia 0, y condicionarlo obliga a tener la estrategia "
                 "apagada la mitad del tiempo.",
    "regla": "En 4h y solo en régimen lateral de BTC: rango de n barras con efficiency ratio del cierre "
             "<= e y ancho >= 2,5·ATR; si la barra asoma >= 0,25·ATR por encima del máximo del rango y "
             "cierra de nuevo adentro a no más de 0,6·ATR del borde -> CORTO en la apertura siguiente, "
             "stop 0,3·ATR por encima del máximo de la barra, objetivo el borde opuesto con 15% de margen, "
             "vigencia n barras; el caso espejo en el borde de abajo -> largo.",
    "prediccion": "E > +0,40% neto por operación en las 8 monedas, en los dos tramos y DENTRO del régimen "
                  "lateral, con acierto 40-50% y R:R ~1,4 (objetivo >= 1,5·ATR, stop ~1,0·ATR), y exceso "
                  "sobre entradas al azar de igual dirección y duración dentro del mismo régimen > +0,30% "
                  "en al menos 6 de las 8 monedas. Los dos lados positivos y de tamaño parecido: en lateral "
                  "no hay un borde privilegiado. La salida dominante tiene que ser el objetivo, no el "
                  "tiempo: si el rango se cruza, se cruza en días.",
    "refuta_si": "En régimen lateral también da ≈0 R: entonces la mezcla de regímenes no era la explicación "
                 "del 0 R medido en las 10.231 operaciones mecánicas y el falso quiebre no tiene ventaja en "
                 "ningún estado -queda muerto para siempre, sin más refinamientos-. También la mata que la "
                 "expectativa no caiga al sacar el filtro de efficiency ratio (si rinde igual cuando el "
                 "precio viene recorriendo, el borde no tenía órdenes apiladas y lo que opera es otra cosa), "
                 "que el objetivo casi nunca se alcance y viva de las salidas por tiempo (el viaje al borde "
                 "opuesto es el mecanismo; sin eso es un rebote corto que no paga el 0,12%) o que el exceso "
                 "sobre el nulo sea <= 0 en más de 3 monedas.",
    "tf": "4h",
    "calentamiento": 200,
    "regimen": "LATERAL",
    "variantes": [{"n": 30, "e": 0.25},
                  {"n": 30, "e": 0.35},
                  {"n": 45, "e": 0.25},
                  {"n": 20, "e": 0.25}],
}

ANCHO_MIN = 2.5        # el viaje al borde opuesto tiene que valer mucho más que el 0,12% de costo
PICO_MIN = 0.25        # si no pasó el borde de verdad, no disparó ninguna orden
CERCA = 0.6            # el cierre vuelve adentro pero pegado al borde: así el stop es corto
BORDE = 0.15           # al extremo del rango no te llenan: el objetivo queda un 15% antes
K_SL = 0.3             # más allá del extremo del asomo, el quiebre era real


def senales(df, n, e):
    """df: t (ms), o, h, l, c, vol, tbuy. Todo con barras <= i.

    El filtro de régimen lo aplica el banco a la entrada (FICHA['regimen']); acá no se programa."""
    h, l, c = df["h"], df["l"], df["c"]
    a = atr(df)
    techo = h.rolling(n).max().shift(1)
    piso = l.rolling(n).min().shift(1)
    ancho = techo - piso
    # que sea un rango y no el último máximo de un recorrido, y que el otro borde esté lejos
    rango = (efficiency_ratio(c, n) <= e) & (ancho >= ANCHO_MIN * a)
    asoma_arriba = ((h - techo) >= PICO_MIN * a) & (c < techo) & (c >= techo - CERCA * a)
    asoma_abajo = ((piso - l) >= PICO_MIN * a) & (c > piso) & (c <= piso + CERCA * a)
    corto = rango & asoma_arriba
    largo = rango & asoma_abajo
    hv, lv, av = h.to_numpy(float), l.to_numpy(float), a.to_numpy(float)
    tv = (piso + BORDE * ancho).to_numpy(float)       # objetivo del corto: el borde de abajo
    pv = (techo - BORDE * ancho).to_numpy(float)      # objetivo del largo: el borde de arriba
    out = [Senal(int(i), -1, sl=float(hv[i] + K_SL * av[i]), tp=float(tv[i]),
                 max_barras=n, tag="F024")
           for i in np.flatnonzero(corto.to_numpy())]
    out += [Senal(int(i), 1, sl=float(lv[i] - K_SL * av[i]), tp=float(pv[i]),
                  max_barras=n, tag="F024")
            for i in np.flatnonzero(largo.to_numpy())]
    return sorted(out, key=lambda s: s.i)
