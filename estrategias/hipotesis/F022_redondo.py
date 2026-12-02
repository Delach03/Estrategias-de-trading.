"""F022 — Números redondos: dónde la gente DEJA las órdenes, no dónde cree que va el precio.

Osler (2003, Journal of Finance, "Currency Orders and Exchange Rate Dynamics") no modeló nada: leyó
el libro de órdenes real de un banco grande durante nueve meses y midió dos regularidades que no se
discuten porque son el registro de las órdenes, no un backtest:

1. Las órdenes de TOMA DE GANANCIA se apiñan EN los números redondos (uno vende los 100.000, no los
   99.873). Ahí hay límites esperando, o sea liquidez, o sea un imán y un freno.
2. Las órdenes de STOP se apiñan JUSTO PASANDO el número redondo (uno protege "si pierde los
   100.000"). Un stop es una orden a mercado disparada por precio: flujo obligado, insensible al
   precio, taker por construcción.

La consecuencia es asimétrica y es la hipótesis: mientras el precio se acerca al número redondo lo
frenan los límites; cuando lo atraviesa, lo que había del otro lado no es un muro sino un cargador
de órdenes a mercado que se vacía solo, y el siguiente lugar donde hay límites esperando es el
número redondo siguiente. O sea: el precio no recorre el tramo entre dos números redondos, lo salta.

Quién pierde: el que dejó el stop pegado del otro lado del número redondo (se ejecuta en el peor
momento, junto con todos los demás stops del mismo precio) y el creador de mercado que tuvo que
tomar ese inventario sin tiempo de reponer el libro.

Por qué no se arbitra aunque esté publicado y sea obvio: la regularidad no vive de que la gente
ignore los números redondos, vive de que la gente TIENE que dejar el stop en algún lado y elige el
lugar que puede nombrar. Eso no cambia porque alguien lo escriba. Lo que sí hace que no se explote
prolijamente es que la rejilla no es universal: en BTC son los miles, en ETH los cincuentas, en XRP
los centavos, y el que programa un umbral absoluto o una rejilla fija no replica en 8 monedas.
Acá la rejilla se deriva del precio de cada moneda (1 / 2,5 / 5 por década, la más gruesa que no
pase de p·precio), que es exactamente la jerarquía que usa un humano al mirar su pantalla.

Diferencia con lo ya muerto: S1/S6 (ruptura de máximo móvil) rompen un nivel que depende del PASADO
RECIENTE del precio y que cada uno calcula distinto (20 velas, 55 velas, el máximo del canal); acá
el nivel no depende de la historia en absoluto —está en el eje de precios, es el mismo para todos y
no hay dos versiones de "cien mil"—. F013 buscó niveles de COORDINACIÓN por Fibonacci y dio ≈0: un
Fibonacci depende del impulso que cada plataforma ancla distinto, un número redondo no depende de
nada. Y a diferencia de los tres, acá la condición que decide no es el nivel sino que el cruce haya
venido ACOMPAÑADO de agresión taker extrema para esa moneda: eso es la firma de que lo que se
ejecutó fueron stops (órdenes a mercado) y no una compra deliberada. Sin esa firma no hay cargador
y no hay operación.

No usa ATR ni ventanas móviles para la geometría: el stop va apenas por debajo del número redondo
(si volvemos adentro, no había cargador) y el objetivo es el número redondo siguiente (donde Osler
midió que esperan los límites de toma de ganancia). Toda la geometría la dicta el mecanismo.
"""
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F022_redondo",
    "mecanismo": "Osler (2003, J. of Finance) leyó el libro de órdenes real de un banco durante nueve meses "
                 "y midió dos cosas: las tomas de ganancia se apiñan EN los números redondos y los stops "
                 "se apiñan JUSTO PASANDO el número redondo. Un stop es una orden a mercado disparada por "
                 "precio: flujo obligado, taker por construcción. Entonces el número redondo frena por un "
                 "lado (hay límites esperando) y del otro lado no hay muro sino un cargador de órdenes a "
                 "mercado que se vacía solo, con el próximo lugar donde hay límites un escalón más allá: "
                 "el precio no recorre el tramo entre dos redondos, lo salta. Pierde el que dejó el stop "
                 "pegado del otro lado y el creador de mercado que tomó ese inventario sin poder reponer. "
                 "No se arbitra porque la regularidad no vive de la ignorancia sino de que todos tienen que "
                 "dejar el stop en un precio que puedan nombrar; lo que impide explotarla prolijamente es "
                 "que la rejilla no es universal (miles en BTC, cincuentas en ETH, centavos en XRP) y una "
                 "rejilla fija o un umbral absoluto no replica en 8 monedas. Distinto de S1/S6 y F013: el "
                 "nivel no se calcula con la historia del precio ni con un impulso anclado, está en el eje "
                 "de precios y es idéntico para todos; y lo que decide es que el cruce venga con agresión "
                 "taker extrema (firma de stops ejecutándose, no de una compra deliberada).",
    "regla": "En 1h: rejilla propia de la moneda (1/2,5/5 por década, la más gruesa que no pase de p·precio); "
             "si la barra cruza UN solo nivel redondo, cierra dentro del primer 35% del escalón siguiente, "
             "el desequilibrio taker de la barra está en el percentil q de sus últimas 240 barras y el "
             "precio no había estado del otro lado del nivel en m barras -> entrada EN EL SENTIDO del cruce "
             "en la apertura siguiente; stop 0,3 escalón del lado de adentro del nivel, objetivo el número "
             "redondo siguiente, vigencia 12 barras.",
    "prediccion": "E > +0,10% neto por operación en las 8 monedas en ambos tramos, con acierto 35-45% y R:R "
                  "medio ~1,5 (el objetivo está a 0,65-0,95 escalón y el stop a 0,35-0,65), y exceso sobre "
                  "entradas al azar de igual dirección y duración > +0,10% en al menos 6 de las 8 monedas. "
                  "Los dos lados positivos y de tamaño parecido: el apiñamiento de stops no tiene signo. "
                  "El exceso sobre el nulo tiene que ser grande en relación a la expectativa: el nulo entra "
                  "en cualquier momento y acá lo único que se afirma es el MOMENTO.",
    "refuta_si": "La misma regla sobre una rejilla CORRIDA medio escalón (precios que no son redondos, con "
                 "idéntico espaciado y por lo tanto idéntica geometría de stop y objetivo) rinde lo mismo: "
                 "entonces no hay apiñamiento de órdenes, solo estamos cobrando momentum de volatilidad y "
                 "la hipótesis queda refutada aunque dé plata. También la mata que la expectativa no caiga "
                 "al sacar el filtro de agresión taker (si el cruce rinde igual sin firma de stops, no era "
                 "el cargador), que gane el lado contrario (serían los límites de toma de ganancia los que "
                 "dominan al cruzar, no los stops) o que el exceso sobre el nulo sea <= 0 en mas de 3 "
                 "monedas.",
    "tf": "1h",
    "calentamiento": 400,
    "variantes": [{"p": 0.02, "q": 0.80, "m": 24},
                  {"p": 0.02, "q": 0.90, "m": 24},
                  {"p": 0.01, "q": 0.80, "m": 24},
                  {"p": 0.02, "q": 0.80, "m": 48}],
}

VENTANA = 240          # 10 días de 1h: la distribución propia de agresión taker de la moneda
RESTO = 0.35           # cuánto puede haber avanzado hacia el próximo nivel: más es llegar tarde
SL_PASO = 0.30         # el stop va del lado de adentro del nivel: si volvemos, no había cargador
MAX_BARRAS = 12        # medio día: los stops se ejecutan en minutos u horas, no en días
MULT = (2.5, 5.0)      # la jerarquía de redondos que mira un humano: 1, 2,5 y 5 por década


def senales(df, p, q, m):
    """df: t (ms), o, h, l, c, vol, tbuy (volumen comprador taker). Todo con barras <= i.

    La rejilla se calcula con el cierre de i-1 (se conoce antes de la barra) y el cruce con el
    cierre de i (barra ya cerrada)."""
    c, vol = df["c"], df["vol"]
    cp = c.shift(1)
    paso = _rejilla(cp, p)
    k_ant, k_act = np.floor(cp / paso), np.floor(c / paso)
    # desequilibrio taker de la barra del cruce: los stops son órdenes A MERCADO
    fr = ((2 * df["tbuy"] - vol) / vol).where(vol > 0)
    alto = fr.rolling(VENTANA).quantile(q).shift(1)
    bajo = fr.rolling(VENTANA).quantile(1 - q).shift(1)
    resto = c / paso - k_act                            # qué parte del escalón ya se recorrió
    techo, piso = k_act * paso, k_ant * paso            # el nivel redondo recién atravesado
    # frescura: el cargador se vacía una sola vez; si el precio ya estuvo del otro lado, no queda nada
    sin_visitar_arriba = cp.rolling(m).max() < techo
    sin_visitar_abajo = cp.rolling(m).min() > piso
    largo = (k_act - k_ant == 1) & (resto <= RESTO) & (fr >= alto) & sin_visitar_arriba
    corto = (k_ant - k_act == 1) & (resto >= 1 - RESTO) & (fr <= bajo) & sin_visitar_abajo
    pv = paso.to_numpy(float)
    tv, qv = techo.to_numpy(float), piso.to_numpy(float)
    out = [Senal(int(i), 1, sl=float(tv[i] - SL_PASO * pv[i]), tp=float(tv[i] + pv[i]),
                 max_barras=MAX_BARRAS, tag="F022")
           for i in np.flatnonzero(largo.to_numpy())]
    out += [Senal(int(i), -1, sl=float(qv[i] + SL_PASO * pv[i]), tp=float(qv[i] - pv[i]),
                  max_barras=MAX_BARRAS, tag="F022")
            for i in np.flatnonzero(corto.to_numpy())]
    return sorted(out, key=lambda s: s.i)


def _rejilla(precio, p):
    """El escalón redondo de ESTA moneda: 1, 2,5 o 5 por década, el más grueso que no pase de p·precio.

    Da los miles en BTC, los cincuentas en ETH, el centavo en XRP y medio centavo en ADA: entre 1,1%
    y 1,8% del precio en las 8 monedas, o sea la misma geometría de operación en todas."""
    x = precio * p
    dec = 10.0 ** np.floor(np.log10(x))
    mantisa = x / dec
    mult = pd.Series(1.0, index=precio.index)
    mult = mult.mask(mantisa >= MULT[0], MULT[0]).mask(mantisa >= MULT[1], MULT[1])
    return mult * dec
