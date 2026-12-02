"""F007 — El carry apiñado y bajo el agua: operar contra el lado que PAGA y pierde.

En un perpetuo el funding dice QUIÉN está pagando por estar posicionado, y el interés abierto —en
MONEDAS, así que una caída de precio no lo baja por valuación— dice si ese lado ya se purgó o
sigue entero. Las dos cosas juntas describen un estado que el precio solo no puede describir:

1. `funding` en el percentil alto de su propia historia reciente = el lado largo está apiñado y
   paga un alquiler cada 8 h por seguir ahí.
2. `oi` todavía en o por encima de su mediana reciente = ese libro NO se liquidó: las posiciones
   siguen abiertas.
3. El precio acaba de caer por debajo del **costo del libro fresco** —el promedio de precios
   ponderado por las aperturas de interés abierto de las últimas semanas—, así que el apiñado
   está en pérdida y además pagando.

Ese es el combustible, no el fuego. La liquidación está ADELANTE, no atrás: el que entró largo
porque el precio subía, apalancado y pagando carry, no tiene ni plazo ni paciencia; sale a mercado,
sin mirar precio, en cuanto el dolor se acumula. Nosotros tomamos el otro lado ANTES del flush y,
por construcción, del lado que COBRA el funding mientras espera: el tiempo juega a favor.

Es simétrico: cuando el funding está en su percentil bajo y es negativo, los que pagan son los
cortos, y si el precio está por ENCIMA del costo del libro fresco son ellos los que están bajo el
agua. Ahí vamos largos y cobramos el funding igual.

Quién pierde: el apalancado que confundió tendencia con derecho y financia su posición a tasa de
pánico. Por qué no se arbitra: hay que vender fuerza (o comprar debilidad) contra el último
movimiento, el estado exige normalizar funding e interés abierto contra la propia escala de cada
moneda (ADA no es BTC), y la ventana entre "recién bajo el agua" y "ya liquidado" dura horas.

No es S5 (funding como FILTRO de otra señal, que no cambió nada): acá el funding no filtra una
señal de precio, define junto al interés abierto QUIÉN es la contraparte frágil, y el precio solo
aporta el nivel donde ese lado empieza a perder.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F007_sobrecarga",
    "mecanismo": "El funding dice quién paga por estar posicionado y el interés abierto en MONEDAS dice si "
                 "ese lado ya se purgó o sigue entero. Cuando el funding está en el percentil alto de la "
                 "propia moneda, el oi NO cayó (el libro está intacto) y el precio acaba de perforar el "
                 "costo del libro fresco (promedio de precios ponderado por las aperturas de oi), el lado "
                 "largo está apiñado, en pérdida y pagando alquiler cada 8 h: su salida es flujo obligado a "
                 "mercado y está adelante, no atrás. Tomamos el otro lado, que además COBRA el funding "
                 "mientras espera. Simétrico con funding negativo y precio por encima del costo del libro: "
                 "ahí los frágiles son los cortos. Pierde el apalancado que financia a tasa de pánico. No "
                 "se arbitra porque obliga a operar contra el último movimiento, exige normalizar funding y "
                 "oi contra la escala de cada moneda y la ventana entre recién bajo el agua y ya liquidado "
                 "dura horas. No es S5: el funding no filtra una señal de precio, define la contraparte.",
    "regla": "En 4h: con funding por encima de su percentil q de 180 barras y positivo, oi >= su mediana de "
             "180 barras y el cierre cruzando por primera vez entre 0,3 y 1,5 ATR por DEBAJO del precio "
             "medio ponderado por aperturas de oi de 60 barras -> corto en la apertura siguiente, stop "
             "0,25 ATR por encima de ese costo del libro, objetivo 1,5 veces la distancia al stop, vigencia "
             "30 barras; simétrico y largo con funding bajo su percentil 1-q y negativo.",
    "prediccion": "E > +0,35% neto por operación en las 8 monedas en ambos tramos, con acierto 45-55% y "
                  "R:R 1,5, y exceso sobre entradas al azar de igual dirección y duración > +0,25%. Los "
                  "cortos van a ser la gran mayoría de la muestra (el funding positivo es el estado normal "
                  "del mercado) y tienen que ser positivos por sí solos; el arrastre de funding a favor "
                  "debería sumar del orden de +0,1% por día de tenencia en los estados extremos.",
    "refuta_si": "La expectativa no cae al relajar el percentil de funding (variante q=0,70): entonces no "
                 "importa quién paga y esto es reversión genérica contra el último movimiento, ya refutada "
                 "en S3 y en F001. También la mata que las operaciones donde el oi YA había caído rindan "
                 "igual que las del libro intacto (el flush no estaría adelante, estaría atrás) o que el "
                 "stop por encima del costo del libro se toque en más del 60% de los casos: querría decir "
                 "que el precio por debajo del costo del libro no obliga a nadie a nada.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"q": 0.80, "banda_min": 0.30},
                  {"q": 0.90, "banda_min": 0.30},
                  {"q": 0.80, "banda_min": 0.60},
                  {"q": 0.70, "banda_min": 0.30}],
}

VENTANA_PCT = 180       # 30 días de 4h: el nivel de funding y de oi propios de la moneda
VENTANA_ACUM = 60       # 10 días: el libro "fresco", el que todavía no digirió su entrada
BANDA_MAX = 1.50        # más allá ya se liquidó o el libro se remarcó: no es nuestro evento
MARGEN_SL = 0.25        # el stop, apenas del otro lado del costo del libro
R_TP = 1.5              # el flush sobrepasa: objetivo 1,5 veces la distancia a la invalidación
MAX_BARRAS = 30         # 5 días: el tiempo lo paga el funding, pero la tesis no es eterna
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, q, banda_min):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, funding, largos_* (NaN donde no hay dato).

    Todo lo que se mira en la barra i depende de barras <= i. Las comparaciones con NaN dan False,
    así que sin dato de oi o de funding no sale señal."""
    c, oi, fund = df["c"], df["oi"], df["funding"]
    a = atr(df)
    # costo del libro fresco: precio medio ponderado por el interés abierto que se ABRIÓ
    nuevo = oi.diff().clip(lower=0)
    peso = nuevo.rolling(VENTANA_ACUM, min_periods=VENTANA_ACUM // MIN_P).sum()
    costo = ((c * nuevo).rolling(VENTANA_ACUM, min_periods=VENTANA_ACUM // MIN_P).sum() / peso
             ).where(peso > 0)
    # ¿quién paga el alquiler, en la escala de esta moneda?
    alto = fund.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1)
    bajo = fund.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(1 - q).shift(1)
    # ¿el libro sigue entero? (oi en monedas: una caída de precio no lo baja por valuación)
    cargado = oi >= oi.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).median().shift(1)
    dolor = ((costo - c) / a).where(a > 0)          # >0: los largos frescos están en pérdida
    banda_c = (dolor >= banda_min) & (dolor <= BANDA_MAX)
    banda_l = (-dolor >= banda_min) & (-dolor <= BANDA_MAX)
    # solo el primer cruce: el evento es ponerse bajo el agua, no seguir estándolo
    corto = (fund >= alto) & (fund > 0) & cargado & banda_c & ~banda_c.shift(1, fill_value=False)
    largo = (fund <= bajo) & (fund < 0) & cargado & banda_l & ~banda_l.shift(1, fill_value=False)
    cv, av, kv = (x.to_numpy(float) for x in (c, a, costo))
    out = []
    for i in np.flatnonzero(corto.to_numpy()):
        i = int(i)
        sl = kv[i] + MARGEN_SL * av[i]
        out.append(Senal(i, -1, sl=float(sl), tp=float(cv[i] - R_TP * (sl - cv[i])),
                         max_barras=MAX_BARRAS, tag="F007"))
    for i in np.flatnonzero(largo.to_numpy()):
        i = int(i)
        sl = kv[i] - MARGEN_SL * av[i]
        out.append(Senal(i, 1, sl=float(sl), tp=float(cv[i] + R_TP * (cv[i] - sl)),
                         max_barras=MAX_BARRAS, tag="F007"))
    return sorted(out, key=lambda s: s.i)
