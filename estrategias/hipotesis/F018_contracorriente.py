"""F018 — El que se pone en contra de una tendencia lenta: retroceso con libro creciendo.

El operador observa que las tendencias de la temporalidad diaria duran semanas y que dentro de
ellas las temporalidades menores forman sus propias tendencias cortas. Esta hipótesis dice POR QUÉ
eso importa y cuál de los dos flujos paga.

La tendencia de semanas la empuja flujo lento: asignación, acumulación en spot, mandatos que se
trabajan por días. Ese flujo no se interrumpe por un retroceso de uno o dos días. El retroceso lo
empuja flujo rápido y apalancado. La diferencia entre un retroceso donde el flujo rápido CIERRA
posiciones y uno donde las ABRE no se ve en el gráfico, pero la publica el exchange:

- `oi` en monedas SUBIENDO durante el retroceso = se abrieron posiciones nuevas mientras el precio
  iba en contra de la tendencia mayor. No fueron cierres, no fue desapalancamiento: fue
  posicionamiento nuevo.
- El flujo taker neto del retroceso VENDEDOR (en una tendencia alcista) dice que el lado agresivo
  de esas aperturas fue el vendedor. Cruzando los dos datos, lo que se abrió son cortos nuevos,
  tomados a los precios del retroceso, contra una tendencia que lleva semanas.

Esa cohorte tiene su invalidación en un solo lugar y todos en el mismo: el máximo del tramo, que es
el precio visible más obvio del gráfico. Cuando el flujo lento vuelve a aparecer —y no se fue, solo
dejó de ser el marginal por un día— el precio sube hacia ahí, y al llegar la cobertura de esos
cortos acelera el recorrido. El objetivo de la operación es exactamente ese máximo, no un múltiplo
de ATR: es donde están las órdenes.

Quién pierde: el que vende en contra de un flujo más lento y más grande que el suyo, con
apalancamiento y con el stop en el lugar donde está el de todos los demás.

Por qué no se arbitra: exige distinguir un retroceso con libro creciendo de uno con libro cayendo
(sin `oi` son el mismo gráfico), normalizar ese crecimiento contra la escala de cada moneda, y
comprar debilidad cuando lo que se ve es debilidad.

Qué NO es. No es S1 ni ninguna ruptura: no hay borde roto, la entrada está DENTRO del tramo y por
debajo del máximo, y el objetivo es el máximo en lugar de un recorrido abierto. No es F011, que
usaba el `oi` para decidir hacia qué lado romper un rango y entraba con la ruptura; acá no hay
rango ni ruptura y el `oi` identifica a una cohorte contraria a una tendencia ya establecida. No es
F004, que compraba la recuperación de un nivel ROTO después de un flush forzado; acá el nivel no se
rompió nunca y lo que se compra es la pausa de un retroceso ordinario. No es F017: ahí la cohorte
atrapada está del lado del precio que ya se movió y se opera la continuación de ese tramo; acá la
cohorte está en contra del tramo mayor y se opera el final del tramo menor.

Simetría: el caso espejo es tendencia bajista de semanas, rebote de un día con `oi` subiendo y
flujo taker COMPRADOR (largos nuevos contra la caída), objetivo el mínimo del tramo.

Nota de muestra: `oi` arranca en 2021-12 para las 7 alts (2020-09 para BTC): el entrenamiento
efectivo son ~2 años.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F018_contracorriente",
    "mecanismo": "La tendencia de semanas la empuja flujo lento (asignación, acumulación, mandatos que se "
                 "trabajan por días) y no se interrumpe por un retroceso de un día; el retroceso lo empuja "
                 "flujo rápido apalancado. La diferencia entre un retroceso donde ese flujo CIERRA y uno "
                 "donde ABRE no está en el gráfico pero la publica el exchange: oi en monedas subiendo "
                 "durante el retroceso = posiciones nuevas, y flujo taker neto vendedor en ese mismo tramo "
                 "= el lado agresivo de esas aperturas fue el vendedor. Cruzados: cortos nuevos tomados a "
                 "los precios del retroceso contra una tendencia de semanas. Toda esa cohorte tiene su "
                 "invalidación en el mismo precio, el máximo del tramo, que es el nivel más obvio del "
                 "gráfico; cuando el flujo lento vuelve a ser el marginal, el precio va hacia ahí y la "
                 "cobertura acelera el recorrido. El objetivo es ese máximo, no un múltiplo de ATR: es "
                 "donde están las órdenes. Pierde el que vende contra un flujo más lento y más grande que "
                 "el suyo con el stop donde está el de todos. No se arbitra porque sin oi un retroceso con "
                 "libro creciendo y otro con libro cayendo son el mismo gráfico, y porque hay que comprar "
                 "debilidad. No es ruptura (la entrada está dentro del tramo), ni F011 (ahí el oi elegía "
                 "hacia qué lado romper un rango), ni F004 (ahí el nivel estaba roto por un flush forzado).",
    "regla": "En 4h: tendencia mayor de n barras de al menos 4 ATR con el cierre del lado correcto de su "
             "media de n; retroceso de entre 1 y 3 ATR desde el máximo de las últimas j barras; el oi "
             "creció en esas j barras por encima de su percentil q de 180 barras; el flujo taker neto de "
             "esas j barras es vendedor; y el cierre actual es mayor que el anterior (el retroceso frenó) "
             "-> largo en la apertura siguiente, objetivo el máximo de las j barras, stop 0,3 ATR bajo el "
             "mínimo del retroceso (mínimo 0,8 ATR), vigencia 18 barras. El espejo para la tendencia "
             "bajista.",
    "prediccion": "E > +0,45% neto por operación en las 8 monedas en ambos tramos, con acierto 50-60% "
                  "(el objetivo está a 1-3 ATR y el stop es más corto que el objetivo) y exceso sobre "
                  "entradas al azar de igual dirección y duración > +0,30% en al menos 6 de las 8 monedas. "
                  "Los dos lados positivos; el largo más numeroso porque hubo más semanas de tendencia "
                  "alcista que bajista en la muestra.",
    "refuta_si": "Los retrocesos con el oi CAYENDO rinden lo mismo: entonces el libro no distingue nada y "
                 "esto es comprar retrocesos en tendencia, que no tiene mecanismo propio. También la mata "
                 "que quitar la condición de flujo taker no cambie la expectativa (sin saber quién fue el "
                 "agresor, el oi creciente podría ser la tendencia sumando posiciones a favor y no una "
                 "cohorte en contra), que la mayoría de las operaciones muera en el stop -el retroceso "
                 "pequeño sería la primera pata de un giro y no una pausa- o que el exceso sobre el nulo "
                 "sea <= 0 en más de 3 monedas.",
    "tf": "4h",
    "calentamiento": 500,
    "variantes": [{"n": 120, "j": 6, "q": 0.70},
                  {"n": 120, "j": 6, "q": 0.85},
                  {"n": 60, "j": 6, "q": 0.70},
                  {"n": 120, "j": 12, "q": 0.70}],
}

VENTANA_PCT = 180       # 30 días de 4h: la escala de crecimiento del libro propia de la moneda
TEND_MIN = 4.0          # el tramo mayor tiene que ser una tendencia, no una banda lateral
RETRO_MIN = 1.0         # menos que esto no deja espacio al objetivo frente a 0,12% de costo
RETRO_MAX = 3.0         # más que esto ya no es una pausa: es un giro y la cohorte corta va ganando
K_BORDE = 0.3           # bajo el mínimo del retroceso: ahí la pausa no era una pausa
SL_MIN = 0.8            # piso de riesgo: el mínimo del retroceso puede quedar pegado al cierre
MAX_BARRAS = 18         # 3 días: o el flujo lento vuelve a ser el marginal o la tesis era falsa
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, n, j, q):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, largos_*, funding (NaN donde no hay dato).

    Todo con barras <= i. Sin dato de oi las comparaciones dan False y no hay señal."""
    c, vol, oi = df["c"], df["vol"], df["oi"]
    a = atr(df)
    media = c.rolling(n).mean()
    pico = df["h"].rolling(j).max()                          # el techo del tramo menor
    valle = df["l"].rolling(j).min()
    previo = oi.shift(j)
    crece = ((oi - previo) / previo).where(previo > 0)        # libro que creció DURANTE el retroceso
    corte = crece.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1)
    nuevo = crece >= corte                                   # se abrieron posiciones, no se cerraron
    agresion = ((2 * df["tbuy"] - vol).rolling(j).sum() / vol.rolling(j).sum())
    # tendencia mayor de semanas, medida en ATR y confirmada por el lado de la media
    sube = ((pico - c.shift(n)) >= TEND_MIN * a) & (c > media)
    baja = ((c.shift(n) - valle) >= TEND_MIN * a) & (c < media)
    hueco, rebote = pico - c, c - valle                      # profundidad del tramo menor
    pausa = (hueco >= RETRO_MIN * a) & (hueco <= RETRO_MAX * a) & (c > c.shift(1))
    freno = (rebote >= RETRO_MIN * a) & (rebote <= RETRO_MAX * a) & (c < c.shift(1))
    lado = np.zeros(len(df), dtype=int)
    lado[(sube & pausa & nuevo & (agresion < 0)).to_numpy()] = 1    # cortos nuevos contra la subida
    lado[(baja & freno & nuevo & (agresion > 0)).to_numpy()] = -1   # largos nuevos contra la caída
    cv, av = c.to_numpy(float), a.to_numpy(float)
    pv, vv = pico.to_numpy(float), valle.to_numpy(float)
    objetivo = np.where(lado > 0, pv, vv)                    # donde están las órdenes de la cohorte
    borde = np.where(lado > 0, vv, pv)                       # el extremo del tramo menor
    riesgo = np.maximum(np.abs(cv - borde) + K_BORDE * av, SL_MIN * av)
    return [Senal(int(i), int(lado[i]), sl=float(cv[i] - lado[i] * riesgo[i]),
                  tp=float(objetivo[i]), max_barras=MAX_BARRAS, tag="F018")
            for i in np.flatnonzero(lado)]
