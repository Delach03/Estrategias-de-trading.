"""F043 — La ventanilla del funding: los dos flujos que cruzan el spread por una razón de caja.

El funding de un perpetuo no es una señal de sentimiento: es una TRANSFERENCIA DE EFECTIVO que ocurre
en un instante conocido y publicado, 00:00, 08:00 y 16:00 UTC, y que se cobra sobre el nominal de la
posición que esté abierta en ESE segundo. Un segundo antes no se debe nada; un segundo después se
debe todo. Esa discontinuidad genera dos flujos mecánicos, los dos en el mismo sentido y los dos sin
una sola unidad de información sobre el precio:

1. **El que paga se va.** Con funding positivo, el largo apalancado que no quiere pagar el período
   achica o cierra en los minutos previos al sello. Vende a mercado porque la razón es un vencimiento
   horario, no un precio: paga el spread para no pagar el cupón.
2. **El que cobra se amontona.** El mismo sello que el largo esquiva es el que el carry quiere
   cobrar: estar corto en perpetuo en el instante de la liquidación es el requisito para recibir. El
   que opera la base abre o agranda su pata corta ANTES del corte, no después.

Con funding positivo las dos cohortes venden en la misma hora. Y las dos tienen fecha de
reversión escrita de antemano: pasado el sello, el que se fue quiere su posición de vuelta (nunca
cambió de opinión: cambió de hora) y el que se amontonó para cobrar ya cobró y no tiene ninguna razón
para seguir corto hasta el próximo corte. El desbalanceo de una hora se desarma en las horas
siguientes. Con funding negativo, todo el párrafo al revés.

Esto no es «filtro de funding», que ya murió tres veces acá (S5 como filtro, F007 contra el oi, F010
precio contra carry, F015 con tendencia, F042 como peaje atribuido). Ninguna de esas usa el dato que
esta hipótesis usa: el RELOJ del cobro. Todas tratan el funding como un nivel que describe un estado
que dura días; acá el funding solo dice CUÁNTO vale esquivar el sello y DE QUÉ LADO, y lo que produce
la operación es la hora. Es una idea que en 4h no se puede escribir: las barras de 4h contienen el
sello adentro y mezclan la huida con la reversión en el mismo precio de cierre. En 1h la hora previa
al corte y la hora posterior son dos barras distintas, y el mecanismo vive exactamente en el borde
entre las dos.

Por qué no se arbitra hasta desaparecer: se arbitra, y por eso el efecto tiene que ser chico. Lo que
queda del otro lado es un costo real de inventario — quien compra la huida de las 23:00 se queda
corto de efectivo y largo de riesgo justo cuando el libro está más fino, y encima paga el funding que
el otro esquivó. Esa prima de inventario no se puede competir a cero mientras el cupón exista. La
predicción honesta es un efecto de décimas, y de ahí sale la exigencia de que el tramo mecánico sea
MATERIAL: si la hora previa al cobro movió menos de m ATR, el premio no paga el 0,12%.

El stop es estructural y lo da el propio mecanismo: el AEL es el extremo que dejó la barra de la
huida, el precio al que el flujo mecánico dejó de encontrar contraparte. Si el precio lo perfora, lo
que pasó en esa hora no fue una razón de caja sino información, y la tesis está muerta sin discusión.
El colchón es de 1,5 ATR y no de 1: la barra de decisión es por construcción una expansión de
volatilidad (se exige que se haya movido m ATR en una hora), que es justo el caso en que el método
pide el colchón ancho, y el motor para por TOQUE y no por cierre, así que el stop tiene que quedar
más allá de donde llega la mecha del siguiente desbalanceo. El objetivo tampoco es un múltiplo: es el reclamo del precio desde el que
la cohorte empujó (la apertura de la barra) más la misma medida otra vez, porque el que se fue
reentra y el que cobró cierra, y las dos cosas pasan por encima del precio al que vendieron. La
vigencia es un período de funding: a las 8 horas hay un sello nuevo y la población es otra.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F043_ventanilla",
    "mecanismo": "El funding es una transferencia de efectivo en un instante publicado (00, 08 y 16 UTC) "
                 "sobre el nominal abierto en ESE segundo: un segundo antes no se debe nada, un segundo "
                 "después se debe todo. Esa discontinuidad produce dos flujos mecánicos en la misma hora y "
                 "en el mismo sentido, ninguno con información de precio. Con funding positivo: (1) el "
                 "largo apalancado que no quiere pagar el período cierra a mercado antes del sello —paga el "
                 "spread para no pagar el cupón—, y (2) el carry que quiere COBRAR necesita estar corto en "
                 "el instante de la liquidación, así que abre su pata corta antes del corte, no después. "
                 "Las dos cohortes tienen fecha de reversión escrita: pasado el sello, el que se fue quiere "
                 "su posición de vuelta (cambió de hora, no de opinión) y el que se amontonó ya cobró y no "
                 "tiene razón para seguir ahí hasta el próximo corte. No es un filtro de funding (eso murió "
                 "en S5, F007, F010, F015 y F042, que lo tratan como un nivel que describe un estado de "
                 "días): acá el funding solo dice cuánto vale esquivar el sello y de qué lado, y lo que "
                 "produce la operación es el RELOJ del cobro. En 4h no se puede escribir, porque la barra "
                 "contiene el sello adentro y mezcla la huida con la reversión en el mismo cierre. Del otro "
                 "lado queda una prima de inventario que no se compite a cero: el que compra la huida de "
                 "las 23:00 se queda largo de riesgo con el libro fino y encima paga el cupón que el otro "
                 "esquivó.",
    "regla": "En 1h, en la barra que CIERRA en un instante de funding (abre 23, 7 o 15 UTC): si la última "
             "tasa liquidada conocida vale al menos f veces el funding absoluto normal de 20 días de la "
             "moneda, y esa barra se movió en el sentido del lado que PAGA (abajo si el funding es "
             "positivo) por al menos m ATR, cruzando el spread en ese sentido (desequilibrio taker del "
             "mismo signo) → entrar en la apertura siguiente, ya pasado el sello, CONTRA el flujo "
             "mecánico. Stop: el extremo de la barra de la huida (AEL) menos 1,5 ATR, el colchón ancho "
             "porque esa barra es por definición una expansión y el motor para por toque. Objetivo: la apertura "
             "de esa barra más la misma medida del tramo (reclamo + reentrada). Trailing de tr ATR y "
             "vigencia de un período de funding.",
    "prediccion": "n entre 200 y 600 (3 sellos por día y 8 monedas, pero funding desde 2020-09 en BTC y "
                  "2021-12 en las otras siete: ~2 años de entrenamiento, no 4, y los filtros dejan ~2% de "
                  "las barras de decisión), o sea ~20 operaciones por moneda y año. E > +0,20% neto por "
                  "operación en las 8 monedas en LOS DOS tramos, con acierto 45-55% y payoff ~1,1 R (R ≈ "
                  "2 ATR de 1h ≈ 1,4% en BTC, donde el 0,12% de costo pesa ~9% de R; es la hipótesis más "
                  "cara de las tres y por eso exige que el tramo mecánico sea material). PF >= 1,15, "
                  "SR/op >= 0,20. Racha perdedora esperada ≈ "
                  "ln(300)/ln(1/0,52) ≈ 9, y hasta ~17 porque las 8 monedas comparten el sello y el mismo "
                  "reloj. Los dos lados positivos, el largo (funding positivo, que es el estado habitual "
                  "del perpetuo) con más muestra.",
    "refuta_si": "La mata que el efecto se apague en el tiempo: si rinde en 2021-22 y se aplana en 2023, es "
                 "una ineficiencia que los ejecutores ya cerraron y el walk-forward la va a matar igual. La "
                 "mata que la expectativa no dependa de f (si esquivar un cupón grande rinde lo mismo que "
                 "esquivar uno normal, lo que se cobra no es el cupón sino reversión genérica de una hora, "
                 "ya refutada en S3). La mata que entrar en una hora CUALQUIERA, con la misma exigencia de "
                 "desplazamiento y agresión, rinda lo mismo: ahí no hay ventanilla, hay reversión intradía. "
                 "La mata que gane el lado del flujo mecánico en vez del contrario: querría decir que la "
                 "hora previa al sello la mueve información y no caja. Y racha perdedora muy por encima de "
                 "17 con R medio negativo.",
    "tf": "1h",
    "calentamiento": 700,
    "variantes": [{"f": 1.5, "m": 0.8, "tr": 2.5, "vig": 8},
                  {"f": 1.0, "m": 0.8, "tr": 2.5, "vig": 8},
                  {"f": 1.5, "m": 1.2, "tr": 2.5, "vig": 8},
                  {"f": 1.5, "m": 0.8, "tr": 0.0, "vig": 24}],
}

HORAS_PREVIAS = (23, 7, 15)   # barras que CIERRAN en 00, 08 y 16 UTC: el instante del cobro
V_BASE = 480                  # 20 días: el cupón NORMAL por período de esta moneda (60 liquidaciones)
MIN_P = 2                     # fracción de ventana exigida para tener línea de base
COLCHON = 1.5                 # la barra de decisión ES una expansión y el motor para por toque
PROY = 1.0                    # el que se fue reentra: el tramo mecánico otra vez, del otro lado
R_MIN = 1.5                   # menos riesgo que esto y el 0,12% se come más del 15% de R
R_MAX = 5.0                   # más que esto no es una hora de caja, es un evento


def senales(df, f, m, tr, vig):
    """df: t (ms, apertura de la barra), o, h, l, c, vol, tbuy y derivados. Todo con barras <= i."""
    o, c, vol = df["o"], df["c"], df["vol"]
    a = atr(df)
    ts = pd.to_datetime(df["t"], unit="ms", utc=True)
    hora = ts.dt.hour

    # cuánto vale esquivar ESTE sello, medido contra lo que esta moneda cobra normalmente por período.
    # Nunca un umbral absoluto: cada perpetuo tiene su nivel y su signo medio.
    tasa = df["funding"]
    normal = tasa.abs().rolling(V_BASE, min_periods=V_BASE // MIN_P).mean()
    caro = (tasa.abs() >= f * normal) & (tasa.abs() > 0)

    d = -np.sign(tasa)                                   # +1 cuando los largos pagan: compramos la huida
    r = np.log(c / o)                                    # lo que se movió DENTRO de la hora del cobro
    huida = (-d * r) >= m * (a / c)                       # y se movió en el sentido del que paga
    imb = ((2 * df["tbuy"] - vol) / vol.where(vol > 0))   # desequilibrio taker de la barra, en [-1, 1]
    cruzo = (-d * imb) > 0                                # el que se fue cruzó el spread: razón de caja

    cond = hora.isin(HORAS_PREVIAS) & caro & huida & cruzo

    cv, av, ov = c.to_numpy(float), a.to_numpy(float), o.to_numpy(float)
    hv, lv, dv = df["h"].to_numpy(float), df["l"].to_numpy(float), d.to_numpy(float)
    out = []
    for i in np.flatnonzero(cond.to_numpy()):
        i = int(i)
        lado = 1 if dv[i] > 0 else -1
        # AEL: el precio al que el flujo mecánico dejó de encontrar contraparte, ya cerrado
        ael = lv[i] if lado > 0 else hv[i]
        sl = ael - lado * COLCHON * av[i]
        riesgo = abs(cv[i] - sl)
        if not (R_MIN * av[i] <= riesgo <= R_MAX * av[i]):
            continue                                      # fuera de rango: no hay operación pagable
        tp = ov[i] + lado * PROY * abs(ov[i] - ael)       # reclamo del tramo + la reentrada del que se fue
        out.append(Senal(i, lado, sl=float(sl), tp=float(tp),
                         trail=float(tr * av[i]) if tr > 0 else None,
                         max_barras=int(vig), tag="F043"))
    return out
