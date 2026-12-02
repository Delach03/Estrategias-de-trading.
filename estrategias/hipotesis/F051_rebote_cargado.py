# -*- coding: utf-8 -*-
"""F051 — El rebote que se cargó de contratos nuevos: vender el fracaso, no el rebote.

SECCIÓN VENTAS (solo cortos, BTC bajista a 90 días). El banco aplica el régimen y el lado.

LA DISTINCIÓN QUE HACE EL INTERÉS ABIERTO Y QUE NADIE APLICÓ A UN REBOTE

El interés abierto tiene una lectura limpia y es la única que los datos de este laboratorio dan sin
ambigüedad: en un tramo al alza, OI que SUBE significa contratos NUEVOS (alguien abrió posición),
y OI que BAJA significa contratos que se CIERRAN. Aplicada a un rebote dentro de una tendencia
bajista, esa distinción separa dos rebotes que en el gráfico son idénticos:

- Rebote con OI CAYENDO: son cortos recomprando. El que compra está cerrando, no abriendo. Cuando
  termina de cerrar, no queda nadie cargado y el rebote simplemente se apaga. No hay operación.
- Rebote con OI SUBIENDO: son LARGOS NUEVOS. Alguien abrió posición comprando el rebote, con
  apalancamiento, en un mercado que viene bajando. Esa cohorte tiene su precio de entrada metido
  dentro del rebote, justo arriba del precio actual, y no tiene tendencia de fondo que la respalde.

La segunda es la operable, y lo que se vende no es el rebote: es su FRACASO. Mientras el rebote
sube, la cohorte nueva está en ganancia y no hace nada. En el momento en que el rebote cede su
estructura, esa cohorte pasa a estar bajo el agua entera y de golpe, porque entró toda en 36 horas
y en un rango estrecho. Sus stops y sus liquidaciones son ventas a mercado, y el bid de un mercado
bajista es fino.

QUIÉN PIERDE DEL OTRO LADO, IDENTIFICADO POR EL DATO Y NO POR EL RELATO

El comprador de rebote apalancado, y no es una suposición: el OI dice cuántos contratos se abrieron
y en qué barras, y el precio de esas barras dice a qué precio. Es la única cohorte de este mercado
que se puede ubicar en el eje de precios con los datos disponibles, porque entró en una ventana
corta y acotada. F009 miró OI cayendo con precio cayendo (liquidación ya en curso: llega tarde, y la
fuente de Galton-Watson explica por qué: el 88% del flujo forzado pasa en 30 minutos y una barra de
1h lo contiene cerrado). F007 miró funding alto con OI alto (estado, sin disparo). F018 miró
tendencia con flujo. Ninguno midió la carga de contratos nuevos DENTRO de un rebote contratendencia
y la operó en su quiebre. La ficha de absorción lo dice explícitamente: la trampa alcista (OI que
sube en una zona estrecha mientras el precio no avanza, y la ruptura bajista de ese clúster) es el
setup que nunca se escribió.

Por qué no se arbitra: exige vender después de dos días verdes, cuando el mercado está lleno de
llamados al piso, y exige NO vender el rebote que no se cargó de contratos —que es la mayoría y el
que más tienta—. El corto discrecional vende el primer impulso al alza, se come el rebote entero y
sale justo cuando la operación empieza.

CONDICIONES (dos familias, ninguna repetida)

(a) precio: mínimo de las últimas lb barras hecho hace <= 36 barras, rebote desde ese mínimo de
    >= b ATR con su máximo ya confirmado (>= 2 barras cerradas que no lo superaron), moneda por
    debajo de su media de 20 días, y el gatillo tras cierre: la barra cierra por debajo del mínimo
    de las 3 barras previas y en el 40% inferior de su rango. Es el estado y su disparo: UNA
    condición. El segundo movimiento es el fracaso, no el rebote.
(b) apalancamiento: el OI en monedas subió durante esas 36 barras por encima de su propio cuantil qo
    (ventana de 480 barras de la MISMA moneda, para no comparar escalas entre monedas). Contratos
    nuevos abiertos mientras el precio subía dentro de un mercado bajista.

No se agrega funding ni largos_*: serían una segunda medida de la misma familia (b), que según el
Manual cuenta como una sola condición y acá no agregaría nada que el OI no diga ya.

STOP, CALIDAD Y SALIDA

AEL = el máximo del rebote, exigido como pivote confirmado (>= K_CONF barras cerradas que no lo
superaron). Es el nivel correcto y no uno cualquiera: por encima de ahí la cohorte vuelve a estar en
ganancia y la tesis se cae. Colchón por señal según su Q (tamaño del rebote en ATR, volumen del
quiebre, dónde cerró, tbuy/vol del quiebre y qué tan extrema fue la carga de OI): 1 ATR con Q
limpia, 1,5 ATR con Q pobre, sin entrada con Q mala.

Objetivo: el mínimo que originó el rebote. Es el nivel estructural que el mecanismo autoriza: ahí
están los stops de la cohorte que compró el rebote y ahí vuelve a empezar el tramo. Trailing de 1 R
para cobrar la parte en que la venta forzada se extiende más allá. `max_barras` = 168 (una semana)
como interruptor: si en una semana el rebote no se deshizo, la cohorte dejó de estar atrapada.

LA LIMITACIÓN QUE HAY QUE DECLARAR

El walk-forward tiene 42 días bajistas. En 1h son ~1.000 barras por moneda y la muestra puede no
llegar a C1 (100 operaciones). Por eso los umbrales se eligen por el mecanismo y del lado permisivo
(cuantil 0,70, rebote de 1,2 ATR): bajarlos para ganar muestra sería sobreajuste, pero exigir más de
lo que el mecanismo pide sería regalar la muestra que no hay. El OI, además, existe desde 2020-09 en
BTC y 2021-12 en las otras siete: el entrenamiento útil es 2022-2023, que por suerte es donde está
casi todo el régimen bajista.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F051_rebote_cargado",
    "seccion": "VENTAS",
    "mecanismo": "El interés abierto da una lectura sin ambigüedad: en un tramo al alza, OI que sube son "
                 "contratos NUEVOS y OI que baja son contratos que se CIERRAN. Aplicada a un rebote "
                 "dentro de una tendencia bajista separa dos rebotes idénticos en el gráfico: si el OI "
                 "cae, son cortos recomprando (el comprador está cerrando, cuando termina el rebote se "
                 "apaga y no queda nadie cargado); si el OI sube, son LARGOS NUEVOS apalancados que "
                 "abrieron comprando un rebote en un mercado que baja, con su precio de entrada metido "
                 "dentro del rebote y sin tendencia de fondo que los respalde. Lo que se vende no es el "
                 "rebote: es su FRACASO. Mientras sube, esa cohorte está en ganancia y no hace nada; "
                 "cuando el rebote cede su estructura pasa a estar bajo el agua entera y de golpe, "
                 "porque entró toda en 36 horas y en un rango estrecho, y sus stops y liquidaciones son "
                 "ventas a mercado contra el bid fino de un mercado bajista. La cohorte no es un relato: "
                 "el OI dice cuántos contratos se abrieron y en qué barras, y el precio de esas barras "
                 "dice a qué precio; es la única cohorte ubicable en el eje de precios con estos datos, "
                 "porque entró en una ventana corta y acotada. F009 miró OI cayendo con precio cayendo "
                 "(liquidación ya en curso: llega tarde, el 88% del flujo forzado pasa en 30 minutos y "
                 "una barra de 1h lo contiene cerrado); F007 miró funding alto con OI alto, un estado sin "
                 "disparo; F018 miró tendencia con flujo. Ninguno midió la carga de contratos nuevos "
                 "DENTRO de un rebote contratendencia ni la operó en su quiebre, que es la trampa alcista "
                 "que la fuente de absorción de OI describe y nadie escribió. No se arbitra porque exige "
                 "vender después de dos días verdes, cuando todos llaman al piso, y exige NO vender el "
                 "rebote que no se cargó de contratos, que es la mayoría y el que más tienta.",
    "regla": "En 1h, solo cortos. Mínimo de las últimas lb barras hecho hace <= 36 barras; rebote desde ese "
             "mínimo hasta su máximo >= b ATR, con el máximo confirmado (>= 2 barras cerradas que no lo "
             "superaron) y al menos 2 barras de recorrido; cierre de la moneda por debajo de su media de "
             "480. Carga: (oi / oi de hace 36 barras - 1) >= su cuantil qo de las últimas 480 barras de la "
             "MISMA moneda. Gatillo tras cierre: la barra cierra por debajo del mínimo de las 3 previas y "
             "en el 40% inferior de su rango. Q por tamaño del rebote (>= 1,8 ATR), volumen del quiebre "
             "(>= 1,3 x mediana de 120), cierre en el 25% inferior, tbuy/vol <= 0,45 y carga de OI por "
             "encima de su cuantil 0,85: colchón 1 ATR con Q >= 3, 1,5 ATR con 2, sin entrada con <= 1. "
             "Stop = máximo del rebote + colchón; se descarta con R fuera de [0,8; 4,5] ATR o R < 0,8% del "
             "precio. Objetivo: el mínimo que originó el rebote, exigiendo >= 1,3 R. Trailing tr x R. "
             "max_barras 168.",
    "prediccion": "~7 operaciones por moneda y año de régimen bajista; n entre 140 y 320 en entrenamiento "
                  "(el bajista útil es 2022-2023, donde ya hay OI de las 8) y entre 60 y 140 en "
                  "walk-forward, que tiene solo 42 días bajistas: C1 puede quedar corta ahí y no se "
                  "compensa aflojando umbrales. Acierto 40-46% con payoff 1,8-2,4 R, mayoría de salidas "
                  "por objetivo y trailing y no por tiempo. E > +0,40% neto por operación en LOS DOS "
                  "tramos, PF >= 1,20, SR/op >= 0,25 en entrenamiento y >= 0,35 en walk-forward. Exceso "
                  "sobre ventas al azar del MISMO lado en el MISMO régimen y de igual duración > +0,35% "
                  "con p < 0,05 y en >= 6 de 8 monedas (vender al azar en bajista ya gana: lo que se "
                  "reclama es solo la identificación de la cohorte). Racha perdedora esperada ~ "
                  "ln(220)/ln(1/0,58) ~ 10, y hasta ~16 porque las 8 monedas rebotan juntas.",
    "refuta_si": "La mata que el OI no aporte: si la misma regla con la carga INVERTIDA (OI cayendo "
                 "durante el rebote, que es cortos recomprando) rinde lo mismo o mejor, entonces lo que "
                 "se cobra es vender rebotes en tendencia bajista y eso es S1 al revés, sin cohorte "
                 "ninguna. La mata que el exceso sobre ventas al azar en régimen bajista tenga p >= 0,05: "
                 "en bajista el nulo ya gana y la hipótesis solo reclama lo que agrega encima. La mata que "
                 "las operaciones mueran por stop en más de la mitad de los casos, porque el reclamo es "
                 "que por encima del máximo del rebote la cohorte vuelve a estar en ganancia y eso debería "
                 "ser raro justo después del quiebre. La mata que el objetivo (el mínimo de origen) casi "
                 "nunca se alcance: significaría que el rebote se deshace sin llegar a soltar a la cohorte, "
                 "o sea que la venta forzada no existe. Y la mata una racha perdedora muy por encima de 16 "
                 "con R medio negativo.",
    "tf": "1h",
    "calentamiento": 720,
    "variantes": [
        {"b": 1.2, "qo": 0.70, "lb": 72, "tr": 1.0},
        {"b": 1.8, "qo": 0.70, "lb": 72, "tr": 1.0},
        {"b": 1.2, "qo": 0.80, "lb": 120, "tr": 1.0},
        {"b": 1.2, "qo": 0.70, "lb": 72, "tr": 0.0},
    ],
}

VENT_REB = 36         # 1,5 días: la ventana en que la cohorte entera entra y en la que se mide su carga
NORMAL = 480          # 20 días: la carga de OI se juzga contra la propia historia de la moneda
SMA_LARGA = 480       # fase de la moneda, por encima del filtro de sección
MED_VOL = 120         # 5 días: volumen normal de la moneda
K_CONF = 2            # el máximo del rebote existe recién con K_CONF barras que no lo superaron
RR_MIN = 1.3
R_MIN, R_MAX = 0.8, 4.5
MIN_R_PCT = 0.008     # 0,12% de ida y vuelta <= 15% de R
MAX_B = 168           # una semana: más que eso y la cohorte ya no está atrapada


def senales(df, b=1.2, qo=0.70, lb=72, tr=1.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Lo de la barra i solo mira barras <= i."""
    h, l, c, vol, oi = df["h"], df["l"], df["c"], df["vol"], df["oi"]
    a = atr(df)

    # --- familia (b): contratos NUEVOS abiertos durante el rebote, contra la escala de esta moneda
    prev = oi.shift(VENT_REB)
    carga = (oi / prev - 1.0).where((oi > 0) & (prev > 0))
    umbral = carga.rolling(NORMAL).quantile(qo)
    umbral_alto = carga.rolling(NORMAL).quantile(0.85)
    cargado = carga >= umbral

    # --- familia (a): la fase de la moneda y el gatillo tras cierre (el FRACASO, no el rebote)
    cuerpo = h - l
    quiebre = (c < l.rolling(3).min().shift(1)) & (cuerpo > 0) & ((c - l) <= 0.40 * cuerpo)
    fase = c < c.rolling(SMA_LARGA).mean()

    cond = (cargado & quiebre & fase).to_numpy()

    cv, hv, lv = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float)
    av, vv = a.to_numpy(float), vol.to_numpy(float)
    mvv = vol.rolling(MED_VOL).median().to_numpy(float)
    rtb = (df["tbuy"] / vol).where(vol > 0).to_numpy(float)
    cgv, uav = carga.to_numpy(float), umbral_alto.to_numpy(float)
    lb = int(lb)

    out = []
    for i in np.flatnonzero(cond):
        i = int(i)
        if i < lb or not (np.isfinite(av[i]) and av[i] > 0 and np.isfinite(mvv[i]) and mvv[i] > 0):
            continue

        # el mínimo de la pata bajista: tiene que ser el más bajo de lb barras y además reciente,
        # para que la carga de OI medida en VENT_REB corresponda al rebote y no a otra cosa
        p = i - lb + 1 + int(np.argmin(lv[i - lb + 1:i + 1]))
        if i - p > VENT_REB or i - p < 4:
            continue

        # el rebote y su máximo ya confirmado
        jh = p + 1 + int(np.argmax(hv[p + 1:i + 1]))
        if jh - p < 2 or i - jh < K_CONF:
            continue
        rebote = hv[jh] - lv[p]
        if rebote < b * av[i]:
            continue

        # calidad Q de ESTA señal: elige el colchón o descarta la entrada
        rango = hv[i] - lv[i]
        pts = 0
        pts += rebote >= 1.8 * av[i]                           # hubo rebote de verdad que cargar
        pts += vv[i] >= 1.3 * mvv[i]                           # el quiebre se pagó
        pts += rango > 0 and (hv[i] - cv[i]) >= 0.75 * rango   # cerró en el cuarto inferior
        pts += np.isfinite(rtb[i]) and rtb[i] <= 0.45          # agresión vendedora en el quiebre
        pts += np.isfinite(uav[i]) and cgv[i] >= uav[i]        # carga de OI extrema, no apenas alta
        if pts <= 1:
            continue
        colchon = 1.0 if pts >= 3 else 1.5

        sl = hv[jh] + colchon * av[i]                          # AEL: arriba de ahí la cohorte vuelve a ganar
        riesgo = sl - cv[i]
        if riesgo <= 0 or not (R_MIN * av[i] <= riesgo <= R_MAX * av[i]):
            continue
        if riesgo < MIN_R_PCT * cv[i]:
            continue                                           # el peaje se comería más del 15% de R
        tp = lv[p]                                             # el mínimo que originó el rebote
        if cv[i] - tp < RR_MIN * riesgo:
            continue
        out.append(Senal(i, -1, sl=float(sl), tp=float(tp),
                         trail=float(tr * riesgo) if tr > 0 else None,
                         max_barras=MAX_B, tag="F051"))
    return out
