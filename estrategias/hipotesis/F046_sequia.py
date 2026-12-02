"""F046 — La deriva es lenta y el ruido se achica: comprar el retroceso QUIETO de una tendencia.

SECCIÓN COMPRAS (solo largos, BTC alcista a 90 días). El banco aplica el régimen y el lado.

LO QUE USA, Y ES LO ÚNICO QUE ESTE LABORATORIO MIDIÓ COMO REAL

De todo lo probado acá, una sola cosa quedó medida y sobrevivió: la MAGNITUD del movimiento se
predice —el rango de ayer y de la semana, relativos a lo normal de la moneda, anticipan el rango que
viene, con IC 0,25–0,58— y la DIRECCIÓN no. Y quedó medido el signo: la compresión NO anticipa
explosión; lo quieto sigue quieto (ahí murió S6). Ninguna hipótesis usó ese hallazgo, porque un
pronóstico de magnitud sin pronóstico de dirección no es una señal de compra.

Con secciones, sí lo es. La dirección ya no hay que pronosticarla: la fija la sección (largos en
mercado alcista) y la fase de la propia moneda. Lo que falta no es dirección, es GEOMETRÍA DE R, y
ahí el pronóstico de magnitud es exactamente el dato que hace falta.

EL MECANISMO: dos relojes distintos

La deriva y el ruido no salen del mismo proceso ni corren al mismo reloj.

- La DERIVA de una tendencia diaria la empuja flujo lento —asignación, acumulación, mandatos que se
  trabajan por días o semanas—. Es la observación del operador: las tendencias de la temporalidad
  diaria duran semanas o meses. Su tamaño por hora no depende de lo que hizo el rango de 1h ayer.
- El RUIDO de 1h —la excursión adversa dentro de la tendencia— es el proceso que SÍ persiste y SÍ se
  mide: rango de las últimas 24 h contra su propia mediana de 20 días.

Si el ruido se contrae y la deriva no, el cociente deriva/ruido sube. Y un stop que se dimensiona en
el ATR de AHORA (contraído) queda, en unidades de deriva, más lejos del precio de lo que estaba en
un retroceso ruidoso, mientras el objetivo —la medida de la pierna, que la dejó la deriva— no se
achicó. No se gana por acertar el rumbo: se gana porque en el estado quieto la misma deriva paga más
R antes de tocar el stop. Esto es lo contrario de pedirle a la compresión que explote: acá se le pide
que SIGA siendo compresión mientras el flujo lento hace su trabajo, que es lo que se midió.

QUIÉN PIERDE DEL OTRO LADO

1. El que vende un retroceso quieto: el efecto disposición (Odean 1998) dice que vende temprano lo
   que gana, y lo vende sin urgencia, en pedazos chicos. Esa es precisamente la razón de que el rango
   se contraiga: su oferta es la única que hay y no tiene prisa. El estado "retroceso quieto" y "el
   que vende es el que toma ganancia" son el mismo hecho visto de dos lados.
2. El mandato de volatilidad objetivo, que es el default de todo bot, todo curso y toda mesa que
   arriesga una fracción fija con stop en ATR: su exposición es ∝ 1/volatilidad, así que cuando la
   volatilidad realizada cae TIENE que agregar exposición, mecánicamente y después del hecho.
   Comprar el retroceso quieto es ponerse delante de esa recompra. F035 intentó cobrar ese flujo
   apostando contra el rebalanceo; acá se cobra yendo ANTES que él, en la dirección que él va a
   empujar.

Por qué no se arbitra: exige comprar cuando en la pantalla no pasa nada, aguantar horas planas con
el costo adentro, y aceptar que la mayor parte del resultado la ponen pocas operaciones que siguen
corriendo. Es el estado que el discrecional abandona por aburrimiento y el que el cazador de
rupturas descarta por falta de "fuerza".

CONDICIONES (dos familias, ninguna repetida)

(a) precio: fase alcista de la propia moneda (cierre sobre la media de 20 días y último mínimo de
    swing confirmado por encima del anterior), una pierna LÍQUIDA (desplazamiento ≥ d ATR con una
    barra de volumen ≥ 1,3 × la mediana de 120), un retroceso de al menos un tercio de esa pierna
    sin perder su origen, el rango de 24 h por debajo de q veces su mediana de 20 días (la sequía) y
    el gatillo tras cierre: la barra que cierra por encima del máximo de la anterior en la mitad alta
    de su rango. Todo esto es UNA condición: es la definición del estado, no confluencia.
(c) tiempo: el cierre del gatillo cae entre las 08:00 y las 20:00 UTC. La deriva que tiene que pagar
    la operación la imprime el flujo lento, y ese flujo está en la mesa en la sesión EU/US. Un
    retroceso que se "recupera" a las 03:00 lo sostiene un libro a una fracción de su profundidad.
    El reloj es el único ingrediente con buena hoja de servicios en este laboratorio (9 de 10 por
    encima del azar, exceso mediano +1,2%).

No se agrega apalancamiento (oi, funding, largos_*): costaría la mitad del entrenamiento y el
mecanismo no lo necesita. El retroceso quieto no es una afirmación sobre quién está cargado.

STOP, CALIDAD Y SALIDA

AEL = el piso del retroceso, exigido como pivote CONFIRMADO: el mínimo del tramo desde el techo de
la pierna, con al menos K_PIV barras cerradas después que no lo perforaron. Sin pierna líquida y sin
piso confirmado no hay entrada. El colchón lo elige la calidad Q de ESA señal (tamaño de la pierna
en ATR, volumen de la pierna, dónde cerró el gatillo, su tbuy/vol y esfuerzo-contra-resultado del
retroceso): 1 ATR con Q limpia, 1,5 ATR con Q pobre, y no se entra con Q mala ni si la propia barra
de gatillo ya es una expansión (rango > 2 ATR: la sequía se terminó justo ahí).

Objetivo: la medida de la pierna proyectada 1,618 desde el piso del retroceso —la deriva, no el ATR
de ahora—. Trailing de 1 R, que es la distancia entrada→AEL: es lo más cerca que la API deja de un
trailing por estructura, y es el que cobra cuando la deriva se muere antes del objetivo. Vigencia de
240 barras (10 días) como interruptor, no como duración: la tendencia diaria dura semanas.

Rechazo por costo: R ≥ 0,8% del precio, o sea el 0,12% de ida y vuelta pesa ≤ 15% de R. Esto
descarta las fases más quietas de BTC, y está bien que las descarte: ahí la sequía es real pero no
queda R suficiente para pagar el peaje.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F046_sequia",
    "mecanismo": "Lo único que este laboratorio midió como real es que la MAGNITUD se predice (rango de "
                 "ayer y de la semana contra lo normal de la moneda, IC 0,25-0,58) y que lo quieto sigue "
                 "quieto (la compresión no anticipa explosión). Nadie lo usó porque un pronóstico de "
                 "magnitud sin dirección no es una señal. Con secciones sí lo es: la dirección la fija la "
                 "sección (largos en mercado alcista) y lo que falta es GEOMETRÍA DE R. Deriva y ruido "
                 "corren a relojes distintos: la deriva de una tendencia diaria la empuja flujo lento "
                 "(asignación, acumulación, mandatos de días o semanas) y su tamaño por hora no depende de "
                 "cuánto rango hizo la última vela de 1h; el ruido de 1h es el proceso que SÍ persiste y SÍ "
                 "se mide. Si el ruido se contrae y la deriva no, el cociente deriva/ruido sube: un stop "
                 "dimensionado en el ATR de AHORA queda, medido en unidades de deriva, más lejos del precio "
                 "que en un retroceso ruidoso, mientras el objetivo (la medida de la pierna, que la dejó la "
                 "deriva) no se achicó. No se gana por acertar el rumbo: la misma deriva paga más R antes "
                 "de tocar el stop. Es lo contrario de pedirle a la compresión que explote (ahí murió S6): "
                 "se le pide que SIGA siendo compresión. Del otro lado pierden dos. (1) El que vende el "
                 "retroceso quieto: el efecto disposición (Odean 1998) lo hace vender temprano lo que gana, "
                 "sin urgencia y en pedazos chicos, y esa es justamente la razón de que el rango se "
                 "contraiga: su oferta es la única que hay. (2) El mandato de volatilidad objetivo, "
                 "exposición ∝ 1/volatilidad, default de todo bot y toda mesa que arriesga fracción fija "
                 "con stop en ATR: cuando la volatilidad realizada cae TIENE que agregar exposición, "
                 "mecánicamente y después del hecho. F035 apostó CONTRA ese rebalanceo; acá se va antes que "
                 "él, en la dirección que va a empujar. No se arbitra porque exige comprar cuando en la "
                 "pantalla no pasa nada, aguantar horas planas con el costo adentro y aceptar que el "
                 "resultado lo ponen pocas operaciones que siguen corriendo: el estado que el discrecional "
                 "abandona por aburrimiento y el cazador de rupturas descarta por falta de fuerza.",
    "regla": "En 1h, solo largos. Fase de la moneda: cierre > media de 480 barras y último mínimo de swing "
             "confirmado > el anterior. Pierna líquida: desde ese mínimo confirmado hasta su techo, "
             "desplazamiento >= d ATR con alguna barra de volumen >= 1,3 x mediana de 120. Retroceso: el "
             "precio volvió al menos un tercio de la pierna sin perder su origen. SEQUÍA: rango de las "
             "últimas 24 barras <= q x su mediana de 480 (20 días). Gatillo tras cierre, entre 08:00 y "
             "20:00 UTC: la barra cierra por encima del máximo de la previa y en la mitad alta de su rango. "
             "Stop: piso del retroceso ya confirmado (nada más bajo en las K_PIV barras cerradas "
             "siguientes) menos 1 ATR si Q está limpia o 1,5 ATR si no; se descarta con Q mala, con barra "
             "de gatillo de rango > 2 ATR (expansión), con R fuera de [1, 5] ATR o con R < 0,8% del precio. "
             "Objetivo: piso del retroceso + 1,618 x pierna, exigiendo >= 1,2 R. Trailing de 1 R "
             "(= entrada->AEL). Vigencia 240 barras como interruptor.",
    "prediccion": "n entre 250 y 500 en entrenamiento y 100 y 250 en walk-forward sumando las 8 monedas "
                  "(solo régimen alcista: 616 días de entrenamiento y 285 de walk-forward), ~12 "
                  "operaciones por moneda y año. Acierto 38-45% con payoff 1,9-2,4 R, dominado por "
                  "trailing y con cola derecha gruesa: la forma de una deriva lenta que a veces sigue "
                  "días. E > +0,30% neto por operación en LOS DOS tramos, PF >= 1,20, SR/op >= 0,25 "
                  "(entrenamiento) y >= 0,35 (walk-forward). Exceso sobre entradas al azar del MISMO lado "
                  "en el MISMO régimen y de igual duración > +0,25% con p < 0,05 y en al menos 6 de las 8 "
                  "monedas: comprar al azar en mercado alcista ya gana, así que lo que se reclama es solo "
                  "la geometría. Las salidas por stop no deberían pasar de la mitad de las operaciones. "
                  "Racha perdedora esperada ≈ ln(350)/ln(1/0,58) ≈ 11, y hasta ~18 porque las 8 monedas "
                  "comparten la deriva.",
    "refuta_si": "La mata que la expectativa no dependa de la sequía: si con q = 1,3 (rango de 24 h por "
                 "ENCIMA de lo normal) rinde lo mismo o mejor, el cociente deriva/ruido no es el que paga y "
                 "esto es un comprador de retrocesos cualquiera, que es lo que ya murió en F018 "
                 "(E -0,578%, p_nulo 0,95, 1/8 monedas). La mata que no le gane a entradas al azar del "
                 "mismo lado dentro del régimen alcista: ahí lo que se cobró fue la subida de BTC, como en "
                 "S1. La mata que las operaciones mueran por stop en más de la mitad de los casos, porque "
                 "el reclamo central es que en el estado quieto el stop en ATR contraído NO se toca. La "
                 "mata que el objetivo (1,618 de la pierna) casi nunca se alcance y el trailing recorte "
                 "siempre debajo de 1 R: eso diría que la deriva no sobrevive a la contracción del rango, "
                 "o sea que los dos relojes son el mismo. Y la mata una racha perdedora muy por encima de "
                 "18 con R medio negativo.",
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 800,
    "variantes": [{"q": 0.85, "d": 1.2, "tr": 1.0},
                  {"q": 0.70, "d": 1.2, "tr": 1.0},
                  {"q": 0.85, "d": 1.8, "tr": 1.0},
                  {"q": 0.85, "d": 1.2, "tr": 0.0}],
}

K_PIV = 3            # barras a cada lado de un pivote: un piso existe recién K_PIV barras después
SMA_LARGA = 480      # 20 días: la tendencia que empuja el flujo lento
NORMAL = 480         # 20 días: "lo normal de la moneda" para el rango de 24 h
MED_VOL = 120        # 5 días: volumen normal de la moneda
PIERNA_MAX = 120     # 5 días: más viejo que esto y la pierna ya no es la que empujó este retroceso
RETRO_MIN = 0.33     # definición del estado "retroceso", no una confluencia extra
VOL_PIERNA = 1.3     # el movimiento tiene que haber sido LÍQUIDO para dejar un ancla confiable
EXT = 1.618          # objetivo: la medida de la pierna proyectada desde el piso del retroceso
RR_MIN = 1.2         # sin esto el objetivo no paga el riesgo
R_MIN, R_MAX = 1.0, 5.0      # en ATR: fuera de ahí el stop no es estructural, es arbitrario
MIN_R_PCT = 0.008    # 0,12% de costo <= 15% de R
EXPANSION = 2.0      # barra de gatillo más ancha que esto: la sequía se terminó en esa misma barra
H_INI, H_FIN = 8, 19  # hora de APERTURA: el cierre cae entre 09:00 y 20:00 UTC
MAX_BARRAS = 240     # 10 días: interruptor, no duración


def senales(df, q, d, tr):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Lo de la barra i solo mira barras <= i."""
    h, l, c, vol = df["h"], df["l"], df["c"], df["vol"]
    a = atr(df)

    # --- pivotes bajos CONFIRMADOS: el mínimo de [j-K, j+K] se sabe en j+K, nunca antes.
    piso_vent = l.rolling(2 * K_PIV + 1).min()          # ventana que TERMINA en la barra actual
    es_piv = l.shift(K_PIV).eq(piso_vent)               # True en j+K: la barra de hace K fue el mínimo
    pv = l.shift(K_PIV).where(es_piv)
    pp = (pd.Series(np.arange(len(df)), index=df.index) - K_PIV).where(es_piv)
    piv, piv_pos = pv.ffill(), pp.ffill()
    piv_ant = pv.ffill().shift(1).where(es_piv).ffill()  # el pivote anterior al vigente

    # --- fase de la propia moneda, por encima del filtro de sección: tendencia y mínimos ascendentes
    fase = (c > c.rolling(SMA_LARGA).mean()) & (piv > piv_ant)

    # --- el RUIDO: rango de 24 h contra lo normal de ESTA moneda (el predictor que sí se midió)
    rango24 = (h.rolling(24).max() - l.rolling(24).min()) / c
    sequia = rango24 <= q * rango24.rolling(NORMAL).median()

    # --- gatillo tras cierre (segundo movimiento: el retroceso ya hizo piso y recupera)
    cuerpo = (c - l) / (h - l).where(h > l)
    gatillo = (c > h.shift(1)) & (cuerpo >= 0.5)

    # --- familia (c): el flujo lento que tiene que pagar la operación está en la mesa
    hora = pd.to_datetime(df["t"], unit="ms", utc=True).dt.hour
    sesion = (hora >= H_INI) & (hora <= H_FIN)

    cond = (fase & sequia & gatillo & sesion).to_numpy()

    cv, hv, lv, av = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float), a.to_numpy(float)
    vv, tbv = vol.to_numpy(float), df["tbuy"].to_numpy(float)
    mvv = vol.rolling(MED_VOL).median().to_numpy(float)
    jv, pivv = piv_pos.to_numpy(float), piv.to_numpy(float)

    out = []
    for i in np.flatnonzero(cond):
        i = int(i)
        if not np.isfinite(jv[i]) or not np.isfinite(mvv[i]) or mvv[i] <= 0:
            continue
        j = int(jv[i])                                  # origen de la pierna (pivote confirmado)
        if not (2 * K_PIV <= i - j <= PIERNA_MAX):
            continue

        # la pierna: del origen a su techo. Tiene que ser un movimiento LÍQUIDO o no deja ancla.
        tramo_h = hv[j + 1:i + 1]
        jh = j + 1 + int(np.argmax(tramo_h))
        pierna = tramo_h.max() - pivv[i]
        if pierna < d * av[i] or vv[j + 1:jh + 1].max() < VOL_PIERNA * mvv[i]:
            continue

        # el retroceso: volvió al menos un tercio de la pierna, no perforó su origen, no rompió el techo
        seg_l = lv[jh:i + 1]
        p = jh + int(np.argmin(seg_l))                  # piso del retroceso
        if i - p < K_PIV:
            continue                                    # todavía no es un pivote confirmado
        ael = lv[p]
        if ael > tramo_h.max() - RETRO_MIN * pierna or ael <= pivv[i] or cv[i] >= tramo_h.max():
            continue

        # calidad Q de ESTA señal: decide el colchón o descarta la entrada
        rango_g = hv[i] - lv[i]
        puntos = 0
        puntos += pierna >= 1.8 * av[i]                                  # desplazamiento
        puntos += vv[j + 1:jh + 1].max() >= 1.6 * mvv[i]                 # volumen del impulso
        puntos += rango_g > 0 and (cv[i] - lv[i]) >= 0.66 * rango_g      # dónde cerró el gatillo
        puntos += vv[i] > 0 and (2.0 * tbv[i] - vv[i]) >= 0.10 * vv[i]   # tbuy/vol a favor
        puntos += vv[jh:i + 1].mean() <= mvv[i]                          # esfuerzo contra resultado
        if puntos <= 2 or rango_g > EXPANSION * av[i]:
            continue
        colchon = 1.0 if puntos >= 4 else 1.5

        sl = ael - colchon * av[i]
        riesgo = cv[i] - sl
        if riesgo <= 0 or not (R_MIN * av[i] <= riesgo <= R_MAX * av[i]):
            continue
        if riesgo < MIN_R_PCT * cv[i]:
            continue                                    # el peaje se comería más del 15% de R
        tp = ael + EXT * pierna                         # la medida de la DERIVA, no del ATR de ahora
        if tp - cv[i] < RR_MIN * riesgo:
            continue
        out.append(Senal(i, 1, sl=float(sl), tp=float(tp),
                         trail=float(tr * riesgo) if tr > 0 else None,
                         max_barras=MAX_BARRAS, tag="F046"))
    return out
