"""F013 — La rejilla de Fibonacci como CONVENCIÓN: no la geometría, el punto de Schelling.

Fibonacci no tiene ninguna propiedad geométrica sobre el precio y esta hipótesis no supone que la
tenga. Lo que tiene es algo mucho más mundano y mucho más operable: **es la rejilla que todos
dibujan igual**. Toda plataforma trae la herramienta con los mismos escalones por defecto
(0,382 / 0,5 / 0,618 / 0,786) y se anclan al mismo lugar obvio: el último impulso visible. Eso
convierte a esos precios en conocimiento común, y el conocimiento común es lo único que coordina
órdenes LÍMITE de miles de participantes que no se hablan entre sí. Un nivel al que mucha gente le
manda límites no es una creencia: es liquidez en reposo, y la liquidez en reposo sí mueve precios.

Por eso no se arbitra: arbitrar una convención es formar parte de ella. El que "sabe" que el 0,618
no tiene magia igual tiene que decidir qué hacer cuando el precio llega ahí y hay tamaño pasivo
esperando.

Lo que informa no es que el precio toque la rejilla —toca siempre—, es **hasta qué escalón tuvo que
bajar para detenerse**:

- Si el retroceso se frenó en el escalón SUPERFICIAL (0,382–0,618) y ahí se transó volumen por
  encima de lo normal de la moneda, la demanda en reposo del primer escalón ALCANZÓ: la oferta era
  fina y los que compraron el impulso lo están defendiendo. Eso es un hecho observado, no una
  predicción.
- Si el retroceso se comió 0,618 y 0,786, la demanda de la rejilla se consumió entera y los que
  compraron en los escalones de arriba quedaron atrapados a precios conocidos. Ese caso NO se opera
  (no se invierte: se descarta). Es la condición que mata la señal, no una señal al revés.

Quién pierde del otro lado: el que vendió el retroceso esperando continuidad del retroceso y tiene
su stop recomprando justo arriba del escalón; y, sobre todo, el que puso su stop donde la convención
le dice que lo ponga —apenas debajo del escalón que compró—, porque los racimos de stops son el
único flujo verdaderamente obligado del mercado y están en un precio público.

De ahí la decisión de diseño que distingue esta hipótesis de la versión retail del mismo dibujo:
**el stop va DONDE NO ESTÁ EL RACIMO**, un escalón más abajo (0,786 si entramos defendiendo 0,382)
y con margen de ATR. Entramos con la convención y nos invalidamos fuera de ella. Si el barrido de
stops ajenos es real, la diferencia entre poner el stop en el racimo y ponerlo después del racimo es
toda la ventaja.

Qué NO es: no es S1 Donchian (no hay ninguna ruptura de extremo: se compra DENTRO del rango del
impulso, contra el último movimiento corto y a favor del largo) ni la "RUPTURA con cuerpo tras
retroceso" del operador, que entraba cuando el precio salía del retroceso y cuyo nivel lo elegía la
FORMA del swing. Acá el nivel lo elige la CONVENCIÓN (una proporción fija del impulso), el filtro es
el VOLUMEN que se transó ahí, y la decisión central es la profundidad alcanzada. Tampoco es F012:
ahí el nivel era el nodo de volumen histórico y la operación era contra la dirección de llegada;
acá el nivel es una proporción del impulso y la operación va a favor del impulso.

Usa solo OHLCV, así que cuenta con los cuatro años de entrenamiento completos.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F013_rejilla",
    "mecanismo": "Fibonacci no tiene poder geométrico: tiene poder de COORDINACIÓN. Toda plataforma trae los "
                 "mismos escalones por defecto (0,382/0,5/0,618/0,786) anclados al último impulso visible, "
                 "así que esos precios son conocimiento común y el conocimiento común es lo único que "
                 "coordina órdenes límite de miles de participantes que no se hablan. Un precio con muchos "
                 "límites en reposo es liquidez real, no una creencia. No se arbitra porque arbitrar una "
                 "convención es formar parte de ella. Lo que informa no es que el precio toque la rejilla "
                 "(toca siempre) sino hasta qué escalón tuvo que bajar para detenerse: frenarse en el "
                 "escalón superficial CON volumen por encima del normal de la moneda es el hecho observado "
                 "de que la demanda en reposo alcanzó y la oferta era fina; comerse 0,786 es que se consumió "
                 "y ese caso se descarta, no se invierte. Pierde el que vendió el retroceso y, sobre todo, "
                 "el que puso el stop donde la convención le dice: los racimos de stops son el único flujo "
                 "obligado que está en un precio público. Por eso nuestro stop va un escalón MÁS ABAJO que "
                 "el racimo. No es S1 (se compra dentro del rango, no una ruptura de extremo) ni el setup de "
                 "ruptura tras retroceso del operador (ahí el nivel lo elegía la forma del swing).",
    "regla": "En 4h: se toma el impulso de las últimas w barras (mínimo antes del máximo para el caso "
             "alcista) con amplitud >= 3 ATR; si el retroceso posterior nunca perforó el escalón prof_max "
             "del impulso y la barra actual pinchó el escalón 0,382 y cerró por encima con volumen >= 1,2 "
             "veces la mediana de 120 barras -> largo en la apertura siguiente, stop un escalón más abajo "
             "del racimo (prof_max + 0,168 del impulso) menos 0,25 ATR, trailing k ATR, vigencia 24 barras; "
             "caso espejo y corto para el impulso bajista.",
    "prediccion": "E > +0,35% neto por operación en las 8 monedas en ambos tramos, con acierto 35-45% y "
                  "ganadoras al menos el doble de grandes que las perdedoras (el trailing cobra la "
                  "continuación del impulso), y exceso sobre entradas al azar de igual dirección y duración "
                  "> +0,25% en al menos 6 de las 8 monedas: la convención es global, no un rasgo de una "
                  "moneda. Los dos lados positivos, el largo más numeroso (los impulsos alcistas con "
                  "retroceso son más frecuentes en la muestra). El motivo SL por debajo de 55% de las "
                  "operaciones.",
    "refuta_si": "Entrar en un retroceso de profundidad CUALQUIERA (sin exigir que el escalón prof_max "
                 "aguante) rinde lo mismo: entonces la rejilla no localiza nada y esto es comprar cualquier "
                 "pullback, que es momentum de tendencia ya refutado en S1. También la mata que el filtro de "
                 "volumen en la barra del toque sea indiferente (querría decir que no se transó liquidez en "
                 "reposo ahí y el nivel era decorativo), o que el stop corrido un escalón no mejore respecto "
                 "de un stop pegado al escalón que se defiende: ahí el barrido de racimos de stops no "
                 "existiría y la mitad del mecanismo sería falsa.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"w": 60, "prof_max": 0.618, "k": 2.0},
                  {"w": 60, "prof_max": 0.786, "k": 2.0},
                  {"w": 90, "prof_max": 0.618, "k": 2.0},
                  {"w": 60, "prof_max": 0.618, "k": 3.0}],
}

RANGO_MIN = 3.0         # el impulso tiene que medir algo: medio escalón >> 0,12% de costo
ESCALON = 0.382         # el escalón superficial de la convención: el que se defiende
PASO = 0.168            # 0,618 -> 0,786 -> 0,954: el salto entre escalones de la rejilla
VOL_MIN = 1.2           # en el toque se transó liquidez en reposo, no fue un roce seco
VENTANA_VOL = 120       # 20 días de 4h: el volumen normal de esta moneda
RECORRIDO_MIN = 1.0     # al extremo del impulso le tiene que quedar >= 1 ATR desde la entrada
K_SL = 0.25             # margen de ATR más allá del racimo de stops ajeno
MAX_BARRAS = 24         # 4 días: la convención se honra pronto o no se la está mirando
MARGEN = 2              # barras mínimas de retroceso: sin pierna no hay retroceso que medir


def senales(df, w, prof_max, k):
    """df: t (ms), o, h, l, c, vol, tbuy. Todo lo de la barra i depende de barras <= i."""
    a = atr(df)
    base = df["vol"].rolling(VENTANA_VOL).median()
    hi, lo, cl = (df[x].to_numpy(float) for x in ("h", "l", "c"))
    vu, av, bv = df["vol"].to_numpy(float), a.to_numpy(float), base.to_numpy(float)
    prof_sl = prof_max + PASO                       # el escalón de más abajo: fuera del racimo
    out = []
    for i in range(w, len(cl)):
        if not (av[i] > 0 and bv[i] > 0 and vu[i] >= VOL_MIN * bv[i]):
            continue
        ini = i - w + 1
        jhi = ini + int(np.argmax(hi[ini:i + 1]))   # el impulso visible: extremos de la ventana
        jlo = ini + int(np.argmin(lo[ini:i + 1]))
        techo, piso = hi[jhi], lo[jlo]
        rango = techo - piso
        if rango < RANGO_MIN * av[i]:
            continue
        if jlo < jhi and i - jhi >= MARGEN:         # mínimo y después máximo: impulso alcista
            escalon = techo - ESCALON * rango
            prof = (techo - lo[jhi + 1:i + 1].min()) / rango
            if (prof <= prof_max and lo[i] <= escalon < cl[i]
                    and techo - cl[i] >= RECORRIDO_MIN * av[i]):
                out.append(Senal(i, 1, sl=float(techo - prof_sl * rango - K_SL * av[i]),
                                 trail=float(k * av[i]), max_barras=MAX_BARRAS, tag="F013"))
        elif jhi < jlo and i - jlo >= MARGEN:       # máximo y después mínimo: impulso bajista
            escalon = piso + ESCALON * rango
            prof = (hi[jlo + 1:i + 1].max() - piso) / rango
            if (prof <= prof_max and hi[i] >= escalon > cl[i]
                    and cl[i] - piso >= RECORRIDO_MIN * av[i]):
                out.append(Senal(i, -1, sl=float(piso + prof_sl * rango + K_SL * av[i]),
                                 trail=float(k * av[i]), max_barras=MAX_BARRAS, tag="F013"))
    return out
