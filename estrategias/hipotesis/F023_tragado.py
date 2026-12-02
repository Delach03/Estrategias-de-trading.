"""F023 — Agresión que se la tragaron: el que pagó el spread y no consiguió nada.

Dos datos de la misma barra que casi nadie mira juntos:

- `tbuy` dice QUIÉN FUE AGRESIVO: cuánto del volumen lo ejecutó el que cruzó el spread. Es una
  medida de intención y de costo pagado, no de resultado.
- la posición del cierre dentro del rango de la barra dice EL RESULTADO: dónde quedó el precio
  después de toda esa pelea.

Lo normal es que coincidan: si el taker vendedor dominó, la barra cierra abajo. La hipótesis es la
barra donde se CONTRADICEN: el taker vendedor dominó la barra entera, el precio fue empujado hacia
abajo durante la barra, y el cierre quedó arriba del rango. Eso no es una opinión sobre el futuro,
es un hecho sobre el pasado inmediato: toda esa venta agresiva se ejecutó contra límites de compra
que se repusieron hasta que la venta se acabó, y terminó pagando el spread para mover el precio en
contra de sí misma.

De ahí salen dos consecuencias mecánicas, las dos del lado comprador:

1. La venta agresiva se GASTÓ. El taker que vendió ya no tiene nada que vender; su flujo era finito
   y se terminó dentro de la barra (por eso el precio volvió).
2. Alguien tomó todo ese inventario con límites, repuestos barra adentro varias veces. El que
   trabaja tamaño con límites lo hace por la misma razón por la que trocea una orden (Lillo y
   Bouchaud): tiene un tamaño que no entra de una. Si repuso hasta agotar la venta, le falta
   comprar, y lo que le falta lo va a comprar igual.

Quién pierde: el taker que pagó spread y comisión por vender en el único precio del día donde había
un comprador con tamaño, y el que está corto cuando ese comprador se queda sin oferta enfrente.

Por qué no se arbitra: hay que tener el flujo taker barra a barra (no está en el precio) y, sobre
todo, hay que mirar las dos cosas JUNTAS. Las dos versiones ingenuas están probadas y refutadas en
este laboratorio: seguir la agresión sola (F006 pacing: E −0,086%) y mirar la forma de la vela sola
(la mecha de rechazo es el patrón más popular del análisis técnico retail, y los 4 setups mecánicos
del operador dieron ≈0 R en 10.231 operaciones). La contradicción entre intención y resultado es un
estado raro —la cola de una distribución conjunta— y es el único de los tres que identifica al
absorbedor sin ambigüedad.

Diferencia con F003/F004: ahí el disparador es de PRECIO (una ruptura de rango de varios días) y la
agresión entra como filtro por ausencia (rompió sin que el taker aumentara). Acá no hay rango, no
hay nivel y no hay ruptura: el disparador es la contradicción interna de UNA barra, que puede pasar
en cualquier parte del recorrido, y la agresión tiene que estar PRESENTE y extrema, no ausente. Son
estados casi disjuntos: la barra de F003 cierra fuera del rango y en su extremo; la de acá cierra
del lado contrario al que empujó.

El volumen tiene que ser al menos el mediano de la moneda: tragarse un hilo de ventas no prueba que
haya tamaño del otro lado. Y el rango de la barra tiene que valer al menos 0,8·ATR: si no hubo
pelea, no hubo nada que absorber.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F023_tragado",
    "mecanismo": "`tbuy` dice quién fue AGRESIVO en la barra (quién cruzó el spread y pagó por hacerlo) y la "
                 "posición del cierre dentro del rango dice el RESULTADO. Lo normal es que coincidan. La "
                 "hipótesis es la barra donde se contradicen: el taker vendedor dominó toda la barra, el "
                 "precio fue empujado abajo y el cierre quedó arriba del rango. Eso es un hecho sobre el "
                 "pasado inmediato: esa venta agresiva se ejecutó contra límites de compra repuestos hasta "
                 "que la venta se acabó. Dos consecuencias mecánicas, las dos del lado comprador: la venta "
                 "agresiva ya se gastó (era finita y se terminó dentro de la barra, por eso el precio "
                 "volvió) y el que absorbió con límites repuestos trabaja un tamaño que no entra de una "
                 "(Lillo y Bouchaud), así que le falta comprar y lo va a comprar igual. Pierde el taker que "
                 "pagó spread por vender en el único precio donde había un comprador con tamaño. No se "
                 "arbitra porque exige el flujo taker barra a barra y mirar intención y resultado JUNTOS: "
                 "las dos versiones ingenuas ya están refutadas acá (seguir la agresión sola = F006, "
                 "E -0,086%; la mecha de rechazo sola = los 4 setups mecánicos, ≈0 R en 10.231 ops). "
                 "Distinto de F003/F004: ahí el disparador es una ruptura de rango y la agresión entra por "
                 "AUSENCIA; acá no hay nivel ni ruptura y la agresión tiene que estar presente y extrema.",
    "regla": "En 4h: desequilibrio taker de la barra en el percentil 1-q de sus últimas 120 barras (venta "
             "agresiva extrema para esa moneda), cierre en el u superior de su propio rango y >= apertura, "
             "rango >= 0,8·ATR y volumen >= su mediana de 120 barras -> LARGO en la apertura siguiente, "
             "stop 0,3·ATR por debajo del mínimo de la barra (ahí estaba el límite que absorbió), trailing "
             "1,5·ATR y vigencia 18 barras; el caso espejo (compra agresiva extrema que cierra abajo del "
             "rango) -> corto.",
    "prediccion": "E > +0,30% neto por operación en las 8 monedas en ambos tramos, con acierto 35-45% y "
                  "ganadoras al menos el doble de grandes que las perdedoras (el trailing cobra el resto "
                  "del tamaño que al absorbedor le falta ejecutar), y exceso sobre entradas al azar de igual "
                  "dirección y duración > +0,20% en al menos 6 de las 8 monedas: el mecanismo es de "
                  "ejecución, no de mercado. Los dos lados positivos, con el lado largo (absorción de "
                  "ventas) más numeroso, porque en estos perpetuos el flujo obligado de venta es el habitual.",
    "refuta_si": "La expectativa no cae al relajar la contradicción (si entrar con venta agresiva extrema "
                 "rinde igual cuando la barra cerró ABAJO, entonces lo que opera es el nivel de agresión y "
                 "esto es F006 dado vuelta, no la absorción). También la mata que gane el lado contrario "
                 "-sería el taker agresivo el informado y el absorbedor el que pierde, mecanismo dado "
                 "vuelta aunque el backtest invertido diera plata-, un acierto por debajo del 30% con "
                 "ganadoras chicas (no habría tamaño pendiente, solo un rebote de una barra que no paga el "
                 "0,12%) o que el exceso sobre el nulo sea <= 0 en más de 3 monedas.",
    "tf": "4h",
    "calentamiento": 250,
    "variantes": [{"q": 0.85, "u": 0.65},
                  {"q": 0.90, "u": 0.65},
                  {"q": 0.85, "u": 0.75},
                  {"q": 0.80, "u": 0.60}],
}

VENTANA = 120          # 20 días de 4h: la distribución propia de agresión y de volumen de la moneda
RANGO_MIN = 0.8        # sin pelea no hay nada que absorber
K_SL = 0.3             # el stop apenas por detrás del extremo: ahí estaba el límite que absorbió
K_TRAIL = 1.5          # al tamaño pendiente no se le conoce objetivo: se acompaña y se protege
MAX_BARRAS = 18        # 3 días: si en 3 días no se ejecutó el resto, no había resto
MIN_P = 2              # fracción de ventana exigida


def senales(df, q, u):
    """df: t (ms), o, h, l, c, vol, tbuy (volumen comprador taker). Todo con barras <= i."""
    o, h, l, c, vol = df["o"], df["h"], df["l"], df["c"], df["vol"]
    a = atr(df)
    fr = ((2 * df["tbuy"] - vol) / vol).where(vol > 0)      # intención: quién cruzó el spread
    sitio = ((c - l) / (h - l)).where(h > l)                # resultado: dónde quedó el cierre
    alto = fr.rolling(VENTANA, min_periods=VENTANA // MIN_P).quantile(q).shift(1)
    bajo = fr.rolling(VENTANA, min_periods=VENTANA // MIN_P).quantile(1 - q).shift(1)
    mediana_vol = vol.rolling(VENTANA, min_periods=VENTANA // MIN_P).median().shift(1)
    pelea = ((h - l) >= RANGO_MIN * a) & (vol >= mediana_vol)
    # la contradicción: agresión para un lado, resultado para el otro
    largo = (fr <= bajo) & (sitio >= u) & (c >= o) & pelea
    corto = (fr >= alto) & (sitio <= 1 - u) & (c <= o) & pelea
    hv, lv, av = h.to_numpy(float), l.to_numpy(float), a.to_numpy(float)
    out = [Senal(int(i), 1, sl=float(lv[i] - K_SL * av[i]), trail=float(K_TRAIL * av[i]),
                 max_barras=MAX_BARRAS, tag="F023")
           for i in np.flatnonzero(largo.to_numpy())]
    out += [Senal(int(i), -1, sl=float(hv[i] + K_SL * av[i]), trail=float(K_TRAIL * av[i]),
                  max_barras=MAX_BARRAS, tag="F023")
            for i in np.flatnonzero(corto.to_numpy())]
    return sorted(out, key=lambda s: s.i)
