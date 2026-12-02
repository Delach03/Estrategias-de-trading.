"""F001 — El lado perdedor de una cascada de liquidaciones.

Cuando el motor de liquidación de la bolsa cierra posiciones apalancadas, manda órdenes de MERCADO
sin mirar el precio: es flujo insensible al precio y obligado. La contraparte que lo absorbe queda
con inventario justo en el peor momento, así que cobra por hacerlo. Esa prima es el retorno.

La firma del flujo forzado no es "el precio se alejó de su media" (eso es S3, ya muerta): es una
barra con (a) recorrido enorme contra el ATR de la moneda, (b) volumen muy por encima del normal y
(c) la fracción TAKER casi toda de un lado — las liquidaciones son taker por construcción. Las tres
juntas, y en UNA barra, es lo que distingue una venta forzada de una venta informada.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F001_cascada",
    "mecanismo": "El motor de liquidación vende/compra a mercado sin mirar precio: flujo obligado e "
                 "insensible al precio, taker por construcción. Quien lo absorbe toma inventario en el "
                 "peor momento y cobra prima por eso. Pierde el apalancado liquidado, no un informado. "
                 "No se arbitra porque el capital que absorbe cascadas es escaso exactamente cuando la "
                 "volatilidad explota: es prima por proveer liquidez, no información.",
    "regla": "En 1h: barra con |cierre-cierre| > k·ATR previo, volumen > volx·mediana(48), fracción "
             "taker ≤ imb a favor del movimiento y cierre en el extremo (capitulación sin rebote "
             "intrabarra) → entrada a contramano en la apertura siguiente; stop 0,5·ATR más allá del "
             "extremo de esa barra, objetivo a la mitad del tramo, vigencia 12 barras.",
    "prediccion": "E > +0,20% neto por operación sumando las 8 monedas en ambos tramos, con acierto "
                  "55–65% y R:R≈1,3. El exceso sobre entradas al azar de igual dirección y duración "
                  "tiene que ser > +0,15% (si la ventaja es beta o reversión genérica, no hay nada).",
    "refuta_si": "La expectativa no cae al quitar el filtro de fracción taker (entonces es reversión "
                 "de volatilidad genérica, ya refutada) o el exceso sobre el nulo es ≤ 0 en más de 3 "
                 "monedas. También la mata que el stop se toque más seguido que el objetivo: querría "
                 "decir que la cascada sigue y el flujo forzado no se agotó en una barra.",
    "tf": "1h",
    "calentamiento": 200,
    "variantes": [{"k": 2.5, "imb": 0.42, "volx": 2.0},
                  {"k": 3.0, "imb": 0.42, "volx": 2.0},
                  {"k": 2.5, "imb": 0.45, "volx": 1.5},
                  {"k": 2.0, "imb": 0.40, "volx": 2.5}],
}

MAX_BARRAS = 12        # medio día: si no revirtió, no era flujo forzado
K_STOP = 0.5           # el stop va más allá del extremo donde imprimió el último forzado
FRAC_TP = 0.5          # objetivo: la mitad del tramo de la cascada
VENTANA_VOL = 48       # dos días de 1h para el volumen "normal" de la moneda


def senales(df, k, imb, volx):
    """df: t (ms), o, h, l, c, vol, tbuy (volumen comprador taker). Todo con barras <= i."""
    c, h, l, vol = df["c"], df["h"], df["l"], df["vol"]
    a = atr(df)
    ap = a.shift(1)                                   # ATR ANTES del salto, no inflado por él
    mov = c - c.shift(1)
    masivo = vol > volx * vol.rolling(VENTANA_VOL).median().shift(1)
    frac = (df["tbuy"] / vol).where(vol > 0)          # 0,5 = flujo taker equilibrado
    rango = (h - l).where(h > l)
    cierre = (c - l) / rango                          # 0 = cierra en el mínimo (sin rebote intrabarra)
    largo = (mov < -k * ap) & (frac <= imb) & masivo & (cierre <= 0.40)
    corto = (mov > k * ap) & (frac >= 1 - imb) & masivo & (cierre >= 0.60)
    cv, hv, lv, av, mv = (x.to_numpy(float) for x in (c, h, l, a, mov))
    out = []
    for i in np.flatnonzero(largo.to_numpy()):
        i = int(i)
        out.append(Senal(i, 1, sl=float(lv[i] - K_STOP * av[i]), tp=float(cv[i] - FRAC_TP * mv[i]),
                         max_barras=MAX_BARRAS, tag="F001"))
    for i in np.flatnonzero(corto.to_numpy()):
        i = int(i)
        out.append(Senal(i, -1, sl=float(hv[i] + K_STOP * av[i]), tp=float(cv[i] - FRAC_TP * mv[i]),
                         max_barras=MAX_BARRAS, tag="F001"))
    return sorted(out, key=lambda s: s.i)
