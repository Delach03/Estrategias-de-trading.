"""F016 — Munición gastada: agresión taker extrema que no movió el precio.

El dato `tbuy` permite calcular, barra a barra, cuánto RETORNO compró cada unidad de desequilibrio
taker: `impacto = (c/o − 1) / ((2·tbuy − vol)/vol)`. Es el coeficiente de impacto de precio (lo que
Kyle llama lambda) estimado con lo único que tenemos, y es adimensional: un retorno dividido por una
fracción, así que se compara entre monedas y entre épocas sin normalizar escalas de volumen.

El evento que busco es el valor BAJO de ese cociente con el desequilibrio ALTO: un tramo donde un
lado barrió el libro de manera inequívoca —desequilibrio taker en el decil extremo de la propia
moneda— y el precio no fue a ninguna parte (o fue en contra). Eso no es una barra aburrida: una
barra aburrida tiene desequilibrio chico y no califica. Es una barra donde hubo mucha agresión y
alguien del otro lado la absorbió PASIVAMENTE con tamaño.

Consecuencia mecánica, no opinión. Quedan dos posiciones:

- El agresor pagó el spread en todo su tamaño y terminó con el precio igual al que empezó. Su
  posición está en cero menos costos, está entera y es apalancada; no le queda munición para
  empujar otra vez y su stop está pegado al borde del tramo.
- El absorbedor terminó con inventario del lado contrario, tomado a un precio promedio que conoce.
  Ese inventario no se regala: para salir plano necesita precio EN CONTRA del agresor, y el único
  flujo que queda en el libro para moverlo hacia ahí es el del agresor cerrando.

Entonces se opera contra el agresor: corto si el que barrió fue el comprador, largo si fue el
vendedor. El objetivo no es volver al inicio del tramo —por construcción el precio casi no se
movió, eso no pagaría los costos— sino el desplazamiento que produce el absorbedor descargando su
inventario mientras el agresor cubre: 1,8 ATR. El stop es el borde del propio tramo absorbido, que
es la refutación exacta del mecanismo: si el precio sale por ahí, no había absorbedor con tamaño,
había un libro fino que todavía no había reaccionado.

Quién pierde: el taker que confundió tamaño con convicción y compró todo lo que le ofrecían.

Por qué no se arbitra: el cociente exige cruzar flujo firmado con retorno en la MISMA ventana y
juzgarlo contra el percentil propio de la moneda (una moneda fina y una profunda tienen lambdas que
difieren en un orden de magnitud); y la operación es incómoda porque va contra el flujo visible y
reciente, que es lo que todos los paneles de order flow muestran en verde.

Qué NO es. F003 miraba flujo taker DÉBIL en una ruptura de rango (vendedor pasivo en un lugar del
eje de precios); acá no hay rango, ni ruptura, ni lugar: hay flujo taker FUERTE y la medición es el
cociente entre ese flujo y lo que consiguió. F006 miraba agresión sostenida CON desplazamiento y
operaba a favor (y perdió): esto es exactamente el estado complementario y el lado contrario.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F016_profundidad",
    "mecanismo": "Con tbuy se estima el impacto de precio por unidad de desequilibrio taker "
                 "((c/o-1) dividido por el desequilibrio), que es adimensional y comparable entre monedas. "
                 "El evento es desequilibrio en el decil extremo de la propia moneda con impacto en el "
                 "decil bajo: un lado barrió el libro y el precio no fue a ninguna parte. Una barra "
                 "aburrida no califica (su desequilibrio es chico). Quedan dos posiciones: el agresor pagó "
                 "el spread en todo su tamaño, terminó plano menos costos, está apalancado y sin munición; "
                 "el absorbedor pasivo quedó con inventario del lado contrario a un precio que conoce y "
                 "para salir plano necesita precio en contra del agresor. Se opera contra el agresor. "
                 "Pierde el taker que confundió tamaño con convicción. No se arbitra porque exige cruzar "
                 "flujo firmado con retorno en la misma ventana contra el percentil propio de cada moneda "
                 "y porque la operación va contra el flujo visible. Distinto de F003 (flujo DÉBIL en una "
                 "ruptura) y de F006 (agresión CON desplazamiento, operada a favor, perdedora).",
    "regla": "En 4h: desequilibrio taker de m barras por encima de su percentil q de 270 barras y el "
             "cociente retorno/desequilibrio del mismo tramo por debajo de su percentil 1-q -> entrada en "
             "la apertura siguiente CONTRA el lado que agredió; stop al borde del tramo absorbido más "
             "0,3 ATR (mínimo 1 ATR), objetivo 1,8 ATR, vigencia 12 barras.",
    "prediccion": "E > +0,30% neto por operación en las 8 monedas en ambos tramos, con acierto 30-40% y "
                  "ganadoras del orden del doble de las perdedoras (stop en el borde, objetivo 1,8 ATR), y "
                  "exceso sobre entradas al azar de igual dirección y duración > +0,20% en al menos 6 de "
                  "las 8 monedas. Los dos lados positivos y el corto algo mejor: el comprador agresivo de "
                  "cripto es el que más seguido se queda sin munición.",
    "refuta_si": "La expectativa no cae al quitar la condición de desequilibrio alto (si alcanza con que el "
                 "precio se haya movido poco, esto es reversión genérica a corto plazo, ya refutada en S3). "
                 "También la mata que gane el lado del agresor -querría decir que el desequilibrio taker "
                 "sin desplazamiento es acumulación disimulada y no munición gastada, y el mecanismo queda "
                 "al revés-, o que el exceso sobre el nulo sea <= 0 en más de 3 monedas, que señalaría un "
                 "rasgo de alguna moneda suelta y no una propiedad del libro.",
    "tf": "4h",
    "calentamiento": 450,
    "variantes": [{"m": 2, "q": 0.90},
                  {"m": 2, "q": 0.95},
                  {"m": 1, "q": 0.90},
                  {"m": 4, "q": 0.85}],
}

VENTANA_PCT = 270       # 45 días de 4h: la profundidad propia de la moneda cambia despacio
IMB_MIN = 0.05          # sin desequilibrio no hay cociente: dividir por ~0 no mide nada
K_BORDE = 0.3           # más allá del borde del tramo no había absorbedor, había libro fino
SL_MIN = 1.0            # piso de riesgo: el borde puede quedar pegado al cierre
TP_K = 1.8              # lo que descarga el absorbedor mientras el agresor cubre
MAX_BARRAS = 12         # 2 días: el inventario del absorbedor se remarca rápido o nunca
MIN_P = 2               # fracción de ventana exigida: el cociente queda NaN donde no hay flujo


def senales(df, m, q):
    """df: t (ms), o, h, l, c, vol, tbuy (volumen comprador taker). Todo con barras <= i."""
    c, vol = df["c"], df["vol"]
    a = atr(df)
    flujo = (2 * df["tbuy"] - vol).rolling(m).sum()         # taker comprador menos vendedor, en monedas
    total = vol.rolling(m).sum()
    imb = (flujo / total).where(total > 0)                  # desequilibrio del tramo, en [-1, 1]
    disp = c / df["o"].shift(m - 1) - 1                     # lo que el tramo consiguió mover el precio
    impacto = (disp / imb).where(imb.abs() >= IMB_MIN)      # retorno por unidad de desequilibrio
    tope = imb.abs().rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1)
    suelo = impacto.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(1 - q).shift(1)
    absorbido = (imb.abs() >= tope) & (impacto <= suelo)    # barrió el libro y no consiguió nada
    # solo el cruce: el evento es que la munición se gaste, no que el estado persista
    evento = absorbido & ~absorbido.shift(1, fill_value=False)
    lado = np.where(imb.to_numpy() > 0, -1, 1)              # contra el agresor que quedó sin munición
    alto = df["h"].rolling(m).max().to_numpy(float)
    bajo = df["l"].rolling(m).min().to_numpy(float)
    borde = np.where(lado < 0, alto, bajo)                  # el borde del tramo absorbido
    cv, av = c.to_numpy(float), a.to_numpy(float)
    riesgo = np.maximum(np.abs(borde - cv) + K_BORDE * av, SL_MIN * av)
    return [Senal(int(i), int(lado[i]), sl=float(cv[i] - lado[i] * riesgo[i]),
                  tp=float(cv[i] + lado[i] * TP_K * av[i]), max_barras=MAX_BARRAS, tag="F016")
            for i in np.flatnonzero(evento.to_numpy())]
