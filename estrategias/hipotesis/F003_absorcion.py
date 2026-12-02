"""F003 — Ruptura sin agresión: alguien grande está del otro lado con órdenes pasivas.

Un vendedor con tamaño real (producción minera, un fondo desarmando, cobertura de un vendedor de
opciones) no barre el libro: pone límites y deja que le compren. Su firma es un precio que sale del
rango de varios días SIN que la agresión taker aumente respecto de lo normal de esa moneda. Quien
pagó el spread para llevarse ese máximo es el que pierde: compró todo el inventario que el grande
quería soltar, y cuando el grande termina no queda nadie empujando.

Es lo contrario de S1/S6 (ya refutadas): acá la ruptura no es la señal, es el MOMENTO en que el
vendedor pasivo queda al descubierto. La condición que decide es el flujo taker, no el nivel. Y a
diferencia de F001, el flujo se mide acumulado sobre el empujón (m barras) y contra la línea de base
de la propia moneda, porque la fracción compradora taker tiene nivel propio en cada perpetuo —
comparar contra 0,5 fijo mezclaría monedas y rompería la réplica en 6 de 8.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F003_absorcion",
    "mecanismo": "El que vende tamaño de verdad usa órdenes pasivas, no barre el libro: su firma es una "
                 "ruptura del rango SIN aumento de la agresión taker respecto de la base de esa moneda. "
                 "Pierde el taker que pagó el spread para absorber el inventario que el grande soltaba; "
                 "cuando el grande termina, no queda flujo que sostenga el precio y vuelve al rango. No "
                 "se arbitra porque exige datos de flujo taker y aceptar vender contra la fuerza, "
                 "mientras casi todo el flujo sistemático es de momentum.",
    "regla": "En 4h: cierre por encima del máximo de n barras con el flujo taker neto acumulado de m "
             "barras por DEBAJO de la mediana de 180 barras de la propia moneda (y simétrico para "
             "rupturas bajistas) → entrada a contramano en la apertura siguiente; stop 1,5·ATR más allá "
             "del cierre, objetivo el medio del rango, vigencia 18 barras.",
    "prediccion": "E > +0,30% neto por operación en las 8 monedas en ambos tramos, con acierto 35–45% y "
                  "R:R≈2 (el objetivo está a ≥1,5·ATR del nivel roto). El exceso sobre entradas al azar "
                  "de igual dirección y duración tiene que ser > +0,20%.",
    "refuta_si": "La expectativa no empeora al invertir el filtro de flujo (si fadear rupturas rinde "
                 "igual CON agresión taker fuerte, el mecanismo no es la absorción sino un sesgo "
                 "corto en un tramo bajista). También la mata un acierto por debajo del 30% o que el "
                 "lado largo (absorción de pánico) sea negativo mientras solo el corto gana: sería el "
                 "tramo 2022, no el flujo.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"n": 30, "m": 6, "fl": 0.00},
                  {"n": 30, "m": 3, "fl": 0.00},
                  {"n": 45, "m": 6, "fl": 0.00},
                  {"n": 30, "m": 6, "fl": 0.02}],
}

VENTANA_BASE = 180     # 30 días de 4h: la línea de base de agresión taker de la moneda
RANGO_MIN = 3.0        # el rango tiene que valer la pena: medio rango ≥ 1,5·ATR >> 0,12% de costo
K_STOP = 1.5           # si el precio acelera más allá, la absorción falló: salir rápido
MAX_BARRAS = 18        # 3 días: el inventario del grande se agota o la tesis era falsa


def senales(df, n, m, fl):
    """df: t (ms), o, h, l, c, vol, tbuy (volumen comprador taker). Todo con barras <= i."""
    c, vol = df["c"], df["vol"]
    a = atr(df)
    techo = df["h"].rolling(n).max().shift(1)
    piso = df["l"].rolling(n).min().shift(1)
    medio = (techo + piso) / 2
    neto = (2 * df["tbuy"] - vol).rolling(m).sum()        # volumen taker comprador menos vendedor
    total = vol.rolling(m).sum()
    flujo = (neto / total).where(total > 0)               # agresión del empujón, en [-1, 1]
    base = flujo.rolling(VENTANA_BASE).median().shift(1)  # nivel propio de la moneda
    ancho = (techo - piso) >= RANGO_MIN * a
    corto = (c > techo) & (flujo <= base + fl) & ancho
    largo = (c < piso) & (flujo >= base - fl) & ancho
    cv, av, mdv = c.to_numpy(float), a.to_numpy(float), medio.to_numpy(float)
    out = []
    for i in np.flatnonzero(corto.to_numpy()):
        i = int(i)
        out.append(Senal(i, -1, sl=float(cv[i] + K_STOP * av[i]), tp=float(mdv[i]),
                         max_barras=MAX_BARRAS, tag="F003"))
    for i in np.flatnonzero(largo.to_numpy()):
        i = int(i)
        out.append(Senal(i, 1, sl=float(cv[i] - K_STOP * av[i]), tp=float(mdv[i]),
                         max_barras=MAX_BARRAS, tag="F003"))
    return sorted(out, key=lambda s: s.i)
