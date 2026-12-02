"""F006 — Agresión sin impacto: la parte de una orden grande que todavía no se ejecutó.

Una orden institucional grande no se manda de una: un programador la parte en cientos de órdenes
hijas y la trabaja durante horas justamente para no mover el precio. Esa es la razón documentada de
que el flujo firmado tenga memoria larga (Lillo y Bouchaud: la autocorrelación del signo de las
órdenes viene del troceado de órdenes padre, no de la información). La firma del troceado es lo
contrario de la de una liquidación: agresión TAKER sostenida varias barras hacia un mismo lado y, al
mismo tiempo, un precio que NO se desplazó —el programador dosifica y los creadores de mercado
absorben—. Mientras el resto de la orden padre siga pendiente, el flujo continúa por razones
mecánicas, no por opinión; y el impacto que todavía no se pagó se paga después.

Quién pierde: la institución que ejecuta. Paga impacto porque tiene un plazo y es insensible al
precio dentro de ese plazo; nosotros cobramos el pedazo de impacto que le falta.

Por qué no se arbitra: hace falta el flujo taker barra a barra (no está en el precio), la ventaja
por evento es chica —solo la cola extrema de la distribución de cada moneda cruza el 0,12%— y hay
que tomar inventario al lado de un flujo que puede terminarse en cualquier barra.

Es el espejo exacto de F003/F004 y no repite ninguna de las de momentum ya muertas (S1, S6, S7):
F003 pide precio FUERA del rango SIN agresión (el pasivo tiene tamaño → se fadea); acá se pide
agresión sostenida SIN desplazamiento de precio (el activo tiene plazo → se acompaña). El disparador
es el flujo, y el momentum de precio está explícitamente APAGADO por el filtro de eficiencia.
"""
from estrategias.catalogo import atr, efficiency_ratio
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F006_pacing",
    "mecanismo": "Una orden institucional grande se trocea y se trabaja durante horas para no mover el "
                 "precio: de ahí la memoria larga del flujo firmado (Lillo y Bouchaud). Su firma es "
                 "agresión taker sostenida de un lado CON desplazamiento de precio casi nulo (el "
                 "programador dosifica, el creador de mercado absorbe). Mientras quede orden padre "
                 "pendiente el flujo sigue por razones mecánicas y el impacto no pagado se paga después. "
                 "Pierde la institución que ejecuta: tiene plazo y es insensible al precio. No se arbitra "
                 "porque exige flujo taker barra a barra, la ventaja por evento es chica (solo la cola de "
                 "la distribución de cada moneda cruza el 0,12%) y obliga a cargar inventario junto a un "
                 "flujo que puede cortarse. Es el espejo de F003: ahí precio fuera del rango sin agresión "
                 "(se fadea), acá agresión sin precio (se acompaña), con el momentum de precio apagado por "
                 "el filtro de eficiencia.",
    "regla": "En 1h: flujo taker neto acumulado de k barras en el decil extremo de sus últimas 480 barras "
             "en esa moneda, con efficiency ratio de k barras <= er_max y desplazamiento neto <= 1·ATR "
             "(agresión sin impacto) → entrada EN EL SENTIDO del flujo en la apertura siguiente, objetivo "
             "1,5·ATR, stop 1,0·ATR, vigencia 8 barras.",
    "prediccion": "E > +0,15% neto por operación en las 8 monedas en ambos tramos, con acierto 45–55% y "
                  "R:R 1,5, y exceso sobre entradas al azar de igual dirección y duración > +0,12%. Los "
                  "dos lados positivos: el troceado no tiene signo preferido. El exceso tiene que estar en "
                  "al menos 6 monedas, porque el mecanismo es de ejecución, no de mercado.",
    "refuta_si": "El signo contrario es el que gana: entonces el que tiene la ventaja es el absorbedor "
                 "pasivo (familia F003/F004) y no la orden padre pendiente, y esta hipótesis queda "
                 "refutada aunque el backtest invertido diera plata. También la mata que la expectativa no "
                 "caiga al relajar el filtro de eficiencia (si entrar con flujo extremo rinde igual cuando "
                 "el precio YA se movió, es momentum de precio, ya refutado en S1/S6/S7) o que el exceso "
                 "sobre el nulo sea <= 0 en más de 3 monedas.",
    "tf": "1h",
    "calentamiento": 700,
    "variantes": [{"k": 6, "er_max": 0.25},
                  {"k": 6, "er_max": 0.35},
                  {"k": 12, "er_max": 0.25},
                  {"k": 4, "er_max": 0.25}],
}

VENTANA_BASE = 480      # 20 días de 1h: la distribución propia de flujo de la moneda
Q_COLA = 0.90           # solo la cola extrema paga el 0,12% de costo
DESP_MAX = 1.0          # "sin impacto": el desplazamiento neto de k barras no llega a 1·ATR
TP_K, SL_K = 1.5, 1.0   # el impacto pendiente contra la invalidación: si el flujo era real, 1,5·ATR
MAX_BARRAS = 8          # si en 8 h el impacto no llegó, la absorción tenía tamaño de sobra


def senales(df, k, er_max):
    """df: t (ms), o, h, l, c, vol, tbuy (volumen comprador taker). Todo con barras <= i."""
    c, vol = df["c"], df["vol"]
    a = atr(df)
    neto = (2 * df["tbuy"] - vol).rolling(k).sum()               # taker comprador menos vendedor
    total = vol.rolling(k).sum()
    flujo = (neto / total).where(total > 0)                      # agresión acumulada, en [-1, 1]
    alto = flujo.rolling(VENTANA_BASE).quantile(Q_COLA).shift(1)
    bajo = flujo.rolling(VENTANA_BASE).quantile(1 - Q_COLA).shift(1)
    desp = c - c.shift(k)
    sin_impacto = (efficiency_ratio(c, k) <= er_max) & (desp.abs() <= DESP_MAX * a)
    largo = (flujo >= alto) & sin_impacto
    corto = (flujo <= bajo) & sin_impacto
    cv, av = c.to_numpy(float), a.to_numpy(float)
    out = [Senal(int(i), 1, sl=float(cv[i] - SL_K * av[i]), tp=float(cv[i] + TP_K * av[i]),
                 max_barras=MAX_BARRAS, tag="F006")
           for i in np.flatnonzero(largo.to_numpy())]
    out += [Senal(int(i), -1, sl=float(cv[i] + SL_K * av[i]), tp=float(cv[i] - TP_K * av[i]),
                  max_barras=MAX_BARRAS, tag="F006")
            for i in np.flatnonzero(corto.to_numpy())]
    return sorted(out, key=lambda s: s.i)
