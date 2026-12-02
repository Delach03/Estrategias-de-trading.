"""F004 — Absorción CONFIRMADA: comprar el nivel roto solo cuando el flush ya fue recuperado.

Refina F003 con dos cosas que dijo su diagnóstico de entrenamiento, no con un ajuste de parámetros:

1. **Un solo lado.** F003 ganó largo (n=189, E=+0,533%) y perdió corto (n=303, E=-0,148%). El
   mecanismo predice esa asimetría: la ruptura BAJISTA de un rango en un perpetuo la empuja flujo
   OBLIGADO (desapalancamiento de largos, que son el lado cargado en cripto, y stops de intradía),
   así que el que pone los límites del otro lado cobra prima por tomar inventario. La ruptura
   ALCISTA sin agresión taker no es simétrica: ahí el precio sube porque hay demanda real en otras
   plazas y el arbitraje de índice la trae; no hay nadie forzado del otro lado al que cobrarle.
2. **Esperar la confirmación.** En F003 las salidas por stop se comieron todo (SL n=283 E=-5,046%
   contra TP n=114 E=+8,897%): el 58% de las veces entrábamos mientras el flush seguía. La
   absorción no es una hipótesis que se tome en la ruptura, es un HECHO que se observa cuando el
   inventario del pasivo alcanzó para frenar el precio y devolverlo DENTRO del rango. Entrar en la
   recuperación del nivel roto elimina por construcción los casos en que el vendedor forzado no se
   había agotado, que son exactamente los que pagaban el stop.

El objetivo sigue siendo el medio del rango PREVIO al flush (el precio al que el pasivo marca su
inventario), no el medio del rango ya deformado por el flush.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F004_reclamo",
    "mecanismo": "La ruptura bajista de un rango en un perpetuo la empuja flujo obligado (liquidación de "
                 "largos, que son el lado cargado, y stops de intradía): quien pone los límites del otro "
                 "lado toma inventario en el peor momento y cobra prima. Esa prima solo se cobra si el "
                 "pasivo tenía tamaño suficiente, y eso no se sabe en la ruptura: se OBSERVA cuando el "
                 "precio vuelve dentro del rango. F003 mostró el lado largo positivo y el corto negativo "
                 "(no hay forzado del otro lado en las rupturas alcistas) y las salidas por stop "
                 "dominando: las dos cosas son lo que predice este mecanismo si se entra antes de la "
                 "confirmación. No se arbitra porque exige datos de flujo taker, aceptar inventario "
                 "contra la fuerza y renunciar a la mejor entrada en precio para comprar certeza.",
    "regla": "En 4h: cierre por debajo del mínimo de n barras con el flujo taker neto de m barras NO más "
             "vendedor que la mediana de 180 barras de la propia moneda (absorción) y rango ancho; si en "
             "las q barras siguientes el cierre vuelve por encima de ese mínimo roto → largo en la "
             "apertura siguiente, stop 0,5·ATR por debajo del mínimo del flush, objetivo el medio del "
             "rango previo, vigencia 18 barras.",
    "prediccion": "E > +0,60% neto por operación en las 8 monedas en ambos tramos (el doble que el lado "
                  "largo de F003, porque se descartan los flushes que no frenaron), con acierto 50–60%, "
                  "R:R≈1,5 y exceso sobre entradas largas al azar de igual duración > +0,35%. El motivo "
                  "SL tiene que bajar a menos de la mitad de las operaciones.",
    "refuta_si": "La expectativa no mejora respecto del lado largo de F003: entonces la recuperación del "
                 "nivel no aporta información y solo pagamos peor precio por la misma apuesta. También la "
                 "mata que el filtro de flujo taker sea indiferente (si recomprar CUALQUIER flush "
                 "recuperado rinde igual, el mecanismo no es la absorción sino reversión genérica, ya "
                 "refutada en S3) o que siga perdiendo por stop en más de la mitad de las operaciones: "
                 "querría decir que la vuelta al rango no prueba que el forzado se agotó.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"n": 30, "m": 6, "q": 4},
                  {"n": 30, "m": 6, "q": 2},
                  {"n": 45, "m": 6, "q": 4},
                  {"n": 30, "m": 3, "q": 6}],
    "deriva_de": "F003_absorcion",
}

VENTANA_BASE = 180      # 30 días de 4h: línea de base de agresión taker de la propia moneda
RANGO_MIN = 3.0         # el rango roto tiene que valer la pena: medio rango >> 0,12% de costo
RECORRIDO_MIN = 1.0     # al objetivo le tiene que quedar >= 1·ATR desde la entrada
K_STOP = 0.5            # por debajo del mínimo del flush: si lo perfora, no estaba absorbido
MAX_BARRAS = 18         # 3 días: o el inventario se remarca al medio del rango o la tesis era falsa
TOL_FLUJO = 0.0         # cuánto por debajo de su base se tolera que esté el flujo del flush


def senales(df, n, m, q):
    """df: t (ms), o, h, l, c, vol, tbuy (volumen comprador taker). Todo con barras <= i."""
    c, l, vol = df["c"], df["l"], df["vol"]
    a = atr(df)
    techo = df["h"].rolling(n).max().shift(1)
    piso = l.rolling(n).min().shift(1)
    medio = (techo + piso) / 2
    neto = (2 * df["tbuy"] - vol).rolling(m).sum()          # taker comprador menos vendedor
    total = vol.rolling(m).sum()
    flujo = (neto / total).where(total > 0)                 # agresión del empujón, en [-1, 1]
    base = flujo.rolling(VENTANA_BASE).median().shift(1)    # nivel propio de la moneda
    # el flush: sale del rango por abajo SIN que la venta taker se acelere respecto de su base
    flush = (c < piso) & (flujo >= base - TOL_FLUJO) & ((techo - piso) >= RANGO_MIN * a)
    nivel = piso.where(flush).ffill(limit=q)                # el mínimo roto, vigente q barras
    objetivo = medio.where(flush).ffill(limit=q)            # medio del rango PREVIO al flush
    vuelve = (c > nivel) & ~(c.shift(1) > nivel.shift(1))   # primera recuperación del nivel
    minimo = l.rolling(q + 1).min()                         # el mínimo del flush, ya cerrado
    largo = vuelve & ((objetivo - c) >= RECORRIDO_MIN * a)
    av, mnv, obv = (x.to_numpy(float) for x in (a, minimo, objetivo))
    return [Senal(int(i), 1, sl=float(mnv[i] - K_STOP * av[i]), tp=float(obv[i]),
                  max_barras=MAX_BARRAS, tag="F004")
            for i in np.flatnonzero(largo.to_numpy())]
