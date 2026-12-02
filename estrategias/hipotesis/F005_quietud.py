"""F005 — El presupuesto de recorrido: fadear la excursión que no cabe en un día quieto.

El laboratorio ya midió una sola cosa como REAL: la MAGNITUD del movimiento se predice (el rango de
ayer y el de la semana, relativos a lo normal de cada moneda, con IC 0,25–0,58) mientras la
DIRECCIÓN no. También midió que la compresión NO anticipa explosión: lo quieto sigue quieto. Esta
hipótesis es el único uso direccional que admite ese hecho: no predice hacia dónde va el precio,
predice CUÁNTO puede recorrer, y opera el techo de ese recorrido.

Si una moneda está en régimen quieto (rango de ayer y de la semana por debajo de su propio normal),
el recorrido total del día es un presupuesto chico y conocido. Cuando el precio ya gastó la mayor
parte de ese presupuesto en una dirección desde el centro del rango de dos días, y la barra que lo
hizo cierra devolviendo la mitad de su propio recorrido (es decir: la excursión ya falló), lo que
queda por delante en esa dirección es poco y la vuelta al centro es la parte grande.

Quién pierde: el que compró/vendió la extensión —ruptura de intradía, stops barridos, impacto de
una orden grande en un libro fino— y necesita continuación que el régimen quieto dice que no va a
venir. Por qué no se arbitra: exige inventario contra la dirección del último movimiento y el mismo
trade es un desastre cuando el régimen es ruidoso; la ventaja no está en el nivel (eso es S3, ya
refutada y negativa aun bruta) sino en el presupuesto, que hay que estimar por moneda.

Nada de esto usa ATR: el stop y el objetivo se escalan con el rango PREDICHO (el de ayer, sin
solaparse con la excursión actual), no con una volatilidad que la propia excursión acaba de inflar.
"""
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F005_quietud",
    "mecanismo": "La magnitud se predice (medido en este laboratorio: IC 0,25–0,58 con el rango de ayer y "
                 "de la semana relativos al normal de la moneda) y lo quieto sigue quieto. En régimen "
                 "quieto el recorrido del día es un presupuesto chico: una excursión que ya gastó el 60% "
                 "de ese presupuesto desde el centro del rango de dos días y que cierra devolviendo medio "
                 "cuerpo tiene poco camino por delante. Pierde el que compró la extensión (ruptura de "
                 "intradía, stops barridos, impacto de una orden grande en libro fino) y necesita una "
                 "continuación que el régimen no puede pagar. No se arbitra porque obliga a tomar "
                 "inventario contra el último movimiento y porque el mismo trade pierde cuando el régimen "
                 "es ruidoso: la ventaja está en el presupuesto estimado por moneda, no en el nivel.",
    "regla": "En 1h, solo si el rango de las 24 h previas Y el de la semana están por debajo de u veces su "
             "mediana de 480 barras de la propia moneda: cuando el cierre se separa más de x veces el "
             "rango de ayer del promedio de 48 barras y la barra cierra en la mitad de su rango que mira "
             "al centro → entrada a contramano en la apertura siguiente, objetivo el promedio de 48 "
             "barras, stop al borde del presupuesto (1,0 rangos de ayer desde el centro), vigencia 24 "
             "barras.",
    "prediccion": "E > +0,25% neto por operación en las 8 monedas en ambos tramos, con acierto 55–65% y "
                  "R:R≈1,5 (objetivo 0,6 y riesgo 0,4 del rango predicho, ambos >> 0,12% de costo), y "
                  "exceso sobre entradas al azar de igual dirección y duración > +0,20%. Los dos lados "
                  "tienen que ser positivos: el presupuesto es simétrico.",
    "refuta_si": "La variante sin filtro de régimen (u = 1,25, que deja pasar casi todo) rinde igual o "
                 "mejor: entonces esto no es el presupuesto predicho sino reversión genérica a la media, "
                 "que ya se midió negativa aun bruta (S3). También la mata que la expectativa sea positiva "
                 "en un solo lado (sería el beta del tramo, no el presupuesto) o que el acierto baje de "
                 "50%: con R:R 1,5 eso deja de pagar el costo.",
    "tf": "1h",
    "calentamiento": 800,
    "variantes": [{"x": 0.60, "u": 0.90},
                  {"x": 0.60, "u": 0.75},
                  {"x": 0.80, "u": 0.90},
                  {"x": 0.60, "u": 1.25}],
}

VENTANA_BASE = 480      # 20 días de 1h: lo "normal" de recorrido de la propia moneda
DIA, SEMANA = 24, 168
ANCLA = 48              # centro del rango de dos días: el objetivo de la reversión
K_STOP = 1.0            # el presupuesto completo del día medido desde el centro: más allá, no era quieto
RECHAZO = 0.5           # la barra de la excursión tiene que cerrar devolviendo medio cuerpo
MAX_BARRAS = 24         # un día: si la vuelta al centro no pasa dentro del día quieto, la tesis falló


def senales(df, x, u):
    """df: t (ms), o, h, l, c, vol, tbuy (volumen comprador taker). Todo con barras <= i."""
    c, h, l = df["c"], df["h"], df["l"]
    rango_d = h.rolling(DIA).max() - l.rolling(DIA).min()
    rango_s = h.rolling(SEMANA).max() - l.rolling(SEMANA).min()
    normal_d = rango_d.rolling(VENTANA_BASE).median().shift(1)
    normal_s = rango_s.rolling(VENTANA_BASE).median().shift(1)
    # el régimen se mide con ventanas que NO se solapan con la excursión en curso
    q_dia = (rango_d.shift(DIA) / normal_d).where(normal_d > 0)
    q_sem = (rango_s.shift(DIA) / normal_s).where(normal_s > 0)
    quieto = (q_dia <= u) & (q_sem <= u)
    rpred = rango_d.shift(DIA).where(rango_d.shift(DIA) > 0)     # el presupuesto del día
    ancla = c.rolling(ANCLA).mean()
    cuerpo = (h - l).where(h > l)
    gasto = (c - ancla) / rpred                                  # fracción del presupuesto consumida
    corto = quieto & (gasto >= x) & ((h - c) >= RECHAZO * cuerpo)
    largo = quieto & (gasto <= -x) & ((c - l) >= RECHAZO * cuerpo)
    hv, lv, anv, rpv = (v.to_numpy(float) for v in (h, l, ancla, rpred))
    out = [Senal(int(i), -1, sl=float(max(hv[i], anv[i] + K_STOP * rpv[i])), tp=float(anv[i]),
                 max_barras=MAX_BARRAS, tag="F005")
           for i in np.flatnonzero(corto.to_numpy())]
    out += [Senal(int(i), 1, sl=float(min(lv[i], anv[i] - K_STOP * rpv[i])), tp=float(anv[i]),
                  max_barras=MAX_BARRAS, tag="F005")
            for i in np.flatnonzero(largo.to_numpy())]
    return sorted(out, key=lambda s: s.i)
