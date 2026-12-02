"""F014 — El tramo de precio donde no hay nadie: cruzar el vacío, no esperar que sostenga.

F012 midió el precio donde cambió de manos MUCHO inventario (el nodo) y apostó a que ahí había una
pared. Dio E ≈ 0: el nodo no frenó nada. Esta hipótesis mira el complemento exacto, que es una
afirmación distinta y más modesta: hay tramos del eje de precios por donde el precio PASÓ sin que
casi nada cambiara de manos, y en esos tramos no hay inventario, no hay punto de empate de nadie y
no hay nada que arreste el paso. La firma en los datos es una barra que cubrió mucho terreno (>= amp
ATR) transando POCO volumen por unidad de precio recorrido —densidad en el cuartil bajo de la propia
moneda—, que es la versión localizada de la lambda de Kyle: cuánto se desplaza el precio por unidad
de flujo. Donde la lambda fue alta, el libro estaba fino.

Lo único que este laboratorio midió como REAL es que la MAGNITUD del movimiento se predice y la
DIRECCIÓN no (IC 0,25–0,58 contra 0). Esta hipótesis se apoya exactamente en eso: no predice
dirección. La dirección la da el precio que ya está entrando a la banda; lo que se predice es una
DISTANCIA —que una vez dentro del vacío lo termine de cruzar antes de salir por donde entró— y es
una distancia conocida de antemano, porque el ancho de la banda está medido.

Quién pierde del otro lado: el que trata al vacío como si fuera un nivel. La convención retail del
"fair value gap" / "imbalance" dice justamente lo contrario de lo que dice el inventario: manda
comprar el retroceso DENTRO de la banda alcista esperando soporte. Soporte lo da el inventario de
alguien, y ahí no hay inventario de nadie: la banda existe porque nadie operó en ella. El que pone
su límite adentro está proveyendo liquidez en el único tramo donde el precio no tiene por qué
detenerse, y el que tiene el stop adentro lo va a ver ejecutar sin pausa.

Por qué no se arbitra: la convención popular usa la FORMA de tres velas y no mira volumen, así que
no distingue un tramo fino de uno que se recorrió con tamaño real; para distinguirlos hay que
normalizar la densidad contra la propia historia reciente de cada moneda (ADA no es BTC y hace seis
meses no es hoy). Y el que acepta la operación tiene que tomar posición adentro de una banda sin
soporte, donde la varianza realizada es alta por construcción: es el trade que peor se siente.

La ventaja se agota sola, lo que es buena señal de que es un mecanismo y no un patrón: si el precio
atraviesa la banda, el inventario ya se transfirió ahí y el vacío deja de existir. Por eso la banda
caduca (v barras) y se descarta en cuanto fue cruzada.

Qué NO es: no es ruptura de rango (S1) —el disparador es el REINGRESO a una banda interior, no la
superación de un extremo— ni compresión->explosión (no hay ninguna condición de quietud: la banda
nace de una barra ANCHA). No es F012 invertida: ahí la banda la elegía el máximo de volumen y se
operaba contra la dirección de llegada con objetivo en el extremo de la excursión; acá la elige el
mínimo de volumen por unidad de recorrido y se opera A FAVOR de la dirección de llegada con objetivo
en el borde lejano de la banda. Usa solo OHLCV: cuatro años de entrenamiento completos.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F014_vacio",
    "mecanismo": "Hay tramos del eje de precios por donde el precio pasó sin que casi nada cambiara de "
                 "manos: su firma es una barra que cubrió >= amp ATR transando poco volumen por unidad de "
                 "precio recorrido (densidad en el cuartil bajo de la propia moneda), la versión localizada "
                 "de la lambda de Kyle. En esa banda no hay inventario, no hay punto de empate de nadie y no "
                 "hay nada que arreste el paso. No predice dirección (este laboratorio midió que la "
                 "dirección no se predice y la magnitud sí): la dirección la da el precio que ya está "
                 "entrando, lo que se predice es una DISTANCIA conocida, el ancho medido de la banda. Pierde "
                 "el que trata al vacío como nivel: la convención del fair value gap manda comprar el "
                 "retroceso DENTRO de la banda esperando soporte, y el soporte lo da el inventario de "
                 "alguien, que ahí no existe porque nadie operó en ella. No se arbitra porque la convención "
                 "popular usa la forma de tres velas y no mira volumen, distinguir el tramo fino exige "
                 "normalizar la densidad contra la historia reciente de cada moneda, y hay que tomar "
                 "posición dentro de una banda sin soporte. La ventaja se agota sola: si el precio la "
                 "atraviesa, el inventario ya se transfirió. No es F012 (ahí la banda era el MÁXIMO de "
                 "volumen y se operaba CONTRA la dirección de llegada) ni ruptura de rango: el disparador es "
                 "un reingreso a una banda interior.",
    "regla": "En 4h: se marca como vacío la banda [mínimo, máximo] de la barra más reciente de las últimas v "
             "que cubrió >= amp ATR con densidad (volumen/rango) por debajo de su percentil p de 180 barras; "
             "si desde entonces todos los cierres quedaron de UN solo lado de la banda y el cierre actual "
             "entra en ella -> operación a favor de la dirección de entrada en la apertura siguiente, "
             "objetivo el borde lejano, stop 0,35 ATR del lado de afuera del borde por el que entró, "
             "vigencia 8 barras.",
    "prediccion": "E > +0,30% neto por operación en las 8 monedas en ambos tramos, con acierto 45-55% y R:R "
                  "cerca de 1,5 (el objetivo es el ancho de la banda y el stop es el borde por donde "
                  "entramos, que está cerca), y exceso sobre entradas al azar de igual dirección y duración "
                  "> +0,20% en al menos 6 de las 8 monedas. Los dos lados positivos y de tamaño parecido: la "
                  "ausencia de inventario no tiene signo. La salida por TIEMPO tiene que ser minoritaria "
                  "(< 25%): el mecanismo dice que el cruce es RÁPIDO, y si la mayoría muere por vigencia el "
                  "vacío no era vacío.",
    "refuta_si": "Gana el lado contrario, es decir la banda SOSTIENE el precio: entonces las órdenes límite "
                 "que la convención deja adentro pesan más que el inventario ausente, que sería un hallazgo "
                 "real y lo contrario de esta hipótesis. También la mata que bandas elegidas por ancho pero "
                 "SIN el filtro de densidad baja rindan igual (el volumen no estaría informando nada y esto "
                 "sería momentum de continuación a secas, ya refutado), o que el objetivo se alcance menos "
                 "seguido que el stop pegado al borde de entrada pese a estar el stop tres veces más cerca.",
    "tf": "4h",
    "calentamiento": 500,
    "variantes": [{"p": 0.25, "amp": 2.0, "v": 60},
                  {"p": 0.15, "amp": 2.0, "v": 60},
                  {"p": 0.25, "amp": 1.5, "v": 60},
                  {"p": 0.25, "amp": 2.0, "v": 30}],
}

VENTANA_PCT = 180       # 30 días de 4h: la densidad normal de esta moneda a esta escala de precio
ANCHO_MIN = 1.5         # el objetivo es el ancho: por debajo de 1,5 ATR no paga el 0,12%
RECORRIDO = 1.0         # al borde lejano le tiene que quedar >= 1 ATR desde la entrada
K_SL = 0.35             # apenas del lado de afuera del borde por el que entramos: salir es invalidar
MAX_BARRAS = 8          # algo más de un día: el mecanismo dice que el cruce es rápido o no es
MIN_P = 2               # fracción de ventana exigida para el percentil


def senales(df, p, amp, v):
    """df: t (ms), o, h, l, c, vol, tbuy. Todo lo de la barra i depende de barras <= i."""
    a = atr(df)
    rango = df["h"] - df["l"]
    densidad = (df["vol"] / rango).where(rango > 0)     # inventario transferido por unidad de recorrido
    corte = densidad.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(p).shift(1)
    vacio = (rango >= amp * a) & (densidad <= corte)    # mucho terreno, poco inventario
    n = len(df)
    # la banda vigente: la barra de vacío más reciente que dejó al menos un cierre afuera
    marca = np.where(vacio.to_numpy(), np.arange(n), -1)
    ultimo = np.full(n, -1)
    ultimo[2:] = np.maximum.accumulate(marca)[:-2]
    hi, lo, cl = (df[x].to_numpy(float) for x in ("h", "l", "c"))
    av = a.to_numpy(float)
    out = []
    for i in range(2, n):
        j = int(ultimo[i])
        if j < 0 or i - j > v:                          # sin banda vigente o ya caducó
            continue
        bl, bh = lo[j], hi[j]
        ancho = bh - bl
        if not (av[i] > 0 and ancho >= ANCHO_MIN * av[i]):
            continue
        fuera = cl[j + 1:i]                             # los cierres desde que nació la banda
        if fuera.min() > bh and bl < cl[i] <= bh and cl[i] - bl >= RECORRIDO * av[i]:
            out.append(Senal(i, -1, sl=float(bh + K_SL * av[i]), tp=float(bl),
                             max_barras=MAX_BARRAS, tag="F014"))     # entra por arriba: sigue bajando
        elif fuera.max() < bl and bl <= cl[i] < bh and bh - cl[i] >= RECORRIDO * av[i]:
            out.append(Senal(i, 1, sl=float(bl - K_SL * av[i]), tp=float(bh),
                             max_barras=MAX_BARRAS, tag="F014"))     # entra por abajo: sigue subiendo
    return out
