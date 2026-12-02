"""F044 — El censo del apalancamiento: a qué PRECIO entró la cohorte nueva, y cuán apretada quedó.

El interés abierto es un STOCK, y hasta ahora acá se usó siempre como un flujo: sube, baja, su delta
contra un percentil (F007, F009, F011, F018). Un stock tiene una propiedad que un flujo no tiene:
está CONSTITUIDO a precios determinados. Cada contrato abierto en una barra quedó abierto al precio
de esa barra, y el exchange publica las dos mitades del dato — cuántos contratos se abrieron y dónde
estaba el precio cuando se abrieron. Con eso se puede calcular algo que ninguna hipótesis de este
laboratorio calculó: el precio medio de entrada de las posiciones que se abrieron en el último día, y
sobre todo la DISPERSIÓN de ese precio medio. Es un censo: no cuánta gente hay, sino en qué cuadra
vive.

Por qué la dispersión es el número que importa. El margen se agota a una distancia del precio de
entrada. Si el apalancamiento nuevo de un día entró repartido en una franja ancha, sus puntos de
liquidación están repartidos en una franja ancha: el precio los va encontrando de a poco y cada uno
se absorbe solo. Si entró todo dentro de una franja angosta —medio ATR de ancho, un día entero de
contratos nuevos apilados en el mismo precio— entonces TODOS tienen su margen agotado casi en el
mismo lugar, y el flujo obligado que se dispara cuando el precio llega ahí no es un goteo: es una
cantidad concentrada de órdenes a mercado, todas del mismo lado, todas disparadas por precio y
ninguna por opinión. Esa es la condición que convierte una cohorte en combustible, y es una propiedad
geométrica de la distribución de entradas, no un nivel de posicionamiento.

El segundo punto, y es el que hace que esta hipótesis no sea ninguna de las anteriores: el `oi` NO
dice de qué lado está la cohorte. Cada contrato abierto tiene un largo y un corto; el dato es
estrictamente simétrico. Eso no es una limitación que haya que rodear con `funding` o con
`largos_cuentas` (ya probado hasta el agotamiento en F008, F017, F029-F033, F036): es la forma
correcta de leerlo. Una franja angosta de interés abierto nuevo es un cúmulo de órdenes de salida
forzada de los DOS lados, y el precio elige a cuál activa saliendo de la franja. Entonces no hay que
predecir el lado: hay que esperar que el precio lo declare. Por eso la operación es la salida
decisiva de la franja, en el sentido en que salga, y por eso es simétrica sin tener que suponer que
el minorista está largo.

Qué la distingue de la ruptura de rango, que acá está muerta (S1, F011, F019, F020, F024): el borde
que se rompe no es un extremo de precio, que lo mira todo el mundo y por eso se defiende, sino el
borde de una distribución de posiciones. Casi siempre está DENTRO del rango de precios del día y no
coincide con ningún máximo ni mínimo visible; dos días con el mismo rango de precios tienen franjas
distintas según dónde se abrieron los contratos. Y el filtro no es «volumen alto»: el volumen mide
manos que cambiaron de dueño, incluidos los cierres y el intradía que no deja nada abierto. El `oi`
mide lo que QUEDÓ abierto, que es lo único que puede ser liquidado.

Salida y stop, los dos estructurales. El stop va al borde OPUESTO de la franja más un colchón de
1 ATR: si el precio vuelve a atravesar el censo entero, el lado que creíamos atrapado salió a la par
o mejor, el combustible se quemó sin incendio y la tesis está muerta — no es una distancia elegida,
es la refutación del mecanismo escrita como precio. No hay objetivo: una cascada no tiene longitud
conocida de antemano (es el único rasgo que todos los modelos de ramificación comparten), así que la
salida es un trailing y la vigencia un interruptor de emergencia largo.

Costo: el `oi` existe desde 2020-09 en BTC y 2021-12 en las otras siete, así que esto se juzga con
~2 años de entrenamiento. Se paga a cambio del único dato que dice a qué precio está parado el
apalancamiento. Donde falta el dato no hay señal.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F044_censo",
    "mecanismo": "El interés abierto es un STOCK y acá se usó siempre como flujo (F007, F009, F011, F018 "
                 "miran su delta contra un percentil). Un stock está CONSTITUIDO a precios: cada contrato "
                 "que se abrió en una barra quedó abierto al precio de esa barra, y el exchange publica las "
                 "dos mitades del dato. Entonces se puede calcular el precio medio de entrada del "
                 "apalancamiento nuevo del último día y, lo que importa, su DISPERSIÓN. El margen se agota "
                 "a una distancia del precio de entrada: si la cohorte entró repartida en una franja ancha, "
                 "sus liquidaciones están repartidas y el precio las absorbe de a una; si un día entero de "
                 "contratos nuevos entró dentro de una franja angosta, todos tienen el margen agotado casi "
                 "en el mismo lugar y el flujo obligado llega concentrado, todo del mismo lado, disparado "
                 "por precio y no por opinión. Segundo punto, y es el que lo separa de todo lo anterior: el "
                 "oi NO dice de qué lado está la cohorte —cada contrato tiene un largo y un corto, el dato "
                 "es simétrico— y eso no hay que rodearlo con funding ni con largos_* (F008, F017, "
                 "F029-F033, F036 ya agotaron ese camino): una franja angosta de interés abierto nuevo es un "
                 "cúmulo de órdenes de salida forzada de los DOS lados, y el precio declara a cuál activa "
                 "saliendo de la franja. No hay que predecir el lado, hay que esperar que el precio lo diga. "
                 "No es ruptura de rango (S1, F011, F019, F020, F024 muertas): el borde no es un extremo de "
                 "precio que todo el mundo mira y por eso se defiende, es el borde de una distribución de "
                 "posiciones, casi siempre interior al rango del día y distinto en dos días de rango igual. "
                 "Y el filtro no es volumen —que incluye cierres e intradía que no deja nada abierto— sino "
                 "lo que QUEDÓ abierto, que es lo único liquidable.",
    "regla": "En 1h: con los contratos que se ABRIERON en las últimas k barras (solo los deltas positivos "
             "del oi) y el precio típico de cada barra, calcular el precio medio de entrada de la cohorte "
             "nueva (ancla) y su desvío ponderado (disp). Si se abrió al menos f veces la cantidad normal "
             "de 20 días de esta moneda, en al menos un tercio de las barras de la ventana, y la franja es "
             "angosta (disp <= u ATR): esperar. Cuando un cierre sale de la franja [ancla±disp] por más de "
             "m ATR viniendo de adentro → entrar en la apertura siguiente en el sentido de la salida. "
             "Stop: el borde OPUESTO de la franja menos 1 ATR. Sin objetivo (una cascada no tiene longitud "
             "conocida): trailing de tr ATR y vigencia de 5 días como interruptor.",
    "prediccion": "n entre 150 y 500 en las 8 monedas (oi desde 2020-09 en BTC y 2021-12 en el resto: ~2 "
                  "años de entrenamiento), ~15 operaciones por moneda y año. E > +0,35% neto por operación "
                  "en LOS DOS tramos, con acierto bajo, 33-42%, y payoff 1,8-2,2 R: la forma del resultado "
                  "tiene que ser la de una cascada —muchas salidas por trailing chicas y unas pocas muy "
                  "grandes—, no la de un acierto alto. R ≈ 3,5 ATR de 1h ≈ 2,4% en BTC, con el 0,12% de "
                  "costo ≈ 5% de R. PF >= 1,15, SR/op >= 0,20, exceso sobre entradas al azar de igual "
                  "dirección y duración > +0,30% en al menos 6 de las 8 monedas. Racha perdedora esperada "
                  "≈ ln(250)/ln(1/0,62) ≈ 12, y hasta ~20 porque las 8 monedas se apalancan juntas. Los dos "
                  "lados positivos: si solo gana el corto, el mecanismo simétrico es falso y lo que se "
                  "cobra es que el minorista está largo, que es otra hipótesis y ya falló.",
    "refuta_si": "La mata que la expectativa no dependa de u: si romper la franja ANCHA rinde lo mismo que "
                 "romper la angosta, la concentración de los puntos de liquidación no es el mecanismo y esto "
                 "es una ruptura más, ya refutada cinco veces. La mata que no dependa de f (si alcanza con "
                 "que haya una franja, sin apalancamiento nuevo que la llene, no hay combustible: hay "
                 "geometría). La mata que el stop en el borde opuesto se coma todo —más de la mitad de las "
                 "operaciones cerrando por SL— porque eso dice que el precio atraviesa el censo entero de "
                 "ida y vuelta sin que pase nada, o sea que la cohorte no estaba apalancada ni atrapada. La "
                 "mata que los dos lados no sean positivos. Y racha perdedora muy por encima de 20 con R "
                 "medio negativo.",
    "tf": "1h",
    "calentamiento": 700,
    "variantes": [{"k": 24, "f": 1.3, "u": 1.5, "m": 0.3, "tr": 3.0},
                  {"k": 48, "f": 1.3, "u": 1.5, "m": 0.3, "tr": 3.0},
                  {"k": 24, "f": 1.3, "u": 1.0, "m": 0.3, "tr": 3.0},
                  {"k": 24, "f": 1.3, "u": 1.5, "m": 0.3, "tr": 0.0}],
}

W_BASE = 480            # 20 días: lo normal de apertura de contratos en esta moneda
MIN_P = 2               # fracción de ventana exigida para tener línea de base
FRAC_ACTIVAS = 3        # el censo necesita barras: 1/3 de la ventana con contratos abriéndose
COLCHON = 1.0           # 1 ATR más allá del borde opuesto de la franja
R_MIN = 1.5             # menos riesgo que esto y el 0,12% pesa demasiado en R
R_MAX = 6.0             # más que esto no es una franja angosta: es otra cosa
MAX_BARRAS = 240        # 10 días: interruptor de emergencia, no una duración


def senales(df, k, f, u, m, tr):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados (oi en monedas). Todo con barras <= i."""
    c = df["c"]
    a = atr(df)
    pm = (df["h"] + df["l"] + c) / 3                      # el precio al que cambiaron de manos esas barras
    alta = df["oi"].diff().clip(lower=0)                  # solo los contratos que se ABRIERON

    # cualquier NaN del oi en la ventana deja la suma en NaN y no hay señal: un hueco del archivo no
    # puede inventar un censo
    den = alta.rolling(k).sum()
    peso = den.where(den > 0)
    ancla = (alta * pm).rolling(k).sum() / peso           # precio medio de entrada de la cohorte nueva
    cuad = (alta * pm * pm).rolling(k).sum() / peso
    disp = np.sqrt((cuad - ancla * ancla).clip(lower=0))  # desvío ponderado: el ANCHO de la franja

    normal = den.rolling(W_BASE, min_periods=W_BASE // MIN_P).median()
    carga = (den >= f * normal) & (normal > 0)            # entró apalancamiento nuevo, mucho para la moneda
    activas = (alta > 0).astype(float).rolling(k).sum()
    censo = activas >= k / FRAC_ACTIVAS                   # y no es un solo salto del dato
    estrecha = disp <= u * a                              # todos con el margen agotado en el mismo lugar

    techo, piso = ancla + disp, ancla - disp
    arriba, abajo = techo + m * a, piso - m * a
    dentro = (c.shift(1) <= techo.shift(1)) & (c.shift(1) >= piso.shift(1))
    sube = (c > arriba) & dentro                          # deja la franja por arriba: cortos varados
    baja = (c < abajo) & dentro                           # por abajo: largos varados

    cond = carga & censo & estrecha & (sube | baja)

    cv, av = c.to_numpy(float), a.to_numpy(float)
    tv, pv = techo.to_numpy(float), piso.to_numpy(float)
    sv = sube.to_numpy()
    out = []
    for i in np.flatnonzero(cond.to_numpy()):
        i = int(i)
        lado = 1 if sv[i] else -1
        # el borde opuesto del censo: si el precio lo atraviesa, el lado varado salió a la par
        ael = pv[i] if lado > 0 else tv[i]
        sl = ael - lado * COLCHON * av[i]
        riesgo = abs(cv[i] - sl)
        if not (R_MIN * av[i] <= riesgo <= R_MAX * av[i]):
            continue
        out.append(Senal(i, lado, sl=float(sl),
                         trail=float(tr * av[i]) if tr > 0 else None,
                         max_barras=MAX_BARRAS, tag="F044"))
    return out
