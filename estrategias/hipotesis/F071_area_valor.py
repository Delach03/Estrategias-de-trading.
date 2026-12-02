# -*- coding: utf-8 -*-
"""F071 — El precio que nadie aceptó: excursión fuera del área de valor con apalancamiento nuevo
(1h, RANGO, los dos lados).

LA CANTIDAD NUEVA: UNA DISTRIBUCIÓN DE VOLUMEN POR PRECIO, NO UN EXTREMO MÓVIL

Las 10 hipótesis de RANGO definieron el rango con `rolling(n).max()` y `rolling(n).min()`: dos
precios EXTREMOS, o sea los dos lugares donde menos negocio hubo. F069 dio un paso al costado y usó
el VWAP, que es la MEDIA de la distribución. Acá se usa la distribución entera: sobre las W barras
cerradas anteriores se arma un histograma de volumen por precio con cubetas de f_b x ATR, y se
calculan tres precios:

    POC  = la cubeta con más volumen (donde más inventario cambió de manos)
    VAL / VAH = los bordes de la banda contigua alrededor del POC que contiene el 70% del volumen

La diferencia con el máximo/mínimo móvil no es cosmética: el VAH puede estar MUY por debajo del
máximo de la ventana, precisamente cuando ese máximo fue una mecha por la que el precio pasó diez
minutos. El máximo móvil dice dónde LLEGÓ el precio; el área de valor dice dónde el mercado
realmente negoció. Son dos niveles distintos y el segundo es el que la cohorte usa como referencia
de su propio precio medio.

El área se recalcula UNA VEZ POR DÍA, en la barra que abre 00:00 UTC, con las W barras anteriores, y
queda congelada 24 barras. No es una comodidad de cálculo: es la forma en que el nivel existe de
verdad. Un nivel que se mueve cada hora no lo mira nadie; uno que se fija a una hora conocida y no se
mueve más es igual para todos, como el máximo y el mínimo de la sesión asiática de F068.

QUIÉN PIERDE, Y POR QUÉ SE PUEDE MEDIR

El evento es: el precio sale del área de valor, pasa unas horas afuera con POCO volumen, y una hora
CIERRA de vuelta adentro. Las dos condiciones que lo acompañan dicen quién está del otro lado:

(a) **Poco volumen afuera** (familia precio/flujo). El volumen de las barras de la excursión,
    medido por barra contra el volumen normal de la moneda, es bajo. En la jerga de Market Profile
    eso es precio NO ACEPTADO: no es que haya habido una pelea arriba del área y la haya ganado el
    vendedor; es que arriba no hubo negocio. Nadie construyó inventario a esos precios salvo los que
    entraron persiguiendo.
(b) **El interés abierto SUBIÓ durante la excursión** (familia apalancamiento). Esto es lo que
    convierte "poco volumen" en "cohorte identificada". Volumen bajo con OI en alza significa pocas
    operaciones y casi todas ABRIENDO posición nueva: el que se sumó afuera del área es
    apalancamiento fresco, a un precio que la distribución de volumen dice que nadie negocia. No es
    contradictorio con (a), es su complemento exacto, y es la lectura que no se puede hacer con el
    precio solo.

El perdedor es ese apalancamiento nuevo. Compró (o vendió) fuera del área de valor, su precio de
entrada está en una zona sin profundidad, y cuando una hora cierra de vuelta adentro su posición
queda contra la totalidad del volumen negociado de los últimos días. Enfrente tiene un creador de
mercado que durante la excursión le cotizó con spread ancho justamente porque no había negocio, y
que ahora puede deshacer su inventario dentro del área, donde sí hay contraparte. Además el POC es
un imán operativo real: es el precio al que la cohorte abierta está más cerca de su punto de
equilibrio, y es a donde van las órdenes que quieren tamaño.

POR QUÉ NO SE ARBITRA: construir la distribución de volumen por precio exige guardar el histograma,
no una media móvil, y el que mira el máximo de n barras ve un rango distinto —más ancho— y por lo
tanto no ve la excursión. Para él el precio nunca salió de nada. Y ponerse del otro lado es comprar
arriba del área de valor con volumen seco, que es exactamente lo que acaba de fallar.

LO QUE NO ES

- NO es F047/F053 (barrido del techo del rango): el nivel de aquellas es el máximo móvil y el gatillo
  es la mecha que vuelve a cerrar adentro en la MISMA hora. Acá el nivel es un borde de volumen que
  puede estar lejos del máximo, la excursión dura varias horas y lo que la califica es cuánto negocio
  hubo afuera, no la forma de la vela.
- NO es F069_equilibrio: ahí el precio de referencia era el VWAP (la media) corregido por alquiler, y
  se operaba un solo lado. Acá el nivel es el MODO de la distribución y los bordes del 70%, y la
  dirección la decide por qué borde salió el precio.
- NO es S3 (reversión Bollinger): las bandas de Bollinger son dos desvíos de la media del PRECIO sin
  volumen y se mueven cada hora. El área de valor es volumen y está quieta todo el día.
- NO es F059_atasco: ahí el oi se medía como nivel (oi/volumen de 24 h contra su cuantil de 30 días);
  acá se mide el CAMBIO de oi durante la ventana del evento, que es lo que identifica a la cohorte
  que se abrió afuera.

RIESGO DECLARADO: si el precio sale del área con volumen seco porque está empezando una tendencia
—el caso del rango que de verdad se rompe por agotamiento de una de las dos puntas—, el cierre de
vuelta adentro es una pausa y no un fracaso, y el stop detrás del extremo de la excursión paga. El
filtro de sección (BTC LATERAL a 90 días) acota cuántas veces pasa eso, pero no lo elimina: por eso
la salida apunta al POC y no al borde opuesto.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F071_area_valor",
    "seccion": "RANGO",
    "mecanismo": (
        "Cantidad nueva: la DISTRIBUCIÓN de volumen por precio, no un extremo móvil. Las 10 "
        "hipótesis de RANGO definieron el rango con rolling max/min, o sea con los dos precios "
        "donde MENOS negocio hubo, y F069 usó el VWAP, que es la media. Acá se arma el histograma "
        "de volumen por precio de las W barras cerradas (cubetas de f_b x ATR) y se sacan el POC "
        "(cubeta de más volumen: donde cambió de manos el inventario) y los bordes VAL/VAH de la "
        "banda contigua que contiene el 70% del volumen. El VAH puede quedar MUY por debajo del "
        "máximo de la ventana, justo cuando ese máximo fue una mecha de diez minutos: el máximo "
        "dice dónde llegó el precio, el área dice dónde se negoció. Se recalcula una vez por día en "
        "la barra de 00:00 UTC y queda congelada 24 barras, porque un nivel que se mueve cada hora "
        "no lo mira nadie y uno que se fija a una hora conocida es igual para todos. Evento: el "
        "precio sale del área, pasa horas afuera con poco volumen y una hora CIERRA de vuelta "
        "adentro. (a) Poco volumen afuera = precio NO ACEPTADO: no hubo pelea afuera, hubo ausencia "
        "de negocio. (b) El interés abierto SUBIÓ durante la excursión: volumen bajo con OI en alza "
        "son pocas operaciones casi todas ABRIENDO, o sea apalancamiento fresco a un precio que la "
        "distribución dice que nadie negocia; eso convierte 'poco volumen' en cohorte identificada "
        "y no se puede leer con el precio solo. El perdedor es ese apalancamiento nuevo: entró fuera "
        "del área, sin profundidad, y al cerrar una hora adentro queda contra todo el volumen "
        "negociado de los últimos días; enfrente tiene al creador de mercado que le cotizó ancho "
        "porque no había negocio y que ahora deshace inventario dentro del área, donde sí hay "
        "contraparte, y el POC es imán porque es donde la cohorte abierta está más cerca de su "
        "punto de equilibrio. No se arbitra porque exige guardar el histograma y no una media: el "
        "que mira el máximo de n barras ve un rango más ancho y para él el precio nunca salió de "
        "nada. No es F047/F053 (nivel = máximo móvil, gatillo = mecha que cierra adentro en la misma "
        "hora), no es F069 (VWAP, un solo lado), no es Bollinger (dos desvíos del precio, sin "
        "volumen, moviéndose cada hora) y no es F059 (ahí el oi era NIVEL contra su cuantil; acá es "
        "el CAMBIO durante la ventana del evento)."
    ),
    "regla": (
        "En 1h (RANGO, los dos lados). En cada barra que abre 00:00 UTC se construye con las W "
        "barras YA CERRADAS el histograma de volumen por precio típico (h+l+c)/3, cubeta = f_b x "
        "ATR, y se fijan POC, VAL y VAH (banda contigua alrededor del POC con el 70% del volumen); "
        "los tres precios quedan congelados 24 barras. Candidata: en alguna de las últimas q barras "
        "el precio salió del área (h > VAH para el corto, l < VAL para el largo) y la barra actual "
        "CIERRA dentro del área (entre VAL y VAH). (a) Volumen de la excursión por barra <= u_thin "
        "veces la mediana de 20 de la moneda (precio no aceptado). (b) oi al cierre / oi antes de "
        "empezar la excursión - 1 >= z_oi (apalancamiento nuevo abierto afuera). Las dos -> entrada "
        "en la apertura siguiente hacia el POC, que tiene que estar del lado del viaje. Calidad Q "
        "por señal: volumen de la excursión <= 0,6 u_thin (vacío extremo), cierre de la barra de "
        "reentrada en el tercio contrario al viaje de la excursión, tbuy/vol a favor de la entrada y "
        "crecimiento de oi >= 2 z_oi. Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,5 ATR; con menos no se "
        "entra. Stop: AEL = extremo de la excursión (barras cerradas) +/- colchón. Rechazo si 1R "
        "sale de [0,6%, 5,0%]. TP = el POC, acotado a [1,0R, 2,5R]; vigencia max_b barras (el área "
        "se recalcula cada día y una referencia vieja caduca); una entrada por excursión."
    ),
    "prediccion": (
        "n entre 200 y 450 en entrenamiento LATERAL sumando las 8 monedas (~0,15 señales por moneda "
        "y día lateral, ~15 operaciones por moneda y año; el oi recorta el entrenamiento a ~2 años "
        "en 7 de las 8 monedas, y en walk-forward LATERAL hay 221 días x 8 monedas, que con esta "
        "frecuencia alcanza para C1). E > +0,35% neto por operación, PF >= 1,25, aciertos 42-48% con "
        "payoff ~1,7 R (R típico 1,2-2,5%, donde el 0,12% pesa 5-10% de R), SR/op >= 0,20, y los dos "
        "lados positivos (si uno aporta todo, el área no es el mecanismo y es el sesgo del tramo). "
        "Exigencia sobre el ingrediente: el exceso sobre el nulo tiene que CRECER al bajar u_thin "
        "(0,60 mejor que 0,80); si da lo mismo, lo que se cobra es reversión genérica de rango, que "
        "ya se midió en F047. Racha perdedora esperada ~ ln(300)/ln(1/0,55) ~ 10, y hasta ~17 porque "
        "las 8 monedas comparten el mismo rango y salen de él el mismo día."
    ),
    "refuta_si": (
        "La mata que el resultado no cambie al reemplazar VAL/VAH por el mínimo/máximo de las mismas "
        "W barras: ahí la distribución de volumen no agrega nada y es F047 con otro nombre. La mata "
        "que el exceso no dependa de u_thin (el volumen de la excursión no distingue precio aceptado "
        "de precio no aceptado). La mata que quitar la condición (b) deje el mismo resultado: sin "
        "apalancamiento nuevo abierto afuera no hay cohorte atrapada, solo una media que revierte. La "
        "mata que el SL se coma más del 45% de las salidas con el colchón ancho: querría decir que la "
        "excursión seca es el principio de una tendencia y no un precio rechazado. Y racha perdedora "
        "muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 400,
    "variantes": [
        {"W": 120, "f_b": 0.25, "q": 8, "u_thin": 0.80, "z_oi": 0.005, "max_b": 48, "k_tr": 0.0},
        {"W": 168, "f_b": 0.25, "q": 8, "u_thin": 0.80, "z_oi": 0.005, "max_b": 48, "k_tr": 0.0},
        {"W": 120, "f_b": 0.25, "q": 6, "u_thin": 0.60, "z_oi": 0.010, "max_b": 48, "k_tr": 0.0},
        {"W": 120, "f_b": 0.25, "q": 8, "u_thin": 0.80, "z_oi": 0.005, "max_b": 72, "k_tr": 1.3},
    ],
}

BARRAS_DIA = 24     # la vigencia del área: se refija en la barra de 00:00 UTC y no se mueve más
COBERTURA = 0.70    # el 70% del volumen alrededor del POC: el área donde el mercado negocia
VENT_VOL = 20       # el volumen normal de la moneda, nunca un umbral absoluto
MAX_CUBETAS = 4000  # guarda contra un ATR colapsado contra un rango ancho
MIN_1R = 0.006      # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.050      # más que esto no es una excursión, es otro rango
TP_MIN = 1.0
TP_MAX = 2.5
Q_FINO = 0.6        # vacío de negocio extremo, para la calidad Q


def _area_valor(precio, peso, paso, cobertura):
    """Histograma de volumen por precio sobre barras YA CERRADAS -> (POC, VAL, VAH)."""
    cub = np.floor(precio / paso).astype(np.int64)
    base = int(cub.min())
    if int(cub.max()) - base > MAX_CUBETAS:
        return np.nan, np.nan, np.nan
    hist = np.bincount(cub - base, weights=peso)
    total = hist.sum()
    k = int(np.argmax(hist))
    lo = hi = k
    acum = hist[k]
    # se expande hacia el lado que más volumen aporta, como el area de valor de Market Profile
    while acum < cobertura * total:
        izq = hist[lo - 1] if lo > 0 else -1.0
        der = hist[hi + 1] if hi < len(hist) - 1 else -1.0
        if izq < 0.0 and der < 0.0:
            break
        if der >= izq:
            hi += 1
            acum += hist[hi]
        else:
            lo -= 1
            acum += hist[lo]
    return (base + k + 0.5) * paso, (base + lo) * paso, (base + hi + 1) * paso


def senales(df, W=120, f_b=0.25, q=8, u_thin=0.80, z_oi=0.005, max_b=48, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    hora = (df["t"] // 3600000) % 24
    tipico = (h + l + c) / 3.0
    vmed = vol.rolling(VENT_VOL).median().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    n = len(df)
    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, vlv, vmv = a.to_numpy(float), vol.to_numpy(float), vmed.to_numpy(float)
    tpv, tbv = tipico.to_numpy(float), ratio_tb.to_numpy(float)
    oiv = df["oi"].to_numpy(float)

    # el área de valor del día, fijada en la barra de 00:00 UTC con barras ya cerradas
    poc = np.full(n, np.nan)
    v_baja = np.full(n, np.nan)
    v_alta = np.full(n, np.nan)
    for j0 in np.flatnonzero((hora == 0).to_numpy()):
        j0 = int(j0)
        if j0 < W + 1:
            continue
        paso = f_b * av[j0 - 1]
        if not (np.isfinite(paso) and paso > 0):
            continue
        seg_p, seg_v = tpv[j0 - W:j0], vlv[j0 - W:j0]
        if not (np.isfinite(seg_p).all() and np.isfinite(seg_v).all() and seg_v.sum() > 0):
            continue
        p_poc, p_val, p_vah = _area_valor(seg_p, seg_v, paso, COBERTURA)
        if not np.isfinite(p_poc):
            continue
        fin = min(j0 + BARRAS_DIA, n)       # una referencia vieja caduca: no se arrastra sin ancla
        poc[j0:fin] = p_poc
        v_baja[j0:fin] = p_val
        v_alta[j0:fin] = p_vah

    arriba = hv > v_alta                    # el precio salió por el borde superior del área
    abajo = lv < v_baja
    exc_arr = pd.Series(arriba.astype(float)).rolling(q, min_periods=1).max().to_numpy() > 0
    exc_aba = pd.Series(abajo.astype(float)).rolling(q, min_periods=1).max().to_numpy() > 0
    dentro = np.isfinite(v_alta) & np.isfinite(v_baja) & (cv < v_alta) & (cv > v_baja)
    cand_c = dentro & exc_arr               # corto: volvió a entrar desde arriba
    cand_l = dentro & exc_aba

    ult_j0 = -1
    out = []

    for i in np.flatnonzero(cand_c | cand_l):
        i = int(i)
        if cand_c[i] and cand_l[i]:
            continue                        # el precio tocó las dos puntas: no hay lado que decidir
        d = -1 if cand_c[i] else 1
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue

        ini = max(i - q + 1, 1)
        marcas = np.flatnonzero((arriba if d < 0 else abajo)[ini:i + 1])
        if marcas.size == 0:
            continue
        j0 = ini + int(marcas[0])           # la primera hora fuera del área: ahí empezó la excursión
        if j0 == ult_j0:
            continue                        # una sola entrada por excursión

        # (a) cuánto negocio hubo afuera, por barra, contra el volumen normal de la moneda
        if not (np.isfinite(vmv[j0]) and vmv[j0] > 0):
            continue
        seco = vlv[j0:i + 1].sum() / ((i - j0 + 1) * vmv[j0])
        if not (seco <= u_thin):
            continue

        # (b) apalancamiento NUEVO abierto afuera del área (sin dato de oi no hay señal)
        o_ini = oiv[j0 - 1]
        if not (np.isfinite(o_ini) and o_ini > 0):
            continue
        g_oi = (oiv[i] - o_ini) / o_ini
        if not (g_oi >= z_oi):
            continue

        p_poc = poc[i]
        if d < 0 and not (p_poc < ci):
            continue                        # el objetivo tiene que estar del lado del viaje
        if d > 0 and not (p_poc > ci):
            continue

        rango = hv[i] - lv[i]
        cierre_contra = ((cv[i] - lv[i]) <= 0.4 * rango) if d < 0 else ((hv[i] - cv[i]) <= 0.4 * rango)
        q_cal = 0
        q_cal += 1 if seco <= Q_FINO * u_thin else 0                  # vacío de negocio extremo
        q_cal += 1 if cierre_contra else 0                            # la hora cerró contra la excursión
        q_cal += 1 if (tbv[i] <= 0.48 if d < 0 else tbv[i] >= 0.52) else 0
        q_cal += 1 if g_oi >= 2.0 * z_oi else 0                       # la cohorte de afuera es grande
        if q_cal <= 1:
            continue
        colchon = 1.0 if q_cal >= 3 else 1.5

        if d < 0:
            ael = hv[j0:i + 1].max()        # el extremo de la excursión, todo en barras cerradas
            sl = ael + colchon * ai
            d1r = (sl - ci) / ci
        else:
            ael = lv[j0:i + 1].min()
            sl = ael - colchon * ai
            d1r = (ci - sl) / ci
        if not np.isfinite(d1r):
            continue
        if d1r < MIN_1R:                    # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * MIN_1R)
        if d1r > MAX_1R:
            continue

        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, abs(ci - p_poc) / ci))
        out.append(Senal(i, d, sl=float(sl), tp=float(ci * (1.0 + d * dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F071"))
        ult_j0 = j0
    return out
