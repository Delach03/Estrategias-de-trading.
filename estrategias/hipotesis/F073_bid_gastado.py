# -*- coding: utf-8 -*-
"""F073 — El soporte muy tocado no es fuerte: es un soporte al que ya le comieron el bid
(1h, VENTAS, solo cortos).

LA CANTIDAD NUEVA: CUÁNTAS VECES SE TOCÓ EL NIVEL Y CUÁNTA VENTA AGRESIVA SE COMIÓ ADENTRO

Ninguna de las 70 hipótesis anteriores contó TOQUES. El nivel siempre fue un precio (máximo o mínimo
móvil, VWAP, número redondo, extremo de sesión) y el gatillo siempre fue cruzarlo. Acá el nivel se
describe con dos números que no existen en el laboratorio:

    episodios = cuántas veces DISTINTAS (separadas por al menos una hora sin tocar) el mínimo de una
                hora entró en la banda [piso de W horas, piso + 0,5 ATR]
    absorcion = la venta taker acumulada en esas horas de toque, dividida por el volumen normal
                de la moneda (mediana de 20)

Juntos miden una sola cosa: cuánta profundidad pasiva se consumió en esa banda. Es el equivalente
observable de mirar el libro, con el único dato que un backtest de velas tiene: el flujo que se
ejecutó contra las órdenes que estaban ahí.

EL MECANISMO, QUE ES EL OPUESTO DE LA CREENCIA CORRIENTE

El manual de todos dice que un soporte probado muchas veces es fuerte. La microestructura dice lo
contrario, y es aritmética: las órdenes límite que forman el soporte son un stock FINITO. Cada test
las ejecuta. Quien las repone —el creador de mercado, el comprador de pisos, el que promedia a la
baja— se queda con inventario LARGO en una tendencia bajista, es decir con una posición que pierde
mientras la mantiene. Su capacidad de reponer no es infinita ni gratuita: cada vuelta al nivel le
cuesta más margen y le deja peor precio medio. El cuarto test contra un libro cuyo stock de bid ya se
ejecutó tres veces no encuentra a nadie.

QUIÉN PIERDE, EXACTAMENTE

1. **El que repuso el bid.** Lleva inventario largo acumulado en la banda, en tendencia bajista, con
   su precio medio pegado al nivel. Cuando el nivel cede no le queda tesis: vende lo que acumuló, y
   lo vende debajo del nivel. Su flujo es forzado por el margen, no por una opinión.
2. **El que compró "en el soporte".** Su stop está unos pocos puntos debajo del nivel, porque el
   nivel es lo que definía su invalidación. Los stops de los tres tests están apilados en el mismo
   sitio. Esa es la liquidez que hay del otro lado de la ruptura, y es toda del mismo signo.

Por eso la ruptura de un soporte muy tocado y muy absorbido no es un movimiento más: es el único
momento en que las dos poblaciones venden juntas. Y es lo contrario de un barrido: acá no se espera
que el precio vuelva, se espera que no haya nada que lo sostenga.

LA SEGUNDA FAMILIA: LA HORA DE LA RUPTURA

La ruptura tiene que cerrar entre las 13:00 y las 20:00 UTC, con el capital de referencia en la mesa.
Razón económica, no estadística: una ruptura a las 03:00 UTC es, por el tamaño del libro, lo que se
puede hacer con poco dinero, y es precisamente la que se reconquista cuando vuelve la profundidad.
Una ruptura con la sesión abierta tuvo que atravesar el libro grueso: cuesta plata hacerla y por eso
tiende a ser una decisión y no un empujón. Es la misma asimetría de profundidad por hora, leída del
lado del que rompe.

Y es TODO: dos condiciones (toques+absorción es una sola idea de la familia precio/flujo; la hora es
la familia del reloj). El gatillo no es el primer movimiento: por construcción es el cuarto, porque
antes hubo m_toq tests.

LO QUE NO ES

- NO es S1 Donchian ni S6 (compresión -> ruptura). Aquellas rompen un extremo de n barras y punto:
  no distinguen un nivel tocado una vez de uno tocado cuatro, ni miden cuánta venta absorbió. Si el
  resultado no mejora con m_toq y con d_abs, esta hipótesis ES S1 y está muerta: eso está escrito en
  `refuta_si` como condición de muerte, no como matiz.
- NO es F003_absorcion ni F061_impacto: ahí la absorción se medía en UNA barra o en una ventana de
  horas cualquiera, y la conclusión era que alguien aguantaba (señal de reversión). Acá la absorción
  se acumula SOLO en las horas que tocaron la misma banda, a lo largo de días, y la conclusión es la
  inversa: lo que se acumuló fue inventario que ya no puede aguantar.
- NO es F047/F053 (barrido del rango con vuelta adentro): esas operan la mecha que FRACASA. Acá se
  opera el cierre que NO fracasa, en el nivel donde ya se consumió la profundidad.
- No usa ningún derivado: entrenamiento de 4 años completos en las 8 monedas.

RIESGO DECLARADO Y DE MUESTRA: la sección VENTAS tiene 334 días bajistas en entrenamiento pero solo
42 en walk-forward, así que una frecuencia de ~0,1 señales por moneda y día bajista deja ~35
operaciones en el walk-forward y puede no alcanzar C1. Se escribe igual porque VENTAS es la sección
con mejor hoja de servicios (3 de 4 le ganaron al azar, exceso mediano +0,274%) y porque el mecanismo
no se puede llevar a RANGO sin cambiarlo: fuera de una tendencia bajista el que repone el bid no está
perdiendo mientras repone, y entonces no hay nadie forzado.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F073_bid_gastado",
    "seccion": "VENTAS",
    "mecanismo": (
        "Cantidad nueva: cuántas VECES se tocó el nivel y cuánta venta agresiva se comió adentro. "
        "Ninguna de las 70 hipótesis anteriores contó toques: el nivel siempre fue un precio (máximo "
        "o mínimo móvil, VWAP, número redondo, extremo de sesión) y el gatillo siempre fue cruzarlo. "
        "Acá el nivel se describe con episodios (cuántas veces distintas, separadas por al menos una "
        "hora sin tocar, el mínimo de una hora entró en la banda [piso de W horas, piso + 0,5 ATR]) y "
        "absorción (la venta taker acumulada en esas horas de toque dividida por el volumen normal de "
        "la moneda). Las dos miden lo mismo: cuánta profundidad pasiva se consumió en esa banda, que "
        "es lo más cerca que se puede estar de mirar el libro con datos de velas. El mecanismo es el "
        "opuesto de la creencia corriente —un soporte muy probado es fuerte— y es aritmética: las "
        "órdenes límite que forman el soporte son un stock FINITO y cada test las ejecuta. Quien las "
        "repone (creador de mercado, comprador de pisos, el que promedia a la baja) se queda con "
        "inventario LARGO en tendencia bajista, o sea una posición que pierde mientras la mantiene: "
        "reponer no es gratis ni infinito, cada vuelta al nivel le cuesta margen y le deja peor "
        "precio medio, y el cuarto test contra un stock ya ejecutado tres veces no encuentra a nadie. "
        "Quién pierde: (1) el que repuso el bid, con inventario acumulado en la banda y precio medio "
        "pegado al nivel, que cuando el nivel cede vende forzado por el margen y lo vende debajo; (2) "
        "el que compró en el soporte, cuyo stop está pocos puntos debajo porque el nivel era su "
        "invalidación, y los stops de los tres tests están apilados en el mismo sitio. La ruptura de "
        "un soporte muy tocado y muy absorbido es el único momento en que las dos poblaciones venden "
        "juntas. Segunda familia, el reloj: la ruptura tiene que cerrar entre las 13 y las 20 UTC, "
        "porque una ruptura a las 03:00 es la que se puede hacer con poco dinero —por el tamaño del "
        "libro— y es la que se reconquista cuando vuelve la profundidad, mientras que atravesar el "
        "libro grueso de la sesión cuesta plata y tiende a ser una decisión. No es S1 ni S6: aquellas "
        "rompen un extremo de n barras y no distinguen un nivel tocado una vez de uno tocado cuatro "
        "ni miden cuánta venta absorbió. No es F003/F061, donde la absorción se medía en una barra o "
        "una ventana cualquiera y la conclusión era que alguien aguantaba: acá se acumula solo en las "
        "horas que tocaron la misma banda, a lo largo de días, y la conclusión es la inversa. No es "
        "F047/F053, que operan la mecha que fracasa: acá se opera el cierre que no fracasa."
    ),
    "regla": (
        "En 1h (VENTAS, solo cortos). Piso = mínimo de las W barras previas; banda = [piso, piso + "
        "0,5 ATR]. Candidata: la primera barra que CIERRA debajo del piso (el cierre anterior estaba "
        "por encima) y que abre entre las 13:00 y las 20:00 UTC. Condiciones: (a) en las W barras "
        "previas hubo al menos m_toq episodios de toque de la banda (toques separados por al menos "
        "una barra sin tocar; tres horas consecutivas en el piso son UN toque) y la venta taker "
        "acumulada en esas horas de toque >= d_abs veces la mediana de volumen de 20 (la profundidad "
        "se consumió); (c) la hora de la ruptura, ya en la candidata. -> corto en la apertura "
        "siguiente. Calidad Q por señal: absorción >= 1,5 d_abs, cierre de la barra de ruptura en su "
        "tercio inferior, tbuy/vol <= 0,45 y volumen >= su mediana de 20. Con 3-4 de 4, colchón 1,0 "
        "ATR; con 2, 1,5 ATR; con menos no se entra. Stop: AEL = máximo de las últimas 12 barras "
        "cerradas (el último techo local, que es lo que invalida la ruptura) + colchón. Rechazo si 1R "
        "sale de [0,6%, 6,0%]. TP = piso - 0,5 x (altura del rango sobre el piso), acotado a [1,2R, "
        "3,0R]; vigencia max_b barras; enfriamiento de 12 barras entre señales; una variante con "
        "trailing."
    ),
    "prediccion": (
        "n entre 250 y 500 en entrenamiento BAJISTA sumando las 8 monedas (~0,1 señales por moneda y "
        "día bajista x 334 días x 8 monedas, ~8 operaciones por moneda y año; no usa derivados, así "
        "que cuenta los 4 años completos). Riesgo de muestra declarado: en walk-forward hay 42 días "
        "bajistas x 8 monedas, o sea ~35 operaciones, y puede no alcanzar C1; es el precio de operar "
        "la sección con mejor hoja de servicios (3 de 4 le ganaron al azar, exceso mediano +0,274%). "
        "E > +0,40% neto por operación, PF >= 1,25, aciertos 38-44% con payoff ~2,0 R (R típico "
        "1,5-3%, donde el 0,12% pesa 4-8% de R), SR/op >= 0,20. Exigencia sobre el ingrediente: el "
        "exceso sobre el nulo tiene que CRECER con m_toq (4 mejor que 3) y con d_abs (5,0 mejor que "
        "3,0). Racha perdedora esperada ~ ln(350)/ln(1/0,59) ~ 11, y hasta ~19 porque las 8 monedas "
        "pierden el mismo soporte el mismo día."
    ),
    "refuta_si": (
        "La mata que el exceso no crezca con m_toq ni con d_abs: ahí no se está cobrando profundidad "
        "consumida sino una ruptura de mínimo de W barras, que es S1 Donchian y ya está muerto. La "
        "mata que el exceso no dependa de la hora de la ruptura (si romper a las 03:00 UTC rinde "
        "igual, la asimetría de profundidad por hora no existe y el filtro es decoración). La mata "
        "que las salidas por SL pasen del 50% con el colchón ancho: querría decir que el nivel muy "
        "tocado SÍ aguanta y que la creencia corriente tiene razón, con lo cual el mecanismo está "
        "invertido y lo que habría que operar es el rebote. La mata que la E positiva venga de la "
        "deriva del tramo bajista y el exceso sobre entradas al azar del mismo lado y régimen sea "
        "<= 0. Y racha perdedora muy por encima de 19 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 250,
    "variantes": [
        {"W": 48, "m_toq": 3, "d_abs": 3.0, "max_b": 72, "k_tr": 0.0},
        {"W": 72, "m_toq": 3, "d_abs": 3.0, "max_b": 72, "k_tr": 0.0},
        {"W": 48, "m_toq": 4, "d_abs": 5.0, "max_b": 72, "k_tr": 0.0},
        {"W": 48, "m_toq": 3, "d_abs": 3.0, "max_b": 48, "k_tr": 1.5},
    ],
}

H_MESA_INI, H_MESA_FIN = 13, 20   # la sesión líquida: romper acá cuesta plata, y por eso informa
E_B = 0.5                         # el ancho de la banda del soporte, en ATR
V_AEL = 12                        # el último techo local: lo que invalida la ruptura
VENT_VOL = 20                     # el volumen normal de la moneda, nunca un umbral absoluto
ENFRIA = 12                       # entre señales: el mismo nivel no se cobra dos veces
F_MM = 0.5                        # la medida del rango, proyectada desde el nivel roto
MIN_1R = 0.006                    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060
TP_MIN = 1.2
TP_MAX = 3.0


def senales(df, W=48, m_toq=3, d_abs=3.0, max_b=72, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    hora = (df["t"] // 3600000) % 24
    piso = l.rolling(W).min().shift(1)      # el soporte vigente, sin la barra que lo está rompiendo
    vmed = vol.rolling(VENT_VOL).median().shift(1)
    vend = (vol - tbuy).clip(lower=0.0)     # venta taker: la que ejecuta las órdenes del bid
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    # el cierre que pierde el nivel, con el capital de referencia en la mesa
    cand = ((c < piso) & (c.shift(1) >= piso)
            & (hora >= H_MESA_INI) & (hora <= H_MESA_FIN))

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, pv, vlv = a.to_numpy(float), piso.to_numpy(float), vol.to_numpy(float)
    vmv, vdv, tbv = vmed.to_numpy(float), vend.to_numpy(float), ratio_tb.to_numpy(float)
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(cand.to_numpy()):
        i = int(i)
        if i < W + V_AEL or i - ult_i < ENFRIA:
            continue
        ci, ai, pi = cv[i], av[i], pv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(pi) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        # (a) cuántas veces se tocó la banda y cuánta venta agresiva se comió adentro
        ini = i - W
        toca = lv[ini:i] <= pi + E_B * ai
        if toca.sum() < m_toq:
            continue
        # tres horas consecutivas en el piso son UN toque: se cuentan episodios, no barras
        epis = int(toca[0]) + int(np.count_nonzero(toca[1:] & ~toca[:-1]))
        if epis < m_toq:
            continue
        absor = vdv[ini:i][toca].sum() / vmv[i]
        if not (absor >= d_abs):
            continue

        rango = hv[i] - lv[i]
        q_cal = 0
        q_cal += 1 if absor >= 1.5 * d_abs else 0                        # se comió mucho más bid
        q_cal += 1 if (cv[i] - lv[i]) <= 0.33 * rango else 0             # cerró en el tercio bajo
        q_cal += 1 if tbv[i] <= 0.45 else 0                              # la rompió venta agresiva
        q_cal += 1 if vlv[i] >= vmv[i] else 0                            # con participación
        if q_cal <= 1:
            continue
        colchon = 1.0 if q_cal >= 3 else 1.5

        ael = hv[i - V_AEL:i + 1].max()     # el último techo local, en barras ya cerradas
        sl = ael + colchon * ai
        if not np.isfinite(sl):
            continue
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:                    # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue

        alto = hv[ini:i].max()              # la altura del rango que se apoyaba en el piso
        objetivo = pi - F_MM * max(alto - pi, 0.0)
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, (ci - objetivo) / ci))
        out.append(Senal(i, -1, sl=float(sl), tp=float(ci * (1.0 - dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F073"))
        ult_i = i
    return out
