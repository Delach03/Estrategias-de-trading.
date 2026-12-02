# -*- coding: utf-8 -*-
"""F090 — La agenda propia de cada moneda: comprar justo antes de la hora del día en que ESTA moneda
viene subiendo con compra agresiva, y seguir al comprador que la está trabajando (1h, COMPRAS).

LA CANTIDAD NUEVA: EL PERFIL HORARIO DE RETORNO DE LA PROPIA MONEDA, ESTIMADO RODANTE

    perfil[hh] = media de (c − o)/ATR en las últimas K apariciones de la hora hh

Veintiuna hipótesis de esta casa usaron el reloj y es su mejor ingrediente medido (14 de 21 le
ganaron al azar, exceso mediano +0,127%, y la mejor de la biblioteca, F025, es calendario). Pero las
21 usan el reloj de una sola manera: una ventana FIJA, elegida de antemano y la misma para las ocho
monedas y para los cuatro años (F034–F041 sesiones, F043 la ventanilla de funding, F002 el finde,
F050 el vencimiento, F068 el rango de Asia, F084 la media jornada). F062 fue la única que estimó algo
por hora contra la propia historia, y midió el VOLUMEN de esa hora, no su retorno.

Acá el reloj no se elige: se estima. Cada barra trae su hora, y con K apariciones previas de cada una
de las 24 horas se arma el perfil completo de la moneda, se compara la hora que está por empezar
contra las otras 23 y se entra solo si es la mejor de su propia agenda. El número es adimensional
(retorno en ATR) y la comparación es interna a la moneda y al mes: no hay umbral absoluto ni ventana
heredada de otro activo.

EL MECANISMO: UNA ORDEN GRANDE SE TRABAJA EN LA MISMA VENTANA TODOS LOS DÍAS

Heston, Korajczyk y Sadka (2010, *Intraday Patterns in the Cross-section of Stock Returns*, Journal
of Finance) encuentran que el retorno de una media hora determinada predice el retorno de ESA MISMA
media hora en los días siguientes, con persistencia de hasta 40 días, y atribuyen el efecto al
troceado de órdenes institucionales: una orden que no se puede ejecutar de una vez se parte en días y
se trabaja en la misma ventana de reloj, por agenda del operador, por el horario de su mesa o porque
su algoritmo está calibrado contra el perfil de volumen de esa hora.

Lo que esa huella identifica no es «una hora buena»: es la PRESENCIA DE UN COMPRADOR PERSISTENTE que
todavía no terminó. Y ésa es la diferencia con todo lo que hizo esta casa con el reloj: la hora no es
la ventaja, es el detector. La ventaja es estar comprado mientras él trabaja, y por eso la posición
no vive una hora sino los días que dura su programa, con trailing detrás de la estructura.

La condición que separa un comprador trabajando de una coincidencia estadística es el flujo: en esas
mismas K apariciones, tbuy/vol promedio ≥ 0,50 significa que el precio subió porque alguien CRUZÓ EL
SPREAD repetidamente a la misma hora. Un ejecutor que vende con límites deja la huella contraria, y
una subida por retiro de oferta no deja ninguna.

QUIÉN PIERDE, EXACTAMENTE

1. **El formador de mercado que cotiza esa hora como cualquier otra.** Le compran todos los días a la
   misma hora y acumula inventario corto que tiene que recomprar más arriba. Su pérdida no es un error
   de opinión: es el costo de proveer inmediatez a un flujo con agenda, y mientras no reconozca la
   agenda lo sigue pagando. Es la contraparte directa.
2. **El que vende esa hora porque «siempre sube a esa hora y ya está cara».** Está vendiendo delante
   de un programa que todavía tiene inventario por comprar.

POR QUÉ NO SE ARBITRA: hay que estimar 24 medias condicionales por moneda y reestimarlas todas las
semanas, porque la hora dominante ROTA con el que esté trabajando. Un estudio estático —«el efecto de
las 12:00 UTC»— promedia una hora que fue buena tres semanas con otras veintiuna que no, y publica
cero; eso es justamente lo que se encuentra cuando se busca estacionalidad intradía fija, y es por lo
que la conclusión corriente es que no existe. Esta hipótesis sostiene que lo que no existe es la hora
FIJA: lo que persiste es que haya una agenda, no cuál.

LO QUE NO ES

- NO es F062: ahí la cantidad por hora es el VOLUMEN y se compara la barra actual contra lo normal de
  su hora (es una medida de participación anómala). Acá la cantidad es el RETORNO y no se compara la
  barra con nada: se comparan las 24 horas ENTRE SÍ y se entra en la ganadora, que es una decisión
  que no se puede tomar sin el perfil completo.
- NO es F034–F041, F043, F084 ni ninguna sesión fija: la hora de entrada cambia por moneda y por mes.
  Si el resultado se concentra en una hora del reloj, el mecanismo es falso y lo que se encontró es
  una sesión más; está en `refuta_si`.
- NO es momentum de 24 horas ni un cruce de medias: el perfil usa UNA barra de cada día (la misma
  hora, K días hacia atrás) y descarta las otras 23. Un momentum de 24 barras las promedia todas y no
  distingue qué hora las produjo.
- NO es S2 (momentum de la primera media hora, muerto por costos) ni ninguna de las seis de 1h que
  entraban y salían seguido: acá el reloj decide CUÁNDO entrar, no cuándo salir. Se paga un solo
  0,12% y la posición dura días.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F090_agenda_propia",
    "seccion": "COMPRAS",
    "mecanismo": (
        "Cantidad nueva: el perfil horario de retorno de la propia moneda, estimado rodante. "
        "perfil[hh] = media de (c-o)/ATR en las últimas K apariciones de la hora hh. Las 21 hipótesis "
        "de calendario de esta casa -su mejor ingrediente medido, 14 de 21 le ganaron al azar, y la "
        "mejor de la biblioteca (F025) es calendario- usan el reloj de una sola manera: una ventana "
        "FIJA, elegida de antemano, la misma para las 8 monedas y los 4 años (F034-F041 sesiones, F043 "
        "la ventanilla de funding, F002 el finde, F050 el vencimiento, F068 el rango de Asia, F084 la "
        "media jornada). F062 fue la única que estimó algo por hora contra la propia historia y midió "
        "el VOLUMEN de esa hora, no su retorno. Acá el reloj no se elige: se estima, se arma el perfil "
        "de las 24 horas con K apariciones previas de cada una y se entra solo si la hora que está por "
        "empezar es la mejor de su propia agenda. Mecanismo: Heston, Korajczyk y Sadka (2010, Intraday "
        "Patterns in the Cross-section of Stock Returns, Journal of Finance) encuentran que el retorno "
        "de una media hora predice el de ESA MISMA media hora en los días siguientes, con persistencia "
        "de hasta 40 días, y lo atribuyen al troceado de órdenes institucionales: una orden que no se "
        "puede ejecutar de una vez se parte en días y se trabaja en la misma ventana de reloj, por la "
        "agenda del operador, el horario de su mesa o porque su algoritmo está calibrado contra el "
        "perfil de volumen de esa hora. Lo que la huella identifica no es 'una hora buena': es la "
        "PRESENCIA DE UN COMPRADOR PERSISTENTE que todavía no terminó, y ahí está la diferencia con "
        "todo lo que esta casa hizo con el reloj -la hora no es la ventaja, es el detector-. La "
        "ventaja es estar comprado mientras él trabaja, así que la posición no vive una hora sino los "
        "días que dura su programa. Lo que separa un comprador trabajando de una coincidencia es el "
        "flujo: en esas mismas K apariciones, tbuy/vol promedio >= 0,50 significa que el precio subió "
        "porque alguien CRUZÓ EL SPREAD repetidamente a la misma hora; un ejecutor que vende con "
        "límites deja la huella contraria y una subida por retiro de oferta no deja ninguna. Pierden "
        "(1) el formador de mercado que cotiza esa hora como cualquier otra: le compran todos los días "
        "a la misma hora y acumula inventario corto que recompra más arriba, y su pérdida no es una "
        "opinión equivocada sino el costo de dar inmediatez a un flujo con agenda, que sigue pagando "
        "mientras no la reconozca; y (2) el que vende esa hora porque 'siempre sube a esa hora y ya "
        "está cara', que se pone delante de un programa con inventario por comprar. No se arbitra "
        "porque hay que estimar 24 medias condicionales por moneda y reestimarlas cada semana: la hora "
        "dominante ROTA con el que esté trabajando, y un estudio estático ('el efecto de las 12:00 "
        "UTC') promedia la hora que fue buena tres semanas con las otras 21 que no y publica cero, que "
        "es por lo que la conclusión corriente es que la estacionalidad intradía no existe. Lo que no "
        "existe es la hora FIJA: lo que persiste es que haya una agenda, no cuál. No es F062 (ahí la "
        "cantidad por hora es el volumen y se compara la barra actual contra lo normal de su hora; acá "
        "se comparan las 24 horas ENTRE SÍ, decisión que no se puede tomar sin el perfil completo), no "
        "es ninguna sesión fija, no es momentum de 24 horas ni un cruce de medias (el perfil usa UNA "
        "barra de cada día y descarta las otras 23; un momentum de 24 barras las promedia todas y no "
        "distingue qué hora las produjo) y no es S2 ni las seis de 1h que entraban y salían seguido: "
        "el reloj decide cuándo ENTRAR, no cuándo salir."
    ),
    "regla": (
        "En 1h, sección COMPRAS, solo largos. Al cerrar la barra i se mira la hora que empieza en i+1 "
        "(se exige que la barra i-23 sea esa misma hora del día anterior: si falta dato, no hay "
        "señal). Perfil: para cada una de las 24 horas, media de (c-o)/ATR de sus últimas K "
        "apariciones; las 24 lecturas están disponibles en las barras i-23..i, una por hora. "
        "Condiciones: (1) la hora que empieza es la MEJOR de las 24 del perfil y su media supera u "
        "ATR, y al menos el 60% de sus K apariciones fue positiva (es una agenda, no un día suelto "
        "grande); (2) tbuy/vol promedio de esas mismas K apariciones >= 0,50: el flujo cruzó el "
        "spread. Calidad Q por señal, cuatro chequeos sobre la estructura a la que se engancha: la "
        "distancia al ancla >= 1 ATR (hay un empuje líquido detrás, no se compra en el vacío); volumen "
        "de la barra >= su mediana de 20; tbuy/vol de la barra >= 0,50; cierre en la mitad alta de su "
        "rango. Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; con 1, 1,5; con 0 no se entra. SL = AEL - "
        "colchón x ATR, con AEL = el último mínimo de swing CONFIRMADO (pivote de 3 barras a cada "
        "lado, existe recién en j+3) de las últimas 72 barras; sin pivote confirmado debajo del precio "
        "no hay entrada. Objetivo estructural: el máximo de las últimas 48 barras si el precio todavía "
        "está debajo; si ya está en ese máximo, extensión 1,272 de la pierna que va del ancla al "
        "precio. Se rechaza si el objetivo no está a 1,2 veces el riesgo, si 1R < 0,5% (el stop se "
        "ensancha hasta ahí, nunca se achica) o si 1R > 5%. max_barras 72: la vigencia es la del "
        "programa que se detectó -tres días sin que la hora vuelva a aparecer en la cabeza del perfil "
        "es que el comprador terminó-, y el trailing es el que cobra el movimiento mientras dura."
    ),
    "prediccion": (
        "n entre 250 y 700 en entrenamiento ALCISTA sumando las 8 monedas, por encima del mínimo de "
        "150 de la sección: 616 días alcistas x 8 = 4.928 días-moneda y la regla mira una vez por "
        "día-moneda (la hora ganadora del perfil existe siempre); el umbral u deja ~75% (la mejor de "
        "24 medias con K=28 suele estar ~2 desvíos del estimador por encima del promedio, o sea ~0,22 "
        "ATR), la consistencia de 60% positivas ~30% de ésos, el flujo agresor ~50% y la Q más los "
        "chequeos de 1R y objetivo ~60% - ~450 señales candidatas, de las que el motor toma la mayoría "
        "pero no todas porque la posición dura hasta 72 barras. En walk-forward 285 x 8 = 2.280 "
        "días-moneda - n ~ 120-300, por encima de C1 (100) pero no con mucho margen. No "
        "usa derivados: cuatro años completos y ocho monedas sin NaN. E > +0,30% neto por operación "
        "con el azar de la sección ya descontado (comprar al azar en alcista ya gana por la subida: "
        "las 8 COMPRAS anteriores tienen exceso mediano -0,458% y ése es el número a vencer), PF >= "
        "1,20, aciertos 42-48% con payoff ~1,5 R (R típico 1,2-2,5%, donde el 0,12% pesa 5-10% de R), "
        "SR/op >= 0,25. Duración 1-72 h, mediana esperada ~20 h. ~25-45 operaciones por moneda y año "
        "alcista. Racha perdedora esperada ~ ln(450)/ln(1/0,55) ~ 10, y hasta ~16 porque las 8 monedas "
        "comparten el régimen aunque NO comparten la hora, que es lo único que acorta la racha acá "
        "sin sobreajustar nada. Exigencia sobre el ingrediente: el exceso sobre el nulo tiene que "
        "CRECER con u, y la hora elegida tiene que REPARTIRSE entre las 24 (si se concentra en dos o "
        "tres, el hallazgo es una sesión fija y no una agenda)."
    ),
    "refuta_si": (
        "La mata que las horas elegidas se concentren en unas pocas del reloj UTC: eso significa que "
        "esto es F034-F041 con un estimador caro en el medio, y la sesión fija ya se midió. La mata "
        "que el exceso sobre entradas al azar de la misma duración y el mismo lado sea <= 0: ahí no "
        "hay comprador persistente, hay beta de la tendencia alcista de la sección, que es lo que mató "
        "a S1 y al momentum entre monedas. La mata que no dependa de K: si estimar con 7 apariciones "
        "rinde igual que con 28, no se está midiendo un programa de ejecución (que tiene una duración "
        "y por lo tanto un K óptimo) sino ruido del estimador. La mata que no dependa de u: sin umbral "
        "de magnitud, la hora ganadora de un perfil plano es la que sacó el número más grande por azar "
        "y esto es ruido puro. La mata que el requisito de tbuy/vol no cambie nada: si da lo mismo que "
        "la huella sea de compra agresiva o de compra pasiva, el mecanismo de ejecución troceada no es "
        "lo que produce el resultado. La mata que convenga invertir el signo (vender la mejor hora), "
        "que querría decir que la hora buena es agotamiento y no un ejecutor. Y racha perdedora muy "
        "por encima de 16 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 800,
    "variantes": [
        {"K": 28, "u": 0.12, "p_pos": 0.60, "k_tr": 1.5},
        {"K": 28, "u": 0.20, "p_pos": 0.60, "k_tr": 1.5},
        {"K": 14, "u": 0.12, "p_pos": 0.60, "k_tr": 1.5},
        {"K": 28, "u": 0.12, "p_pos": 0.60, "k_tr": 0.0},
    ],
}

VENT_VOL = 20     # el volumen normal de la moneda
N_TP = 48         # la resistencia estructural de los últimos dos días
K_PIV = 3         # pivote confirmado recién en j+3
M_AEL = 72        # el ancla tiene que ser reciente: sin AEL no hay entrada
U_AGR = 0.50      # la huella tiene que ser de compra que cruzó el spread
F_MIN = 1.2       # el objetivo tiene que pagar 1,2 veces el riesgo
MIN_1R = 0.005
MAX_1R = 0.050
MAX_B = 72        # vigencia del programa detectado, no una duración elegida
EXT = 1.272       # extensión de la pierna cuando el precio ya está en el máximo


def _perfil_horario(valores, hora, K):
    """Para cada barra j: media de las últimas K apariciones de la hora de j (incluida j). Cada hora
    se procesa con su propia serie, así que la media de la hora hh en la barra j solo usa barras
    anteriores de esa misma hora. Nada depende del futuro."""
    out = np.full(valores.size, np.nan)
    for hh in range(24):
        idx = np.flatnonzero(hora == hh)
        if idx.size < K:
            continue
        out[idx] = pd.Series(valores[idx]).rolling(K).mean().to_numpy(float)
    return out


def _pivote_bajo(lv, k):
    """Índice del último mínimo de swing CONFIRMADO disponible en cada barra: el pivote en j se
    confirma al cerrar j+k, así que en la barra i solo se evalúa j = i-k."""
    n = lv.size
    idx = np.full(n, -1, dtype=np.int64)
    ult = -1
    for i in range(n):
        j = i - k
        if j - k >= 0:
            seg = lv[j - k:j + k + 1]
            if np.isfinite(seg).all() and lv[j] <= seg.min():
                ult = j
        idx[i] = ult
    return idx


def senales(df, K=28, u=0.12, p_pos=0.60, k_tr=1.5):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    ov, hv, lv, cv = (o.to_numpy(float), h.to_numpy(float),
                      l.to_numpy(float), c.to_numpy(float))
    vlv, av = vol.to_numpy(float), a.to_numpy(float)
    agv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)
    hora = ((df["t"].to_numpy(np.int64) // 3600000) % 24).astype(np.int64)

    # retorno de la barra en unidades de ATR: comparable entre monedas y entre épocas
    x = np.where(av > 0, (cv - ov) / np.where(av > 0, av, 1.0), np.nan)
    med = _perfil_horario(x, hora, int(K))                       # media de la hora
    frp = _perfil_horario((x > 0).astype(float), hora, int(K))    # consistencia de la hora
    agh = _perfil_horario(agv, hora, int(K))                      # flujo agresor de la hora

    pos = ((c - l) / (h - l)).where(h > l, 0.5).to_numpy(float)
    vmv = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1).to_numpy(float)
    techo = h.rolling(N_TP, min_periods=N_TP).max().to_numpy(float)
    idx_l = _pivote_bajo(lv, K_PIV)

    n = cv.size
    out = []
    for i in range(max(24, K_PIV + 1), n - 1):
        j = i - 23                                   # la última aparición de la hora que empieza
        if hora[j] != (hora[i] + 1) % 24:            # hueco en los datos: no hay perfil comparable
            continue
        perfil = med[j:i + 1]
        if perfil.size != 24 or not np.isfinite(perfil).all():
            continue
        if med[j] < perfil.max():                    # tiene que ser la mejor de su propia agenda
            continue
        if not (med[j] >= u):
            continue
        if not (np.isfinite(frp[j]) and frp[j] >= p_pos):
            continue
        if not (np.isfinite(agh[j]) and agh[j] >= U_AGR):
            continue

        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        jl = int(idx_l[i])                           # ancla estructural confirmada
        if jl < 0 or i - jl > M_AEL:
            continue
        ael = lv[jl]
        if not (np.isfinite(ael) and ael < ci):
            continue

        q_cal = 0
        q_cal += 1 if (ci - ael) >= ai else 0                  # hay empuje líquido detrás del ancla
        q_cal += 1 if (np.isfinite(vmv[i]) and vlv[i] >= vmv[i]) else 0
        q_cal += 1 if agv[i] >= U_AGR else 0
        q_cal += 1 if pos[i] >= 0.5 else 0
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        sl = ael - colchon * ai
        if not (sl > 0):
            continue
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:                             # el colchón se ensancha, nunca se achica
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue

        tc = techo[i]
        if not np.isfinite(tc):
            continue
        tp = tc if ci < tc - 0.1 * ai else ci + EXT * (ci - ael)
        if (tp - ci) < F_MIN * d1r * ci:
            continue

        out.append(Senal(i, 1, sl=float(sl), tp=float(tp),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F090"))
    return out
