# -*- coding: utf-8 -*-
"""F066 — Inventario corto: el único comprador obligado que existe en un mercado alcista
(1h, COMPRAS, solo largos).

POR QUÉ COMPRAS ESTÁ 0 DE 5, Y QUÉ FALTA PROBAR

La sección COMPRAS tiene cinco intentos y ninguno le ganó al azar (exceso mediano -0,567%). La razón
es estructural y el banco la hace explícita: en régimen alcista comprar al azar YA gana por la subida,
así que una compra solo agrega valor si identifica a alguien OBLIGADO a comprar. En una tendencia
alcista hay exactamente un comprador obligado: el que está vendido y se equivocó. No compra porque
quiera, compra porque su margen se lo exige, a mercado y sin mirar precio.

Los cinco intentos buscaron en otra parte: F046/F055 en la magnitud, F050 en el calendario de
vencimientos, F056 en el horario, F060 en el agotamiento de una cascada, F057 en el corto que paga
funding (el nivel del alquiler, no el inventario) y F063 en el minorista que desertó y tiene que
volver. Ninguno midió el INVENTARIO del equivocado. El `oi` lo mide, y es el único dato que lo mide:
contratos abiertos, en monedas, de modo que una suba de precio no los infla por valuación.

CÓMO SE SABE QUE EL INVENTARIO NUEVO ES CORTO (la atribución, que es toda la hipótesis)

Durante un RETROCESO dentro de una tendencia alcista, si el `oi` CRECE, hay contratos nuevos. El que
ya está largo y compra la caída no abre contratos nuevos en masa —promedia o espera—, y el nuevo
largo apalancado que entra con urgencia deja una huella inconfundible: el perpetuo se va a prima y el
funding sube. Entonces: `oi` que crece durante el retroceso MÁS funding que se queda por debajo de su
propio nivel normal = los contratos nuevos no los está abriendo un largo que paga de más; el que
aparece en la caída, vendiendo, es el que cree que el techo ya se puso. Ese es el inventario corto, y
está constituido DENTRO del retroceso: todos sus stops quedan arriba, apilados en el nivel que el
retroceso dejó atrás, que es justamente adonde va el precio si la tendencia sigue.

QUIÉN PIERDE, Y POR QUÉ ES FINITO

Pierde el que vendió el retroceso de una tendencia alcista con apalancamiento. Cuando el precio
reclama el nivel del que vino la caída, su pérdida deja de ser una opinión y pasa a ser una llamada de
margen: recompra a mercado, en una banda estrecha de precio, y cada contrato que cierra sale del `oi`
y no vuelve a vender nunca. Es flujo mecánico, concentrado y de duración conocida. Por eso el gatillo
es el SEGUNDO movimiento y no el primero: no se compra la caída —ahí el corto todavía gana y no hace
nada—, se compra el cierre que recupera el nivel, que es donde empieza la recompra.

POR QUÉ NO SE ARBITRA: ponerse del otro lado es vender un retroceso en tendencia alcista, que es
cómodo, barato y lo que todo el mundo quiere hacer ("ya subió mucho"). Y la atribución del signo del
`oi` nuevo no es un nivel que se lea de un panel: de las 14 hipótesis del laboratorio que tocaron el
`oi`, once lo usaron como delta contra percentil SIN atribuir signo, una como stock valuado a precios
(F044), una contra la rotación (F059) y una como contracción durante un rebote (F064). Cruzar el
crecimiento del `oi` con el funding para decidir QUIÉN abrió es lo que distingue combustible de humo,
y F007 probó ese cruce para la mitad contraria —el largo apiñado— sin filtro de régimen.

LO QUE ESTO NO ES

- NO es F007_sobrecarga: ésa es la trampa de LARGOS (funding en percentil alto, libro intacto, precio
  bajo el costo del libro) en 4h y en todo régimen. Acá el lado frágil es el corto, el dato es el
  CRECIMIENTO del oi durante el retroceso y el régimen lo impone la sección.
- NO es F063_desertor: su cohorte es el minorista que SALIÓ (censo de cuentas en su cuantil bajo) y
  que tendría que volver a comprar — una compra voluntaria. Dio n=136 E=+0,482% pero p_nulo 0,75 y
  2/8 monedas: no agregó nada sobre comprar cualquier retroceso. Acá la cohorte es la que ENTRÓ
  vendiendo y su compra no es voluntaria.
- NO es la ruptura con cuerpo tras retroceso en versión mecánica (bruto ~ 0 R, n=10.231) ni S1: ese
  patrón de precio es el GATILLO, no la ventaja. La ventaja es que exista inventario corto
  constituido en el retroceso; sin la condición de oi y funding la hipótesis se cae a ese setup, y el
  `refuta_si` lo mide.

Fuente: `_fuentes/open_interest - Open Interest Divergence Flushes and Regime Filtered Backtest.txt`
(su candidata H1 es la trampa de cortos con filtro de régimen, y observa que a F007 lo que le faltaba
era el régimen: acá el régimen lo aplica el banco por la sección). El gatillo y el stop son propios:
la fuente entraba con el precio subiendo cinco barras, que es perseguir el primer movimiento.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F066_inventario_corto",
    "seccion": "COMPRAS",
    "fuente": "_fuentes/open_interest - Open Interest Divergence Flushes and Regime Filtered Backtest.txt",
    "mecanismo": (
        "COMPRAS esta 0 de 5 (exceso mediano -0,567%) por una razon estructural: en regimen alcista "
        "comprar al azar ya gana por la subida, asi que una compra agrega valor solo si identifica a "
        "alguien OBLIGADO a comprar, y en una tendencia alcista el unico comprador obligado es el que "
        "esta vendido y se equivoco. Los cinco intentos buscaron en la magnitud (F046, F055), el "
        "calendario (F050), el horario (F056), el agotamiento de una cascada (F060), el nivel del "
        "alquiler que paga el corto (F057) y el minorista que deserto (F063): ninguno midio el "
        "INVENTARIO del equivocado, que solo lo mide el oi -contratos abiertos en monedas, que una suba "
        "de precio no infla por valuacion-. La atribucion es toda la hipotesis: durante un RETROCESO en "
        "tendencia alcista, si el oi crece hay contratos nuevos; el que ya esta largo y compra la caida "
        "no abre contratos nuevos en masa y el largo apalancado que entra con urgencia deja huella -el "
        "perpetuo va a prima y el funding sube-, asi que oi que crece en el retroceso MAS funding por "
        "debajo de su propio nivel normal dice que el que aparece vendiendo es el que cree que el techo "
        "ya se puso. Ese inventario queda constituido DENTRO del retroceso y todos sus stops arriba, "
        "apilados en el nivel que la caida dejo atras, que es adonde va el precio si la tendencia sigue. "
        "Cuando el cierre reclama ese nivel su perdida deja de ser opinion y es llamada de margen: "
        "recompra a mercado en una banda estrecha, y cada contrato cerrado sale del oi y no vuelve a "
        "vender nunca; flujo mecanico, concentrado y finito. Por eso el gatillo es el segundo "
        "movimiento: no se compra la caida, donde el corto todavia gana, se compra el cierre que "
        "recupera el nivel. No se arbitra porque el otro lado es vender un retroceso en tendencia "
        "alcista, que es comodo y lo que todos quieren hacer, y porque atribuir el signo del oi nuevo no "
        "es leer un nivel: de las 14 hipotesis con oi, once lo usaron como delta contra percentil sin "
        "atribuir signo. No es F007 (trampa de LARGOS, 4h, todo regimen), no es F063 (el que salio y "
        "volveria a comprar, compra voluntaria, p_nulo 0,75) y no es la ruptura tras retroceso mecanica "
        "(bruto ~ 0 R, n=10.231): ese patron es el gatillo, no la ventaja."
    ),
    "regla": (
        "En 1h (COMPRAS, solo largos). (a) Fase propia: cierre por encima de su media de 240 barras "
        "(10 dias). (b) Inventario corto nuevo: el oi crecio en las ultimas r_dip barras y ese cambio "
        "esta en o por encima de su cuantil q_oi de 720 barras, con el funding medio de esas r_dip "
        "barras en o por debajo de su cuantil q_fd de 720 barras (contratos nuevos sin prima: no los "
        "abre un largo que paga de mas). (c) Gatillo tras cierre: hubo un retroceso de al menos p_ret "
        "ATR por debajo del maximo de n_imp barras y el cierre lo RECUPERA (c > ese maximo), con vela "
        "alcista y tbuy/vol >= 0,55. Entrada en la apertura siguiente. Calidad Q por senal (el oi "
        "CAYO en la barra del gatillo: la recompra ya arranco; tbuy/vol >= 0,60; cuerpo >= 0,8 ATR; "
        "volumen >= 1,2 veces su mediana de 10 dias): con 3-4 de 4, colchon 1,0 ATR; con 2, 1,5 ATR; "
        "con 1 o menos no se entra. Stop: AEL = minimo del retroceso, pivote ya confirmado (al menos 3 "
        "barras antes del gatillo) menos el colchon. Rechazo si 1R sale de [0,6%, 6,0%]. TP = el nivel "
        "recuperado mas la profundidad del retroceso (movimiento medido), acotado a [1,3R, 3,0R]; "
        "vigencia max_b barras como interruptor; una variante con trailing."
    ),
    "prediccion": (
        "n entre 150 y 400 en entrenamiento ALCISTA sumando las 8 monedas. La cuenta, que es el riesgo "
        "principal: hay 616 dias alcistas pero el oi y el funding empiezan en 2020-09 para BTC y en "
        "2021-12 para las otras siete, y el alcista de 2021 queda sin datos para las altcoins, asi que "
        "quedan ~1900 dias-moneda utiles (~45.000 barras); el gatillo pide ~0,45% de las barras. Por eso "
        "hay dos condiciones y no cinco (F046 n=20, F050 25, F056 3, F060 33, F057 93 murieron por C1) y "
        "las ventanas son cortas a proposito. E > +0,45% neto por operacion, PF >= 1,25, aciertos 44-50% "
        "con payoff ~1,7 R (R tipico 1,0-2,5%, donde el 0,12% pesa 5-12% de R), SR/op >= 0,20, y lo que "
        "de verdad importa en esta seccion: exceso sobre entradas al azar de igual lado y duracion > 0 "
        "con p < 0,05 y en >= 6 de 8 monedas, que es donde murieron las cinco anteriores. Gradiente del "
        "mecanismo: la variante con q_oi = 0,70 (mas inventario nuevo) tiene que dar MAS exceso que la "
        "juzgada con 0,50. Racha perdedora esperada ~ ln(300)/ln(1/0,53) ~ 9, y hasta ~16 porque las 8 "
        "monedas retroceden el mismo dia."
    ),
    "refuta_si": (
        "La mata que quitar la condicion (b) deje el mismo resultado: ahi no hay inventario corto, hay "
        "una ruptura tras retroceso, ya medida en bruto ~ 0 R con n=10.231. La mata que el exceso no "
        "dependa de q_oi (si 0,70 rinde igual o menos que 0,50, el crecimiento del oi no mide "
        "inventario) ni de q_fd (si da lo mismo con funding alto, la atribucion del signo es falsa y los "
        "contratos nuevos podian ser largos). La mata que el exceso sobre el nulo siga negativo como en "
        "las cinco COMPRAS anteriores: querria decir que en regimen alcista ni el inventario del "
        "equivocado agrega algo sobre comprar cualquier retroceso, y entonces la seccion no se gana con "
        "cohortes. La mata que la mayoria de las salidas sean por SL con el colchon de 1,5 ATR: el "
        "minimo del retroceso no seria el ancla. Y racha perdedora muy por encima de 16 con R medio "
        "negativo."
    ),
    "tf": "1h",
    "calentamiento": 950,
    "variantes": [
        {"n_imp": 24, "p_ret": 1.0, "q_oi": 0.50, "q_fd": 0.60, "r_dip": 12, "max_b": 120, "k_tr": 0.0},
        {"n_imp": 24, "p_ret": 1.0, "q_oi": 0.70, "q_fd": 0.60, "r_dip": 12, "max_b": 120, "k_tr": 0.0},
        {"n_imp": 48, "p_ret": 1.5, "q_oi": 0.50, "q_fd": 0.60, "r_dip": 24, "max_b": 120, "k_tr": 0.0},
        {"n_imp": 24, "p_ret": 1.0, "q_oi": 0.50, "q_fd": 0.60, "r_dip": 12, "max_b": 72, "k_tr": 1.5},
    ],
}

VENT_FASE = 240     # 10 días: la fase propia de la moneda, encima del régimen de la sección
VENT_PCT = 720      # 30 días: la escala PROPIA del oi y del funding de esta moneda
VENT_VOL = 240      # 10 días: el volumen normal, para la Q
K_CONF = 3          # barras que confirman el pivote: el mínimo del retroceso existe recién en j+3
EXT = 1.0           # movimiento medido: la recompra sobrepasa el nivel la profundidad del retroceso
MIN_1R = 0.006      # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060      # más que esto no es un retroceso operable
TP_MIN = 1.3
TP_MAX = 3.0


def senales(df, n_imp=24, p_ret=1.0, q_oi=0.50, q_fd=0.60, r_dip=12, max_b=120, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # (a) la fase propia sigue al alza; el régimen alcista de BTC lo aplica la sección
    fase = c > c.rolling(VENT_FASE).mean()

    # el nivel que la caída dejó atrás y donde quedaron los stops del que vendió el retroceso
    nivel = h.rolling(n_imp).max().shift(1)
    piso = l.rolling(r_dip).min()
    hubo_dip = ((nivel - piso) / a) >= p_ret

    # (b) contratos NUEVOS abiertos durante el retroceso y sin prima: el que entró, entró vendiendo
    d_oi = df["oi"] / df["oi"].shift(r_dip) - 1.0
    carga = d_oi.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q_oi).shift(1)
    nuevo = (d_oi > 0) & (d_oi >= carga)        # NaN -> False: sin dato de oi no hay señal

    renta = df["funding"].rolling(r_dip, min_periods=r_dip // 2).mean()
    tope = renta.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q_fd).shift(1)
    sin_prima = renta <= tope

    # (c) el SEGUNDO movimiento: el cierre que RECUPERA el nivel, que es donde empieza la recompra
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    reclamo = (c > nivel) & (c > o) & (ratio_tb >= 0.55)

    cond = fase & hubo_dip & nuevo & sin_prima & reclamo
    primera = cond & ~cond.shift(1, fill_value=False)   # solo la primera de la secuencia

    rel_vol = vol / vol.rolling(VENT_VOL, min_periods=VENT_VOL // 2).median()
    cuerpo = (c - o) / a

    cv, lv, av = c.to_numpy(float), l.to_numpy(float), a.to_numpy(float)
    nvv, oiv = nivel.to_numpy(float), df["oi"].to_numpy(float)
    cuv, rvv, tbv = cuerpo.to_numpy(float), rel_vol.to_numpy(float), ratio_tb.to_numpy(float)
    out = []

    for i in np.flatnonzero(primera.to_numpy()):
        i = int(i)
        if i == 0:
            continue
        ci, ai, niv = cv[i], av[i], nvv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(niv) and ci > 0 and ai > 0):
            continue

        # el AEL tiene que ser un pivote YA confirmado: el mínimo no puede ser de las últimas 3 barras
        j0 = max(0, i - r_dip + 1)
        vent = lv[j0:i + 1]
        if not np.isfinite(vent).all():
            continue
        j = j0 + int(np.argmin(vent))
        if i - j < K_CONF:
            continue

        q = 0
        q += 1 if oiv[i] < oiv[i - 1] else 0        # ya se cierran contratos: la recompra arrancó
        q += 1 if tbv[i] >= 0.60 else 0             # agresión compradora pagando el spread
        q += 1 if cuv[i] >= 0.8 else 0              # desplazamiento del gatillo
        q += 1 if rvv[i] >= 1.2 else 0              # volumen relativo
        if q <= 1:
            continue            # sin movimiento líquido no hay AEL, y sin AEL no se entra
        colchon = 1.0 if q >= 3 else 1.5

        sl = lv[j] - colchon * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:        # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue

        objetivo = niv + EXT * (niv - lv[j])        # movimiento medido sobre el nivel recuperado
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, (objetivo - ci) / ci))
        out.append(Senal(i, 1, sl=float(sl), tp=float(ci * (1.0 + dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F066"))
    return out
