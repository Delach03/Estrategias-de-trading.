# -*- coding: utf-8 -*-
"""F070 — Cuánta venta costó el retroceso: esfuerzo contra resultado ENTRE DOS PIERNAS (1h, COMPRAS).

LA CANTIDAD NUEVA: UN COCIENTE DE FLUJOS ENTRE EL IMPULSO Y SU RETROCESO

Las 26 hipótesis que usaron `tbuy` midieron siempre un flujo contra su propia mediana móvil: "hubo
mucha agresión compradora para lo normal de esta moneda". Eso contesta cuánto flujo hubo, nunca cuánto
flujo COSTÓ el movimiento. Acá se identifican dos piernas consecutivas con barras cerradas —el
impulso, del mínimo al máximo de las últimas L barras, y el retroceso, del máximo hasta ahora— y se
calcula una sola cosa:

    oferta = (venta taker por barra del retroceso) / (venta taker por barra del impulso)

Es esfuerzo contra resultado, pero del retroceso y no del impulso, y comparado con la pierna de al
lado en vez de con una mediana de 10 días. Un retroceso que devuelve la mitad de un impulso con el 40%
de la tasa de venta que el impulso tuvo que absorber no es un retroceso: es la retirada del bid. El
precio no bajó porque llegara oferta; bajó porque dejó de haber demanda, y eso se ve en que no hubo
casi venta taker que lo empujara.

QUIÉN PIERDE, EN UNA SECCIÓN QUE ESTÁ 1 DE 6

El diagnóstico de COMPRAS es estructural y está escrito: en régimen alcista comprar al azar ya gana
por la subida, así que una compra agrega valor solo si identifica a alguien OBLIGADO a comprar. Acá
hay dos, y los dos están del mismo lado:

1. **El creador de mercado con inventario corto.** Durante el impulso cotizó las dos puntas y le
   compraron: quedó corto de inventario a precios del tramo. Su trabajo es cerrar plano, y la única
   forma es recomprar. El retroceso seco le dice que no va a poder hacerlo barato, porque nadie está
   vendiendo: la oferta que necesita no existe a esos precios.
2. **El que vendió el retroceso.** Vendió en el vacío, con poca compañía — la propia medición lo
   prueba: la tasa de venta del retroceso es una fracción de la del impulso. Está corto contra un
   libro sin oferta y arriba de él solo hay ofertas más caras.

El gatillo es el SEGUNDO movimiento y no el primero (Manual, paso 4): no se compra el retroceso
mientras cae, se compra la hora que CIERRA por encima del máximo de la hora anterior, o sea cuando el
bid volvió y lo demostró pagando. Y se exige que esa hora caiga entre las 08 y las 21 UTC: un reclamo
a las 03:00 UTC no es el bid que vuelve, es el libro fino moviéndose solo. Esa es la segunda
condición y es de la familia del tiempo, no una segunda medida del mismo flujo.

POR QUÉ NO SE ARBITRA: el cociente exige separar las dos piernas y pesar el flujo vendedor de cada
una por barra; el que mira el volumen del retroceso contra su media móvil ve "volumen bajo", que es la
lectura que se confunde con "no pasa nada" y que está en todos los manuales como motivo para no hacer
nada. Y ponerse del otro lado —vender el reclamo— es vender arriba de un creador de mercado que tiene
que recomprar.

LO QUE NO ES

- NO es "ruptura con cuerpo tras retroceso", el setup mecanizado del operador que dio bruto ~0 R con
  n=10.231. Ese entra por la FORMA de la vela del reclamo. Lo que acá decide es el cociente de flujo
  vendedor entre las dos piernas, que ese setup no mide: sin el cociente, la mitad de los retrocesos
  que se compran son retrocesos CON oferta de verdad, y esos son los que lo dejaron en cero.
- NO es S1 Donchian ni compresión → ruptura: no se compra un máximo de n barras ni se pide quietud.
- NO es F045_rastro ni F006_pacing (la huella del ejecutor algorítmico): ahí el flujo sostenido ERA la
  señal; acá la señal es la AUSENCIA de flujo en la pierna de vuelta.

RIESGO DECLARADO: el retroceso seco también es lo que precede a una distribución tranquila, donde el
precio cae sin oferta visible porque el que reparte usa límites. Si eso domina, el acierto no llega al
48% y la hipótesis muere; el stop estructural bajo el mínimo del retroceso es lo que acota el costo de
esa confusión.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F070_vacio_oferta",
    "seccion": "COMPRAS",
    "mecanismo": (
        "Cantidad nueva: un cociente de flujos ENTRE DOS PIERNAS. Se identifican con barras cerradas el "
        "impulso (del mínimo al máximo de las últimas L barras) y su retroceso (del máximo hasta ahora) "
        "y se calcula oferta = venta taker por barra del retroceso / venta taker por barra del impulso. "
        "Las 26 hipótesis con tbuy midieron siempre un flujo contra su propia mediana móvil, que "
        "contesta cuánto flujo hubo y nunca cuánto flujo COSTÓ el movimiento. Un retroceso que devuelve "
        "media pierna con el 40% de la tasa de venta que el impulso tuvo que absorber no es un "
        "retroceso: es la retirada del bid. El precio no bajó porque llegara oferta, bajó porque dejó "
        "de haber demanda. Quién está obligado a comprar (COMPRAS está 1 de 6 porque en alcista "
        "comprar al azar ya gana por la subida y hay que identificar a alguien forzado): (1) el creador "
        "de mercado que durante el impulso cotizó las dos puntas y quedó corto de inventario a precios "
        "del tramo, tiene que cerrar plano y el retroceso seco le dice que no hay oferta para "
        "recomprar; (2) el que vendió el retroceso en el vacío, con poca compañía —la propia medición "
        "lo prueba— y con ofertas más caras arriba. Gatillo en el SEGUNDO movimiento: no se compra el "
        "retroceso cayendo, se compra la hora que cierra sobre el máximo de la hora previa, o sea "
        "cuando el bid volvió y lo demostró pagando, y solo entre las 08 y las 21 UTC (un reclamo a las "
        "03:00 es el libro fino moviéndose solo). No se arbitra porque el que mira el volumen del "
        "retroceso contra su media móvil lee volumen bajo, que es el motivo clásico para no hacer nada, "
        "y porque vender el reclamo es vender arriba de un creador de mercado que tiene que recomprar. "
        "No es la ruptura con cuerpo tras retroceso del operador (bruto ~0 R, n=10.231): esa entra por "
        "la FORMA de la vela y no mide el cociente, así que compra también los retrocesos que SÍ "
        "traían oferta. No es F045/F006, donde el flujo sostenido era la señal: acá la señal es su "
        "ausencia en la pierna de vuelta."
    ),
    "regla": (
        "En 1h (COMPRAS, solo largos). Candidata: barra que cierra por encima del máximo de la barra "
        "previa, con hora de apertura entre 08 y 21 UTC. Sobre las últimas L barras cerradas se ubican "
        "el máximo (jmax, al menos 2 barras atrás) y el mínimo previo a él (jmin, al menos 2 barras "
        "antes de jmax). (a) Impulso líquido: jmax-jmin >= m_imp ATR y volumen medio del impulso >= su "
        "mediana de 20 (sin movimiento líquido no hay AEL ni entrada). Retroceso: devuelve entre 25% y "
        "80% del impulso y el cierre sigue por debajo del máximo. Vacío de oferta: oferta = tasa de "
        "venta taker por barra del retroceso / la del impulso <= u_seco. (b) Reclamo en horario de "
        "mesa (familia del tiempo, ya en la candidata). -> largo en la apertura siguiente. Calidad Q "
        "por señal: oferta <= 0,6 u_seco, tbuy/vol >= 0,58 en el reclamo (el bid pagó), volumen del "
        "reclamo >= su mediana de 20 y retroceso <= 55% (quedaron manos firmes). Con 3-4 de 4, colchón "
        "1,0 ATR; con 2, 1,5 ATR; con menos no se entra. Stop: AEL = mínimo del retroceso (barras "
        "cerradas) - colchón. Rechazo si 1R sale de [0,8%, 4,5%]. TP = el máximo del impulso, acotado a "
        "[1,0R, 2,2R]; vigencia max_b barras (si en un día el vacío no se resolvió, la tesis era falsa); "
        "una entrada por impulso; una variante con trailing."
    ),
    "prediccion": (
        "n entre 200 y 500 en entrenamiento ALCISTA sumando las 8 monedas (~0,06 señales por moneda y "
        "día alcista: 616 días alcistas x 8 monedas y el evento pide impulso + retroceso seco + "
        "reclamo, así que supera con margen el mínimo de 150 que pidió el operador, y no usa derivados, "
        "así que tiene los 4 años completos; en walk-forward hay 285 días alcistas x 8 monedas, ~140 "
        "operaciones, suficiente para C1). ~25 operaciones por moneda y año. E > +0,35% neto por "
        "operación, PF >= 1,25, aciertos 48-53% con payoff ~1,5 R (R típico 1,2-2,5%, donde el 0,12% "
        "pesa 5-10% de R), SR/op >= 0,20. Exigencia sobre el ingrediente: el exceso sobre el nulo tiene "
        "que CRECER al bajar u_seco (0,45 mejor que 0,65); si no, lo que se cobra es comprar el "
        "retroceso en una tendencia y eso ya lo hace el nulo. Racha perdedora esperada ~ "
        "ln(300)/ln(1/0,52) ~ 9, y hasta ~16 porque las 8 monedas retroceden juntas."
    ),
    "refuta_si": (
        "La mata que el exceso no dependa de u_seco: ahí el cociente entre piernas no aporta nada y es "
        "la ruptura tras retroceso que ya dio ~0 R con n=10.231. La mata que dé lo mismo medir la tasa "
        "de venta del retroceso contra su mediana móvil que contra la del impulso (sería volumen bajo, "
        "no vacío de oferta). La mata que el exceso sobre entradas al azar del mismo lado y régimen "
        "sea <= 0 pese a una E positiva: en alcista la E positiva la da la subida, y eso es el muro "
        "donde murieron F046, F050, F055, F057, F060, F063 y F066. La mata que el reclamo fuera de "
        "horario de mesa rinda lo mismo. Y racha perdedora muy por encima de 16 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 300,
    "variantes": [
        {"L": 12, "m_imp": 2.0, "u_seco": 0.65, "max_b": 24, "k_tr": 0.0},
        {"L": 18, "m_imp": 2.0, "u_seco": 0.65, "max_b": 24, "k_tr": 0.0},
        {"L": 12, "m_imp": 2.5, "u_seco": 0.45, "max_b": 24, "k_tr": 0.0},
        {"L": 12, "m_imp": 2.0, "u_seco": 0.65, "max_b": 36, "k_tr": 1.2},
    ],
}

H_INI = 8           # horario de mesa: el reclamo tiene que ser el bid que vuelve, no el libro fino
H_FIN = 21
VENT_VOL = 20       # el volumen normal de la moneda, para exigir impulso líquido y reclamo con gente
RET_MIN = 0.25      # menos devuelto que esto no es un retroceso
RET_MAX = 0.80      # más que esto invalida el impulso: la pierna quedó deshecha
MIN_1R = 0.008      # al 0,8% de riesgo el 0,12% ya pesa 15% de R: el piso del método
MAX_1R = 0.045
TP_MIN = 1.0
TP_MAX = 2.2
Q_SECO = 0.6        # vacío de oferta extremo, para la calidad Q


def senales(df, L=12, m_imp=2.0, u_seco=0.65, max_b=24, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    hora = (df["t"] // 3600000) % 24
    # el reclamo: la hora que cierra por encima del máximo de la anterior, en horario de mesa
    reclamo = (c > h.shift(1)) & (hora >= H_INI) & (hora <= H_FIN)

    vend = (vol - tbuy).clip(lower=0.0)          # venta taker: la que empuja el precio hacia abajo
    vmed = vol.rolling(VENT_VOL).median().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    hv, lv, cv, av = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float), a.to_numpy(float)
    vdv, vlv, vmv = vend.to_numpy(float), vol.to_numpy(float), vmed.to_numpy(float)
    tbv = ratio_tb.to_numpy(float)
    ultimo_jmax = -1
    out = []

    for i in np.flatnonzero(reclamo.to_numpy()):
        i = int(i)
        if i < L:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue

        # las dos piernas, con barras ya cerradas: impulso jmin->jmax y retroceso jmax->i
        ini = i - L + 1
        jmax = ini + int(np.argmax(hv[ini:i + 1]))
        if jmax > i - 2:
            continue                             # todavía no hay retroceso que medir
        if jmax == ultimo_jmax:
            continue                             # una sola entrada por impulso
        jmin = ini + int(np.argmin(lv[ini:jmax + 1]))
        if jmax - jmin < 2:
            continue
        imp = hv[jmax] - lv[jmin]
        if not (imp >= m_imp * ai):
            continue                             # sin desplazamiento no hay movimiento líquido

        rl = lv[jmax + 1:i + 1].min()            # el mínimo del retroceso: el AEL del método
        frac = (hv[jmax] - rl) / imp
        if not (RET_MIN <= frac <= RET_MAX) or ci >= hv[jmax]:
            continue                             # ya recuperó todo: no queda recorrido que pague

        if not (np.isfinite(vmv[jmax]) and vlv[jmin + 1:jmax + 1].mean() >= vmv[jmax]):
            continue                             # el impulso tiene que haber sido líquido

        tasa_imp = vdv[jmin + 1:jmax + 1].sum() / (jmax - jmin)
        tasa_ret = vdv[jmax + 1:i + 1].sum() / (i - jmax)
        if not (tasa_imp > 0):
            continue
        oferta = tasa_ret / tasa_imp             # cuánta venta costó devolver la pierna
        if not (oferta <= u_seco):
            continue

        q = 0
        q += 1 if oferta <= Q_SECO * u_seco else 0                            # vacío extremo
        q += 1 if tbv[i] >= 0.58 else 0                                       # el bid volvió pagando
        q += 1 if (np.isfinite(vmv[i]) and vlv[i] >= vmv[i]) else 0           # con gente, no solo
        q += 1 if frac <= 0.55 else 0                                         # quedaron manos firmes
        if q <= 1:
            continue
        colchon = 1.0 if q >= 3 else 1.5

        sl = rl - colchon * ai                   # el motor para por toque: el stop va más allá
        if not np.isfinite(sl):
            continue
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:                         # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R or d1r <= 0:
            continue

        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, (hv[jmax] - ci) / ci))
        out.append(Senal(i, 1, sl=float(sl), tp=float(ci * (1.0 + dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F070"))
        ultimo_jmax = jmax
    return out
