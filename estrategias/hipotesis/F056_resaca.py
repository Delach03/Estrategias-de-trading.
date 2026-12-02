# -*- coding: utf-8 -*-
"""F056 — La caída que ocurrió donde no había libro y encima fue de contratos que se CERRARON.

(1h, COMPRAS, solo largos. Tres condiciones, una por familia: reloj + apalancamiento + precio.)

DE DÓNDE SALE

La familia del reloj es la única que le gana al nulo con consistencia en este laboratorio
(calendario/hora: 12 hipótesis, 11 le ganaron, exceso mediano +1,005%). Su mejor cara en 1h es
F041_turno_apertura (n=779, E=+0,641%, SR/op +0,076, 7/8 monedas, falla SOLO C3). Y su tesis es
mean-reversion de ventana: el precio hecho entre 00:00 y 08:00 UTC —sin CME, sin mesas de EE.UU.,
sin cobertura de ETF, con el libro a una fracción de su profundidad— predice CONTRA, porque no lo
hizo un consenso sino el que podía empujar un libro vacío.

Lo que al reloj le falta para pasar C3 no es más calibración: es saber QUIÉN movió el precio esa
noche. El reloj dice DÓNDE pasó el movimiento; no dice si del otro lado quedó alguien obligado.

LA PIEZA QUE AGREGA ESTA HIPÓTESIS (y por qué el mecanismo la pedía de antemano)

El interés abierto da una lectura sin ambigüedad en una caída: `oi` que BAJA son contratos que se
CIERRAN (largos que salen o a los que liquidan) y `oi` que SUBE son contratos NUEVOS (una cohorte
corta que se está armando con una tesis). Son dos caídas distintas con el mismo gráfico:

- Caída nocturna con `oi` cayendo = oferta FORZADA. Es inventario que se vacía: stops encadenados y
  margin calls en el libro más fino del día. Esa oferta se agota sola, y cuando se agota no queda
  nadie arriba esperando para vender, porque los que estaban arriba ya fueron ejecutados.
- Caída nocturna con `oi` subiendo = alguien se posicionó corto a propósito. Esa cohorte tiene
  convicción, margen fresco y va a defender su entrada vendiendo cada rebote. Comprarle enfrente es
  pagarle el spread a alguien que recién empieza.

QUIÉN PIERDE: el largo apalancado al que lo sacaron entre las 00:00 y las 08:00 UTC y el vendedor de
momento que leyó esa caída como cambio de tendencia. El primero no eligió el precio al que vendió
—lo eligió su margen y un libro a un tercio de profundidad—; el segundo persiguió un movimiento que
no tenía detrás flujo nuevo. A las 08:00 abre el libro europeo y a las 13:00-14:00 llega el efectivo
de EE.UU.: el bid que faltaba vuelve, y vuelve sobre un tramo sin oferta pendiente.

POR QUÉ NO SE ARBITRA: para cobrarlo hay que comprar de madrugada en el libro más fino del día,
mientras la cascada puede seguir, con la tendencia mayor como única red. El que hace carry o basis
no toca esto: necesita delta cero. El creador de mercado no repone inventario a esa hora
—justamente por eso el precio se movió—. Queda sin dueño el riesgo direccional de la hora mala, que
es lo que esta hipótesis cobra. Y se cobra sobre el retroceso de una tendencia mayor viva: comprar
la caída de madrugada en una tendencia que ya se rompió es comprar una cascada, no un retroceso, y
la condición de estructura de 10 días lo excluye.

EL GATILLO ES EL SEGUNDO MOVIMIENTO, NO EL PRIMERO

No se compra la caída: se compra la RECUPERACIÓN. Se decide en la barra que cierra a las 08:00 (la
ventana fina ya está completa y cerrada) y después se espera, dentro de la sesión profunda, el primer
cierre de 1h que recupere los tres máximos previos con cuerpo comprador. Si antes de eso el precio
hace un mínimo nuevo por debajo del mínimo de la noche, la tesis estaba mal y el episodio se
descarta sin operar: la oferta forzada no se había agotado.

STOP Y SALIDA: el AEL es el mínimo del episodio entero (noche + sesión), todo en barras cerradas.
El colchón lo elige cada señal por su calidad Q —desplazamiento en ATR, volumen contra su mediana de
20, dónde cerró la vela y `tbuy/vol`—: con Q limpia 1,0 ATR; con cierre flojo, agresión tibia o
expansión, 1,5 ATR; sin movimiento líquido (poco rango o poco volumen) no hay ancla y no se entra, y
si hay mucho volumen para poco rango tampoco (lo están absorbiendo). Objetivo estructural en el
máximo de las 48 h previas a la noche —el nivel desde el que la tendencia fue barrida— acotado a
[1,5R, 4,0R]. La variante que se juzga va sin trailing: en esta familia, lo que paga es dejar correr
(F041 aguantó ~86 h) y lo que destruye es el ratchet (F049: TRAIL n=160 E=-1,572%).
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F056_resaca",
    "seccion": "COMPRAS",
    "deriva_de": "F041_turno_apertura",
    "mecanismo": (
        "La familia del reloj es la única que le gana al nulo con consistencia acá (11 de 12, exceso "
        "mediano +1,005%) y su mejor cara en 1h es F041 (n=779 E=+0,641% SR/op +0,076 7/8, falla solo "
        "C3): el precio hecho entre 00:00 y 08:00 UTC, sin CME ni mesas de EE.UU. ni cobertura de "
        "ETF y con el libro a una fracción de su profundidad, predice CONTRA porque no lo hizo un "
        "consenso. Lo que al reloj le falta no es calibración: el reloj dice DÓNDE pasó el "
        "movimiento, no si del otro lado quedó alguien obligado. El interés abierto lo dice sin "
        "ambigüedad en una caída: oi que BAJA son contratos que se CIERRAN (largos que salen o a los "
        "que liquidan) y oi que SUBE es una cohorte corta NUEVA, con margen fresco, que va a vender "
        "cada rebote. Son dos caídas con el mismo gráfico y contraparte opuesta. La primera es "
        "oferta FORZADA: inventario que se vacía por stops y margin calls en el libro más fino del "
        "día, que se agota sola y no deja a nadie arriba esperando para vender, porque a los de "
        "arriba ya los ejecutaron. Pierden el largo apalancado al que sacaron de madrugada (no "
        "eligió su precio: lo eligió su margen) y el vendedor de momento que leyó la caída como "
        "cambio de tendencia. A las 08:00 abre el libro europeo y a las 13:00-14:00 llega el "
        "efectivo de EE.UU.: el bid vuelve sobre un tramo sin oferta pendiente. No se arbitra porque "
        "exige comprar en el libro más fino del día mientras la cascada puede seguir: el carry y el "
        "basis necesitan delta cero y el creador de mercado no repone inventario a esa hora, que es "
        "justamente por qué el precio se movió."
    ),
    "regla": (
        "En 1h (COMPRAS, solo largos). (c) En la barra que cierra a las 08:00 UTC, la ventana fina "
        "completa (00:00-08:00) cayó >= k_noche x ATR y su mínimo no perforó el mínimo de los 10 "
        "días previos a la noche (es un retroceso, no una ruptura). (b) oi cayó en esa misma ventana "
        "y la caída está en la cola baja de los cambios de oi de 20 días de esa moneda (z <= -z_oi): "
        "contratos que se cierran, no cohorte corta nueva. (a) Dentro de las q_ses horas siguientes "
        "(la sesión profunda), el primer cierre que supera los 3 máximos previos con cuerpo "
        "comprador, siempre que el mínimo de la noche haya aguantado; si antes hay mínimo nuevo, el "
        "episodio se descarta sin operar. Largo en la apertura siguiente. Stop: mínimo del episodio "
        "(AEL, barras cerradas) menos 1,0 ATR con Q limpia o 1,5 ATR con cierre flojo, agresión "
        "tibia o expansión; sin movimiento líquido o con absorción en contra, no se entra. Rechazo "
        "si 1R sale de [0,6%, 6,0%]. TP en el máximo de las 48 h previas a la noche, acotado a "
        "[1,5R, 4,0R]; vigencia max_b como interruptor."
    ),
    "prediccion": (
        "Una decisión por moneda y día; con el filtro de caída, el de oi y el de estructura califican "
        "~10% de las noches y el gatillo dispara en ~la mitad: n entre 150 y 350 en entrenamiento "
        "ALCISTA sumando las 8 monedas (~12 operaciones por moneda y año; oi recorta el entrenamiento "
        "a ~3,3 años en BTC y ~2 en las otras 7) y entre 70 y 160 en walk-forward (285 días "
        "alcistas). E > +0,55% neto por operación, PF >= 1,30, acierto 44-50% con payoff ~1,9 R "
        "(R típico 1,2-2,5%, donde el 0,12% pesa 5-10% de R), SR/op >= 0,22 en entrenamiento y "
        "exceso sobre compras al azar del mismo régimen en >= 6 de 8 monedas. Reparto de salidas: SL "
        "por debajo del 35%, y la plata en TP y TIEMPO. Racha perdedora esperada ~ ln(250)/ln(1/0,53) "
        "~ 9, y hasta ~17 porque las 8 monedas comparten la misma noche y el mismo libro fino."
    ),
    "refuta_si": (
        "La mata que E no dependa de z_oi: si exigir la cola baja de los cambios de oi rinde lo mismo "
        "que no exigir nada, la distinción entre oferta forzada y cohorte corta nueva no existe en "
        "este dato y lo que se cobra es la reversión de ventana que F041 ya cobra. La mata que la "
        "caída con oi cayendo sea ambigua de otra manera: oi también baja si los cortos toman "
        "ganancia contra la caída, y en ese caso la cohorte liquidada que supongo no estaba ahí. La "
        "mata que el gatileo de recuperación no mejore a entrar directo a las 09:00 (ahí la ventaja "
        "es el reloj solo, ya medido). La mata que el SL se coma más del 40% de las salidas con el "
        "colchón de Q: querría decir que el mínimo de la noche no es ancla porque la cascada seguía. "
        "Y racha perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 700,
    "variantes": [
        {"k_noche": 2.5, "z_oi": 0.5, "q_ses": 8, "max_b": 96, "k_tr": 0.0},
        {"k_noche": 3.5, "z_oi": 0.5, "q_ses": 8, "max_b": 96, "k_tr": 0.0},
        {"k_noche": 2.5, "z_oi": 0.5, "q_ses": 5, "max_b": 72, "k_tr": 0.0},
        {"k_noche": 2.5, "z_oi": 0.8, "q_ses": 8, "max_b": 96, "k_tr": 2.0},
    ],
}

H_FIN = 7           # la barra que ABRE a las 07:00 cierra a las 08:00: la ventana fina ya está completa
N_NOCHE = 8         # 00:00-08:00 UTC: sin CME, sin mesas de EE.UU., libro a una fracción
VENT_OI = 480       # 20 días: el cambio NORMAL de oi en esta moneda, nunca un umbral absoluto
VENT_FASE = 240     # 10 días: la estructura que el retroceso no tiene derecho a romper
VENT_VOL = 20       # la mediana de volumen contra la que se mide la calidad de la señal
VENT_TP = 48        # el máximo desde el que la tendencia fue barrida durante la noche
TOL_MIN = 0.25      # tolerancia de mecha al mínimo de la noche, en ATR
MIN_1R = 0.006      # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060      # más que esto no es un retroceso con ancla
TP_MIN = 1.5
TP_MAX = 4.0


def senales(df, k_noche=2.5, z_oi=0.5, q_ses=8, max_b=96, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    hora = pd.to_datetime(df["t"], unit="ms", utc=True).dt.hour

    # (c) el daño de la ventana fina, medido en ATR de la propia moneda
    atr_pct = a / c
    caida = (c / c.shift(N_NOCHE) - 1.0) <= -k_noche * atr_pct

    # (b) ¿contratos que se CIERRAN (oferta forzada) o cohorte corta NUEVA?
    doi = df["oi"] / df["oi"].shift(N_NOCHE) - 1.0
    mu = doi.rolling(VENT_OI, min_periods=VENT_OI // 2).mean().shift(1)
    sd = doi.rolling(VENT_OI, min_periods=VENT_OI // 2).std().shift(1)
    vacia = (doi < 0) & (((doi - mu) / sd) <= -z_oi)

    # es un retroceso de la tendencia, no su ruptura: el mínimo de 10 días sigue en pie
    piso10 = l.rolling(VENT_FASE, min_periods=VENT_FASE // 2).min().shift(N_NOCHE)
    sostiene = l.rolling(N_NOCHE).min() > piso10

    noche = ((hora == H_FIN) & caida & vacia & sostiene).to_numpy()

    # (a) el segundo movimiento: el primer cierre que recupera los 3 máximos previos con cuerpo
    reclamo = ((c > h.rolling(3).max().shift(1)) & (c > o)).to_numpy()

    med_vol = vol.rolling(VENT_VOL).median().shift(1)
    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, volv, tbv = a.to_numpy(float), vol.to_numpy(float), tbuy.to_numpy(float)
    mvv, hr = med_vol.to_numpy(float), hora.to_numpy()

    ultimo_j1 = -1
    out = []
    for i in np.flatnonzero(reclamo):
        i = int(i)
        d = int(hr[i]) - H_FIN              # horas transcurridas desde el cierre de la ventana fina
        if d < 1 or d > q_ses:
            continue                        # fuera de la sesión profunda que sigue a la noche
        j1 = i - d                          # la barra que cerró a las 08:00
        j0 = j1 - (N_NOCHE - 1)             # la primera barra de la noche
        if j0 < 1 or int(hr[j1]) != H_FIN or not noche[j1] or j1 == ultimo_j1:
            continue

        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue
        nl = lv[j0:j1 + 1].min()            # el mínimo de la noche
        if lv[j1 + 1:i + 1].min() < nl - TOL_MIN * ai:
            continue                        # hizo mínimo nuevo: la oferta forzada no se había agotado

        # calidad Q de ESTA señal: sin movimiento líquido no hay ancla, y el colchón sale de acá
        rango = hv[i] - lv[i]
        desp = rango / ai
        volr = volv[i] / mvv[i] if (np.isfinite(mvv[i]) and mvv[i] > 0) else 0.0
        cierre = (ci - lv[i]) / rango if rango > 0 else 0.5
        agr = tbv[i] / volv[i] if volv[i] > 0 else 0.5
        if not (desp >= 0.6 and volr >= 0.9):
            continue                        # ni desplazamiento ni volumen: no dejó ancla confiable
        if agr < 0.45 or cierre < 0.40:
            continue                        # recuperación sin agresión compradora ni cierre arriba
        if volr >= 2.5 and desp <= 0.9:
            continue                        # mucho esfuerzo para poco resultado: absorción en contra
        colchon = 1.0 if (cierre >= 0.60 and agr >= 0.55 and desp <= 1.8) else 1.5

        ael = lv[j0:i + 1].min()            # el mínimo del episodio entero, todo cerrado
        sl = ael - colchon * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:                    # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue                        # sin ancla pagable: mejor no entrar que un stop arbitrario
        techo_prev = hv[max(0, j0 - VENT_TP):j0].max()
        objetivo = (techo_prev - ci) / ci if np.isfinite(techo_prev) else TP_MIN * d1r
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, objetivo))
        out.append(Senal(i, 1, sl=float(sl), tp=float(ci * (1.0 + dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F056"))
        ultimo_j1 = j1
    return out
