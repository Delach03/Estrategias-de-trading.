# -*- coding: utf-8 -*-
"""F077 — El punto de equilibrio de la cohorte apalancada viva: vender el rebote que lo toca y no lo
reclama (1h, VENTAS, solo cortos).

LA CANTIDAD NUEVA: EL PRECIO AL QUE SE ABRIERON LOS CONTRATOS QUE HOY ESTÁN VIVOS

Las 16 hipótesis con `oi` de este laboratorio lo usaron como FLUJO (delta contra un percentil) o como
NIVEL (stock, rotación contra el volumen). Ninguna lo usó para construir un PRECIO. Se puede, y con
una línea:

    ancla = Σ_{últimas N barras} max(0, Δoi_t) · pt_t  /  Σ max(0, Δoi_t)

donde `pt = (h + l + 2c)/4` aproxima el precio al que se negoció la barra. Cada barra en que el `oi`
SUBIÓ creó contratos nuevos, y los creó a los precios de esa barra; ponderar los precios por los
contratos nuevos da el precio medio de apertura de la cohorte apalancada que se cargó en las últimas
N horas. Es su punto de equilibrio: el precio al que, en conjunto, no gana ni pierde.

No es el VWAP. El VWAP pondera por volumen NEGOCIADO, que cuenta diez veces al intradiario que entró
y salió a la mañana y una vez al que abrió una posición y la sigue teniendo. `Δoi⁺` cuenta solo lo
que quedó ABIERTO: es la única ponderación de este laboratorio que pesa a la gente que todavía tiene
que decidir algo. F069 usó VWAP × (1 + alquiler) y es otra cosa: un precio de tránsito corregido por
el cupón, no el coste de un inventario.

EL MECANISMO: EL ESTANTE DE OFERTA ESTÁ EN EL PUNTO DE EQUILIBRIO, NO EN UN MÁXIMO

El efecto disposición (documentado en `_fuentes/Conductual Disposition Effect Odean Momentum
Lecture.txt`) dice dos cosas sobre el que está perdiendo: aguanta —no realiza la pérdida— y liquida
en cuanto vuelve a estar a la par. Las dos juntas hacen una predicción fuerte y comprobable:

1. Mientras el precio está DEBAJO del punto de equilibrio de la cohorte, no hay venta voluntaria:
   todos aguantan. Por eso el mercado bajista rebota.
2. El rebote termina EN el punto de equilibrio, porque ahí aparece de golpe toda la venta que estuvo
   aguantando un día entero. Es un estante de oferta cuya altura no depende del dibujo del gráfico
   sino de dónde se abrieron los contratos.

Lo que esta hipótesis opera es el FALLO de ese rebote: la barra que TOCA el estante y cierra otra vez
debajo. No el primer quiebre del nivel (que es el primer movimiento y no dice nada), sino el segundo:
la prueba de que la oferta del que quiere salir a la par es más grande que la demanda que llevó el
precio hasta ahí.

QUIÉN PIERDE, EXACTAMENTE

1. **El largo de la cohorte que no logró salir a la par.** Es el que define el nivel y el que, al no
   poder vender ahí, queda otra vez bajo el agua con un día más de alquiler pagado y el margen más
   cerca. Su siguiente salida no es a la par: es a mercado.
2. **El que compra el rebote mirando el gráfico.** Ve un mínimo que aguantó y un rebote con fuerza;
   no ve que el techo de ese rebote es el coste de inventario de la gente que tiene que vender. Paga
   el estante completo.

POR QUÉ NO SE ARBITRA: el nivel no está en ningún gráfico. No es un máximo, ni un mínimo, ni una
media, ni un Fibonacci: es un promedio ponderado por una serie (`oi`) que casi nadie cruza con el
precio barra por barra, y se MUEVE cada hora según dónde se abran los contratos nuevos. Ponerse del
otro lado exige comprar justo contra la oferta de una cohorte identificable y medible.

LAS DOS CONDICIONES, DE FAMILIAS DISTINTAS

- (a) precio: la cohorte estuvo bajo el agua la mayor parte de las últimas `p` horas y el rebote tocó
  el ancla y cerró debajo.
- (b) apalancamiento: la cohorte TODAVÍA ESTÁ. Si el `oi` ya cayó más de `u_sal` en esas `p` horas, la
  capitulación ya ocurrió y llegamos tarde — que es exactamente la lección de F060 y de la fuente de
  las cascadas (87,8% del flujo forzado en 30 minutos: en barras de 1 h no se persigue, se espera).

Nada más. La calidad Q elige el colchón del stop por señal, que es método y no una tercera tesis.

LO QUE NO ES

- NO es F047/F053 (reclamo de un techo de rango): ahí el nivel es un extremo de precio y la tesis es
  la ausencia de agresión compradora en el barrido. Acá el nivel es un coste de inventario que puede
  estar en cualquier parte del rango, incluso en el medio, y la tesis es de quién es la oferta.
- NO es F064/F051, que leen el SIGNO del `oi` durante el rebote para saber quién compra. Acá el `oi`
  no dice quién compra: dice A QUÉ PRECIO se abrió lo que hay que cerrar.
- NO es F049/F054, que identifican al largo que paga con `funding`. Acá no interviene `funding`: la
  presión no es el cupón, es el precio de entrada.
- NO es F069 (VWAP × alquiler): la ponderación es otra y la conclusión es otra.

RIESGO DE MUESTRA, DECLARADO Y GRANDE: usa `oi`, que arranca en 2021-12 en 7 de las 8 monedas, así
que el entrenamiento útil es ~2 años y no 4; y la sección VENTAS tiene 42 días bajistas en
walk-forward. Es la restricción más fuerte de esta hipótesis y está escrita en `prediccion`.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F077_coste_cohorte",
    "seccion": "VENTAS",
    "mecanismo": (
        "Cantidad nueva: un PRECIO construido con el interés abierto. Las 16 hipótesis con oi de acá "
        "lo usaron como flujo (delta contra percentil) o como nivel (stock, rotación contra volumen); "
        "ninguna lo usó para construir un precio. ancla = Σ max(0, Δoi_t)·pt_t / Σ max(0, Δoi_t) sobre "
        "las últimas N barras, con pt = (h+l+2c)/4: cada barra en que el oi subió creó contratos "
        "nuevos a los precios de esa barra, así que ponderar los precios por los contratos nuevos da "
        "el precio medio de apertura de la cohorte apalancada viva, o sea su punto de equilibrio. No "
        "es el VWAP: el VWAP pondera por volumen negociado y cuenta diez veces al intradiario que "
        "entró y salió, una vez al que abrió y sigue teniendo; Δoi+ cuenta solo lo que quedó ABIERTO, "
        "la única ponderación de este laboratorio que pesa a la gente que todavía tiene que decidir "
        "algo. No es F069 (VWAP × alquiler), que es un precio de tránsito corregido por el cupón y no "
        "un coste de inventario. El mecanismo es el efecto disposición (Odean 1998, en _fuentes/): el "
        "que pierde aguanta y liquida en cuanto vuelve a estar a la par. Las dos mitades predicen que "
        "mientras el precio está debajo del equilibrio no hay venta voluntaria —por eso el mercado "
        "bajista rebota— y que el rebote MUERE en el equilibrio, porque ahí aparece de golpe toda la "
        "venta que estuvo aguantando. Es un estante de oferta cuya altura no la dibuja el gráfico: la "
        "fija dónde se abrieron los contratos. Se opera el FALLO del rebote (toca el ancla y cierra "
        "debajo), que es el segundo movimiento y no el primer quiebre del nivel. Pierden (1) el largo "
        "de la cohorte que no logró salir a la par, que queda otra vez bajo el agua con un día más de "
        "alquiler y el margen más cerca, y cuya próxima salida ya no es a la par sino a mercado, y (2) "
        "el que compra el rebote mirando el gráfico, que ve un mínimo que aguantó y no ve que el techo "
        "del rebote es el coste de inventario de quien tiene que vender. No se arbitra porque el nivel "
        "no está en ningún gráfico (no es máximo, mínimo, media ni Fibonacci) y se mueve cada hora con "
        "los contratos nuevos. Segunda condición, de otra familia: la cohorte TODAVÍA está (si el oi "
        "ya cayó más de u_sal en p horas, la capitulación ocurrió y llegamos tarde: lección de F060 y "
        "de la fuente de cascadas, 87,8% del flujo forzado en 30 minutos). No es F047/F053 (ahí el "
        "nivel es un extremo de precio y la tesis es la falta de agresión en el barrido) ni F064/F051 "
        "(ahí el oi dice quién compra; acá dice a qué precio se abrió lo que hay que cerrar) ni "
        "F049/F054 (ahí la presión es el cupón; acá es el precio de entrada)."
    ),
    "regla": (
        "En 1h (VENTAS, solo cortos). Nivel: ancla = suma de max(0, Δoi)·(h+l+2c)/4 dividida por la "
        "suma de max(0, Δoi) sobre las últimas N barras. Condición de precio: en las p barras previas "
        "el cierre estuvo debajo del ancla al menos una fracción u_agua del tiempo (la cohorte lleva "
        "horas bajo el agua). Condición de apalancamiento: oi/oi de hace p barras − 1 >= −u_sal (la "
        "cohorte no se purgó todavía; si ya se purgó, el flujo forzado pasó). Gatillo: una barra cuyo "
        "máximo llega al ancla (h >= ancla − 0,5 ATR) y CIERRA debajo del ancla → corto en la apertura "
        "siguiente, con enfriamiento de 6 barras. Calidad Q por señal: volumen >= su mediana de 20, "
        "tbuy/vol <= 0,50, cierre en el tercio inferior de su rango y h − ancla <= 0,5 ATR (tocó el "
        "estante y lo rechazó, no lo atravesó: si lo atravesó, parte de la cohorte salió en verde y el "
        "estante no aguantó). Con 3-4 de 4, colchón 1,0 ATR; con 2, 1,25; con 1, 1,5; con 0 no se "
        "entra. SL = AEL + colchón·ATR con AEL = máximo de las 12 barras cerradas previas (el techo "
        "del rebote fallido, que es el nivel que invalidaría la lectura: si lo supera, la cohorte sí "
        "pudo salir a la par). Objetivo estructural: el mínimo de las últimas 72 barras, donde está el "
        "stop de la cohorte que no vendió. Se rechaza la operación si el objetivo no está a f_min "
        "veces el riesgo, si 1R < 0,6% (el 0,12% pesaría más del 20% de R; el stop se ensancha hasta "
        "ahí, nunca se achica) o si 1R > 6,0%. Vigencia 240 barras (10 días) como interruptor de "
        "emergencia. Una variante cambia el objetivo por trailing a la distancia entrada→SL."
    ),
    "prediccion": (
        "n entre 120 y 300 en entrenamiento BAJISTA sumando las 8 monedas. El cálculo: ~0,25 señales "
        "por moneda y día bajista con dato de oi, y el oi arranca en 2021-12 en 7 de las 8 monedas "
        "(BTC en 2020-09), así que de los 334 días bajistas del entrenamiento quedan ~280 útiles × 8 "
        "monedas. RIESGO PRINCIPAL, DECLARADO: en walk-forward hay 42 días bajistas × 8 = 336 "
        "días-moneda, o sea n ~ 85, por DEBAJO del mínimo de C1 (100). Si muere por C1 en walk-forward "
        "no es el mecanismo el que falla sino la sección, y lo que corresponde es llevar el mismo "
        "nivel a RANGO (la cohorte que se cargó en el techo de un rango tiene el mismo punto de "
        "equilibrio y la misma salida a la par). E > +0,50% neto por operación, PF >= 1,30, aciertos "
        "45-52% con payoff ~1,5 R (R típico 1,5-3,5%, donde el 0,12% pesa 3-8% de R), SR/op >= 0,25. "
        "~6-10 operaciones por moneda y año bajista. Racha perdedora esperada ~ ln(200)/ln(1/0,52) ~ "
        "8, y hasta ~15 porque las 8 monedas comparten el régimen y tocan su ancla el mismo día. "
        "Exigencia sobre el ingrediente: el exceso sobre el nulo tiene que caer si se reemplaza el "
        "ancla ponderada por Δoi+ por el VWAP del mismo tramo; si da lo mismo, la ponderación por "
        "contratos nuevos no aporta y esto es F069 con otro nombre."
    ),
    "refuta_si": (
        "La mata que el resultado no dependa de N: el ancla de 7 días y la de 14 describen cohortes "
        "distintas, y si rinden igual el nivel no es el coste de nadie, es una media móvil. La mata "
        "que quitar la condición de oi vivo (u_sal) no cambie nada: ahí no se está esperando a una "
        "cohorte que todavía tiene que vender, se está vendiendo cualquier rebote. La mata que la "
        "mayoría de las operaciones termine en SL por encima del techo del rebote: querría decir que "
        "el estante no existe y que el precio reclama el ancla con la misma facilidad con que la toca "
        "(y entonces lo correcto es lo opuesto, comprar el reclamo del equilibrio, que es otra "
        "hipótesis). La mata que el exceso sea igual usando el VWAP en lugar de la ponderación por "
        "Δoi+. La mata que n no llegue a 100 en walk-forward (fracaso de muestra de la sección, no del "
        "mecanismo). Y racha perdedora muy por encima de 15 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 700,
    "variantes": [
        {"N": 336, "p": 12, "u_agua": 0.75, "u_sal": 0.03, "f_min": 1.0, "k_tr": 0.0},
        {"N": 168, "p": 12, "u_agua": 0.75, "u_sal": 0.03, "f_min": 1.0, "k_tr": 0.0},
        {"N": 336, "p": 24, "u_agua": 0.85, "u_sal": 0.06, "f_min": 1.0, "k_tr": 0.0},
        {"N": 336, "p": 12, "u_agua": 0.75, "u_sal": 0.03, "f_min": 0.0, "k_tr": 1.0},
    ],
}

VENT_VOL = 20     # el volumen normal de la moneda
V_AEL = 12        # el techo del rebote fallido: lo que invalidaría la lectura
V_TP = 72         # 3 días: donde está el stop de la cohorte que no vendió a la par
E_TOC = 0.5       # cuánto le falta al máximo de la barra para contar como "tocó el estante" (en ATR)
ENFRIA = 6        # entre señales
MIN_1R = 0.006    # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060    # más que esto no es un rebote fallido: es el movimiento entero
MAX_B = 240       # 10 días: interruptor de emergencia, no una duración


def senales(df, N=336, p=12, u_agua=0.75, u_sal=0.03, f_min=1.0, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy, oi = df["h"], df["l"], df["c"], df["vol"], df["tbuy"], df["oi"]
    a = atr(df, 14)

    # el precio medio de apertura de la cohorte viva: los precios pesados por los CONTRATOS NUEVOS
    pt = (h + l + 2.0 * c) / 4.0
    alta = (oi - oi.shift(1)).clip(lower=0.0).fillna(0.0)
    peso = alta.rolling(N, min_periods=N // 2).sum()
    ancla = ((alta * pt).rolling(N, min_periods=N // 2).sum() / peso).where(peso > 0)

    # la cohorte lleva horas bajo el agua: nadie realizó todavía
    bajo_agua = (c < ancla).rolling(p, min_periods=p).mean().shift(1) >= u_agua

    # y la cohorte TODAVÍA está: si el oi ya se purgó, el flujo forzado pasó (F060)
    d_oi = oi / oi.shift(p) - 1.0
    viva = d_oi >= -u_sal                      # NaN -> False: sin dato de oi no hay señal

    cerca = h >= (ancla - E_TOC * a)           # el rebote tocó el estante
    cand = bajo_agua & viva & cerca & (c < ancla)

    vmed = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, anv = a.to_numpy(float), ancla.to_numpy(float)
    vlv, vmv, tbv = vol.to_numpy(float), vmed.to_numpy(float), ratio_tb.to_numpy(float)
    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(cand.to_numpy()):
        i = int(i)
        if i < N + V_TP or i - ult_i < ENFRIA:
            continue
        ci, ai, ani = cv[i], av[i], anv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(ani) and ci > 0 and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        rango = hv[i] - lv[i]
        q_cal = 0
        q_cal += 1 if vlv[i] >= vmv[i] else 0                             # el rechazo tuvo gente
        q_cal += 1 if tbv[i] <= 0.50 else 0                               # sin agresión compradora
        q_cal += 1 if rango > 0 and (ci - lv[i]) <= 0.33 * rango else 0   # cerró en el tercio bajo
        q_cal += 1 if (hv[i] - ani) <= 0.5 * ai else 0                    # tocó y rechazó, no atravesó
        if q_cal == 0:
            continue
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        ael = hv[i - V_AEL + 1:i + 1].max()    # el techo del rebote fallido, en barras cerradas
        sl = ael + colchon * ai
        if not np.isfinite(sl):
            continue
        d1r = (sl - ci) / ci
        if d1r < MIN_1R:                       # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 + d1r)
        if d1r > MAX_1R:
            continue

        tp = None
        if f_min > 0:
            objetivo = lv[i - V_TP + 1:i + 1].min()   # el stop de los que no vendieron a la par
            if not np.isfinite(objetivo) or objetivo >= ci:
                continue
            if (ci - objetivo) < f_min * (sl - ci):   # el viaje no paga el riesgo
                continue
            tp = float(objetivo)

        out.append(Senal(i, -1, sl=float(sl), tp=tp,
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=MAX_B, tag="F077"))
        ult_i = i
    return out
