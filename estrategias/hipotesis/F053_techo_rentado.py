# -*- coding: utf-8 -*-
"""F053 — El techo barrido que además le cuesta plata al que lo compró (1h, RANGO, solo cortos).

Lo que pidió el operador para esta corrida: unir las dos mitades que el entrenamiento 2020-23
dejó separadas, con DOS condiciones y nada más.

LAS DOS MITADES, Y QUÉ DIJO CADA UNA EN ENTRENAMIENTO

1. F047_reclamo_rango (familia precio/flujo): barrido del extremo del rango de 36-48 h que vuelve a
   cerrar adentro sin aceleración del flujo taker. Lado LARGO n=292 E=+0,310%; lado CORTO n=516
   E=-0,021%. O sea: el barrido del PISO identifica algo y el barrido del TECHO, solo, no identifica
   a nadie. Tiene sentido: que el precio pinche el techo y vuelva adentro dice que la ruptura no
   tenía flujo, pero NO dice que el que la compró tenga que salir. Puede esperar sentado, gratis.
2. F048_renta_rango / F049_renta_ventas (familia apalancamiento): la sangría del largo —alquiler
   pagado durante w_h horas menos la parte del retorno que lo compensa— en su cuantil alto de 14
   días. En RANGO el lado corto dio n=721 E=+0,175%; en VENTAS n=414 E=+0,334%, SR/op +0,088,
   p_nulo 0,04, 6/8 monedas, y falla SOLO C3. Esta mitad sí identifica a la cohorte: el que paga
   cupón cada 8 horas sin que el precio avance tiene un costo de inventario que corre. Lo que no
   tiene es MOMENTO: su gatillo era un quiebre de precio, o sea perseguir el primer movimiento.

QUIÉN PIERDE, CON LAS DOS JUNTAS

La condición (b) dice QUIÉN está cargado y la condición (a) dice CUÁNDO se le muere la tesis, y son
la misma persona. El largo que lleva días pagando alquiler en un rango lateral no está esperando
cualquier cosa: está esperando exactamente la ruptura del techo, que es lo único que convierte su
cupón pagado en ganancia. Cuando esa ruptura ocurre y falla DENTRO DE LA MISMA HORA —mecha arriba
del techo, cierre adentro, sin agresión compradora que la sostenga—, se le juntan tres cosas: pagó
el cupón, su tesis se ejecutó y falló, y encima arriba quedó el peor precio del rango. Su salida no
es paciente ni opcional: el alquiler sigue corriendo cada 8 horas y el margen ya está drenado. Del
otro lado, además, está el comprador de ruptura que acaba de entrar en el techo con el stop pegado
abajo del nivel. Las dos cohortes venden al mismo sitio: la mitad del rango.

POR QUÉ NO SE ARBITRA: ponerse del otro lado es estar corto del perpetuo en el techo del rango
cobrando funding, que es la pata del carry — pero el que hace carry es delta-neutral y NO empuja el
precio de vuelta al centro. El flujo direccional que devuelve el precio es la salida del atrapado, y
para cobrarlo hay que saber QUIÉN está atrapado: eso es lo que miden las dos condiciones juntas y
ninguna de las dos sola.

LO QUE CAMBIA RESPECTO DE LAS MADRES, Y POR QUÉ LO PIDE EL DIAGNÓSTICO

- Solo cortos. El lado largo de esta unión sería "piso barrido + cortos pagando", y el entrenamiento
  de F048 dice que esa mitad pierde (largo n=264 E=-0,295%). No se cruza el mercado y no se agrega
  un lado que ya se midió negativo.
- Objetivo en la MITAD del rango, no en el borde opuesto. F047 apuntaba al piso y solo 126 de 808
  salidas fueron por TP (E=+4,983%) contra 359 por SL (E=-2,644%). El mecanismo tampoco pide el
  borde opuesto: el atrapado sale cerca de su punto de equilibrio, no da vuelta el rango entero.
- Colchón más generoso (1,5 ATR cuando el barrido ya fue expansión, umbral 1,2 ATR y no 1,5): el
  motor para por TOQUE, y el hecho que define la señal es una mecha fuera del nivel.
- DOS condiciones y punto. F046 apiló seis y se quedó con n=20: sin muestra no hay nada que juzgar.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F053_techo_rentado",
    "seccion": "RANGO",
    "deriva_de": "F047_reclamo_rango",
    "mecanismo": (
        "Une las dos mitades que el entrenamiento dejó separadas. (a) El barrido del techo del "
        "rango que vuelve a cerrar adentro sin agresión compradora taker dice que la ruptura no "
        "tenía flujo, pero solo —F047 lado corto n=516 E=-0,021%— no identifica a nadie obligado a "
        "salir: el que la compró puede esperar sentado y gratis. (b) La sangría del largo (alquiler "
        "de w_h horas menos la parte del retorno que lo compensa) en su cuantil alto de 14 días sí "
        "identifica a la cohorte —F048 corto n=721 E=+0,175%, F049 corto n=414 E=+0,334% SR/op "
        "+0,088 p_nulo 0,04 6/8, falla solo C3— pero su gatillo era un quiebre de precio, o sea "
        "perseguir el primer movimiento. Juntas apuntan a la misma persona: el largo que lleva días "
        "pagando cupón en un lateral está esperando exactamente la ruptura del techo, lo único que "
        "convierte su alquiler pagado en ganancia. Cuando esa ruptura ocurre y falla en la misma "
        "hora, pagó el cupón, su tesis se ejecutó y falló, y arriba quedó el peor precio del rango; "
        "el alquiler sigue corriendo cada 8 horas y el margen ya está drenado, así que su salida no "
        "es paciente ni opcional. Al lado de él sale el comprador de ruptura que entró en el techo "
        "con el stop pegado debajo del nivel: las dos cohortes venden al mismo sitio, la mitad del "
        "rango. No se arbitra porque el otro lado natural es el carry, que es delta-neutral y no "
        "empuja el precio de vuelta al centro: el flujo que lo devuelve es la salida del atrapado, y "
        "cobrarlo exige saber quién está atrapado, que es lo que miden las dos condiciones juntas."
    ),
    "regla": (
        "En 1h (RANGO, solo cortos). (a) Barrido: h > techo de n_r barras previas y el flujo taker "
        "neto de 6 barras <= su mediana de 240 h + 0,04 (no hubo aceleración compradora). Dentro de "
        "las q_rec barras siguientes, la primera que cierra DEBAJO del techo, bajista y con "
        "tbuy/vol <= 0,50. (b) Sangría del largo: media(funding, w_h)*(w_h/8) - 0,25*retorno(w_h) "
        ">= su cuantil q_f de 336 h en esa misma barra, con alquiler medio positivo (los largos "
        "pagan de verdad, no es un signo prestado). Las dos -> corto en la apertura siguiente. "
        "Stop: máximo del barrido (AEL, barras cerradas) + 1,0 ATR, o 1,5 ATR si alguna barra del "
        "barrido superó 1,2 ATR (el motor para por toque y el hecho es una mecha). Rechazo si 1R "
        "sale de [0,6%, 6,0%]. TP en la mitad del rango acotado a [1,3R, 3,0R]; vigencia max_b."
    ),
    "prediccion": (
        "n entre 180 y 400 en entrenamiento LATERAL sumando las 8 monedas (~12 operaciones por "
        "moneda y año; el funding recorta el entrenamiento a ~2 años en 7 de las 8). E > +0,35% "
        "neto por operación (contra -0,021% del lado corto de F047 y +0,175% del de F048), "
        "PF >= 1,25, acierto 40-45% con payoff ~1,9 R (R típico 1,5-2,5%, donde el 0,12% pesa "
        "5-8% de R), SR/op >= 0,20. Reparto de salidas corrido: SL por debajo del 40% de las "
        "salidas (en F047 fue 44%). Racha perdedora esperada ~ ln(300)/ln(1/0,58) ~ 10, y hasta "
        "~17 porque las 8 monedas comparten el mismo rango y el mismo signo de funding."
    ),
    "refuta_si": (
        "La mata que el lado corto siga en ~0 como en F047: querría decir que la sangría de funding "
        "no identifica a nadie que tenga que salir y que el barrido del techo es simetría falsa del "
        "barrido del piso. La mata que E no dependa de q_f (si exigir cuantil 0,70 rinde lo mismo "
        "que 0,60 y que no exigir nada, lo que se cobra es reversión genérica de rango, ya medida "
        "en F047). La mata que el SL siga comiéndose más del 45% de las salidas con el colchón "
        "ancho: ahí el nivel no es un barrido, es una ruptura de verdad. Y racha perdedora muy por "
        "encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 600,
    "variantes": [
        {"n_r": 36, "q_f": 0.60, "w_h": 60, "q_rec": 6, "max_b": 48, "k_tr": 0.0},
        {"n_r": 48, "q_f": 0.60, "w_h": 60, "q_rec": 6, "max_b": 48, "k_tr": 0.0},
        {"n_r": 36, "q_f": 0.70, "w_h": 60, "q_rec": 4, "max_b": 48, "k_tr": 0.0},
        {"n_r": 36, "q_f": 0.60, "w_h": 48, "q_rec": 6, "max_b": 36, "k_tr": 1.5},
    ],
}

M_FLUJO = 6         # las horas que empujaron el barrido
VENT_BASE = 240     # 10 días: el flujo taker NORMAL de esta moneda, nunca un umbral absoluto
TOL = 0.04          # margen de la comparación de flujo contra su mediana (como en F047)
VENT_PCT = 336      # 14 días: la sangría NORMAL del largo en esta moneda
MIN_1R = 0.006      # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060      # más que esto no es un barrido, es una ruptura
TP_MIN = 1.3
TP_MAX = 3.0
COLCHON_EXP = 1.2   # barra del barrido por encima de 1,2 ATR: expansión -> colchón ancho


def senales(df, n_r=36, q_f=0.60, w_h=60, q_rec=6, max_b=48, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # el rango vigente, sin la barra que lo está pinchando
    techo = h.rolling(n_r).max().shift(1)
    piso = l.rolling(n_r).min().shift(1)

    # (a) barrido SIN aceleración del flujo agresor comprador, medido contra la propia moneda
    neto = (2.0 * tbuy - vol).rolling(M_FLUJO).sum()
    tot = vol.rolling(M_FLUJO).sum()
    flujo = (neto / tot).where(tot > 0)
    base = flujo.rolling(VENT_BASE, min_periods=VENT_BASE // 2).median().shift(1)
    barrido = ((h > techo) & (flujo <= base + TOL)).to_numpy()

    # (b) el largo lleva w_h horas pagando alquiler sin que el precio se lo devuelva
    renta = df["funding"].rolling(w_h, min_periods=w_h // 2).mean() * (w_h / 8.0)
    sangra = renta - 0.25 * (c / c.shift(w_h) - 1.0)
    alto = sangra.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q_f).shift(1)
    cargado = ((sangra >= alto) & (renta > 0)).to_numpy()

    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    vuelve = ((c < o) & (ratio_tb <= 0.50)).to_numpy()

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, tv, pv = a.to_numpy(float), techo.to_numpy(float), piso.to_numpy(float)
    ultimo_i = -1
    out = []

    for j in np.flatnonzero(barrido):
        j = int(j)
        if j <= ultimo_i:
            continue
        nivel, medio = tv[j], 0.5 * (tv[j] + pv[j])
        if not (np.isfinite(nivel) and np.isfinite(medio)):
            continue
        # la hora del barrido también cuenta: el upthrust clásico pincha y cierra adentro
        for i in range(j, min(j + q_rec, len(cv) - 1) + 1):
            if cv[i] >= nivel:
                continue                      # sigue fuera del rango: la ruptura todavía no falló
            if not (vuelve[i] and cargado[i]):
                continue
            ci, ai = cv[i], av[i]
            if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
                break
            ael = hv[j:i + 1].max()           # el extremo del barrido, todo en barras cerradas
            ancho = (hv[j:i + 1] - lv[j:i + 1]).max()
            sl = ael + (1.5 if ancho > COLCHON_EXP * ai else 1.0) * ai
            d1r = (sl - ci) / ci
            if d1r < MIN_1R:                  # el colchón nunca se achica: se ensancha
                d1r = MIN_1R
                sl = ci * (1.0 + d1r)
            if d1r > MAX_1R:
                break
            dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, (ci - medio) / ci))
            out.append(Senal(i, -1, sl=float(sl), tp=float(ci * (1.0 - dtp)),
                             trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                             max_barras=int(max_b), tag="F053"))
            ultimo_i = i
            break
    return out
