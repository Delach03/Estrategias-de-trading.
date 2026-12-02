# -*- coding: utf-8 -*-
"""F058 — Agresión con interés abierto que CAE no es demanda: es alguien cerrando.

(1h, RANGO, los dos lados. Dos condiciones: precio/flujo + apalancamiento.)

LA IDENTIDAD QUE NADIE USÓ TODAVÍA

En un perpetuo, cada operación tiene un agresor (taker) y un pasivo (maker), y el interés abierto
dice qué le pasó al inventario total: si `oi` SUBE, el agresor estaba ABRIENDO posición; si `oi`
BAJA, el agresor estaba CERRANDO la que ya tenía. No es una interpretación ni un indicador: es
contabilidad de contratos. Cruzada con la dirección de la agresión taker (`tbuy/vol`) deja cuatro
casillas, y dos de ellas son movimientos que se autodestruyen:

- Sube el precio + agresión COMPRADORA + `oi` cayendo  = cobertura de cortos. Los que compran son
  los que estaban vendidos y se están yendo.
- Baja el precio + agresión VENDEDORA + `oi` cayendo   = capitulación de largos. Los que venden son
  los que estaban comprados y se están yendo.

Un movimiento hecho de órdenes de CIERRE tiene una propiedad que lo distingue de uno hecho de
órdenes de apertura: su combustible es finito y se agota por construcción, porque la cohorte que lo
empuja se termina cuando se termina su posición. Nadie que compró para cerrar un corto va a volver a
comprar al día siguiente: ya está plano. Un movimiento de apertura, en cambio, deja una cohorte
nueva con margen comprometido que lo defiende.

POR QUÉ EN EL EXTREMO DE UN RANGO Y POR QUÉ LOS DOS LADOS

En régimen LATERAL (sección RANGO) ningún lado tiene flujo macro que sostenga una ruptura, y los dos
extremos del rango son donde se concentran los stops de la cohorte contraria: eso es lo que hace que
el último tramo hacia el extremo sea, muchas veces, puro cierre forzado. La hipótesis no elige por
etiqueta si el rango es acumulación o distribución: el lado lo decide lo que se ve en la barra —qué
extremo se alcanzó y quién fue el agresor que lo alcanzó—, que es exactamente el mandato de la
sección.

QUIÉN PIERDE: el que lee un tramo de cierres como si fuera demanda (u oferta) nueva. Es el comprador
de ruptura que entra en el techo del rango porque "viene con volumen y agresión compradora" sin ver
que el libro se está encogiendo, y su espejo que vende el piso. Esa gente abre su posición justo
cuando el único flujo que la empujaba se queda sin inventario, y queda sola en el peor precio del
rango con el stop pegado del otro lado del extremo.

POR QUÉ NO SE ARBITRA: para cobrarlo hay que ponerse contra un tramo rápido, con volumen y con
agresión a favor, en el punto donde todos los indicadores de momento dicen lo contrario; y hay que
mirar el interés abierto para ver la diferencia, que es un dato publicado con retraso y que la
mayoría usa como "subió el OI, hay interés". El que hace carry no lo toca (necesita delta cero) y el
creador de mercado está del lado pasivo de esas mismas órdenes, acumulando el inventario que después
tiene que soltar.

QUÉ LO SEPARA DE LO QUE YA MURIÓ: F009_desagote comparaba caída con `oi` cayendo contra caída con
`oi` subiendo, sin agresión, sin lugar dentro del rango y sin gatillo de fin de movimiento.
F011/F018 usaron el delta de `oi` como percentil para CONTINUACIÓN en 4h, que es la lectura opuesta.
F051_rebote_cargado exigía `oi` SUBIENDO en un rebote bajista (cohorte nueva) y vendía: E=-1,541%
en 40 operaciones, o sea que el tramo con apertura de contratos no se agota —consistente con esta
hipótesis, que opera la casilla contraria—. Acá lo nuevo es usar `oi` + agresión como una IDENTIDAD
que dice si el movimiento es de apertura o de cierre, y operar solo el de cierre.

EL GATILLO ES EL FIN DEL MOVIMIENTO, NO SU MITAD: el primer cierre de 1h que perfora el extremo de
la barra anterior en contra del tramo (el flujo de cierre se detuvo). Stop detrás del extremo del
tramo (AEL, barras cerradas) con colchón por calidad Q de cada señal. Objetivo en la MITAD del
rango: el que mal leyó sale cerca de su punto de equilibrio, no da vuelta el rango entero.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F058_cobertura",
    "seccion": "RANGO",
    "mecanismo": (
        "Contabilidad de contratos, no indicador: en un perpetuo cada operación tiene un agresor "
        "taker, y si oi SUBE el agresor estaba ABRIENDO y si oi BAJA estaba CERRANDO. Cruzada con la "
        "dirección de la agresión (tbuy/vol) deja dos casillas que se autodestruyen: precio arriba + "
        "agresión compradora + oi cayendo = cobertura de cortos (los que compran son los que estaban "
        "vendidos y se van), y precio abajo + agresión vendedora + oi cayendo = capitulación de "
        "largos. Un movimiento hecho de órdenes de CIERRE tiene combustible finito por construcción: "
        "la cohorte que lo empuja se termina cuando se termina su posición, y el que cerró queda "
        "plano, no vuelve mañana. Un movimiento de apertura deja en cambio una cohorte nueva con "
        "margen comprometido que lo defiende. En lateral ningún lado tiene flujo macro que sostenga "
        "una ruptura y los extremos del rango son donde están los stops de la cohorte contraria: por "
        "eso el último tramo hacia el extremo suele ser puro cierre forzado. Pierde el que lee un "
        "tramo de cierres como demanda nueva —el comprador de ruptura del techo porque 'viene con "
        "volumen y agresión', sin ver que el libro se encoge— y su espejo que vende el piso: abren "
        "justo cuando el único flujo que empujaba se queda sin inventario, solos en el peor precio "
        "del rango. No se arbitra porque exige ponerse contra un tramo rápido con agresión a favor, "
        "donde todo indicador de momento dice lo contrario, y mirar el interés abierto para ver la "
        "diferencia; el carry necesita delta cero y el creador de mercado está del lado pasivo de "
        "esas órdenes, cargando el inventario que después tiene que soltar. No es F009 (caída con oi "
        "cayendo, sin agresión, sin lugar en el rango ni gatillo de fin de movimiento) ni F011/F018 "
        "(delta de oi por percentil para continuación en 4h); F051 exigió oi SUBIENDO en un rebote y "
        "dio E=-1,541%, que es la casilla contraria a esta."
    ),
    "regla": (
        "En 1h (RANGO, los dos lados; el lado lo decide la barra, no una etiqueta). (a) El tramo de "
        "m horas llegó a un extremo del rango de n_r horas (pos >= p_ext del rango, o <= 1-p_ext), "
        "se movió >= k_mov x ATR hacia ese extremo y la agresión taker acumulada del tramo fue a "
        "favor del movimiento (>= u_agr, o <= 1-u_agr). (b) oi CAYÓ en ese mismo tramo y la caída "
        "está en la cola baja de los cambios de oi de 20 días de esa moneda (z <= -z_oi): el agresor "
        "estaba cerrando, no abriendo. Gatillo: dentro de las 3 horas siguientes, el primer cierre "
        "que perfora el extremo de la barra anterior en contra del tramo. Entrada contra el tramo en "
        "la apertura siguiente. Stop: extremo del tramo (AEL, barras cerradas) + 1,0 ATR con Q "
        "limpia o 1,5 ATR con cierre flojo, agresión tibia o expansión; sin movimiento líquido no se "
        "entra. Rechazo si 1R sale de [0,6%, 6,0%]. TP en la mitad del rango, acotado a [1,3R, "
        "3,0R]; vigencia max_b."
    ),
    "prediccion": (
        "n entre 200 y 450 en entrenamiento LATERAL sumando las 8 monedas y los dos lados (~14 "
        "operaciones por moneda y año; oi recorta el entrenamiento a ~3,3 años en BTC y ~2 en las "
        "otras 7) y entre 110 y 260 en walk-forward (221 días laterales). E > +0,45% neto por "
        "operación, PF >= 1,30, acierto 43-49% con payoff ~1,8 R (R típico 1,0-2,2%, el 0,12% pesa "
        "6-12% de R), SR/op >= 0,20 en entrenamiento y exceso sobre entradas al azar del mismo lado "
        "y régimen en >= 6 de 8 monedas. Los dos lados positivos por separado: si el mecanismo es la "
        "identidad contable, no tiene por qué haber asimetría grande (espero el lado corto algo "
        "mejor, como en F047/F048/F053, por el sesgo estructural de largos del retail). SL por "
        "debajo del 40% de las salidas. Racha perdedora esperada ~ ln(320)/ln(1/0,54) ~ 9, y hasta "
        "~17 porque las 8 monedas comparten el mismo rango."
    ),
    "refuta_si": (
        "La mata que E no dependa de z_oi: si el mismo tramo con oi subiendo o sin condición de oi "
        "rinde lo mismo, la identidad apertura/cierre no está en este dato (publicado con 10 minutos "
        "de retraso y en monedas) y lo que se cobra es reversión genérica de extremo de rango, ya "
        "medida en F047 (lado corto E=-0,021%). La mata que solo funcione un lado con el otro "
        "claramente negativo: la identidad es simétrica, y una asimetría fuerte diría que lo que "
        "pago es el sesgo de largos del retail y no el agotamiento del flujo de cierre. La mata que "
        "el SL se coma más del 45% de las salidas con el colchón de Q: ahí el extremo del tramo no "
        "es ancla y el tramo no era cierre sino ruptura. Y racha perdedora muy por encima de 17 con "
        "R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 700,
    "variantes": [
        {"n_r": 72, "m": 6, "k_mov": 1.8, "u_agr": 0.57, "z_oi": 0.5, "max_b": 48, "k_tr": 0.0},
        {"n_r": 96, "m": 6, "k_mov": 1.8, "u_agr": 0.57, "z_oi": 0.5, "max_b": 48, "k_tr": 0.0},
        {"n_r": 72, "m": 4, "k_mov": 1.4, "u_agr": 0.60, "z_oi": 0.5, "max_b": 36, "k_tr": 0.0},
        {"n_r": 72, "m": 6, "k_mov": 1.8, "u_agr": 0.57, "z_oi": 0.8, "max_b": 48, "k_tr": 1.5},
    ],
}

VENT_OI = 480       # 20 días: el cambio NORMAL de oi en esta moneda, nunca un umbral absoluto
VENT_VOL = 20
P_EXT = 0.85        # qué tan cerca del extremo del rango tiene que llegar el tramo
G_DISP = 3          # horas de vigencia del tramo: el gatillo es su fin, no otro hecho
ESPERA = 6          # no se repite la misma señal dentro de 6 h: es el mismo hecho
MIN_1R = 0.006
MAX_1R = 0.060
TP_MIN = 1.3
TP_MAX = 3.0


def senales(df, n_r=72, m=6, k_mov=1.8, u_agr=0.57, z_oi=0.5, max_b=48, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # el rango vigente, sin la barra actual
    techo = h.rolling(n_r).max().shift(1)
    piso = l.rolling(n_r).min().shift(1)
    ancho = techo - piso
    pos = ((c - piso) / ancho).where(ancho > 0)

    # el tramo de m horas: cuánto se movió y quién fue el agresor
    atr_pct = a / c
    ret_m = c / c.shift(m) - 1.0
    agr_m = (tbuy.rolling(m).sum() / vol.rolling(m).sum()).where(vol.rolling(m).sum() > 0)

    # (b) el agresor estaba CERRANDO: oi cae, y cae fuerte para esta moneda
    doi = df["oi"] / df["oi"].shift(m) - 1.0
    mu = doi.rolling(VENT_OI, min_periods=VENT_OI // 2).mean().shift(1)
    sd = doi.rolling(VENT_OI, min_periods=VENT_OI // 2).std().shift(1)
    vacia = ((doi < 0) & (((doi - mu) / sd) <= -z_oi)).to_numpy()

    med_vol = vol.rolling(VENT_VOL).median().shift(1)
    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, volv, tbv = a.to_numpy(float), vol.to_numpy(float), tbuy.to_numpy(float)
    mvv = med_vol.to_numpy(float)
    tv, pv = techo.to_numpy(float), piso.to_numpy(float)
    posv, retv, agrv, apv = (pos.to_numpy(float), ret_m.to_numpy(float),
                             agr_m.to_numpy(float), atr_pct.to_numpy(float))
    crudo = []

    for lado in (-1, 1):
        # el tramo va en dirección -lado: hacia el techo si vamos a vender, hacia el piso si vamos
        # a comprar. Todo se mide relativo a esa dirección para que el código sea el mismo.
        pos_rel = 0.5 - lado * (posv - 0.5)
        ret_rel = -lado * retv
        agr_rel = 0.5 - lado * (agrv - 0.5)
        base = ((pos_rel >= P_EXT) & (ret_rel >= k_mov * apv) & (agr_rel >= u_agr) & vacia)
        if lado < 0:
            disp = cv < np.concatenate(([np.nan], lv[:-1]))      # cierre debajo del mínimo anterior
        else:
            disp = cv > np.concatenate(([np.nan], hv[:-1]))      # cierre encima del máximo anterior

        ultimo = -ESPERA - 1
        for i in np.flatnonzero(disp & np.isfinite(cv)):
            i = int(i)
            if i - ultimo <= ESPERA:
                continue
            jq = -1
            for d in range(1, G_DISP + 1):                       # ¿el tramo estaba vigente?
                if i - d >= 0 and base[i - d]:
                    jq = i - d
                    break
            if jq < 0:
                continue
            j0 = jq - m
            if j0 < 0:
                continue
            ci, ai = cv[i], av[i]
            if not (np.isfinite(ci) and np.isfinite(ai)) or ci <= 0 or ai <= 0:
                continue
            if not (np.isfinite(tv[i]) and np.isfinite(pv[i])):
                continue

            # calidad Q de ESTA señal, relativa al lado: define el colchón o descarta la entrada
            rango = hv[i] - lv[i]
            desp = rango / ai
            volr = volv[i] / mvv[i] if (np.isfinite(mvv[i]) and mvv[i] > 0) else 0.0
            if rango > 0:
                cierre = (ci - lv[i]) / rango if lado > 0 else (hv[i] - ci) / rango
            else:
                cierre = 0.5
            agr_b = tbv[i] / volv[i] if volv[i] > 0 else 0.5
            agr_s = 0.5 + lado * (agr_b - 0.5)
            if not (desp >= 0.6 and volr >= 0.9):
                continue                    # sin movimiento líquido no hay ancla: no se entra
            if agr_s < 0.45 or cierre < 0.40:
                continue                    # el flujo de cierre no se detuvo todavía
            if volr >= 2.5 and desp <= 0.9:
                continue                    # esfuerzo sin resultado: absorción en contra
            colchon = 1.0 if (cierre >= 0.60 and agr_s >= 0.55 and desp <= 1.8) else 1.5

            ael = hv[j0:i + 1].max() if lado < 0 else lv[j0:i + 1].min()
            sl = ael - lado * colchon * ai      # detrás del extremo del tramo, del lado que toca
            d1r = lado * (ci - sl) / ci
            if d1r < MIN_1R:                # el colchón nunca se achica: se ensancha
                d1r = MIN_1R
                sl = ci * (1.0 - lado * d1r)
            if d1r > MAX_1R:
                continue                    # el tramo no dejó ancla pagable
            medio = 0.5 * (tv[i] + pv[i])
            objetivo = lado * (medio - ci) / ci
            dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, objetivo))
            crudo.append((i, lado, float(sl), float(ci * (1.0 + lado * dtp)),
                          float(k_tr * d1r * ci) if k_tr > 0 else None))
            ultimo = i

    crudo.sort(key=lambda s: s[0])
    return [Senal(x[0], x[1], sl=x[2], tp=x[3], trail=x[4], max_barras=int(max_b), tag="F058")
            for x in crudo]
