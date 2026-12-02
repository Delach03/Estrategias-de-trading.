# -*- coding: utf-8 -*-
"""F065 — Mesa cerrada: el impacto que dejó la ejecución del día y nadie sostiene de noche
(1h, RANGO, los dos lados).

LA MITAD TEMPORAL DEL IMPACTO, QUE ACÁ SE APOSTÓ UNA SOLA VEZ Y AL REVÉS

El precio que deja una orden institucional grande tiene dos componentes y la microestructura los
separa desde siempre: uno PERMANENTE (la información: el precio nuevo se queda) y uno TEMPORAL (el
pago por la inmediatez: el que proveyó liquidez quedó con inventario adverso y lo deshace cuando la
corriente agresora se corta). Este laboratorio apostó dos veces a la mitad permanente y nunca a la
temporal:
  · F045_rastro apostó a que la huella del troceo CONTINÚA (n=199, E=-0,284%, p_nulo 0,42). Perdió.
  · F039/F041 apostaron a que la deriva de la mesa se reimpone en los 5 días siguientes (F041 n=779,
    E=+0,641%, 7/8 monedas, falla solo C3). Ganó.
Las dos son coherentes con la descomposición: el componente permanente dura días, el temporal se
devuelve en horas. Lo que nunca se midió es el temporal, y se mide exactamente en un sitio: el
RELEVO, cuando la corriente que estaba pagando el spread se va de la mesa.

QUIÉN PIERDE

La sesión 07:00-20:00 UTC es donde opera el capital que ejecuta en bloque (apertura europea, efectivo
de EE.UU. desde las 13:00, CME, cobertura de ETF). Una sesión que termina 2,5 ATR arriba, con el
desbalance taker del día en su cuantil alto PROPIO y el cierre pegado al máximo de la sesión describe
una sola cosa: una corriente agresora de un lado que todavía estaba pagando el spread en la última
hora. Ahí hay dos perdedores. (1) El que persiguió: entró en las últimas horas, al precio más alto
del día, convencido de que el movimiento era información. (2) Nadie más lo sostiene: a las 20:00 UTC
el que ejecutaba cierra el programa del día y el que le vendió —el proveedor de liquidez— se queda
corto de inventario, en el libro más fino de las 24 horas y sin la agresión que lo estaba lastimando.
Deshacer ese inventario es su negocio, no su opinión: compra barato lo que vendió caro y empuja el
precio de vuelta hacia donde empezó la sesión. El flujo es mecánico, finito y tiene un horario de
inicio conocido.

POR QUÉ NO SE ARBITRA: para cobrarlo hay que vender el máximo del día sin ninguna confirmación, a la
hora en que el libro es más fino, contra el movimiento que todo el mundo acaba de ver. Y hay que
ATRIBUIR el movimiento a impacto y no a información, que exige el desbalance taker medido contra la
escala de la propia moneda y de la propia ventana horaria: con precio solo, las dos sesiones son
idénticas. Los que sí pueden cobrarlo sistemáticamente son los que ya tienen el inventario adverso.

LO QUE ESTO NO ES

- NO es F002_finde ni "el precio nocturno revierte solo" (eso murió): la condición no es la hora, es
  una sesión extendida y atribuida a agresión taker que cierra en su extremo. Sin esa atribución no
  hay señal, y es la diferencia entre impacto e información.
- NO es F041/F039: ésas entran A FAVOR de la deriva de la mesa y la mantienen 5 días (componente
  permanente). Ésta entra EN CONTRA de la última pierna y la suelta a las 12 horas, cuando la mesa
  vuelve. Las dos pueden ser ciertas a la vez; si no lo son, se sabrá por el signo.
- NO es F062_hora_fina: eso mide una barra sorpresa contra el volumen normal de SU hora y revierte
  una dislocación de una hora en las horas finas. Acá el objeto es una sesión entera de 13 horas en
  la ventana de MÁS liquidez, y el gatillo es su relevo.

Fuente de la idea externa: Olbrys & Mursztyn (2026), "On the Performance of Lagged Momentum and
Reversal Strategies Across Daytime and Overnight Sessions in Bitcoin and Ethereum",
J. Risk Financial Manag. 19(9):692 — reporta 23,9 pb de diferencia en la sesión nocturna de BTC
(p Holm 0,003). Ese backtest no es evidencia acá: el banco lo juzga igual que a lo propio, y 23,9 pb
no pagan 12 pb de costo, así que la hipótesis NO opera todas las noches: solo las sesiones
extendidas, atribuidas y cerradas en el extremo, y con objetivo estructural en el origen de la
sesión.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F065_mesa_cerrada",
    "seccion": "RANGO",
    "mecanismo": (
        "El precio que deja una ejecucion institucional grande tiene un componente permanente "
        "(informacion) y uno temporal (el pago por la inmediatez: el que proveyo liquidez quedo con "
        "inventario adverso y lo deshace cuando la corriente agresora se corta). El laboratorio aposto "
        "dos veces al permanente -F045 a que la huella del troceo continua (n=199, E=-0,284%) y "
        "F039/F041 a que la deriva de la mesa se reimpone en 5 dias (F041 n=779, E=+0,641%, 7/8, falla "
        "solo C3)- y nunca al temporal, que se mide en un unico sitio: el relevo, cuando el que pagaba "
        "el spread se va de la mesa. La sesion 07:00-20:00 UTC es la del capital que ejecuta en bloque "
        "(apertura europea, efectivo de EE.UU. desde las 13:00, CME, cobertura de ETF). Una sesion que "
        "termina u ATR arriba, con el desbalance taker del dia en su cuantil alto PROPIO de esa misma "
        "ventana horaria y el cierre pegado al extremo de la sesion, describe una corriente de un lado "
        "que todavia pagaba el spread en la ultima hora. Pierden dos: el que persiguio en las ultimas "
        "horas al peor precio del dia creyendo que el movimiento era informacion, y nadie que lo "
        "sostenga, porque a las 20:00 el programa del dia se cierra y el proveedor de liquidez se queda "
        "con el inventario adverso en el libro mas fino de las 24 horas, sin la agresion que lo "
        "lastimaba: deshacerlo es su negocio, no su opinion, y empuja el precio hacia el origen de la "
        "sesion. Flujo mecanico, finito y con horario de inicio conocido. No se arbitra porque exige "
        "vender el extremo del dia sin confirmacion, a la hora de menos libro, y ATRIBUIR el movimiento "
        "a impacto y no a informacion con el desbalance taker contra la escala de la propia moneda: con "
        "precio solo las dos sesiones son identicas. No es F002 ni reversion nocturna generica (sin la "
        "atribucion no hay senal), no es F041 (esa va A FAVOR de la mesa y dura 5 dias: el componente "
        "permanente) y no es F062 (esa revierte una barra sorpresa en las horas finas; aca el objeto es "
        "una sesion de 13 horas en la ventana de mas liquidez). Idea externa: Olbrys y Mursztyn (2026), "
        "JRFM 19(9):692, 23,9 pb de diferencia en la sesion nocturna de BTC (p Holm 0,003); 23,9 pb no "
        "pagan 12 pb de costo, por eso solo se operan las sesiones extendidas y atribuidas."
    ),
    "regla": (
        "En 1h (RANGO, los dos lados). En la barra que cierra a las h0 UTC (h0=20: la barra que abre "
        "19:00) se mide la sesion de las 13 barras que abren h0-13..h0-1 (07:00-20:00). Senal si (a) el "
        "movimiento de la sesion |cierre - apertura de la primera barra| >= u ATR, (b) el desbalance "
        "taker de la sesion (suma de 2*tbuy-vol sobre suma de vol) va en el mismo sentido y su valor "
        "absoluto supera su cuantil q_f de las ultimas 30 apariciones de ESA ventana horaria en esa "
        "moneda, y (c) el cierre queda en el 25% extremo del rango de la sesion. Se entra en la apertura "
        "de h0 en el sentido CONTRARIO al de la sesion. Calidad Q por senal (extension >= 1,5u, mas de "
        "la mitad del movimiento hecho en las ultimas 4 horas, desbalance de las ultimas 4 horas mas "
        "unilateral que el de la sesion, volumen de la sesion >= 1,2 veces el normal de su ventana "
        "horaria): con 3-4 de 4, colchon 1,0 ATR; con 2, 1,5 ATR; con 1 o menos no se entra. Stop: AEL = "
        "extremo de la sesion (barras cerradas) mas el colchon. Rechazo si 1R sale de [0,5%, 5,0%]. "
        "TP = la apertura de la sesion (devolucion completa del impacto), acotado a [1,2R, 3,0R]. "
        "Vigencia 12 barras: la noche, 20:00-08:00; cuando la mesa vuelve la tesis caduca."
    ),
    "prediccion": (
        "n entre 180 y 450 en entrenamiento LATERAL sumando las 8 monedas (una decision por moneda y "
        "dia; 420 dias laterales x 8 = 3360 oportunidades y los tres filtros, que estan correlacionados "
        "entre si -una sesion extendida suele ser unilateral y cerrar cerca de su extremo-, dejan pasar "
        "entre el 6% y el 12%). No usa "
        "derivados, asi que tiene los 4 anos completos de entrenamiento. E > +0,30% neto por operacion, "
        "PF >= 1,20, aciertos 42-48% con payoff ~1,6 R (R tipico 0,8-1,6%, donde el 0,12% pesa 8-15% de "
        "R: es el riesgo de costo mas alto de las tres de esta corrida y por eso el objetivo es "
        "estructural y no 24 pb), SR/op >= 0,20, >= 6 de 8 monedas sobre el nulo. Los dos lados "
        "positivos: si solo rinde el corto, lo que se cobra es el sesgo del tramo y no el relevo. "
        "Racha perdedora esperada ~ ln(350)/ln(1/0,56) ~ 10, y hasta ~17 porque las 8 monedas comparten "
        "la misma sesion y el mismo relevo."
    ),
    "refuta_si": (
        "La mata que la noche CONTINUE el movimiento del dia (E < 0 con el signo inverso positivo): ahi "
        "no hay componente temporal a 1h de granularidad y lo unico que existe es el permanente que ya "
        "cobra F041. La mata que quitar la condicion (b) -el desbalance taker en su cuantil alto- deje "
        "el mismo resultado: eso seria reversion nocturna generica, que es F002 y esta muerta, y "
        "significaria que la atribucion a impacto no distingue nada. La mata que el resultado no dependa "
        "de h0: si decidir a las 12:00 (sin relevo por delante) rinde lo mismo que a las 20:00, no hay "
        "mesa que cierre, hay ruido con calendario. La mata que la mayoria de las salidas sean por SL "
        "con colchon de 1,5 ATR: el extremo de la sesion no seria ancla y se estaria vendiendo el medio "
        "de un tramo. Y racha perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 900,
    "variantes": [
        {"h0": 20, "u": 2.5, "q_f": 0.60, "max_b": 12, "k_tr": 0.0},
        {"h0": 20, "u": 3.5, "q_f": 0.60, "max_b": 12, "k_tr": 0.0},
        {"h0": 20, "u": 2.5, "q_f": 0.75, "max_b": 12, "k_tr": 0.0},
        {"h0": 20, "u": 2.5, "q_f": 0.60, "max_b": 12, "k_tr": 1.5},
    ],
}

N_SES = 13          # las barras que abren 07:00..19:00: la sesión 07:00-20:00 UTC del capital en bloque
D_PERF = 30         # apariciones pasadas de la misma ventana horaria: su escala propia en esta moneda
M_FIN = 4           # las últimas 4 horas de la sesión: donde entra el que persigue
P_EXT = 0.25        # el cierre tiene que quedar en el 25% extremo del rango de la sesión
Q_EXT = 1.5         # extensión que cuenta como impacto extremo en la Q
Q_VOL = 1.2         # volumen de sesión que cuenta como "alguien absorbió tamaño real"
MIN_1R = 0.005      # menos riesgo que esto y el 0,12% se come más del 24% de R
MAX_1R = 0.050      # más que esto no es una sesión, es un tramo
TP_MIN = 1.2
TP_MAX = 3.0


def senales(df, h0=20, u=2.5, q_f=0.60, max_b=12, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    hora = (df["t"] // 3600000) % 24

    # la sesión entera, medida en barras ya cerradas: de la apertura de la primera al cierre de ésta
    d_ses = (c - o.shift(N_SES - 1)) / a
    neto = (2.0 * tbuy - vol).rolling(N_SES).sum()
    tot = vol.rolling(N_SES).sum()
    desb = (neto / tot).where(tot > 0)

    # la escala PROPIA de esta ventana horaria en esta moneda (nunca un umbral absoluto): sus
    # apariciones pasadas, con shift(1) dentro del grupo para no mirarse a sí misma
    lim = desb.abs().groupby(hora).transform(
        lambda s: s.shift(1).rolling(D_PERF, min_periods=D_PERF // 2).quantile(q_f))
    vol_norm = tot.groupby(hora).transform(
        lambda s: s.shift(1).rolling(D_PERF, min_periods=D_PERF // 2).median())

    ses_hi = h.rolling(N_SES).max()
    ses_lo = l.rolling(N_SES).min()
    pos = ((c - ses_lo) / (ses_hi - ses_lo)).where(ses_hi > ses_lo, 0.5)

    # si falta alguna barra, la ventana de 13 no empieza en h0-13 y no hay sesión que atribuir
    alineada = hora.shift(N_SES - 1) == (h0 - N_SES) % 24
    decide = (hora == (h0 - 1) % 24) & alineada

    arriba = decide & (d_ses >= u) & (desb >= lim) & (pos >= 1.0 - P_EXT)
    abajo = decide & (-d_ses >= u) & (-desb >= lim) & (pos <= P_EXT)

    # cuánto del movimiento se hizo en las últimas horas, y si la agresión se aceleró al final
    tarde = (c - c.shift(M_FIN)) / (c - o.shift(N_SES - 1))
    desb_fin = ((2.0 * tbuy - vol).rolling(M_FIN).sum() / vol.rolling(M_FIN).sum())
    rel_vol = (tot / vol_norm).where(vol_norm > 0)

    cv, hv, lv, av = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float), a.to_numpy(float)
    ov = o.to_numpy(float)
    dsv, dbv, dfv = d_ses.to_numpy(float), desb.to_numpy(float), desb_fin.to_numpy(float)
    tav, rvv = tarde.to_numpy(float), rel_vol.to_numpy(float)
    shv, slv = ses_hi.to_numpy(float), ses_lo.to_numpy(float)
    up, dn = arriba.to_numpy(), abajo.to_numpy()
    out = []

    for i in np.flatnonzero(up | dn):
        i = int(i)
        imp = 1 if up[i] else -1        # sentido de la corriente agresora del día
        d = -imp                        # se opera contra el componente temporal de su impacto
        ci, ai = cv[i], av[i]
        origen = ov[i - N_SES + 1]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(origen) and ci > 0 and ai > 0):
            continue

        q = 0
        q += 1 if abs(dsv[i]) >= Q_EXT * u else 0                   # impacto extremo
        q += 1 if (np.isfinite(tav[i]) and tav[i] >= 0.50) else 0   # la persecución fue tardía
        q += 1 if imp * dfv[i] >= imp * dbv[i] else 0               # la agresión se aceleró al cierre
        q += 1 if (np.isfinite(rvv[i]) and rvv[i] >= Q_VOL) else 0  # alguien absorbió tamaño real
        if q <= 1:
            continue            # sin impacto medible no hay inventario adverso que deshacer
        colchon = 1.0 if q >= 3 else 1.5

        # AEL: el extremo de la sesión, todo en barras cerradas; el stop va más allá de la mecha
        ael = shv[i] if imp > 0 else slv[i]
        if not np.isfinite(ael):
            continue
        sl = ael + imp * colchon * ai
        d1r = abs(ci - sl) / ci
        if d1r < MIN_1R:        # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d * MIN_1R)
        if d1r > MAX_1R:
            continue

        dist = d * (origen - ci) / ci   # la devolución completa del impacto de la sesión
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, dist))
        out.append(Senal(i, d, sl=float(sl), tp=float(ci * (1.0 + d * dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F065"))
    return out
