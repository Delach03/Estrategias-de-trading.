"""F041 — Si la tesis es que las mesas reimponen el precio, hay que estar cuando las mesas llegan.

Rama de F039_turno_mesa. Entrenamiento 2020-23 de la madre: n=763, E=+0,952%, PF=1,35, acierto 51%,
SR/op +0,115, DSR 0,66, p_nulo 0,00, 6/8 monedas sobre el nulo; falla solo C3 (Deflated Sharpe).

QUÉ CAMBIA Y POR QUÉ

La madre decide en la barra que abre 20:00 UTC y entra a las 00:00. O sea: entra EN la ventana fina
y se queda las 8 horas siguientes dentro del mismo libro de juguete contra el que apuesta. Su tesis
no es que el precio nocturno revierta solo —eso es F002, que murió— sino que el flujo lento
reimpone su deriva CUANDO VUELVE A LA MESA. Entre la entrada y ese momento hay 13 horas en las que
la hipótesis no dice nada y el stop sí: son 13 horas de la noche siguiente, la misma población que
creó el desajuste, apretando con la posición ya abierta. El diagnóstico de la madre es consistente
con eso: 390 de 763 salidas por trailing con E=-2,089% contra 372 por vencimiento con E=+4,135%.
Buena parte de ese trailing se activa antes de que llegue el relevo.

El cambio es de TEMPORALIDAD, y la temporalidad no es un parámetro acá: en 4h el día tiene seis
cortes fijos (00, 04, 08, 12, 16, 20 UTC) y ninguno cae donde el mecanismo señala. La hora en que
llega el capital que fija la referencia no son las 12:00 ni las 16:00: es alrededor de las 13:00-14:00
UTC, cuando abre el efectivo de EE.UU., se concentra la actividad del CME y empieza la cobertura de
creaciones y rescates de los ETF. En 1h eso se puede decir; en 4h no existe. Tres consecuencias, las
tres del mismo principio:

1. Se decide en la barra que cierra a las 13:00 UTC y se entra en la apertura de las 13:00: la
   posición nace cuando el relevo entra a la mesa, no 13 horas antes.
2. Las dos poblaciones se miden con granularidad horaria y no con bloques de cuatro horas. La
   ventana de mesa son las 7 horas 13:00-20:00 de lunes a viernes (la madre metía adentro las
   12:00-13:00, que todavía es libro europeo tardío) y la ventana fina son las 8 horas 00:00-08:00
   de los días hábiles más el fin de semana entero, como en la madre.
3. La exclusión de entradas sin sesión por delante, que en la madre hay que programar (no decidir
   viernes ni sábado a las 20:00), acá sale sola: entrar a las 13:00 de un día hábil es entrar
   dentro de la sesión. La regla se simplifica porque la entrada está en el lugar correcto.

Lo que NO cambia, a propósito: la señal sigue siendo la contradicción de signo entre las dos
ventanas con el mismo test de materialidad, la dirección sigue siendo la de la mesa, la tenencia
sigue siendo de 5 días y la salida sigue siendo stop y trailing con el MISMO aire en precio —4 ATR
de 4h equivalen a ~8 ATR de 1h porque el rango típico escala con la raíz del tiempo, así que el
trailing se traduce, no se recalibra. Si se cambiara también la salida, no se sabría si la mejora
vino del horario o del ratchet, y de la salida ya se ocupó F037.

Costo: la frecuencia de decisión sigue siendo diaria, una operación por día como máximo. Pasar a 1h
no multiplica las operaciones ni el 0,12%: solo ubica la entrada. Es la razón por la que este cambio
de temporalidad no arrastra el problema que mató a S2 (momentum de la primera media hora, donde los
costos se comieron todo).

Quién pierde: el mismo de la madre —el que corrió el libro fino de madrugada o el fin de semana
contra la deriva de las mesas— pero cobrado donde el mecanismo dice que se cobra, con el flujo lento
ya en la mesa y sin regalarle a la cohorte una noche más para moverlo en contra.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F041_turno_apertura",
    "deriva_de": "F039_turno_mesa",
    "mecanismo": "F039 decide a las 20:00 UTC y entra a las 00:00: entra DENTRO de la ventana fina y pasa "
                 "las 13 horas siguientes en el mismo libro de juguete contra el que apuesta. Su tesis no "
                 "es que el precio nocturno revierta solo (eso es F002, muerto) sino que el flujo lento "
                 "reimpone su deriva CUANDO VUELVE A LA MESA; entre la entrada y ese momento la hipótesis "
                 "no dice nada y el stop sí, con la misma población nocturna apretando sobre una posición "
                 "ya abierta (en la madre, 390 de 763 salidas fueron por trailing a E=-2,089% contra 372 "
                 "por vencimiento a +4,135%). El cambio es de temporalidad, y acá la temporalidad no es un "
                 "parámetro: en 4h el día tiene seis cortes fijos y ninguno cae donde el mecanismo señala, "
                 "porque el capital que fija la referencia llega a las 13:00-14:00 UTC (apertura del "
                 "efectivo de EE.UU., concentración del CME, cobertura de creaciones y rescates de los "
                 "ETF). En 1h eso se puede decir y en 4h no existe. Entonces: se entra en la apertura de "
                 "las 13:00, la posición nace cuando entra el relevo; las dos poblaciones se miden por "
                 "hora (mesa = 13:00-20:00 de lunes a viernes, sin el libro europeo tardío de las "
                 "12:00-13:00 que la madre contaba; fina = 00:00-08:00 de días hábiles más el fin de "
                 "semana entero); y la exclusión de entradas sin sesión por delante deja de ser una regla "
                 "programada porque entrar a las 13:00 de un día hábil ya es entrar dentro de la sesión. "
                 "La frecuencia de decisión sigue siendo diaria: pasar a 1h no multiplica el 0,12%.",
    "regla": "En 1h: retorno intrabarra log(c/o) acumulado de los últimos n días por separado en la "
             "ventana de MESA (las 7 barras que abren h0..h0+6 UTC, solo lunes a viernes) y en la ventana "
             "FINA (las 8 barras que abren 00:00..07:00 de días hábiles más todas las barras de sábado y "
             "domingo). En la barra que abre h0−1 de un día hábil, si los dos acumulados tienen signo "
             "OPUESTO y el de mesa vale al menos u·ATR/c·√(barras de mesa efectivamente contadas), entrar "
             "en la apertura de h0 —la hora en que llega el capital de referencia— en el sentido de la "
             "MESA; stop y trailing de 8 ATR de 1h (el mismo aire en precio que los 4 ATR de 4h de la "
             "madre: el rango escala con la raíz del tiempo), vigencia 120 barras (5 días, como la madre).",
    "prediccion": "E > +1,2% neto por operación sumando las 8 monedas en LOS DOS tramos, contra +0,952% "
                  "de la madre, con el reparto de salidas corrido hacia vencimiento: TRAIL por debajo del "
                  "45% de las salidas (en la madre fue 51% y rindió -2,089%), porque se eliminan las 13 "
                  "horas de ventana fina que la madre atraviesa con la posición abierta. n entre 600 y 900 "
                  "(una decisión por día hábil, como la madre, sin perder las entradas de fin de semana "
                  "que la madre ya excluía). Exceso sobre entradas al azar de igual dirección y duración "
                  "> +1,2% con p < 0,05 y en al menos 6 de las 8 monedas; SR/op >= 0,20. Los dos lados "
                  "positivos y de tamaño parecido.",
    "refuta_si": "La mata que E no supere a la madre: si entrar 13 horas más tarde, justo cuando llega el "
                 "capital que supuestamente reimpone el precio, no mejora nada, entonces lo que F039 cobra "
                 "no es el relevo del flujo lento sino una regularidad del movimiento nocturno que se "
                 "agota antes del mediodía. La mata que el reparto de salidas no se corra hacia "
                 "vencimiento: querría decir que el trailing no se activaba de noche y la mitad del "
                 "argumento era falsa. La mata que el exceso sobre el nulo sea <= 0, o que la variante "
                 "h0=8 (apertura europea) rinda lo mismo que h0=13: si cualquier apertura sirve, no hay "
                 "un relevo identificable, hay ruido con calendario.",
    "tf": "1h",
    "calentamiento": 700,
    "variantes": [{"n": 10, "u": 0.6, "h0": 13},
                  {"n": 20, "u": 0.6, "h0": 13},
                  {"n": 10, "u": 1.0, "h0": 13},
                  {"n": 10, "u": 0.6, "h0": 8}],
}

BARRAS_DIA = 24         # 24 h / 1 h
HORAS_MESA = 7          # h0..h0+6: cubren h0:00 - (h0+7):00, la sesión del capital de referencia
FIN_FINA = 8            # barras que abren 00:00..07:00: cubren 00:00-08:00, sin TradFi en la mesa
SIN_MESA = (5, 6)       # sábado y domingo: no hay una sola hora con mesa abierta
K = 8.0                 # 4 ATR de 4h traducidos a 1h: el rango escala con la raíz del tiempo
MAX_BARRAS = 120        # 5 días: lo que tarda el flujo lento en imponerse (igual que la madre)


def senales(df, n, u, h0):
    """df: t (ms, apertura de la barra), o, h, l, c, vol, tbuy y derivados. Todo con barras <= i."""
    o, c = df["o"], df["c"]
    a = atr(df)
    r = np.log(c / o)                                   # retorno producido DENTRO de la barra
    ts = pd.to_datetime(df["t"], unit="ms", utc=True)
    hora, dia = ts.dt.hour, ts.dt.dayofweek              # 0 = lunes ... 6 = domingo
    w = BARRAS_DIA * n                                  # la ventana de n días, en barras
    h_decide = (h0 - 1) % 24                            # la barra que cierra a las h0: se entra en h0

    habil = ~dia.isin(SIN_MESA)
    en_mesa = (hora >= h0) & (hora < h0 + HORAS_MESA)
    mesa = en_mesa & habil                              # el capital que fija la referencia, operando
    fina = ((hora < FIN_FINA) & habil) | ~habil         # madrugadas + el fin de semana entero

    r_mesa = r.where(mesa, 0.0).rolling(w).sum()
    r_fin = r.where(fina, 0.0).rolling(w).sum()

    # "material" se mide contra el ruido de las barras de mesa que DE VERDAD hubo en la ventana
    barras_mesa = mesa.astype(float).rolling(w).sum()
    material = r_mesa.abs() >= u * (a / c) * np.sqrt(barras_mesa)
    disienten = np.sign(r_mesa) * np.sign(r_fin) < 0

    # si faltan barras, la ventana de w barras no empieza en la hora h0 de hace n días y no hay señal:
    # los huecos no inventan una atribución incompleta
    alineada = hora.shift(w - 1) == h0 % 24
    cond = (hora == h_decide) & habil & alineada & disienten & material

    cv, av, mv = c.to_numpy(float), a.to_numpy(float), r_mesa.to_numpy(float)
    out = []
    for i in np.flatnonzero(cond.to_numpy()):
        i = int(i)
        d = 1 if mv[i] > 0 else -1                      # a favor de la deriva de la mesa abierta
        out.append(Senal(i, d, sl=float(cv[i] - d * K * av[i]), trail=float(K * av[i]),
                         max_barras=MAX_BARRAS, tag="F041"))
    return out
