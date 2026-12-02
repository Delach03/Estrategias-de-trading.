"""F039 — El sábado a las 16:00 UTC no hay nadie en la mesa, y F034 lo cuenta como ventana líquida.

Rama de F034_turno. Entrenamiento 2020-23 de la madre: n=794, E=+1,085%, PF=1,38, acierto 50%,
SR/op +0,118, DSR 0,73, p_nulo 0,00, 7/8 monedas sobre el nulo; falla solo C3 (Deflated Sharpe).
Lados simétricos (largo +0,961%, corto +1,194%), positiva en los tres regímenes.

QUÉ CAMBIA Y POR QUÉ

La madre define sus dos poblaciones con el RELOJ solo: "barras que abren 12:00 y 16:00 UTC" = mesas
de EE.UU., CME y cobertura de ETF; "barras que abren 00:00 y 04:00 UTC" = apalancado con el libro
fino. El reloj alcanza de lunes a viernes. El sábado y el domingo a las 16:00 UTC el CME está
cerrado, las mesas no están, los creadores de mercado no reponen inventario y los ETF no crean ni
rescatan: es exactamente la misma población fina de la madrugada, con el mismo libro de juguete.
F034 le pone la etiqueta "líquida" a esas barras. En una ventana de 10 días hay ~2,9 días de fin de
semana: casi 3 de cada 10 barras de su acumulado "líquido" miden lo contrario de lo que la etiqueta
dice, y la señal es una CONTRADICCIÓN DE SIGNO entre dos acumulados, el objeto más sensible que hay
a que una parte de los datos esté del lado equivocado.

Esto no es calibrar un umbral: es corregir cuál es la población. El mecanismo nunca habló de horas,
habló de QUIÉN estaba en la mesa, y eso lo determinan el reloj y el calendario juntos. Tres cambios,
los tres del mismo principio:

1. Ventana líquida = barras que abren h0 y h0+4 UTC SOLO de lunes a viernes. Es la única ventana
   donde el capital que fija el precio de referencia estuvo efectivamente operando.
2. Ventana fina = las barras que abren 00:00 y 04:00 de cualquier día MÁS EL FIN DE SEMANA ENTERO.
   El sábado y el domingo no hay una hora en que haya mesa: las 24 h son ventana fina. El fin de
   semana no se descarta —sería tirar el dato más limpio de "apalancado solo"— se reclasifica donde
   el mecanismo lo pone.
3. No se abre posición cuyo primer día no tenga sesión de TradFi. La tesis de la madre es que el
   atrapado "tiene que enfrentar la próxima sesión": entrando el sábado a las 00:00 UTC no hay
   próxima sesión, hay 48 h más del mismo libro fino que creó el desajuste, y la tenencia de 5 días
   se consume en la ventana que no decide nada. Se excluyen las entradas de sábado y domingo (las
   barras que deciden a las 20:00 del viernes y del sábado).

Como la ventana líquida ya no tiene 2 barras por día sino 2 por día HÁBIL, el umbral de
materialidad se normaliza con la cantidad de barras líquidas que de verdad hubo en la ventana
(√(barras contadas) en vez de √(2n) a ciegas): si la madre comparaba su acumulado contra el ruido de
20 barras cuando en realidad lo formaban ~14, el umbral era más exigente de lo que decía ser, y de
nuevo no es un ajuste sino la misma corrección de etiqueta aplicada a la escala.

Quién pierde, dicho con esta partición: el apalancado que corrió el libro cuando no había nadie
—de madrugada cualquier día, o a cualquier hora del fin de semana— contra la deriva que las mesas
venían imprimiendo en sus propias horas y en sus propios días. El lunes (o el día hábil siguiente)
vuelve el flujo lento y encuentra el precio donde él no lo dejó. Aproximación aceptada: el CME
reabre domingo 22:00 UTC y cierra viernes 21:00 UTC, así que la barra que abre 20:00 el domingo es
mixta; no se usa para clasificar porque no pertenece a ninguna de las dos ventanas.

Qué NO es. No es F002_finde, que murió: F002 apostaba a la REVERSIÓN del movimiento del fin de
semana una vez terminado, filtrada por volumen bajo, con n=45 y E=-1,275%. Acá el fin de semana no
se opera ni se fadea: se USA COMO MEDICIÓN de la ventana fina, la dirección la da la ventana de
mesa abierta y se operan todos los días hábiles, no 52 veces al año. No es un filtro de calendario
agregado a la madre: cambia de qué subconjunto sale cada uno de los dos acumulados que forman la
señal, incluida su escala. Y no es momentum de n días: la suma de las dos ventanas puede ser cero.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F039_turno_mesa",
    "deriva_de": "F034_turno",
    "mecanismo": "F034 define sus dos poblaciones con el reloj solo, y el reloj alcanza de lunes a "
                 "viernes: el sábado y el domingo a las 16:00 UTC el CME está cerrado, las mesas no están, "
                 "los creadores de mercado no reponen inventario y los ETF no crean ni rescatan, o sea que "
                 "son la misma población fina de la madrugada. La madre las etiqueta 'líquidas': en una "
                 "ventana de 10 días hay ~2,9 de fin de semana, casi 3 de cada 10 barras de su acumulado "
                 "miden lo contrario de lo que la etiqueta dice, y la señal es una contradicción DE SIGNO "
                 "entre dos acumulados, lo más sensible que hay a que parte del dato esté del lado "
                 "equivocado. Esta rama corrige la población, que es lo que el mecanismo siempre nombró "
                 "(quién estaba en la mesa, no qué hora era): la ventana líquida son las horas de mesa de "
                 "los días hábiles; la fina son las madrugadas MÁS el fin de semana entero —el dato más "
                 "limpio de 'apalancado solo', que se reclasifica en vez de descartarse—; y no se abre "
                 "posición cuyo primer día no tenga sesión de TradFi, porque la tesis es que el atrapado "
                 "tiene que ENFRENTAR la próxima sesión y entrando el sábado no hay ninguna, hay 48 h más "
                 "del mismo libro fino. Pierde el que corrió el libro cuando no había nadie, de madrugada "
                 "o el fin de semana, contra la deriva que las mesas imprimían en sus propias horas y "
                 "días; el día hábil siguiente el flujo lento encuentra el precio donde él no lo dejó.",
    "regla": "En 4h: retorno intrabarra log(c/o) acumulado de los últimos n días en la ventana de MESA "
             "ABIERTA (barras que abren h0 y h0+4 UTC, solo lunes a viernes) y en la ventana FINA "
             "(barras que abren 00:00 y 04:00 de días hábiles más todas las barras de sábado y domingo). "
             "En la barra que abre 20:00 UTC, si los dos acumulados tienen signo OPUESTO, el de mesa "
             "abierta vale al menos u·ATR/c·√(barras de mesa efectivamente contadas) y el día siguiente "
             "es hábil, entrar en la apertura de las 00:00 en el sentido de la ventana de mesa; stop y "
             "trailing de 4 ATR, vigencia 30 barras (5 días), como la madre.",
    "prediccion": "E > +1,4% neto por operación sumando las 8 monedas en LOS DOS tramos, contra +1,085% "
                  "de la madre: se saca ~29% de barras mal etiquetadas de un comparador de signos y las "
                  "entradas sin sesión por delante. n >= 450 (la madre hizo 794 y acá se pierden las "
                  "entradas de sábado y domingo, ~2/7 de los días de decisión). Exceso sobre entradas al "
                  "azar de igual dirección y duración > +1,4% con p < 0,05 y en al menos 6 de las 8 "
                  "monedas; SR/op >= 0,20. Los dos lados positivos y de tamaño parecido.",
    "refuta_si": "La mata que E no supere a la madre: si etiquetar bien el fin de semana no cambia nada, "
                 "entonces la partición de F034 no estaba separando dos poblaciones de participantes sino "
                 "capturando una regularidad horaria cualquiera, y el mecanismo entero queda sin sostén. "
                 "La mata que el exceso sobre el nulo sea <= 0. La mata que las entradas excluidas "
                 "(sábado y domingo) hubieran sido las MEJORES de la madre, que invertiría el argumento: "
                 "ahí lo que paga es el desajuste que se amplifica sin mesa, no el relevo del flujo lento. "
                 "Y la mata que la variante h0=8 (sesión europea) rinda lo mismo que h0=12: si cualquier "
                 "partición del día hábil sirve, lo que hay es ruido con calendario.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"n": 10, "u": 0.6, "h0": 12},
                  {"n": 20, "u": 0.6, "h0": 12},
                  {"n": 10, "u": 1.0, "h0": 12},
                  {"n": 10, "u": 0.6, "h0": 8}],
}

BARRAS_DIA = 6          # 24 h / 4 h
H_FINA = (0, 4)         # abren 00:00 y 04:00 UTC: sin TradFi en la mesa ningún día
H_DECIDE = 20           # la barra que abre 20:00 cierra 00:00: el último cierre del día UTC
SIN_MESA = (5, 6)       # sábado y domingo: no hay una sola hora con mesa abierta
VISPERA = (4, 5)        # decidir el viernes o el sábado a las 20:00 = entrar sin sesión por delante
K = 4.0                 # stop y trailing: 5 días de tenencia necesitan aire (igual que la madre)
MAX_BARRAS = 30         # 5 días: lo que tarda el flujo lento en imponerse (igual que la madre)


def senales(df, n, u, h0):
    """df: t (ms, apertura de la barra), o, h, l, c, vol, tbuy y derivados. Todo con barras <= i."""
    o, c = df["o"], df["c"]
    a = atr(df)
    r = np.log(c / o)                                   # retorno producido DENTRO de la barra
    ts = pd.to_datetime(df["t"], unit="ms", utc=True)
    hora, dia = ts.dt.hour, ts.dt.dayofweek              # 0 = lunes ... 6 = domingo
    w = BARRAS_DIA * n                                  # la ventana de n días, en barras

    habil = ~dia.isin(SIN_MESA)
    mesa = hora.isin((h0, h0 + 4)) & habil              # el capital que fija la referencia, operando
    fina = hora.isin(H_FINA) | ~habil                   # madrugadas + el fin de semana entero
    r_mesa = r.where(mesa, 0.0).rolling(w).sum()
    r_fin = r.where(fina, 0.0).rolling(w).sum()

    # "material" se mide contra el ruido de las barras de mesa que DE VERDAD hubo en la ventana, no
    # contra las que habría si todos los días fueran hábiles
    barras_mesa = mesa.astype(float).rolling(w).sum()
    sigma = (a / c) * np.sqrt(barras_mesa)
    disienten = np.sign(r_mesa) * np.sign(r_fin) < 0
    material = r_mesa.abs() >= u * sigma
    hay_relevo = ~dia.isin(VISPERA)                     # mañana hay sesión que enfrentar

    # si faltan barras, la ventana no empieza en la barra de las 00:00 y no hay señal: los huecos no
    # inventan una atribución incompleta
    alineada = hora.shift(w - 1) == 0
    cond = (hora == H_DECIDE) & alineada & hay_relevo & disienten & material

    cv, av, mv = c.to_numpy(float), a.to_numpy(float), r_mesa.to_numpy(float)
    out = []
    for i in np.flatnonzero(cond.to_numpy()):
        i = int(i)
        d = 1 if mv[i] > 0 else -1                      # a favor de la ventana de mesa abierta
        out.append(Senal(i, d, sl=float(cv[i] - d * K * av[i]), trail=float(K * av[i]),
                         max_barras=MAX_BARRAS, tag="F039"))
    return out
