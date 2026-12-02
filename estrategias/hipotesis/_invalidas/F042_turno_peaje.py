"""F042 — Al que empujó de noche no lo echa el precio: lo echa el alquiler que paga cada 8 horas.

Rama de F039_turno_mesa. Entrenamiento 2020-23 de la madre: n=763, E=+0,952%, PF=1,35, acierto 51%,
SR/op +0,115, DSR 0,66, p_nulo 0,00, 6/8 monedas sobre el nulo; falla solo C3 (Deflated Sharpe).

QUÉ CAMBIA Y POR QUÉ

La madre afirma que la cohorte que corrió el libro fino "tiene que enfrentar la próxima sesión", y
deja sin contestar por qué habría de SALIR. Enfrentar una pérdida latente no obliga a nada: el
apalancado puede aguantar, promediar o esperar, y de hecho es lo que suele hacer (eso es el efecto
disposición, y por el lado del precio ya se exploró hasta F033). En un perpetuo hay un solo
mecanismo que convierte una posición incómoda en una salida FORZADA sin necesidad de tocar el stop:
el funding. Cada 8 horas el lado cargado transfiere efectivo al otro lado. No es una opinión ni una
señal de sentimiento: es un débito en la cuenta de margen que corre mientras la posición esté
abierta y que, en una posición apalancada en pérdida latente, come el colateral que la sostiene.

Esta rama agrega al mecanismo la única pieza que explica la salida, y la agrega ATRIBUIDA como la
madre atribuye el retorno: no el nivel de funding de la moneda —eso ya se probó y no pasó (S5 como
filtro, F007 con oi, F010 comparando precio contra carry, F015 con tendencia)— sino el peaje que
pagó ESPECÍFICAMENTE la cohorte que la hipótesis acusa. El cálculo es directo y no existía en
ninguna de esas: cada noche (o cada día de fin de semana, que en F039 es noche entera) tiene un lado
que empujó —el signo del retorno de sus barras finas— y una tasa liquidada a las 08:00 UTC, que es
la que se le cobra justamente al que entró de madrugada y siguió ahí. El producto signo × tasa es el
alquiler que esa cohorte pagó, con signo: positivo = pagó, negativo = cobró. Sumado sobre las n
noches de la ventana da cuánto lleva pagando la población que vamos a apretar.

El estado que se opera es el de la cohorte que está en el peor lugar posible: empujó el libro cuando
no había nadie, en contra de la deriva que las mesas venían imprimiendo, y encima paga por seguir
ahí. Si en cambio esa cohorte COBRA funding, el mecanismo se cae solo: tiene subsidio para aguantar,
el tiempo juega a su favor y la pérdida latente no la fuerza a nada. Ese subconjunto —que la madre
opera igual— es el que esta rama saca.

Dos decisiones de medición que el mecanismo pide y no son calibración:

1. La dirección de la cohorte nocturna se cuenta por NOCHES, no por tamaño del movimiento: votos
   (+1 / −1) en vez del acumulado de precio de la madre. El funding se cobra por período y por
   nominal, no por porcentaje recorrido: cada noche es una cohorte que paga su peaje, y pesarlas por
   cuántos puntos movieron el precio mezcla dos escalas distintas. Es la medición que hace juego con
   el peaje.
2. El umbral es relativo a la propia moneda: el peaje acumulado tiene que ser al menos f veces lo
   que esa moneda cobra NORMALMENTE por período (media móvil de 30 días del valor absoluto del
   funding) multiplicado por las noches contadas. Nunca un umbral absoluto: cada perpetuo tiene su
   nivel y su signo medio.

Qué cuesta: el funding existe desde 2020-09 para BTC y 2021-12 para las otras siete, así que esta
rama se juzga con ~2 años de entrenamiento y no con 4, igual que F038. Se acepta a cambio de la
única pieza que explica por qué la cohorte sale en vez de aguantar. Y una nota de prudencia en la
medición: una noche sin dato de funding cuenta como peaje CERO, lo que subestima el alquiler y hace
el umbral más difícil de pasar, nunca más fácil.

Quién pierde, dicho completo: el que de madrugada —o un sábado, que no tiene horas con mesa— corrió
el libro en contra de la deriva de las mesas, quedó en pérdida latente y además le paga alquiler al
otro lado cada 8 horas. El día hábil siguiente vuelve el flujo lento, encuentra el precio donde él
no lo dejó, y el colateral que le queda para discutirlo se achica en cada liquidación de funding.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F042_turno_peaje",
    "deriva_de": "F039_turno_mesa",
    "mecanismo": "F039 dice que la cohorte que corrió el libro fino 'tiene que enfrentar la próxima "
                 "sesión' y no contesta por qué habría de SALIR: una pérdida latente no obliga a nada, el "
                 "apalancado aguanta o promedia (efecto disposición, ya explorado por el lado del precio "
                 "hasta F033). En un perpetuo hay un solo mecanismo que convierte una posición incómoda en "
                 "salida forzada sin tocar el stop: el funding, un débito en la cuenta de margen cada 8 h "
                 "que come el colateral que sostiene la posición. Esta rama agrega esa pieza ATRIBUIDA "
                 "igual que la madre atribuye el retorno: no el nivel de funding de la moneda (eso ya "
                 "falló como filtro en S5, con oi en F007, contra el carry en F010 y con tendencia en "
                 "F015) sino el peaje que pagó ESPECÍFICAMENTE la cohorte acusada. Cada noche —o cada día "
                 "de fin de semana, que en F039 es noche entera— tiene un lado que empujó, el signo del "
                 "retorno de sus barras finas, y una tasa liquidada a las 08:00 UTC, que es la que se le "
                 "cobra al que entró de madrugada y siguió ahí: signo × tasa es su alquiler con signo, y "
                 "sumado sobre las n noches dice cuánto lleva pagando la población que vamos a apretar. Se "
                 "opera solo cuando esa cohorte PAGA; si cobra funding tiene subsidio para aguantar, el "
                 "tiempo juega a su favor y el mecanismo se cae, y ese subconjunto —que la madre opera "
                 "igual— es el que esta rama saca. La dirección nocturna se cuenta por NOCHES (votos "
                 "+1/−1) y no por tamaño del movimiento, porque el funding se cobra por período y por "
                 "nominal, no por porcentaje recorrido: es la medición que hace juego con el peaje.",
    "regla": "En 4h: deriva de MESA = retorno intrabarra log(c/o) acumulado de los últimos n días en las "
             "barras que abren h0 y h0+4 UTC de lunes a viernes. Por cada día de la ventana, voto "
             "nocturno = signo del retorno de sus barras finas (00:00 y 04:00 en días hábiles; las 6 "
             "barras en sábado y domingo) y peaje = voto × tasa de funding liquidada a las 08:00 UTC de "
             "ese día. En la barra que abre 20:00 UTC, si la suma de votos tiene signo OPUESTO a la deriva "
             "de mesa, la deriva de mesa vale al menos u·ATR/c·√(barras de mesa contadas), el peaje "
             "acumulado es POSITIVO y vale al menos f veces el funding absoluto normal de 30 días de la "
             "moneda por cada noche contada, y el día siguiente es hábil: entrar en la apertura de las "
             "00:00 en el sentido de la MESA; stop y trailing de 4 ATR, vigencia 30 barras (5 días), como "
             "la madre.",
    "prediccion": "n entre 120 y 350 (hay funding desde 2020-09 en BTC y 2021-12 en las otras siete: ~2 "
                  "años de entrenamiento, no 4, y además se descartan las noches en que la cohorte cobra) "
                  "y E > +1,8% neto por operación sumando las 8 monedas en LOS DOS tramos, contra +0,952% "
                  "de la madre: si el peaje es lo que fuerza la salida, la E por operación tiene que SUBIR "
                  "aunque n baje. Exceso sobre entradas al azar de igual dirección y duración > +1,5% con "
                  "p < 0,05 y en al menos 6 de las 8 monedas; SR/op >= 0,20. Y el número que de verdad "
                  "juzga el mecanismo: E mayor que la de la madre restringida al MISMO subperíodo con dato "
                  "(2022-2023). Los dos lados positivos.",
    "refuta_si": "La mata que E no supere a la madre sobre el período con dato: ahí el alquiler que paga la "
                 "cohorte nocturna no explica su salida y lo que F039 cobra es otra cosa. La mata, sobre "
                 "todo, que el subconjunto DESCARTADO —noches en que la cohorte que empujó COBRA "
                 "funding— rinda igual o mejor que el conservado: eso invertiría el mecanismo entero, "
                 "porque querría decir que al apalancado nocturno lo liquida el precio y el carry es "
                 "irrelevante, o peor, que el funding solo marca de qué lado está la multitud. La mata que "
                 "el exceso sobre el nulo sea <= 0, o que no llegue a C1 con f = 0,5 (si con el umbral más "
                 "laxo no hay 60 operaciones, el estado es demasiado raro para medirlo con dos años).",
    "tf": "4h",
    "calentamiento": 500,
    "variantes": [{"n": 10, "u": 0.6, "f": 1.0, "h0": 12},
                  {"n": 10, "u": 0.6, "f": 0.5, "h0": 12},
                  {"n": 10, "u": 0.6, "f": 2.0, "h0": 12},
                  {"n": 10, "u": 0.6, "f": 1.0, "h0": 8}],
}

BARRAS_DIA = 6          # 24 h / 4 h
H_FINA = (0, 4)         # abren 00:00 y 04:00 UTC: sin TradFi en la mesa ningún día
H_DECIDE = 20           # la barra que abre 20:00 cierra 00:00: el último cierre del día UTC
SIN_MESA = (5, 6)       # sábado y domingo: no hay una sola hora con mesa abierta
VISPERA = (4, 5)        # decidir el viernes o el sábado a las 20:00 = entrar sin sesión por delante
OFFSET_F = 3            # 3 barras antes de la de 20:00 abre la de 08:00, que trae la tasa de las 08:00
H_FUNDING = 8           # la liquidación que paga el que entró de madrugada y siguió ahí
V_BASE = 180            # 30 días: el peaje NORMAL por período de esta moneda
K = 4.0                 # stop y trailing: 5 días de tenencia necesitan aire (igual que la madre)
MAX_BARRAS = 30         # 5 días: lo que tarda el flujo lento en imponerse (igual que la madre)


def senales(df, n, u, f, h0):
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

    # dirección: la deriva que imprimieron las mesas en sus propias horas y días (igual que la madre)
    r_mesa = r.where(mesa, 0.0).rolling(w).sum()
    barras_mesa = mesa.astype(float).rolling(w).sum()
    material = r_mesa.abs() >= u * (a / c) * np.sqrt(barras_mesa)

    # una noche = un lado que empujó el libro fino. Evaluado en la barra de las 20:00, la ventana de
    # BARRAS_DIA cubre el día entero y la máscara fina deja solo sus barras sin mesa.
    voto = np.sign(r.where(fina, 0.0).rolling(BARRAS_DIA).sum())
    # el alquiler que le cobraron a ESA cohorte: la tasa liquidada a las 08:00 del mismo día, que paga
    # el que entró de madrugada y siguió ahí. Positivo = pagó; negativo = cobró y tiene subsidio.
    tasa = df["funding"].shift(OFFSET_F).where(hora.shift(OFFSET_F) == H_FUNDING)
    noche = hora == H_DECIDE
    # una noche sin dato cuenta como peaje cero: subestima el alquiler, nunca lo exagera
    peaje = (voto * tasa).where(noche, 0.0).fillna(0.0).rolling(w).sum()
    votos = voto.where(noche, 0.0).rolling(w).sum()
    noches = noche.astype(float).rolling(w).sum()

    # lo normal por período en esta moneda: mientras no haya funding el umbral es NaN, la comparación
    # da False y no hay señal (no se opera una cohorte cuyo costo no se puede medir)
    normal = df["funding"].abs().rolling(V_BASE, min_periods=V_BASE // 2).mean()
    paga = (peaje > 0) & (peaje >= f * normal * noches)

    disienten = np.sign(r_mesa) * votos < 0             # las noches empujaron contra las mesas
    hay_relevo = ~dia.isin(VISPERA)                     # mañana hay sesión que enfrentar

    # si faltan barras, la ventana no empieza en la barra de las 00:00 y no hay señal: los huecos no
    # inventan una atribución incompleta
    alineada = hora.shift(w - 1) == 0
    cond = (noche & alineada & hay_relevo & disienten & material & paga)

    cv, av, mv = c.to_numpy(float), a.to_numpy(float), r_mesa.to_numpy(float)
    out = []
    for i in np.flatnonzero(cond.to_numpy()):
        i = int(i)
        d = 1 if mv[i] > 0 else -1                      # a favor de la deriva de la mesa abierta
        out.append(Senal(i, d, sl=float(cv[i] - d * K * av[i]), trail=float(K * av[i]),
                         max_barras=MAX_BARRAS, tag="F042"))
    return out
