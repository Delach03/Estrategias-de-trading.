# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F102_rotacion_agotada",
    "seccion": "COMPRAS",
    "deriva_de": "F100_fuerza_propia",
    "mecanismo": (
        "Cantidad nueva: la POSICION DENTRO DEL RANGO PROPIO del cociente c/btc_c sobre 10 "
        "dias. rel = c / btc_c (misma barra); pos = (rel - rmin) / (rmax - rmin) sobre N "
        "barras. Dentro de un ciclo alcista el capital rota: entra primero al lider -el libro "
        "profundo, donde aterriza el flujo que no elige moneda- y las alts financian esa "
        "compra. Esa rotacion es visible en rel: cuando el capital se va al lider, rel baja "
        "durante dias sin que haya pasado nada en la moneda. El vendedor marginal de ese tramo "
        "es voluntario y SE AGOTA: el que vendio la alt para comprar BTC ya la vendio. Y en "
        "el extremo de la rotacion aparece el flujo de vuelta, porque la toma de ganancias en "
        "el lider busca beta mas alta y porque las mesas de valor relativo tienen el par "
        "(largo alt / corto BTC) en su mejor precio de diez dias. Del otro lado pierden dos: "
        "el que vendio la moneda abajo del rango para perseguir al lider y el corto que "
        "shorteo la debil del sector justo cuando el unico vendedor que quedaba se termino. "
        "No se arbitra porque el panel que mira todo el mundo es el precio en dolares, y en "
        "dolares -regimen alcista- esta moneda apenas se movio: la debilidad solo existe al "
        "dividir por BTC. POR QUE ESTA HIPOTESIS EXISTE (diagnostico de F100): F100 compro "
        "rel en su MAXIMO de 120 barras y su propio refuta_si dejo escrito ANTES de ver los "
        "resultados: 'la mata que el signo se invierta -que convenga comprar el MINIMO "
        "relativo-: eso seria reversion del cociente... es la hipotesis contraria y no esta'. "
        "El resultado fue E = -0,490%, exceso -1,019% por operacion, p_nulo 0,95 y 0 de 7 "
        "monedas por encima del nulo: un negativo ancho y consistente en las siete, no un "
        "fallo de una moneda. Esa es la condicion de refutacion pre-registrada disparandose, "
        "y la lectura que deja es que el cociente REVIERTE en vez de repreciarse. F102 es esa "
        "hipotesis contraria, con la medicion cambiada para que no sea el mismo codigo con "
        "max por min: no se usa una ruptura de extremo sino la posicion dentro del rango "
        "propio del cociente, el gatillo es el giro del cociente (no una ruptura de precio), "
        "y la salida es un objetivo estructural en el cociente (F100 no tenia tp). Para BTC "
        "mismo rel es constante en 1 y la amplitud es 0: no hay senal."
    ),
    "regla": (
        "En 1h, seccion COMPRAS, solo largos, con el cierre de BTCUSDT en la misma barra "
        "(btc_*). rel = c / btc_c. Sobre las N barras i-N+1..i: rmax = max(rel), "
        "rmin = min(rel). Riel de amplitud: rmax/rmin - 1 >= 0,06 (si el rango relativo es "
        "plano la posicion dentro de el es ruido). Condicion 1 (rotacion agotada, el estado): "
        "pos = (rel_i - rmin) / (rmax - rmin) <= u_pos; relativo a la historia propia de cada "
        "moneda, sin umbral absoluto y sin ranking entre monedas. Condicion 2 (gatillo): "
        "rel_i > rel_{i-6} (el cociente giro: el capital dejo de salir) Y c_i > c_{i-1} "
        "(en dolares la barra cierra al alza, para no comprar un cuchillo donde el cociente "
        "sube solo porque BTC cae mas rapido). Largo en apertura i+1, enfriamiento 24 barras "
        "(el estado es persistente; sin esto se apilan entradas del mismo evento). Calidad Q "
        "por senal, 4 chequeos: (a) pos <= 0,07 (bien abajo, no al limite); (b) vol >= "
        "mediana 20 barras que terminan en i-1; (c) tbuy/vol >= 0,52; (d) (c_i - l_i) / "
        "(h_i - l_i) >= 0,50. Con Q 3-4 colchon 1,0 ATR(14); Q=2 colchon 1,25; Q 0-1 "
        "colchon 1,50. AEL = min(l) en J_BASE=24 barras ya cerradas i-23..i (la base en "
        "dolares que quedo mientras el capital rotaba afuera). SL = AEL - colchon x ATR. "
        "Piso 1R = 0,8%, techo 1R = 5,0% (por debajo el stop se ensancha, por encima no hay "
        "senal). Objetivo estructural en el cociente: rmid = rmin + 0,5*(rmax - rmin); "
        "dtp = rmid/rel_i - 1; tp = c_i * (1 + dtp): la moneda recupera la mitad del "
        "terreno relativo perdido, conservador en regimen alcista (si BTC sube el objetivo "
        "en dolares llega antes). Riel: si dtp < 0,012 o dtp < 1,1 x d1R no hay senal. "
        "Sin trail (el premio tiene tamano definido; un trailing lo recortaria). "
        "max_barras = 240 (10 dias) como interruptor."
    ),
    "prediccion": (
        "n entre 300 y 900 en entrenamiento ALCISTA sumando las 7 altcoins (4 anos: sin "
        "derivados). Cuenta: ~103.000 barras alcistas-moneda; pos <= 0,15 cae en ~15% de las "
        "barras por definicion de posicion en el rango, el riel de amplitud conserva la "
        "mayoria en estas monedas, el giro del cociente a 6 barras ~45%, el cierre al alza "
        "~52%, y enfriamiento de 24 mas los rieles de tp/1R descartan ~75% de lo que queda "
        "-> ~0,006 senales por barra. En walk-forward (~48.000 barras) n ~ 150-450, sobre C1. "
        "E > +0,35% neto por operacion, PF >= 1,25, aciertos 46-54% con payoff ~1,4 R "
        "(R tipico 2,0-4,0%, el 0,12% pesa 3-6% de R), SR/op >= 0,25. Duracion mediana "
        "24-90 h con cola en 240. ~12-25 operaciones por moneda y ano alcista. BTC no "
        "senaliza (rel constante en 1, amplitud 0): C9 sobre 7, pidiendo >= 6. Racha "
        "perdedora esperada ~ ln(600)/ln(1/0,50) ~ 9, y hasta ~18 porque la rotacion es un "
        "evento del sector y varias monedas estan abajo del rango la misma semana."
    ),
    "refuta_si": (
        "Que el exceso no dependa de u_pos: si 0,08 no rinde mas por operacion que 0,15, lo "
        "que se cobra no es el agotamiento de la rotacion sino la beta de BTC en regimen "
        "alcista (el nulo de C8). Que siga siendo negativa como F100 CON EL SIGNO INVERTIDO: "
        "si comprar el piso del rango relativo tambien pierde contra el nulo, entonces el "
        "cociente c/btc_c no informa nada direccionalmente en 1h y la familia entera -maximo "
        "y minimo- queda cerrada. Ese es el resultado mas valioso de las tres hipotesis de "
        "esta corrida si sale negativo. Que el tp a mitad de rango no se alcance mas seguido "
        "que un objetivo del mismo tamano puesto al azar: ahi el rango relativo no actua como "
        "iman y la posicion en el rango era contabilidad. Que la ganancia venga de que BTC "
        "subio y no de que el cociente se recupero: si en las ganadoras rel al salir es igual "
        "o menor que al entrar, lo que se cobro fue el factor comun y no la rotacion. Que no "
        "dependa de N (si 48 barras rinde igual que 240, no se esta midiendo rotacion de "
        "capital sino ruido del dia). Que n no llegue a 150 en entrenamiento. Racha perdedora "
        "muy por encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 400,
    "variantes": [
        {"N": 240, "u_pos": 0.15},
        {"N": 240, "u_pos": 0.08},
    ],
}

NOMBRES_BTC = ("btc_c", "btc_close", "btc_cierre", "btc_precio", "c_btc")
AMP_MIN = 0.06
J_GIRO = 6
J_BASE = 24
VENT_VOL = 20
PISO_1R = 0.008
TECHO_1R = 0.050
K_GEO = 1.1
TP_MIN = 0.012
MAX_B = 240
ENFRIA = 24


def _btc_cierre(df):
    for nom in NOMBRES_BTC:
        if nom in df.columns:
            s = pd.to_numeric(df[nom], errors="coerce")
            if s.notna().sum() > 240:
                return s
    return None


def senales(df, N=240, u_pos=0.15):
    """df: t (ms), o, h, l, c, vol, tbuy, derivados y btc_* (BTCUSDT en la misma barra).
    Todo lo que se dice en la barra i depende solo de barras <= i."""
    cb = _btc_cierre(df)
    if cb is None:
        return []

    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    N = int(N)
    u_pos = float(u_pos)

    rel = c / cb.where(cb > 0)

    # rango relativo: max y min sobre N barras terminando en i (incluye barra i cerrada)
    rmax = rel.rolling(N, min_periods=N).max()
    rmin = rel.rolling(N, min_periods=N).min()

    amp = rmax / rmin.where(rmin > 0) - 1.0
    rspan = (rmax - rmin).where(rmax > rmin)
    pos = (rel - rmin) / rspan

    estado = (pos <= u_pos) & (amp >= AMP_MIN)
    giro = rel > rel.shift(J_GIRO)
    cierre_alza = c > c.shift(1)

    cond = (estado & giro & cierre_alza).to_numpy()

    rminv = rmin.to_numpy(float)
    rmaxv = rmax.to_numpy(float)
    posv = pos.to_numpy(float)
    relv = rel.to_numpy(float)
    hv = h.to_numpy(float)
    lv = l.to_numpy(float)
    cv = c.to_numpy(float)
    av = a.to_numpy(float)
    vlv = vol.to_numpy(float)
    agv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)
    vmv = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1).to_numpy(float)

    ult_i = -10 ** 9
    out = []

    for i in np.flatnonzero(cond):
        i = int(i)
        if i < J_BASE or i - ult_i < ENFRIA:
            continue
        ci, ai = cv[i], av[i]
        rango_i = hv[i] - lv[i]
        if not (np.isfinite(ci) and ci > 0 and np.isfinite(ai) and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        q_cal = 0
        q_cal += 1 if (np.isfinite(posv[i]) and posv[i] <= 0.07) else 0
        q_cal += 1 if vlv[i] >= vmv[i] else 0
        q_cal += 1 if agv[i] >= 0.52 else 0
        q_cal += 1 if (rango_i > 0 and (ci - lv[i]) / rango_i >= 0.50) else 0
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        ini_base = i - J_BASE + 1
        ael = float(np.min(lv[ini_base:i + 1]))
        sl = ael - colchon * ai
        if not (np.isfinite(sl) and 0 < sl < ci):
            continue
        d1r = (ci - sl) / ci
        if d1r < PISO_1R:
            d1r = PISO_1R
            sl = ci * (1.0 - d1r)
        if d1r > TECHO_1R:
            continue

        rmin_i = rminv[i]
        rmax_i = rmaxv[i]
        rel_i = relv[i]
        if not (np.isfinite(rmin_i) and np.isfinite(rmax_i) and np.isfinite(rel_i) and rel_i > 0):
            continue
        rmid = rmin_i + 0.5 * (rmax_i - rmin_i)
        dtp = rmid / rel_i - 1.0
        if not (np.isfinite(dtp) and dtp >= TP_MIN and dtp >= K_GEO * d1r):
            continue
        tp = ci * (1.0 + dtp)

        out.append(Senal(i, 1, sl=float(sl), tp=float(tp), max_barras=MAX_B, tag="F102"))
        ult_i = i

    return out
