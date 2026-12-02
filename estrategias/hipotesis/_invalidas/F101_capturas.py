# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F101_capturas",
    "seccion": "COMPRAS",
    "deriva_de": "F098_no_cede",
    "mecanismo": (
        "Cantidad nueva: el PAR DE CAPTURAS alza/baja de la moneda medida contra BTC, calculado "
        "hora por hora sobre una ventana deslizante. sub = suma(rc en barras con rb > 0) / "
        "suma(rb en barras con rb > 0); baj = suma(rc en barras con rb < 0) / suma(rb en "
        "barras con rb < 0). Es la medida estandar de upside/downside capture de la gestion de "
        "carteras, aplicada contra la propia historia de la moneda y no como ranking entre "
        "monedas. Una correccion de BTC es un shock del factor comun y el flujo que la ejecuta "
        "es mecanico y ciego a la moneda: liquidaciones en cuenta cruzada que venden la cartera "
        "entera, cestas de alts que se venden enteras, y market makers de altcoin que cubren "
        "inventario vendiendo lo que tienen a mano. Ese flujo vende la alt a un precio fijado "
        "por BTC. Si durante tres dias la moneda tomo toda la subida del factor y casi nada de "
        "la bajada, la unica explicacion compatible es que hay un comprador que no mira a BTC "
        "sosteniendo el bid: un programa de acumulacion que se ejecuta repartido en dias para no "
        "mover el precio (tesoreria, fondo, inclusion en un indice, un sumidero de oferta). Un "
        "programa asi es persistente por construccion -si pudiera comprar todo de golpe lo "
        "haria-, y eso es lo que hace que la asimetria de ayer informe sobre la de manana. Del "
        "otro lado pierde el que usa la moneda como proxy de BTC: el que la vende para cubrir "
        "delta y el corto que la shortea por extendida, que siguen entregando inventario a un "
        "bid que no es del factor. QUE DEL DIAGNOSTICO DE F098 LLEVO ACA: F098 midio esta "
        "misma economia con el mejor resultado por operacion de la biblioteca (E = +2,458%, "
        "PF 3,68, SR/op 0,581, exceso +1,445%) y murio por C1 con n = 13. El defecto es de "
        "medicion, no de idea: F098 exigia un EVENTO -un pico de BTC, un valle posterior, una "
        "caida >= 1,2 sigma*sqrt(span), un giro de 3 cierres- y los eventos son raros. La "
        "asimetria de captura es un ESTADO, esta presente la mayor parte del tiempo y se mide "
        "hora por hora, asi que da dos ordenes de magnitud mas de muestra con el mismo "
        "mecanismo. Y cambia el gatillo: F098 esperaba a que BTC girara; aca se entra MIENTRAS "
        "el factor todavia empuja hacia abajo y el libro de la moneda se niega, que es cuando "
        "la ausencia de oferta se ve y no cuando ya la vio todo el mundo. Para BTC mismo baj "
        "vale 1 exacta contra si mismo y el gatillo (rb < 0 y rc > 0) es imposible: BTC no "
        "genera senales por construccion. No es F100_fuerza_propia: alli el estado es un "
        "maximo relativo de dias sin particion por signo y el gatillo es un cierre sobre el "
        "maximo previo; aca el estado es la asimetria medida al partir la ventana y el gatillo "
        "es la barra activa de presion del factor."
    ),
    "regla": (
        "En 1h, seccion COMPRAS, solo largos, con el cierre de BTCUSDT en la misma barra "
        "(btc_*). lb = log(btc_c), lc = log(c), rb = lb.diff(), rc = lc.diff(). Sobre las W "
        "barras i-W+1..i: U = barras con rb > 0, D = barras con rb < 0. Rieles de medicion "
        "(no filtros de la idea): len(U) >= 20, len(D) >= 20, suma(rb en U) >= 0,02, "
        "suma(rb en D) <= -0,02. Par de capturas: sub = suma(rc en U) / suma(rb en U); "
        "baj = suma(rc en D) / suma(rb en D) (denominador negativo; baj > 0 cayo, baj < 0 "
        "subio). Condicion 1 (par de capturas, asimetria): baj <= u_baj Y sub >= 0,90. "
        "Referencia de lo normal: con beta 1,0-1,4 lo esperable es sub ~ baj ~ 1,0-1,4; "
        "pedir baj <= 0,60 con sub >= 0,90 es un desvio grande del comportamiento propio. "
        "Condicion 2 (gatillo, absorcion vistiendose): rb_i < 0 (factor empuja abajo) Y "
        "rc_i > 0 (moneda cierra arriba) Y (c_i - l_i)/(h_i - l_i) >= 0,50 (cerro en la "
        "mitad alta del rango). Largo en apertura i+1, enfriamiento 8 barras. Las dos "
        "condiciones son las dos mitades de una sola cantidad (el par de capturas), que el "
        "metodo cuenta como UNA: COMPRAS exige >= 150 operaciones. Calidad Q por senal, 4 "
        "chequeos: (a) baj <= 0,5 x u_baj (asimetria profunda); (b) vol >= mediana 20 barras "
        "que terminan en i-1; (c) tbuy/vol >= 0,55; (d) sub >= 1,10 (toma toda la subida). "
        "Con Q 3-4 colchon 1,0 ATR(14); Q=2 colchon 1,25; Q 0-1 colchon 1,50. AEL = min(l) "
        "en J_BASE=24 barras ya cerradas i-23..i (la base que la moneda defendio durante el "
        "ultimo dia de presion del factor). SL = AEL - colchon x ATR. Piso 1R = 0,7%, techo "
        "1R = 4,5% (por debajo el stop se ensancha, por encima no hay senal). Sin tp: un "
        "programa de ejecucion no tiene un precio objetivo legible, la operacion dura lo que "
        "dure el movimiento. trail = 1,0 x (c_i - SL) (devuelve 1 R desde el mejor precio). "
        "max_barras = 168 (7 dias) como interruptor de emergencia."
    ),
    "prediccion": (
        "n entre 300 y 900 en entrenamiento ALCISTA sumando las 7 altcoins (4 anos: sin "
        "derivados). Cuenta: ~103.000 barras alcistas-moneda; el estado asimetrico (baj <= "
        "0,60 con sub >= 0,90) cae en ~8-15% de las barras (~1,5 sigma del par de capturas "
        "estimado sobre ~25 horas por lado), y dentro del estado el gatillo (barra de BTC a "
        "la baja + moneda al alza + cierre en la mitad alta) aparece en ~12% de las barras; "
        "enfriamiento y rieles de 1R descartan ~45% -> ~0,005 senales por barra. En "
        "walk-forward (~48.000 barras) n ~ 150-450, sobre C1 (100). E > +0,35% neto por "
        "operacion, PF >= 1,25, aciertos 38-46% con payoff ~1,9 R (salida por trailing: "
        "pocas ganadoras largas; R tipico 1,5-3,0% y el 0,12% pesa 4-8% de R), SR/op >= "
        "0,25. Duracion mediana 20-70 h con cola en 168. ~12-25 operaciones por moneda y "
        "ano alcista. BTC no senaliza: baj vale 1 exacta contra si mismo y el gatillo "
        "(rb < 0 y rc > 0) es imposible. C9 sobre 7, pidiendo >= 6. Racha perdedora "
        "esperada ~ ln(500)/ln(1/0,58) ~ 11, y hasta ~20 porque el gatillo es una barra de "
        "BTC y varias monedas la cumplen la misma hora."
    ),
    "refuta_si": (
        "La prueba central: que el retorno relativo simple de 3 dias (suma(rc) - suma(rb), "
        "sin partir por el signo de BTC) rinda lo mismo o mas. Si eso pasa, lo que se cobra "
        "es fuerza relativa de 3 dias -primo del momentum entre monedas a 7/28 dias, ya "
        "medido aca como incapaz de ganarle al azar- y la ASIMETRIA no aporta nada: la "
        "hipotesis queda muerta aunque el P&L sea positivo. Que el exceso no dependa de "
        "u_baj: con u_baj = 1,3 (lo normal de una beta > 1) esto es comprar cualquier barra "
        "verde de alt en una hora roja de BTC, que es casi el nulo de C8. Si 0,45 no rinde "
        "mas por operacion que 0,60, la captura no informa. Que sub >= 0,90 no aporte: si "
        "quitarlo rinde igual, lo que se mide no es un comprador presente sino una moneda "
        "dormida, y eso ya se midio como falso aca ('lo quieto sigue quieto'). Que la mayoria "
        "salga por trailing con menos de 1 R de ganancia: ahi no hay ningun programa "
        "ejecutandose en dias y la asimetria era un dato de una ventana. Que casi todo salga "
        "por SL: la base que la moneda defendio mientras el factor empujaba, mas el colchon, "
        "tendria que contener si de verdad no hay oferta. Que n no llegue a 150 (el defecto "
        "exacto que mato a F098 con n = 13). Racha perdedora muy por encima de 20 con R "
        "medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 240,
    "variantes": [
        {"W": 72, "u_baj": 0.60},
        {"W": 72, "u_baj": 0.45},
    ],
}

NOMBRES_BTC = ("btc_c", "btc_close", "btc_cierre", "btc_precio", "c_btc")
SUB_MIN = 0.90
N_LADO = 20
S_MIN = 0.02
VENT_VOL = 20
J_BASE = 24
PISO_1R = 0.007
TECHO_1R = 0.045
K_TRAIL = 1.0
MAX_B = 168
ENFRIA = 8


def _btc_cierre(df):
    for nom in NOMBRES_BTC:
        if nom in df.columns:
            s = pd.to_numeric(df[nom], errors="coerce")
            if s.notna().sum() > 72:
                return s
    return None


def senales(df, W=72, u_baj=0.60):
    """df: t (ms), o, h, l, c, vol, tbuy, derivados y btc_* (BTCUSDT en la misma barra).
    Todo lo que se dice en la barra i depende solo de barras <= i."""
    cb = _btc_cierre(df)
    if cb is None:
        return []

    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    W = int(W)
    u_baj = float(u_baj)

    lb = np.log(cb)
    lc = np.log(c)
    rb = lb.diff()
    rc = lc.diff()

    rbv = rb.to_numpy(float)
    rcv = rc.to_numpy(float)
    hv = h.to_numpy(float)
    lv = l.to_numpy(float)
    cv = c.to_numpy(float)
    av = a.to_numpy(float)
    vlv = vol.to_numpy(float)
    agv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)
    vmv = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1).to_numpy(float)

    n_bar = len(cv)
    ult_i = -10 ** 9
    out = []

    for i in range(W, n_bar):
        # filtro rapido por el gatillo antes de computar el estado
        if not (np.isfinite(rbv[i]) and rbv[i] < 0):
            continue
        if not (np.isfinite(rcv[i]) and rcv[i] > 0):
            continue
        rango_i = hv[i] - lv[i]
        if not (rango_i > 0 and (cv[i] - lv[i]) / rango_i >= 0.50):
            continue
        if i - ult_i < ENFRIA:
            continue
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and ci > 0 and np.isfinite(ai) and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        # par de capturas sobre la ventana W
        ini = i - W + 1
        rb_win = rbv[ini:i + 1]
        rc_win = rcv[ini:i + 1]

        mask_u = rb_win > 0
        mask_d = rb_win < 0
        if mask_u.sum() < N_LADO or mask_d.sum() < N_LADO:
            continue

        sum_rb_u = rb_win[mask_u].sum()
        sum_rb_d = rb_win[mask_d].sum()
        sum_rc_u = rc_win[mask_u].sum()
        sum_rc_d = rc_win[mask_d].sum()

        if not (sum_rb_u >= S_MIN and sum_rb_d <= -S_MIN):
            continue

        sub = sum_rc_u / sum_rb_u
        baj = sum_rc_d / sum_rb_d   # denominador negativo: baj > 0 cayo, baj < 0 subio

        if not (sub >= SUB_MIN and baj <= u_baj):
            continue

        q_cal = 0
        q_cal += 1 if baj <= 0.5 * u_baj else 0
        q_cal += 1 if vlv[i] >= vmv[i] else 0
        q_cal += 1 if agv[i] >= 0.55 else 0
        q_cal += 1 if sub >= 1.10 else 0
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

        trail = K_TRAIL * (ci - sl)
        out.append(Senal(i, 1, sl=float(sl), trail=float(trail), max_barras=MAX_B, tag="F101"))
        ult_i = i

    return out
