# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F099_rezago",
    "seccion": "COMPRAS",
    "mecanismo": (
        "Cantidad nueva: la BRECHA BETA, lo que le falta a la moneda para haber seguido a BTC. "
        "brecha = beta x (log BTC_i - log BTC_{i-M}) - (log c_i - log c_{i-M}), con beta por "
        "minimos cuadrados rodantes sobre los retornos horarios de las 240 barras ANTERIORES al "
        "impulso (desplazada M barras, para no estimar la beta con el tramo que se esta midiendo). "
        "BTC explica ~74% del movimiento de las 8 monedas y es el unico libro donde aterriza el "
        "flujo macro, el de los ETF y el de las mesas grandes; cuando ese libro mueve el precio "
        "hacia arriba, el precio de equilibrio de cada altcoin cambia en el instante, pero su "
        "precio OBSERVADO no, porque actualizarlo exige que alguien cruce el spread en un libro "
        "fino. No es latencia informativa sino tiempo de rotacion de capital: las decisiones de "
        "asignacion las toman personas y mandatos en horas. El par largo-alt / corto-BTC que "
        "cerraria la brecha paga dos spreads, dos comisiones, dos funding, margen en dos patas e "
        "impacto en el libro fino de la altcoin. Pierden dos: el que rota al reves justo antes del "
        "relevo (vende la alt para comprar al lider mientras el lider sube) y el que deja oferta "
        "pasiva apoyada en un precio que BTC ya invalido. La brecha es el residuo del factor "
        "comun: vale 0 si la moneda hizo lo que su beta decia y es positiva y grande si BTC subio "
        "y la moneda se quedo quieta. Para BTC mismo beta=1 y brecha=0 siempre, sin senales. "
        "CORRECCION del F099 invalido: la version anterior exigia brecha >= 1,0 x sigma_moneda x "
        "raiz(M) Y retorno propio >= 0 Y BTC en maximo de 48 barras. Con rho~0,75 eso pide que "
        "BTC se mueva ~1,3 sigma y la moneda capture CERO: una cola conjunta que dio 0 senales en "
        "entrenamiento. La correccion reemplaza el umbral absoluto por una BANDA DE SEGUIMIENTO "
        "(la moneda capturo entre -25% y u_cap de lo que le tocaba) y borra la condicion de "
        "maximo de 48 barras, que era confluencia falsa: ya estaba dicha por el impulso."
    ),
    "regla": (
        "En 1h, seccion COMPRAS, solo largos, con el cierre del perpetuo BTCUSDT de la misma "
        "barra (btc_*). Con la barra i ya cerrada: (1) BTC lidera: su retorno log de M=6 barras "
        "supera U_B=1,0 x sigma_BTC x raiz(M), con sigma_BTC de las 240 barras desplazadas M "
        "(la beta se estima con la historia anterior al tramo, no con el tramo mismo). "
        "(2) La moneda se quedo (banda de seguimiento): "
        "seguimiento = mov_c / (beta x mov_b) en [-0,25, u_cap=0,50] Y brecha >= 0,006 (5x el "
        "0,12% de costo). Piso -0,25: si la moneda cayo fuerte mientras BTC subia no esta "
        "rezagada, tiene un problema propio. (3) Gatillo tras cierre: c_i > c_{i-1}, el relevo "
        "arranco y la brecha sigue abierta. Largo en apertura i+1, enfriamiento 12 barras. "
        "Calidad Q por senal, 4 chequeos: (a) seguimiento <= 0,5 x u_cap (rezago profundo, no al "
        "limite); (b) vol >= mediana 20 barras; (c) tbuy/vol >= 0,50; (d) cierre en mitad alta del "
        "rango. Con Q 3-4: colchon 1,0 ATR; Q=2: 1,25; Q 0-1: 1,50 (no se descarta con Q=0). "
        "AEL = min(l) en M barras ya cerradas i-M+1..i, la base que el bid sostuvo mientras BTC "
        "subia. SL = AEL - colchon x ATR. Piso 1R = 0,7%, techo 1R = 4,0% (si queda corto se "
        "ensancha; si queda largo no hay senal). Riel de geometria: si d1R > 2,0 x brecha no hay "
        "senal (el premio seria menor que la mitad del riesgo). "
        "tp = c_i x exp(brecha), el precio implicito por la beta; trail = 1,0 x (c_i - SL); "
        "max_barras = 48."
    ),
    "prediccion": (
        "n entre 400 y 900 en entrenamiento ALCISTA sumando las 7 altcoins (4 anos: sin "
        "derivados). Cuenta: 616 dias alcistas x 7 = 4.312 dias-moneda ~ 103.000 barras; impulso "
        "de BTC >= 1 sigma x raiz(6) en ~12-16% de las barras, banda de seguimiento en ~20% de "
        "esas, cierre al alza ~55%, y enfriamiento mas rieles descartan ~40% -> ~0,006 senales por "
        "barra. En walk-forward (285 dias alcistas x 7 ~ 48.000 barras) n ~ 180-450, sobre C1 "
        "(100). E > +0,30% neto por operacion, PF >= 1,20, aciertos 52-60% con payoff ~1,0 R "
        "(R tipico 1,2-2,0% y el 0,12% pesa 6-10% de R), SR/op >= 0,25. Duracion mediana 6-20 h "
        "con cola en 48. ~15-30 operaciones por moneda y ano alcista. BTC no senaliza (brecha 0 "
        "por construccion): C9 sobre 7, pidiendo >= 6 de esas 7. Racha perdedora esperada ~ "
        "ln(600)/ln(1/0,45) ~ 8, y hasta ~16 porque el gatillo es un evento de BTC y las 7 "
        "monedas senalan la MISMA hora; eso no es motivo para tocar parametros. Exigencia sobre el "
        "ingrediente: el exceso tiene que CRECER con u_cap=0,35 (menos n, mas premio por operacion), "
        "porque si el rezago informa informa mas cuanto mas profundo."
    ),
    "refuta_si": (
        "Que el exceso no dependa de u_cap: con u_cap=2,0 esto es comprar cualquier altcoin cada "
        "vez que BTC empuja, que es casi el nulo de C8 en regimen alcista. Si 0,35 no rinde mas "
        "por operacion que 0,50, el rezago no informa y lo unico que se cobra es la beta de BTC. "
        "Que el signo se invierta: que convenga comprar la que sobre-reacciono (seguimiento > 1,2). "
        "Eso seria momentum de horas con BTC de excusa, es otra hipotesis y no es esta. "
        "Que el tp ligado a la brecha no se alcance mas seguido que un objetivo del mismo tamano "
        "puesto al azar: ahi la brecha era contabilidad y no un desequilibrio. "
        "Que el acierto quede por debajo de 50% con payoff 1,0 R: con ese payoff el acierto es la "
        "unica fuente de E. "
        "Que haya que estimar la beta con la ventana que incluye el impulso para que funcione: "
        "seria ajustar la beta al tramo y la cantidad perderia sentido. "
        "Que n no llegue a 150 en entrenamiento (el defecto exacto que mato a las 14 COMPRAS "
        "anteriores y a la version invalida de este mismo nombre). "
        "Racha perdedora muy por encima de 16 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 400,
    "variantes": [
        {"M": 6, "u_cap": 0.50},
        {"M": 6, "u_cap": 0.35},
    ],
}

NOMBRES_BTC = ("btc_c", "btc_close", "btc_cierre", "btc_precio", "c_btc")
VENT_B = 240
VENT_VOL = 20
B_MIN, B_MAX = 0.3, 3.0
G_MIN = 0.006
U_B = 1.0
SEG_MIN = -0.25
PISO_1R = 0.007
TECHO_1R = 0.040
K_GEO = 2.0
MAX_B = 48
ENFRIA = 12


def _btc_cierre(df):
    for nom in NOMBRES_BTC:
        if nom in df.columns:
            s = pd.to_numeric(df[nom], errors="coerce")
            if s.notna().sum() > VENT_B:
                return s
    return None


def senales(df, M=6, u_cap=0.50):
    cb = _btc_cierre(df)
    if cb is None:
        return []

    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    M = int(M)
    u_cap = float(u_cap)

    lb, lc = np.log(cb), np.log(c)
    rb, rc = lb.diff(), lc.diff()

    # Beta estimated on 240 bars ending at i-M (shifted by M: no data from the tramo)
    _rb2 = (rb * rb).rolling(VENT_B, min_periods=VENT_B).mean()
    _rb_m = rb.rolling(VENT_B, min_periods=VENT_B).mean()
    _rc_m = rc.rolling(VENT_B, min_periods=VENT_B).mean()
    _rc_rb = (rc * rb).rolling(VENT_B, min_periods=VENT_B).mean()
    _vx = _rb2 - _rb_m * _rb_m
    beta_s = ((_rc_rb - _rb_m * _rc_m) / _vx.where(_vx > 0)).shift(M).clip(lower=B_MIN, upper=B_MAX)
    sig_b_s = rb.rolling(VENT_B, min_periods=VENT_B).std().shift(M)

    mov_b = lb.diff(M)
    mov_c = lc.diff(M)

    btc_comp = beta_s * mov_b
    brecha_s = btc_comp - mov_c
    seg_s = mov_c / btc_comp.where(btc_comp > 1e-15)

    lidera = mov_b >= U_B * sig_b_s * np.sqrt(float(M))
    moneda_quedo = (seg_s >= SEG_MIN) & (seg_s <= u_cap) & (brecha_s >= G_MIN)
    cond = (lidera & moneda_quedo & (c > c.shift(1))).to_numpy()

    hv = h.to_numpy(float)
    lv = l.to_numpy(float)
    cv = c.to_numpy(float)
    av = a.to_numpy(float)
    vlv = vol.to_numpy(float)
    agv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)
    vmv = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1).to_numpy(float)
    brv = brecha_s.to_numpy(float)
    segv = seg_s.to_numpy(float)

    ult_i = -10 ** 9
    out = []
    for i in np.flatnonzero(cond):
        i = int(i)
        if i < M or i - ult_i < ENFRIA:
            continue
        ci, ai, rango = cv[i], av[i], hv[i] - lv[i]
        if not (np.isfinite(ci) and ci > 0 and np.isfinite(ai) and ai > 0):
            continue
        if not (np.isfinite(vmv[i]) and vmv[i] > 0):
            continue

        q_cal = 0
        q_cal += 1 if (np.isfinite(segv[i]) and segv[i] <= 0.5 * u_cap) else 0
        q_cal += 1 if vlv[i] >= vmv[i] else 0
        q_cal += 1 if agv[i] >= 0.50 else 0
        q_cal += 1 if (rango > 0 and (ci - lv[i]) / rango >= 0.50) else 0
        colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

        ael = float(np.min(lv[i - M + 1:i + 1]))
        sl = ael - colchon * ai
        if not (np.isfinite(sl) and 0 < sl < ci):
            continue
        d1r = (ci - sl) / ci
        if d1r < PISO_1R:
            d1r = PISO_1R
            sl = ci * (1.0 - d1r)
        if d1r > TECHO_1R:
            continue

        bri = brv[i]
        if not (np.isfinite(bri) and bri > 0):
            continue
        if d1r > K_GEO * bri:
            continue

        tp = float(ci * np.exp(bri))
        trail = float(ci - sl)
        out.append(Senal(i, 1, sl=float(sl), tp=tp, trail=trail, max_barras=MAX_B, tag="F099"))
        ult_i = i
    return out
