# -*- coding: utf-8 -*-
"""F100 — Máximo de 5 días MEDIDO EN BTC, con el precio en dólares por debajo de su propio máximo
(1h, COMPRAS, solo largos).

LA CANTIDAD NUEVA: EL PRECIO DE LA MONEDA DENOMINADO EN BTC

    rel = c / btc_c        (misma barra, mismo cierre)

y el hecho que se busca son DOS cosas al mismo tiempo:

    (1) rel hace un máximo de N barras  -> en BTC, la moneda está en su mejor precio de 5 días
    (2) c  NO hace un máximo de N barras -> en dólares, la moneda está POR DEBAJO de su máximo

Las dos juntas solo pueden pasar si BTC retrocedió durante la ventana. Esa combinación es el punto
de la hipótesis y es lo que la separa de todo lo que esta casa ya mató: la condición (2) PROHIBE
explícitamente el caso de la ruptura de precio propio. S1 Donchian H4 y S6 compresión-ruptura H1
quedan afuera por construcción, no por un umbral.

EL MECANISMO Y QUIÉN PIERDE DEL OTRO LADO

BTC explica ~74% de la varianza de estas monedas. Un comprador que ejecuta un programa sobre UNA
moneda -tesorería, mandato de un fondo, cobertura de un market maker que quedó corto del token,
flujo de un ecosistema- no puede ocultar su huella en el precio relativo, pero sí queda tapado en el
precio en dólares, porque el factor común se mueve más que él. Por eso la huella de la demanda
específica de una moneda es invisible en el panel que todos miran y visible al dividir por BTC.

Y la huella importa porque esa clase de flujo es PERSISTENTE: un programa de compra se parte en
órdenes hijas y se ejecuta durante días, no durante una hora. El que pierde del otro lado es doble:

- El de valor relativo. El par estándar en cripto es justamente apostar a que la relación
  altcoin/BTC vuelve a su media (pairs trading, rotación «las alts siempre vuelven a BTC»). Esa mesa
  provee sistemáticamente el otro lado de un máximo relativo, y cuando el máximo relativo es una
  repreciación y no un desvío, esa mesa está obligada a cerrar con pérdida: su stop es el mismo
  cociente que subió.
- El tenedor que vende mirando dólares. Ve que su moneda cae con el mercado y vende «antes de que
  sea peor», sin saber que está entregando el activo que el mercado prefiere.

POR QUÉ NO SE ARBITRA: porque exige mirar un cociente que no está en ningún panel por defecto, y
porque la lectura inmediata del mismo dato -precio en dólares por debajo de su máximo, mercado en
retroceso- dice «debilidad». Además la forma neutral de cobrarlo (largo alt / corto BTC) paga dos
spreads, dos comisiones y dos funding, y no mueve el precio en dólares: el que lo mueve es el
comprador desnudo, y en régimen alcista a 90 días esa pata tiene la deriva a favor. De ahí COMPRAS.

LA SALIDA: MIENTRAS EL COMPRADOR SIGA EJECUTANDO

Un programa de ejecución no tiene un precio objetivo que yo pueda leer, así que no hay `tp`: la
operación dura lo que dure el movimiento. La salida es un trailing fijo a la distancia
entrada->ancla (1 R), que es lo más cerca que la API deja de un trailing por estructura, y
`max_barras` 240 (10 días) como interruptor: si el programa duró más que eso, lo que se está cobrando
ya no es su ejecución. El stop va debajo del mínimo del último día ya cerrado -la base sobre la que
el comprador estuvo trabajando-: perder esa base con BTC débil es la refutación de que haya alguien
sosteniendo.

LO QUE NO ES

- NO es F098_no_cede: ahí el hecho es un EVENTO -una corrección medible de BTC, su giro al alza, y
  la caída de la moneda dividida por la de BTC en esa misma ventana-, con objetivo en lo que BTC
  debe recuperar. Acá no hay evento ni corrección medida ni giro de BTC: hay un ESTADO de varios
  días (máximo relativo de N barras) y la salida es trailing sin objetivo.
- NO es F099_rezago, que compra lo que la moneda NO hizo cuando BTC subió (residuo de beta, horas,
  objetivo en el precio implícito). Acá se compra lo que la moneda SÍ hizo cuando BTC bajó.
- NO es momentum entre monedas a 7 y 28 días (medido acá: no le gana al azar, p 0,12-0,24): eso
  rankea el retorno en DÓLARES de las 8 monedas entre sí y necesita el panel completo; acá la regla
  ve una sola moneda, el retorno en dólares puede ser negativo -de hecho la condición (2) empuja a
  que lo sea- y lo que se mide es el cociente contra el factor común, que es lo que ese momentum
  nunca descontó.
- Para BTC mismo `rel` es constante en 1 y nunca hace un máximo nuevo: no hay señal. C9 se juzga
  sobre las 7 altcoins, declarado en `prediccion`.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F100_fuerza_propia",
    "seccion": "COMPRAS",
    "mecanismo": (
        "Cantidad nueva: el precio de la moneda DENOMINADO EN BTC, rel = c / btc_c en la misma barra. "
        "El hecho son dos cosas juntas: (1) rel hace un maximo de N barras -en BTC la moneda esta en "
        "su mejor precio de 5 dias- y (2) c NO hace un maximo de N barras -en dolares esta por debajo "
        "de su maximo-. Las dos solo pueden pasar si BTC retrocedio en la ventana, y la condicion (2) "
        "PROHIBE explicitamente el caso de la ruptura de precio propio: S1 Donchian y S6 "
        "compresion-ruptura quedan afuera por construccion y no por un umbral. Mecanismo: BTC explica "
        "~74% de la varianza de estas monedas, asi que un comprador que ejecuta un programa sobre UNA "
        "moneda -tesoreria, mandato de un fondo, cobertura de un market maker que quedo corto del "
        "token, flujo de un ecosistema- no puede ocultar su huella en el precio relativo pero si "
        "queda tapado en el precio en dolares, porque el factor comun se mueve mas que el: la demanda "
        "especifica de una moneda es invisible en el panel que todos miran y visible al dividir por "
        "BTC. La huella importa porque ese flujo es PERSISTENTE: un programa de compra se parte en "
        "ordenes hijas y se ejecuta durante dias, no durante una hora. Pierden dos. El de valor "
        "relativo: el par estandar en cripto es apostar a que la relacion altcoin/BTC vuelve a su "
        "media (pairs trading, 'las alts siempre vuelven a BTC'), esa mesa provee sistematicamente el "
        "otro lado de un maximo relativo, y cuando el maximo relativo es una repreciacion y no un "
        "desvio esa mesa esta obligada a cerrar con perdida porque su stop es el mismo cociente que "
        "subio. Y el tenedor que vende mirando dolares: ve que su moneda cae con el mercado y vende "
        "antes de que sea peor, sin saber que entrega el activo que el mercado prefiere. No se "
        "arbitra porque exige mirar un cociente que no esta en ningun panel por defecto y porque la "
        "lectura inmediata del mismo dato -precio en dolares debajo de su maximo, mercado en "
        "retroceso- dice debilidad; ademas la forma neutral de cobrarlo (largo alt / corto BTC) paga "
        "dos spreads, dos comisiones y dos funding y no mueve el precio en dolares: el que lo mueve "
        "es el comprador desnudo, y en regimen alcista a 90 dias esa pata tiene la deriva a favor, de "
        "ahi COMPRAS. No es F098_no_cede: ahi el hecho es un EVENTO -correccion medible de BTC, su "
        "giro al alza, y la caida de la moneda dividida por la de BTC en esa ventana- con objetivo en "
        "lo que BTC debe recuperar; aca no hay evento ni correccion medida ni giro, hay un ESTADO de "
        "varios dias y la salida es trailing sin objetivo. No es F099_rezago, que compra lo que la "
        "moneda NO hizo cuando BTC subio (residuo de beta, horas, objetivo en el precio implicito): "
        "aca se compra lo que la moneda SI hizo cuando BTC bajo. No es momentum entre monedas a 7/28 "
        "dias (ya medido, no le gana al azar), que rankea el retorno en DOLARES de las 8 entre si y "
        "necesita el panel completo: aca la regla ve una sola moneda, el retorno en dolares puede ser "
        "negativo -la condicion (2) empuja a que lo sea- y lo que se mide es el cociente contra el "
        "factor comun, que ese momentum nunca descontó."
    ),
    "regla": (
        "En 1h, seccion COMPRAS, solo largos, con el cierre del perpetuo BTCUSDT de la MISMA barra "
        "(btc_*). Estado, con la barra j ya cerrada: (1) c/btc_c supera el maximo de las N = 120 "
        "barras previas (maximo de 5 dias medido en BTC) y (2) el cierre en dolares esta por debajo "
        "del maximo de los maximos de esas mismas N barras, con BTC igual o mas abajo que N barras "
        "atras: la fuerza es relativa, no una ruptura propia. Gatillo tras cierre, el segundo "
        "movimiento y no el primero: dentro de las 6 barras siguientes, la PRIMERA que cierra por "
        "encima del maximo de la barra anterior (la oferta acumulada arriba cedio). Largo en la "
        "apertura siguiente, enfriamiento 12 barras. Dos condiciones de la familia precio, que el "
        "metodo cuenta como UNA: COMPRAS exige >= 150 operaciones y las 12 compras anteriores "
        "murieron por apilar filtros. Calidad Q por senal, 4 chequeos: el retorno propio de las N "
        "barras es positivo (la moneda SUBIO mientras BTC bajaba: demanda, no apenas menos oferta), "
        "volumen >= su mediana de 20, tbuy/vol >= 0,55 y cierre en el tercio alto del rango de la "
        "barra. Con 3-4 colchon 1,0 ATR, con 2 1,25, con 1 1,5, con 0 no se entra. SL = minimo de las "
        "J = 24 barras ya cerradas (la base sobre la que el comprador trabaja) - colchon x ATR; 1R "
        "dentro de [0,8%, 5,0%] y por debajo el stop se ensancha, nunca se achica. Sin tp: un "
        "programa de ejecucion no tiene un precio objetivo legible, asi que la operacion dura lo que "
        "dure el movimiento y la salida es trailing fijo a la distancia entrada->ancla (1 R), lo mas "
        "cerca que la API deja de un trailing por estructura. max_barras 240 (10 dias) como "
        "interruptor: si duro mas, lo que se cobra ya no es esa ejecucion."
    ),
    "prediccion": (
        "n entre 180 y 500 en entrenamiento ALCISTA sumando las 7 altcoins, sobre el minimo de 150 "
        "que pidio el operador -es la mas escasa de las tres de esta corrida y el riesgo declarado es "
        "C1-. Cuenta: no usa derivados, cuentan los 4 anos completos; 616 dias alcistas x 7 monedas = "
        "4.312 dias-moneda = ~103.000 barras. Un maximo relativo de 120 barras cae en ~0,8% de las "
        "barras por definicion de maximo rodante; de esos, el precio en dolares esta debajo de su "
        "propio maximo en ~50-65% (es el caso con BTC en retroceso), el gatillo de cierre sobre el "
        "maximo anterior aparece dentro de 6 barras en ~50%, y el enfriamiento mas la Q y el filtro "
        "de 1R descartan ~35%: ~0,0015 senales por barra. En walk-forward, 285 dias alcistas x 7 = "
        "1.995 dias-moneda -> n ~ 90-250: C1 (100) es el filo, y si no llega, el resultado util es "
        "igualmente saber si el ingrediente btc_* aporta en entrenamiento. E > +0,45% neto por "
        "operacion, PF >= 1,25, aciertos 38-45% con payoff ~1,9 R (salida por trailing: pocas "
        "ganadoras largas; R tipico 1,5-3,0% y el 0,12% pesa 4-8% de R), SR/op >= 0,25. Duracion "
        "mediana 20-70 h con cola en 240. ~8-15 operaciones por moneda y ano alcista. BTC no genera "
        "senales por construccion (rel es constante en 1): C9 se juzga sobre 7 monedas y se pide "
        "ganarle al nulo en >= 6 de 7. Racha perdedora esperada ~ ln(300)/ln(1/0,58) ~ 10, y hasta "
        "~16 porque la condicion se activa cuando BTC retrocede y varias monedas la cumplen la misma "
        "semana. Exigencia sobre el ingrediente: el exceso tiene que sostenerse al alargar N a 168 "
        "(variante 2), porque un programa de ejecucion dura dias y no deberia depender de que la "
        "ventana sea exactamente de cinco."
    ),
    "refuta_si": (
        "La mata que rinda igual sin la condicion (2) -o mejor sin ella-: si comprar el maximo "
        "relativo CON ruptura de precio propio rinde lo mismo, lo que se cobra es la ruptura, que es "
        "S1/S6 y ya esta muerta, y entonces no hay nada nuevo. La mata que el exceso sea igual "
        "comprando cualquier barra con BTC en retroceso en regimen alcista (el nulo de C8): ahi el "
        "cociente no informa y lo que paga es el rebote del factor comun, que es lo que mato a las 12 "
        "COMPRAS anteriores. La mata que el signo se invierta -que convenga comprar el MINIMO "
        "relativo-: eso seria reversion del cociente, es decir que la mesa de valor relativo tiene "
        "razon y el maximo relativo es un desvio y no una repreciacion; es la hipotesis contraria y "
        "no esta. La mata la persistencia: si las ganadoras no duran mas que las perdedoras, no hay "
        "ningun programa ejecutandose en dias y el maximo relativo es un dato de una hora. La mata "
        "que no dependa de N (si 24 barras rinde igual que 120, no se esta midiendo un flujo lento "
        "sino ruido del dia). La mata que el trailing a 1 R corte casi todas las operaciones con "
        "ganancia menor a 1 R: ahi la salida no esta siguiendo un movimiento, lo esta recortando. La "
        "mata que n no llegue a 150 en entrenamiento. Y racha perdedora muy por encima de 16 con R "
        "medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 400,
    "variantes": [
        {"N": 120, "J": 24},
        {"N": 168, "J": 24},
    ],
}

NOMBRES_BTC = ("btc_c", "btc_close", "btc_cierre", "btc_precio", "c_btc")
Q_REC = 6          # el gatillo tiene 6 horas para aparecer; después el estado ya no es el mismo
VENT_VOL = 20
MIN_1R = 0.008     # el 0,12% no debe pasar del 15% de R
MAX_1R = 0.050
MAX_B = 240        # 10 días: interruptor, no objetivo
ENFRIA = 12


def _btc_cierre(df):
    """El cierre del perpetuo BTCUSDT en la MISMA barra: el único dato externo que hace falta.
    Si la moneda ES BTC, `rel` es constante en 1 y no hace máximos nuevos: no hay señal."""
    for nom in NOMBRES_BTC:
        if nom in df.columns:
            s = pd.to_numeric(df[nom], errors="coerce")
            if s.notna().sum() > 300:
                return s
    return None


def senales(df, N=120, J=24):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy, derivados y btc_* (BTCUSDT en la misma barra).
    Todo lo que se dice en la barra i depende solo de barras <= i."""
    cb = _btc_cierre(df)
    if cb is None:
        return []

    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)
    N, J = int(N), int(J)

    rel = (c / cb.where(cb > 0))                       # la moneda medida en BTC
    techo_rel = rel.rolling(N, min_periods=N).max().shift(1)
    techo_usd = h.rolling(N, min_periods=N).max().shift(1)

    estado = ((rel > techo_rel)                        # (1) mejor precio en BTC de N barras
              & (c < techo_usd)                        # (2) y en dólares NO: prohíbe la ruptura propia
              & (cb <= cb.shift(N)))                   # BTC no está más arriba que N barras atrás

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, vlv = a.to_numpy(float), vol.to_numpy(float)
    agv = (tbuy / vol).where(vol > 0, 0.5).to_numpy(float)
    vmv = vol.rolling(VENT_VOL, min_periods=VENT_VOL).median().shift(1).to_numpy(float)
    retn = (c / c.shift(N) - 1.0).to_numpy(float)      # lo que hizo la moneda en dólares
    n_bar = len(cv)

    ult_i = -10 ** 9
    out = []
    for j in np.flatnonzero(estado.to_numpy()):
        j = int(j)
        if j < J or j <= ult_i:
            continue
        # el gatillo: la primera barra que cierra por encima del máximo de la anterior
        for i in range(j, j + Q_REC + 1):
            if i >= n_bar or i < 1:
                break
            if not (cv[i] > hv[i - 1]):
                continue
            if i - ult_i < ENFRIA:
                break
            ci, ai, rango = cv[i], av[i], hv[i] - lv[i]
            if not (np.isfinite(ci) and ci > 0 and np.isfinite(ai) and ai > 0):
                break
            if not (np.isfinite(vmv[i]) and vmv[i] > 0):
                break

            q_cal = 0
            q_cal += 1 if (np.isfinite(retn[j]) and retn[j] > 0) else 0   # subió con BTC bajando
            q_cal += 1 if vlv[i] >= vmv[i] else 0
            q_cal += 1 if agv[i] >= 0.55 else 0
            q_cal += 1 if (rango > 0 and (ci - lv[i]) / rango >= 0.66) else 0
            if q_cal == 0:
                break
            colchon = 1.0 if q_cal >= 3 else (1.25 if q_cal == 2 else 1.5)

            base = float(np.min(lv[i - J + 1:i + 1]))    # la base sobre la que se acumula
            sl = base - colchon * ai
            if not (np.isfinite(sl) and 0 < sl < ci):
                break
            d1r = (ci - sl) / ci
            if d1r < MIN_1R:                   # el colchón se ensancha, nunca se achica
                d1r = MIN_1R
                sl = ci * (1.0 - d1r)
            if d1r > MAX_1R:
                break

            out.append(Senal(i, 1, sl=float(sl), trail=float(d1r * ci),
                             max_barras=MAX_B, tag="F100"))
            ult_i = i
            break
    return out
