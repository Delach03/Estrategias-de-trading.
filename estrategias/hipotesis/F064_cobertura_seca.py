# -*- coding: utf-8 -*-
"""F064 — Cobertura seca: el rebote bajista que lo compraba el corto que se cerraba, y ya terminó
(1h, VENTAS, solo cortos).

LA MITAD QUE FALTA DE UNA PREGUNTA QUE SE HIZO MAL

En un rebote dentro de una tendencia bajista, el interés abierto distingue sin ambigüedad dos
poblaciones que a precio son idénticas:
  (A) `oi` SUBE mientras el precio rebota: hay contratos NUEVOS, alguien se apalanca largo comprando
      el rebote. F051_rebote_cargado shorteó exactamente esa población: n=40, E=-1,541%, p_nulo 0,93,
      22% de aciertos. Es la peor cifra de toda la fábrica.
  (B) `oi` CAE mientras el precio rebota: no hay largos nuevos; lo que hay es el corto cerrando. El
      comprador es el que estaba vendido y recompra — flujo obligado, mecánico y FINITO.
La población (B) nunca se midió. Y el resultado de (A) no es un argumento contra (B): son dos cosas
distintas y la lógica de cada una es opuesta.

QUIÉN PIERDE

Un rebote sostenido por cobertura de cortos tiene una propiedad que ningún rebote comprado tiene: su
comprador se termina. Cada contrato cerrado sale del `oi` y no vuelve a comprar nunca: es una demanda
que se agota por construcción, no por cambio de opinión. Mientras dura, imprime velas verdes con
agresión compradora que parecen fuerza y atraen al comprador discrecional de rebotes, que entra arriba
y queda con el peor precio del tramo. Cuando la cobertura se agota, el libro se queda sin esa demanda
mecánica justo donde el precio ya subió 1 o 2 ATR, dentro de una estructura de máximos decrecientes,
con el que compró el rebote pagando alquiler y sin spot que lo sostenga. La señal de que se agotó es
de precio y hay que esperarla: el primer cierre que pierde el mínimo de las últimas 3 horas sin
agresión compradora. Eso es el segundo movimiento, no el primero: no se vende el rebote mientras
sube, se vende cuando falla.

POR QUÉ NO SE ARBITRA: ponerse del otro lado es comprar el rebote junto a los cortos que se cubren,
que es la operación más cómoda del mercado bajista y la que todo el mundo hace. Y el `oi` es la única
serie que separa (A) de (B): se publica, pero en barras de 1 h casi nadie lo usa como el STOCK que es
—las 13 hipótesis del laboratorio que lo tocaron lo usaron 11 veces como delta contra percentil, una
como stock valuado a precios (F044) y una contra la rotación (F059)—, y leer su contracción a lo largo
de una ventana de rebote exige atribuir el signo del flujo, no mirar un nivel.

LO QUE ESTO NO ES

- NO es F051 (es su población complementaria y con el signo de `oi` al revés), NO es F009_desagote
  (precio que CAE con `oi` que cae; acá el precio SUBE mientras `oi` cae, que es lo contrario) y NO es
  F060_desapalanque, que compraba el agotamiento de una cascada en régimen alcista.
- NO es F049/F054, que identifican al largo que paga alquiler con funding: acá no interviene funding.
  Las dos pueden describir a la misma persona; esta la encuentra por la contracción del `oi` durante
  el rebote y no por su costo de acarreo.

RIESGO CONOCIDO, DECLARADO: la sección VENTAS tiene 334 días bajistas en entrenamiento pero solo 42 en
walk-forward (336 días-moneda). Para llegar a C1 (n >= 100) ahí se necesita ~0,3 señales por moneda y
día, y por eso el gatillo se deja deliberadamente frecuente (ventana de rebote de un día, umbral de
subida de 1 ATR) en lugar de apilar condiciones: F046, F050, F051, F056 y F060 murieron por C1 con
n entre 3 y 40. Si aun así no llega, el resultado del entrenamiento queda igual como dato sobre la
población (B), que es lo que hoy no se sabe.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F064_cobertura_seca",
    "seccion": "VENTAS",
    "mecanismo": (
        "En un rebote dentro de una tendencia bajista el interes abierto separa dos poblaciones que a "
        "precio son identicas: (A) oi SUBE mientras el precio rebota, hay contratos nuevos y alguien se "
        "apalanca largo; (B) oi CAE mientras el precio rebota, no hay largos nuevos y el comprador es "
        "el corto que recompra. F051 shorteo la poblacion (A) y dio la peor cifra de la fabrica (n=40, "
        "E=-1,541%, p_nulo 0,93); la poblacion (B) nunca se midio y su logica es la opuesta. Quien "
        "pierde: un rebote sostenido por cobertura de cortos tiene un comprador que se AGOTA por "
        "construccion -cada contrato cerrado sale del oi y no vuelve a comprar nunca-, a diferencia del "
        "rebote comprado, donde el comprador puede seguir. Mientras dura imprime velas verdes con "
        "agresion compradora que parecen fuerza y atraen al comprador discrecional de rebotes, que entra "
        "arriba y se queda con el peor precio del tramo; cuando se agota, el libro pierde esa demanda "
        "mecanica justo donde el precio ya subio 1-2 ATR, dentro de maximos decrecientes y sin spot que "
        "lo sostenga. El agotamiento se confirma con precio y se espera: el primer cierre que pierde el "
        "minimo de las ultimas 3 horas sin agresion compradora (el segundo movimiento, no el primero). "
        "No se arbitra porque el otro lado es comprar el rebote junto a los cortos que se cubren, la "
        "operacion mas comoda del mercado bajista, y porque separar (A) de (B) exige atribuir el signo "
        "del flujo de oi a lo largo de la ventana del rebote y no mirar un nivel: de las 13 hipotesis "
        "con oi, 11 lo usaron como delta contra percentil, una como stock valuado a precios y una "
        "contra la rotacion. No es F009 (ahi el precio CAE con oi que cae; aca sube), no es F060 "
        "(agotamiento de cascada en regimen alcista) y no es F049/F054, que encuentran al atrapado por "
        "su costo de acarreo: aca no interviene funding."
    ),
    "regla": (
        "En 1h (VENTAS, solo cortos). Etapa 1, el rebote de cobertura: cierre por debajo de su media de "
        "480 barras (20 dias) y por debajo del maximo de 240 barras (maximos decrecientes intactos), "
        "precio >= b_up ATR por encima del minimo de las ultimas w_b barras, y oi/oi de hace w_b barras "
        "- 1 negativo y <= su cuantil q_oi de 720 barras (se cerraron contratos mientras el precio "
        "subia: el comprador era el corto). Etapa 2, el agotamiento: dentro de las q_esp barras "
        "siguientes, el primer cierre que queda por debajo del minimo de las 3 barras previas, con vela "
        "bajista y tbuy/vol <= 0,50; si antes el precio supera el maximo mayor, la tesis se rompio y no "
        "se entra. Entrada en la apertura siguiente. Calidad Q por senal (cuerpo en ATR, volumen "
        "relativo a su mediana de 10 dias, donde cerro la vela, agresion vendedora): con 3-4 de 4, "
        "colchon 1,0 ATR; con 2, 1,5 ATR; con 1 o menos no se entra. Stop: AEL = maximo del rebote (ya "
        "confirmado, barras cerradas) mas el colchon. Rechazo si 1R > 6%. TP = el minimo que origino el "
        "rebote, acotado a [1,3R, 3,0R]; vigencia max_b barras; una variante con trailing."
    ),
    "prediccion": (
        "n entre 200 y 450 en entrenamiento BAJISTA sumando las 8 monedas (~0,15 senales por moneda y "
        "dia bajista, ~1 cada 7 dias por moneda; el oi arranca en 2021-12 en 7 de las 8, pero el grueso "
        "de los dias bajistas del entrenamiento es 2022, con dato completo). E > +0,40% neto por "
        "operacion, PF >= 1,25, aciertos 40-46% con payoff ~1,9 R (R tipico 1,5-3%, donde el 0,12% pesa "
        "4-8% de R), SR/op >= 0,20, >= 6 de 8 monedas sobre el nulo. El exceso tiene que ser mayor que "
        "el de la poblacion complementaria: si shortear rebotes con oi SUBIENDO (F051) y con oi CAYENDO "
        "rinde parecido, el oi no separa nada. En walk-forward hay 42 dias bajistas x 8 monedas = 336 "
        "dias-moneda: a esta frecuencia salen ~50 operaciones y C1 (n >= 100) probablemente no se "
        "alcance; queda declarado de antemano. Racha perdedora esperada ~ ln(300)/ln(1/0,58) ~ 10, y "
        "hasta ~17 porque las 8 monedas rebotan el mismo dia."
    ),
    "refuta_si": (
        "La mata que quitar la condicion de oi deje el mismo resultado: ahi no hay cobertura agotada, "
        "hay un fallo de rebote generico, que es el setup mecanico del operador (bruto ~ 0 R, n=10.231). "
        "La mata que el exceso no dependa de q_oi (si 0,50 rinde igual que 0,25, la contraccion no mide "
        "el agotamiento). La mata que el resultado se parezca al de F051 pese al signo opuesto de oi. La "
        "mata que la mayoria de las salidas sean por SL con el colchon de 1,5 ATR: el maximo del rebote "
        "no seria el ancla y lo que se esta vendiendo es el medio de un tramo al alza. Y racha perdedora "
        "muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 950,
    "variantes": [
        {"w_b": 24, "b_up": 1.0, "q_oi": 0.35, "q_esp": 12, "max_b": 72, "k_tr": 0.0},
        {"w_b": 24, "b_up": 1.5, "q_oi": 0.35, "q_esp": 12, "max_b": 72, "k_tr": 0.0},
        {"w_b": 48, "b_up": 1.0, "q_oi": 0.25, "q_esp": 12, "max_b": 72, "k_tr": 0.0},
        {"w_b": 24, "b_up": 1.0, "q_oi": 0.35, "q_esp": 8, "max_b": 48, "k_tr": 1.5},
    ],
}

VENT_TEND = 480     # 20 días: la tendencia propia de la moneda, en el mismo df de 1h
VENT_TECHO = 240    # 10 días: el máximo mayor que el rebote no debe superar
VENT_PCT = 720      # 30 días: la contracción NORMAL del oi en esta moneda, nunca un umbral absoluto
VENT_VOL = 240      # 10 días: el volumen normal, para la Q
M_FALLO = 3         # las horas cuyo mínimo pierde el cierre que marca el agotamiento
MIN_1R = 0.006      # menos riesgo que esto y el 0,12% se come más del 20% de R
MAX_1R = 0.060      # más que esto no es el fallo de un rebote
TP_MIN = 1.3
TP_MAX = 3.0


def senales(df, w_b=24, b_up=1.0, q_oi=0.35, q_esp=12, max_b=72, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # etapa 1: estructura bajista intacta y rebote medido desde el mínimo de la ventana
    bajista = c < c.rolling(VENT_TEND).mean()
    techo_mayor = h.rolling(VENT_TECHO).max().shift(1)
    piso = l.rolling(w_b).min()
    subida = (c - piso) / a

    # el oi se CONTRAJO mientras el precio subía: el comprador era el corto que se cerraba
    d_oi = df["oi"] / df["oi"].shift(w_b) - 1.0
    seca = d_oi.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q_oi).shift(1)
    cobertura = (d_oi < 0) & (d_oi <= seca)     # NaN -> False: sin dato de oi no hay señal

    rebote = (bajista & (c < techo_mayor) & (subida >= b_up) & cobertura).to_numpy()

    # etapa 2: el agotamiento, confirmado por precio y sin agresión compradora
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    fallo = ((c < o) & (c < l.rolling(M_FALLO).min().shift(1)) & (ratio_tb <= 0.50)).to_numpy()

    rel_vol = vol / vol.rolling(VENT_VOL, min_periods=VENT_VOL // 2).median()
    pos = ((c - l) / (h - l)).where(h > l, 0.5)
    cuerpo = (c - o) / a

    cv, hv, lv, av = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float), a.to_numpy(float)
    tmv = techo_mayor.to_numpy(float)
    cuv, rvv = cuerpo.to_numpy(float), rel_vol.to_numpy(float)
    psv, tbv = pos.to_numpy(float), ratio_tb.to_numpy(float)
    n = len(cv)
    ultimo_i = -1
    out = []

    for j in np.flatnonzero(rebote):
        j = int(j)
        if j <= ultimo_i:
            continue
        # el origen del rebote: el mínimo de la ventana, que es también el objetivo estructural
        j0 = max(0, j - w_b + 1)
        base = lv[j0:j + 1]
        if not np.isfinite(base).all():
            continue
        j_bajo = j0 + int(np.argmin(base))
        origen, limite = lv[j_bajo], tmv[j]
        if not np.isfinite(limite):
            continue

        for i in range(j, min(j + q_esp, n - 1) + 1):
            if hv[i] > limite:
                break                     # el rebote superó el máximo mayor: la tesis se rompió
            if not fallo[i]:
                continue
            ci, ai = cv[i], av[i]
            if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
                break

            q = 0
            q += 1 if cuv[i] <= -0.8 else 0             # desplazamiento del fallo
            q += 1 if rvv[i] >= 1.2 else 0              # volumen relativo
            q += 1 if psv[i] <= 0.4 else 0              # cerró en el tercio bajo
            q += 1 if tbv[i] <= 0.45 else 0             # agresión vendedora
            if q <= 1:
                break                 # sin movimiento líquido no hay AEL, y sin AEL no se entra
            colchon = 1.0 if q >= 3 else 1.5

            tramo = hv[j_bajo:i + 1]                    # el rebote entero, barras ya cerradas
            i_alto = j_bajo + int(np.argmax(tramo))
            if i_alto > i - 1:
                break                 # el máximo es la propia barra de entrada: no está confirmado
            sl = hv[i_alto] + colchon * ai
            d1r = (sl - ci) / ci
            if d1r < MIN_1R:          # el colchón nunca se achica: se ensancha
                d1r = MIN_1R
                sl = ci * (1.0 + d1r)
            if d1r > MAX_1R:
                break

            dist = (ci - origen) / ci
            dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, dist))
            out.append(Senal(i, -1, sl=float(sl), tp=float(ci * (1.0 - dtp)),
                             trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                             max_barras=int(max_b), tag="F064"))
            ultimo_i = i
            break
    return out
