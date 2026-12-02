# -*- coding: utf-8 -*-
"""F060 — Comprar al liquidado, no a la liquidación (1h, COMPRAS, solo largos).

EL PROBLEMA QUE RESUELVE

La ficha de `_fuentes/Liquidaciones Liquidation Cascades Branching And Timing.txt` deja una
conclusión incómoda y bien fundada: el flujo forzado se descarga en minutos (87,8% en 30 min en el
evento que cita), así que cualquier entrada que REACCIONE a la cascada dentro de barras de 1 h llega
tarde. Eso es exactamente lo que mató a F001_cascada. La misma ficha señala la salida: no operar la
cascada, operar su AGOTAMIENTO, y propone como lectura mecánica que el oi que YA cayó es la prueba
de que las posiciones ya se cerraron (su H2). Esta hipótesis es esa idea, con tres cosas que la
ficha no define: cómo se mide "ya cayó" sin umbral absoluto, cuál es el gatillo, y dónde va el stop.

QUIÉN PIERDE, Y POR QUÉ NO PUEDE ESPERAR

En régimen alcista (sección COMPRAS) el retroceso no lo hace el que vende tenencia: lo hace el
apalancado que compró más arriba y al que el motor de liquidación cierra a mercado, más el que tiene
el stop debajo del mínimo obvio. Los dos venden sin mirar precio, en el momento en que el libro está
más fino, y los dos quedan FUERA: su contrato se cerró. Esa es la diferencia entre un retroceso de
apalancamiento y una distribución: en el primero, el vendedor marginal desaparece del mercado y para
volver tiene que COMPRAR. El interés abierto es el único dato que distingue los dos casos, porque es
un stock: si bajó contra su propio pico de 3 días, los contratos se cerraron de verdad; si el precio
cayó con el oi intacto, nadie fue liquidado y la oferta sigue ahí arriba.

CÓMO SE MIDE SIN UMBRAL ABSOLUTO

`oi / máximo de oi de 72 h − 1` es el drawdown del apalancamiento (siempre <= 0). Cada moneda tiene
su escala, así que el umbral es su propio cuantil q_oi de 30 días: estar en el cuartil malo de su
historia de desapalancamiento. Esto es distinto de F009_desagote, que comparaba el DELTA de oi de
una barra contra un percentil de deltas, y de F051_rebote_cargado, que exigía oi SUBIENDO: acá
interesa el stock que falta, no la velocidad con la que se fue.

EL GATILLO ES EL SEGUNDO MOVIMIENTO

No se entra en la vela de capitulación (ahí no se sabe si la cadena sigue). Se espera a que una vela
CIERRE por encima del máximo de la vela que marcó el mínimo, con la agresión taker ya del lado
comprador. Eso es el rechazo de la zona de liquidación: el precio volvió a aceptarse arriba del
rango donde se ejecutó el flujo obligado, y el inventario que lo generó ya no está. El stop va
debajo del mínimo de la capitulación (el AEL que dejó el movimiento líquido) más un colchón que
depende de la Q de la señal: el motor para por TOQUE y el mínimo de una capitulación es precisamente
donde vuelven a barrer.

EL OBJETIVO LO DA EL MECANISMO: el precio desde el que arrancó el desplome. Si el vendedor marginal
era forzado y ya salió, lo que se recupera es lo que su liquidación se llevó, no una extensión
nueva. Acotado a [1,2R, 3,0R], con una variante que lo deja correr con trailing.

PRECAUCIÓN DE DATO: la ficha advierte que el punto 5 de esa transcripción menciona nomenclatura
interna del laboratorio y es probablemente glosa del operador; no uso nada de ese punto. Y el crash
de octubre 2025 que cita cae fuera del backtest: no calibré ningún número con él.
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F060_desapalanque",
    "seccion": "COMPRAS",
    "fuente": "_fuentes/Liquidaciones Liquidation Cascades Branching And Timing.txt",
    "mecanismo": (
        "La fuente demuestra que reaccionar a la cascada en barras de 1 h llega tarde (87,8% del "
        "flujo forzado en 30 min; es lo que mató a F001) y propone operar su AGOTAMIENTO: el oi que "
        "ya cayó prueba que las posiciones ya se cerraron. En régimen alcista el retroceso no lo "
        "hace el que vende tenencia sino el apalancado al que el motor de liquidación cierra a "
        "mercado y el que tiene el stop debajo del mínimo obvio: los dos venden sin mirar precio y "
        "los dos quedan FUERA, con el contrato cerrado, y para volver tienen que comprar. El "
        "interés abierto es el único dato que separa ese retroceso de una distribución, porque es "
        "un STOCK: si cayó contra su propio pico de 72 h, los contratos se cerraron; si el precio "
        "cayó con el oi intacto, nadie fue liquidado y la oferta sigue arriba. Se mide como "
        "drawdown relativo (oi / máx 72 h - 1) contra su propio cuantil de 30 días, no con un "
        "umbral absoluto: distinto de F009, que comparaba el DELTA de una barra contra percentiles "
        "de deltas, y de F051, que exigía oi SUBIENDO. No se arbitra porque el otro lado es poner "
        "el bid contra un flujo mecánico de tamaño desconocido mientras la cadena corre; saber que "
        "terminó exige el stock de oi, que se publica con retraso, y la contrapartida la cobra "
        "quien tiene liquidez cuando el libro está vacío, no quien tiene información."
    ),
    "regla": (
        "En 1h (COMPRAS, solo largos). (a) Desplome: el cierre cae >= m_f ATR en w_f barras. "
        "(b) Desapalancamiento consumado: oi / máx(oi, 72 h) - 1 <= su cuantil q_oi de los últimos "
        "30 días, verificado en la barra de entrada. Gatillo (segundo movimiento): dentro de las "
        "q_rec barras siguientes al desplome, la primera vela que CIERRA por encima del máximo de "
        "la vela que marcó el mínimo, con tbuy/vol >= 0,50 -> largo en la apertura siguiente. "
        "Calidad Q por señal (volumen de la capitulación contra su mediana de 10 días, magnitud del "
        "desplome en ATR, cierre en el tercio alto de la vela de gatillo, tbuy/vol >= 0,55): con "
        "3-4 de 4, colchón 1,0 ATR; con 2, colchón 1,5 ATR; con 1 o menos no se entra. Stop: "
        "mínimo de la capitulación (AEL, barras cerradas) menos el colchón; rechazo si 1R > 6%. "
        "TP: el máximo previo al desplome, acotado a [1,2R, 3,0R]; vigencia max_b barras."
    ),
    "prediccion": (
        "n entre 150 y 400 en entrenamiento ALCISTA sumando las 8 monedas (~0,1 señales por moneda "
        "y día; el oi deja ~2 años útiles de entrenamiento en 7 monedas, y en walk-forward hay 285 "
        "días alcistas x 8 monedas, que a esta frecuencia alcanza para C1). E > +0,40% neto por "
        "operación, PF >= 1,25, aciertos 45-52% con payoff ~1,6 R (R típico 1,2-2,5%), SR/op >= "
        "0,20. La prueba del mecanismo es el contraste contra sí misma: con el oi intacto (sin la "
        "condición b) el E tiene que caer al menos a la mitad. Tiene que ganarle al nulo de largos "
        "al azar en régimen alcista, que es el listón más duro del laboratorio (sección COMPRAS "
        "0/2 hasta hoy) y la razón por la que acá el retorno no puede venir de estar comprado sino "
        "del momento: comprar la venta forzada. Racha perdedora esperada ~ ln(250)/ln(1/0,52) ~ 8, "
        "y hasta ~14 porque las 8 monedas se liquidan el mismo día."
    ),
    "refuta_si": (
        "La mata que el E sea igual con y sin la condición de oi: ahí no se está comprando a un "
        "liquidado, se está comprando un retroceso cualquiera en un mercado que sube. La mata que "
        "las salidas por SL dominen (más del 50%) con el colchón ancho: significaría que el mínimo "
        "de la capitulación no es piso y que la cadena seguía (la fuente avisa que una barra de 1 h "
        "puede contener solo el principio). La mata que el exceso sobre el nulo sea <= 0 en 4 o más "
        "monedas: el apalancamiento de BTC no es el de LINK y el mecanismo tiene que valer en las "
        "ocho. Y racha perdedora muy por encima de 14 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 900,
    "variantes": [
        {"w_f": 6, "m_f": 2.5, "q_oi": 0.25, "q_rec": 8, "max_b": 96, "k_tr": 0.0},
        {"w_f": 8, "m_f": 2.5, "q_oi": 0.25, "q_rec": 8, "max_b": 96, "k_tr": 0.0},
        {"w_f": 6, "m_f": 3.5, "q_oi": 0.15, "q_rec": 6, "max_b": 96, "k_tr": 0.0},
        {"w_f": 6, "m_f": 2.5, "q_oi": 0.25, "q_rec": 8, "max_b": 72, "k_tr": 1.5},
    ],
}

VENT_PCT = 720      # 30 días: la historia de su propio desapalancamiento
V_PICO = 72         # 3 días: el pico de apalancamiento que se está deshaciendo
VENT_VOL = 240      # 10 días: el volumen normal de la moneda
MIN_1R = 0.006
MAX_1R = 0.060
TP_MIN = 1.2
TP_MAX = 3.0


def senales(df, w_f=6, m_f=2.5, q_oi=0.25, q_rec=8, max_b=96, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # (a) el desplome, medido en ATR de la propia moneda
    caida = c / c.shift(w_f) - 1.0
    flush = caida <= -m_f * (a / c)

    # (b) el stock de apalancamiento contra su propio pico de 3 días, en su cuartil malo
    pico = df["oi"].rolling(V_PICO, min_periods=V_PICO // 2).max()
    dd = df["oi"] / pico - 1.0
    dd_bajo = dd <= dd.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q_oi).shift(1)

    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)
    pos = ((c - l) / (h - l)).where(h > l, 0.5)
    rel_vol = vol / vol.rolling(VENT_VOL, min_periods=VENT_VOL // 2).median()

    cv, hv, lv, av = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float), a.to_numpy(float)
    cav, tbv, psv, rvv = (caida.to_numpy(float), ratio_tb.to_numpy(float),
                          pos.to_numpy(float), rel_vol.to_numpy(float))
    fl, ddb = flush.to_numpy(), dd_bajo.to_numpy()
    n = len(cv)
    ultimo_i = -1
    out = []

    for j in np.flatnonzero(fl):
        j = int(j)
        if j <= ultimo_i:
            continue
        j0 = max(0, j - w_f + 1)
        k = j0 + int(np.argmin(lv[j0:j + 1]))      # la vela de la capitulación
        ael, techo_cap = lv[k], hv[k]
        previo = hv[max(0, j - w_f):j + 1].max()   # el precio desde el que arrancó el desplome
        if not (np.isfinite(ael) and np.isfinite(techo_cap) and np.isfinite(previo)):
            continue
        if not (np.isfinite(av[j]) and av[j] > 0 and np.isfinite(cav[j])):
            continue
        mag_atr = -cav[j] * cv[j] / av[j]          # el desplome medido en ATR
        for i in range(j, min(j + q_rec, n - 1) + 1):
            if cv[i] <= techo_cap:
                continue                           # todavía no reclamó la zona de la liquidación
            if not (ddb[i] and tbv[i] >= 0.50):
                break                              # sin desapalancamiento consumado no hay tesis
            ci, ai = cv[i], av[i]
            if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
                break

            q = 0
            q += 1 if rvv[k] >= 1.5 else 0                         # capitulación con volumen
            q += 1 if mag_atr >= 1.4 * m_f else 0                  # desplome de verdad, en ATR
            q += 1 if psv[i] >= 0.6 else 0                         # el gatillo cerró arriba
            q += 1 if tbv[i] >= 0.55 else 0                        # con agresión compradora
            if q <= 1:
                break
            colchon = 1.0 if q >= 3 else 1.5

            sl = ael - colchon * ai
            d1r = (ci - sl) / ci
            if d1r < MIN_1R:
                d1r = MIN_1R
                sl = ci * (1.0 - d1r)
            if d1r > MAX_1R:
                break
            dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, (previo - ci) / ci))
            out.append(Senal(i, 1, sl=float(sl), tp=float(ci * (1.0 + dtp)),
                             trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                             max_barras=int(max_b), tag="F060"))
            ultimo_i = i
            break
    return out
