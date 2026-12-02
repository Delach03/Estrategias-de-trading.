# -*- coding: utf-8 -*-
"""F057 — El corto que paga alquiler por estar en contra de la tendencia.

(1h, COMPRAS, solo largos. Dos condiciones: apalancamiento + precio.)

DE DÓNDE SALE

`funding` es el mejor ingrediente de este laboratorio: 9 hipótesis lo usaron, 8 le ganaron al azar,
exceso mediano +0,389%. Y toda la familia lo usó para lo MISMO: el largo que paga. F010_renta,
F048_renta_rango, F049_renta_ventas, F053_techo_rentado y F054_renta_apertura miden la sangría del
comprador y venden. Nadie miró nunca el otro signo.

El signo del funding no es un detalle de calibración: dice QUIÉN paga. Positivo, pagan los largos
—es casi siempre así, y es la mitad que ya se explotó—. NEGATIVO, el perpetuo cotiza por debajo del
spot y pagan los CORTOS. En una tendencia alcista declarada (sección COMPRAS: BTC +15% a 90 días),
funding negativo sostenido es un hecho raro y muy específico: hay una cohorte corta lo bastante
grande como para empujar el perpetuo por debajo del contado, y lo está haciendo contra la tendencia
mayor. Esa cohorte no solo está perdiendo en precio: está PAGANDO cada 8 horas por el derecho de
seguir perdiendo. Es la contraparte mejor identificada que hay en estos datos, porque la identifica
un asiento contable y no una interpretación de velas.

QUIÉN PIERDE: el vendedor contratendencia. Su tesis es "esto ya subió demasiado"; su posición le
cuesta plata en precio y en cupón a la vez, y el cupón corre sin importar lo que haga el gráfico.
Un corto así tiene su stop en un solo lugar: arriba del último máximo que el precio dejó, porque ese
máximo es la prueba de que su tesis no funcionó. Cuando el precio retrocede y después RECUPERA ese
máximo, su salida no es paciente: es la ejecución de un stop con cupón acumulado encima. Del otro
lado, además, el que vendió el retroceso esperando continuación de la baja queda atrapado en el
mismo nivel. Las dos cohortes compran en el mismo punto.

POR QUÉ NO SE ARBITRA: la respuesta natural al funding negativo es la base invertida —comprar el
perpetuo y vender el contado, cobrando el cupón—, y eso es exactamente lo que no mueve el precio:
es delta cero, no direccional. El flujo que mueve el precio es la cobertura del corto apretado, y
para cobrarlo hay que tomar riesgo direccional largo justo en el momento en que el precio "ya subió
demasiado", que es la lectura que el propio corto está pagando por mantener.

EL GATILLO ES EL SEGUNDO MOVIMIENTO

El primer movimiento es el impulso que dejó el máximo de swing. El segundo —el que se opera— es la
RECUPERACIÓN de ese máximo después del retroceso: primer cierre de 1h por encima de un pivote de 3
barras YA CONFIRMADO (existe recién 3 barras después de formarse), habiendo retrocedido antes al
menos medio ATR por debajo de él. No se compra el impulso ni el retroceso: se compra la hora en que
el nivel que define el stop del corto deja de contenerlo.

ESTO NO ES F053 NI F054 AL REVÉS. Esas dos venden al que cobra... no: venden al que paga, y el que
paga ahí es el largo, en rango o en bajista. Acá la cohorte es la opuesta, el signo del dato es el
opuesto, el lado es el opuesto, la sección es la opuesta y el gatillo es una recuperación de nivel y
no un barrido fallido ni un sello de funding. Lo único compartido es la idea de que un costo de
inventario identifica mejor a una contraparte que cualquier lectura de sentimiento.

STOP Y SALIDA: AEL = el mínimo del retroceso (ventana de 12 barras cerradas), que es el ancla que
dejó el movimiento líquido. Colchón por calidad Q de cada señal (desplazamiento en ATR, volumen
contra su mediana de 20, cierre dentro del rango, `tbuy/vol`): 1,0 ATR con Q limpia, 1,5 ATR con
cierre flojo, agresión tibia o expansión; sin movimiento líquido no hay ancla y no se entra.
Objetivo estructural: extensión 1,272 de la pierna (mínimo del retroceso -> máximo recuperado),
acotada a [1,5R, 4,0R]. Sin trailing en la variante que se juzga: el que cubre un corto rentado no
se detiene en el primer rechazo, y el ratchet es lo que arruinó a F049 (TRAIL n=160 E=-1,572%).
"""
import numpy as np
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F057_cortos_rentados",
    "seccion": "COMPRAS",
    "mecanismo": (
        "funding es el mejor ingrediente medido acá (9 hipótesis, 8 le ganaron al azar, exceso "
        "mediano +0,389%) y las cinco de su familia (F010, F048, F049, F053, F054) usaron siempre la "
        "misma mitad: el LARGO que paga. El signo del funding no es calibración, dice quién paga: "
        "negativo significa que el perpetuo cotiza por debajo del contado y que pagan los CORTOS. En "
        "una tendencia alcista declarada eso es un hecho raro y específico: existe una cohorte corta "
        "lo bastante grande para empujar el perpetuo debajo del spot, y lo hace contra la tendencia "
        "mayor. No solo pierde en precio: paga cada 8 horas por el derecho de seguir perdiendo, y la "
        "identifica un asiento contable, no una interpretación de velas. Un corto contratendencia "
        "tiene el stop en un solo lugar, arriba del último máximo que el precio dejó, porque ese "
        "máximo es la prueba de que su tesis falló; cuando el precio retrocede y después RECUPERA "
        "ese máximo, su salida es la ejecución de un stop con cupón acumulado encima, y al lado sale "
        "el que vendió el retroceso esperando continuación: las dos cohortes compran en el mismo "
        "punto. No se arbitra porque la respuesta natural al funding negativo es la base invertida "
        "—comprar perpetuo, vender contado, cobrar el cupón—, que es delta cero y no mueve el "
        "precio; el flujo que lo mueve es la cobertura del corto apretado, y cobrarla exige tomar "
        "riesgo direccional largo justo cuando 'esto ya subió demasiado', que es la lectura que el "
        "corto está pagando por mantener."
    ),
    "regla": (
        "En 1h (COMPRAS, solo largos). (b) Los cortos pagan: media(funding, w_h) <= 0 (en las "
        "últimas w_h horas el lado corto pagó en neto, no cobró) y además <= su cuantil q_f de "
        "336 h en esa moneda (es barato para el largo incluso contra su propia historia). (a) "
        "Recuperación: primer cierre de 1h por encima del último máximo pivote de 3 barras YA "
        "CONFIRMADO (visible recién 3 barras después), habiendo retrocedido antes >= 0,5 ATR por "
        "debajo de ese nivel. Las dos -> largo en la apertura siguiente. Stop: mínimo del retroceso "
        "(AEL, 12 barras cerradas) menos 1,0 ATR con Q limpia o 1,5 ATR con cierre flojo, agresión "
        "tibia o expansión; sin movimiento líquido no se entra. Rechazo si 1R sale de [0,6%, 6,0%]. "
        "TP en la extensión 1,272 de la pierna (mínimo del retroceso -> máximo recuperado) acotada a "
        "[1,5R, 4,0R]; vigencia max_b como interruptor."
    ),
    "prediccion": (
        "El funding negativo sostenido es raro en alcista: espero que califique ~10-15% de las horas "
        "alcistas y que el cruce dispare en ~1-2% de las barras, o sea n entre 120 y 300 en "
        "entrenamiento ALCISTA sumando las 8 monedas (~8-10 operaciones por moneda y año; funding "
        "recorta el entrenamiento a ~3,3 años en BTC y ~2 en las otras 7) y entre 60 y 140 en "
        "walk-forward. E > +0,60% neto por operación, PF >= 1,35, acierto 42-48% con payoff ~2,0 R "
        "(R típico 1,2-2,5%, el 0,12% pesa 5-10% de R), SR/op >= 0,22 en entrenamiento, y exceso "
        "sobre compras al azar del mismo régimen en >= 6 de 8 monedas. Salidas: TP y TIEMPO se "
        "quedan con la plata y SL por debajo del 40%. Racha perdedora esperada ~ ln(200)/ln(1/0,55) "
        "~ 9, y hasta ~17 porque el funding negativo llega a las 8 monedas a la vez."
    ),
    "refuta_si": (
        "La mata que E no dependa del signo: si la misma regla con media(funding, w_h) >= 0 rinde lo "
        "mismo, lo que se cobra es la recuperación de nivel en tendencia (continuación pura, prima "
        "hermana de S1 Donchian, que ya no le gana al azar) y la cohorte corta rentada no existe. La "
        "mata que el cuantil q_f no agregue nada sobre el signo solo. La mata que n no llegue a 100 "
        "en walk-forward: ahí el hecho es demasiado raro para operarlo, por más que el mecanismo sea "
        "correcto. La mata que el SL se coma más del 45% de las salidas: querría decir que el mínimo "
        "del retroceso no es ancla y que la recuperación del pivote no aprieta a nadie. Y racha "
        "perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 560,
    "variantes": [
        {"w_h": 48, "q_f": 0.40, "max_b": 120, "k_tr": 0.0},
        {"w_h": 72, "q_f": 0.40, "max_b": 120, "k_tr": 0.0},
        {"w_h": 48, "q_f": 0.25, "max_b": 120, "k_tr": 0.0},
        {"w_h": 48, "q_f": 0.40, "max_b": 96, "k_tr": 2.0},
    ],
}

VENT_PCT = 336      # 14 días: lo que el funding de ESTA moneda considera normal
KP = 3              # pivote de 3 barras a cada lado: confirmado recién 3 barras después
LIM_PIV = 120       # 5 días: si no hay pivote reciente, no hay nivel que defienda a nadie
VENT_PB = 8         # el retroceso tiene que haber existido: ventana donde se mide su profundidad
VENT_AEL = 12       # el mínimo del retroceso: el ancla que dejó el movimiento
VENT_VOL = 20
PROF_PB = 0.5       # profundidad mínima del retroceso, en ATR
EXT = 1.272         # extensión estructural de la pierna recuperada
MIN_1R = 0.006
MAX_1R = 0.060
TP_MIN = 1.5
TP_MAX = 4.0


def senales(df, w_h=48, q_f=0.40, max_b=120, k_tr=0.0):
    """df: t (ms, apertura), o, h, l, c, vol, tbuy y derivados. Todo decidido con barras <= i."""
    h, l, c, vol, tbuy = df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    # (b) en las últimas w_h horas el lado CORTO pagó, y pagó barato para el largo incluso
    # contra la propia historia de la moneda
    f_bar = df["funding"].rolling(w_h, min_periods=w_h // 2).mean()
    f_q = f_bar.rolling(VENT_PCT, min_periods=VENT_PCT // 2).quantile(q_f).shift(1)
    rentados = (f_bar <= 0.0) & (f_bar <= f_q)

    # (a) el nivel que define el stop del corto: último máximo pivote YA CONFIRMADO
    pico = h.where(h >= h.rolling(2 * KP + 1, center=True).max())
    nivel = pico.shift(KP).ffill(limit=LIM_PIV)
    # el retroceso existió: en las últimas VENT_PB barras el precio estuvo bien debajo del nivel
    hubo_pb = l.rolling(VENT_PB).min().shift(1) <= nivel - PROF_PB * a
    cruce = (c > nivel) & (c.shift(1) <= nivel.shift(1)) & hubo_pb

    med_vol = vol.rolling(VENT_VOL).median().shift(1)
    ael_s = l.rolling(VENT_AEL).min()

    hv, lv, cv = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, volv, tbv = a.to_numpy(float), vol.to_numpy(float), tbuy.to_numpy(float)
    mvv, nvv, aelv = med_vol.to_numpy(float), nivel.to_numpy(float), ael_s.to_numpy(float)

    out = []
    for i in np.flatnonzero((cruce & rentados).to_numpy()):
        i = int(i)
        ci, ai, niv, ael = cv[i], av[i], nvv[i], aelv[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and np.isfinite(niv) and np.isfinite(ael)):
            continue
        if ci <= 0 or ai <= 0 or ael >= niv:
            continue

        # calidad Q de ESTA señal: define el colchón, o descarta la entrada
        rango = hv[i] - lv[i]
        desp = rango / ai
        volr = volv[i] / mvv[i] if (np.isfinite(mvv[i]) and mvv[i] > 0) else 0.0
        cierre = (ci - lv[i]) / rango if rango > 0 else 0.5
        agr = tbv[i] / volv[i] if volv[i] > 0 else 0.5
        if not (desp >= 0.6 and volr >= 0.9):
            continue                        # sin movimiento líquido no hay ancla: no se entra
        if agr < 0.48 or cierre < 0.45:
            continue                        # recuperación sin agresión: nadie está cubriendo todavía
        if volr >= 2.5 and desp <= 0.9:
            continue                        # esfuerzo sin resultado: lo están absorbiendo arriba
        colchon = 1.0 if (cierre >= 0.60 and agr >= 0.55 and desp <= 1.8) else 1.5

        sl = ael - colchon * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:                    # el colchón nunca se achica: se ensancha
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue                        # pierna estirada: no hay ancla pagable
        objetivo = (ael + EXT * (niv - ael) - ci) / ci
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, objetivo))
        out.append(Senal(i, 1, sl=float(sl), tp=float(ci * (1.0 + dtp)),
                         trail=float(k_tr * d1r * ci) if k_tr > 0 else None,
                         max_barras=int(max_b), tag="F057"))
    return out
