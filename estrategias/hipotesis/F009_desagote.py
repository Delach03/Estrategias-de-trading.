"""F009 — Posiciones CERRADAS, no transferidas: el interés abierto distingue las dos cosas.

Un movimiento de precio puede tener dos causas que se ven idénticas en el gráfico y en el volumen,
pero que dejan al mercado en estados opuestos:

- **Cierre forzado.** Los apalancados se liquidan o cortan. Las posiciones DESAPARECEN: el interés
  abierto cae. Lo que empujaba el precio era flujo obligado, y cuando se agota no queda nadie
  obligado a seguir: el excedente de oferta se terminó junto con el libro.
- **Transferencia.** El precio cae porque entra posicionamiento NUEVO del otro lado. Las posiciones
  no desaparecen, cambian de dueño y hasta se multiplican: el interés abierto SUBE. El libro sigue
  cargado, el flujo no era obligado y no hay ninguna razón para que el precio vuelva.

El dato nuevo hace esa distinción con una limpieza que el precio y el volumen no tienen: `oi` está
en MONEDAS, así que su caída es posiciones que se cierran y no valuación que baja. Esta hipótesis
opera UNA sola cosa: la vuelta después de un desagote CONFIRMADO del libro —el interés abierto se
derrumbó en su propio percentil extremo, el libro estaba cargado ANTES (había algo que purgar) y en
la barra en curso la caída se detuvo, que es la firma de que el motor de liquidación terminó—.

Quién pierde: el apalancado liquidado, que no vende porque crea nada sino porque le cerraron la
posición, y el que le puso el stop al lado. Por qué no se arbitra: el capital dispuesto a tomar
inventario es escaso exactamente cuando la volatilidad explota —es prima por proveer liquidez— y
exige el interés abierto barra a barra normalizado contra la escala de cada moneda.

**Relación con F001, que murió:** F001 fadeaba la barra grande con volumen y agresión taker, y le
fue peor que entrar al azar en la misma dirección (E -0,342%, p_nulo 0,99). El diagnóstico es
coherente con este mecanismo: volumen alto y taker de un lado los tienen IGUAL la liquidación y la
toma de posición nueva, así que F001 compraba las dos y la segunda no tiene vuelta. Acá no hay
filtro de tamaño de barra, ni de volumen, ni de agresión taker, ni de cierre en el extremo: el
disparador es el desagote del libro y el precio solo da el signo (si el libro se purgó mientras el
precio caía, los liquidados eran largos). No es un ajuste de F001: es el discriminante que a F001 le
faltaba, con un dato que no existía cuando se escribió.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F009_desagote",
    "mecanismo": "Una caída de precio con el interés abierto CAYENDO son posiciones que se cierran (flujo "
                 "obligado: liquidación y stops); la misma caída con el interés abierto SUBIENDO es "
                 "posicionamiento nuevo del otro lado, que no desaparece y no tiene por qué revertir. El "
                 "oi en monedas separa las dos (su caída es posiciones, no valuación). Operamos solo la "
                 "primera: desagote en el percentil extremo de la propia moneda, libro cargado ANTES (había "
                 "qué purgar) y el oi dejando de caer en la barra en curso, que es la firma de que el motor "
                 "de liquidación terminó; entrada a contramano del tramo purgado. Pierde el liquidado, que "
                 "no vende por criterio sino porque le cerraron la posición. No se arbitra porque el "
                 "capital que absorbe cascadas es escaso justo cuando la volatilidad explota: es prima por "
                 "liquidez. F001 fadeaba la barra grande con volumen y taker y perdió contra el azar: "
                 "volumen y agresión los tienen igual la liquidación y la toma de posición nueva. Acá no "
                 "hay filtro de barra, volumen ni taker; el disparador es el desagote del libro.",
    "regla": "En 1h: cambio del oi en m barras por debajo de su percentil q de 240 barras, oi de m barras "
             "atrás >= su mediana de 240 barras, oi sin caer en la barra en curso y tramo de precio de esas "
             "m barras mayor a 1,5 ATR previo -> entrada a contramano en la apertura siguiente, stop 0,5 ATR "
             "más allá del extremo del tramo, objetivo el 61,8% de lo purgado, vigencia 12 barras.",
    "prediccion": "E > +0,25% neto por operación en las 8 monedas en ambos tramos, con acierto 50-60% y "
                  "R:R cerca de 1, y exceso sobre entradas al azar de igual dirección y duración > +0,20%. "
                  "Los dos lados positivos (el desagote de cortos en una subida es el mismo evento "
                  "espejado), con el lado largo más numeroso porque el libro cargado en cripto es el largo.",
    "refuta_si": "La expectativa no cae al relajar el percentil de desagote (variante q=0,10) o al sacar la "
                 "condición de libro cargado: entonces el interés abierto no estaba discriminando nada y "
                 "esto es F001 otra vez, ya refutada. También la mata que las entradas donde el oi SUBIÓ "
                 "durante el tramo rindan parecido (sería reversión de volatilidad genérica, negativa aun "
                 "bruta en S3) o que el stop se toque más seguido que el objetivo: querría decir que el "
                 "freno del oi en una barra no prueba que el forzado se agotó.",
    "tf": "1h",
    "calentamiento": 500,
    "variantes": [{"m": 4, "q": 0.05},
                  {"m": 4, "q": 0.10},
                  {"m": 8, "q": 0.05},
                  {"m": 2, "q": 0.05}],
}

VENTANA = 240           # 10 días de 1h: la escala de desagote propia de la moneda
J_MOV = 1.5             # el tramo purgado tiene que valer la pena contra el 0,12% de costo
K_SL = 0.5              # más allá del extremo donde imprimió el último forzado
FRAC_TP = 0.618         # lo que devuelve un tramo sin oferta obligada detrás
MAX_BARRAS = 12         # medio día: si no volvió, el libro no estaba purgado
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, m, q):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, funding, largos_* (NaN donde no hay dato).

    Todo con barras <= i. Sin dato de oi las comparaciones dan False y no hay señal."""
    c, h, l, oi = df["c"], df["h"], df["l"], df["oi"]
    a = atr(df)
    previo = oi.shift(m)
    purga = ((oi - previo) / previo).where(previo > 0)      # fracción del libro que se cerró
    corte = purga.rolling(VENTANA, min_periods=VENTANA // MIN_P).quantile(q).shift(1)
    cargado = previo >= oi.rolling(VENTANA, min_periods=VENTANA // MIN_P).median().shift(1)
    freno = oi.diff() >= 0                                  # el cierre forzado se detuvo
    tramo = c - c.shift(m)
    ap = a.shift(m)                                         # ATR de ANTES del tramo, no inflado por él
    desagote = (purga <= corte) & cargado & freno
    largo = desagote & (tramo <= -J_MOV * ap)               # se purgaron largos: la oferta se terminó
    corto = desagote & (tramo >= J_MOV * ap)                # se purgaron cortos: la demanda se terminó
    piso = l.rolling(m + 1).min()
    techo = h.rolling(m + 1).max()
    cv, av, tv, pv, hv = (x.to_numpy(float) for x in (c, a, tramo, piso, techo))
    out = [Senal(int(i), 1, sl=float(pv[i] - K_SL * av[i]), tp=float(cv[i] - FRAC_TP * tv[i]),
                 max_barras=MAX_BARRAS, tag="F009")
           for i in np.flatnonzero(largo.to_numpy())]
    out += [Senal(int(i), -1, sl=float(hv[i] + K_SL * av[i]), tp=float(cv[i] - FRAC_TP * tv[i]),
                  max_barras=MAX_BARRAS, tag="F009")
            for i in np.flatnonzero(corto.to_numpy())]
    return sorted(out, key=lambda s: s.i)
