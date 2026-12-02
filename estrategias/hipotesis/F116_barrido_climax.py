from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F116_barrido_climax",
    "mecanismo": (
        "En régimen bajista, la barra de 1h que perfora el mínimo de N barras con clímax de "
        "volumen y cierra de vuelta por encima del nivel contiene la cascada de liquidaciones "
        "Y su absorción completa. El flujo forzado (taker puro, 87,8% en 30 min según "
        "_conocimiento/Liquidaciones...) se agotó dentro de la misma hora; quien compró ahí "
        "queda largo abajo y necesita que el precio suba para pasar el inventario, y el "
        "liquidado ya no puede volver a vender. Pierden: (a) los largos forzados, vendieron "
        "sin elegir precio; (b) los cortos tardíos que vendieron el barrido y ahora están del "
        "lado equivocado del reclamo. El filtro de clímax invierte el signo respecto de F004: "
        "en régimen bajista la venta acelerada es firma de flujo forzado, no de información."
    ),
    "regla": (
        "RECLAMO 1h: largo en apertura de i+1 cuando la barra i (a) perfora el mínimo de las "
        "N barras cerradas anteriores por al menos 0.10 ATR, (b) tiene volumen >= u × mediana "
        "de 120 barras, y (c) cierra sobre el piso perforado, sobre su propia apertura y en la "
        "mitad superior del rango. Calidad Q por señal determina el colchón ATR del stop. "
        "Stop bajo el mínimo del barrido. TP al punto medio del rango previo, acotado a 3R. "
        "Trailing 1R. Límite de emergencia 72 barras."
    ),
    "prediccion": (
        "n ≈ 300–550 en entrenamiento (8 monedas × 334 días bajistas) y ~50–100 en "
        "walk-forward (42 días bajistas): el riesgo real de C1 está en el walk-forward y es "
        "estructural de la sección. E > +0.35% neto/op en ambos tramos, PF >= 1.25, aciertos "
        "38–45% con payoff ~1.9R (R típico 1.5–2.5%, costo 0.12% ≈ 5–8% de R), SR/op >= 0.20. "
        "~8–12 operaciones por moneda y año bajista. Racha perdedora esperada ≈ 11; hasta ~18 "
        "porque las 8 monedas capitulan el mismo día."
    ),
    "refuta_si": (
        "(1) El exceso sobre el nulo no depende del clímax: si con u=1.0 rinde igual, se está "
        "comprando reversión genérica de mecha, ya refutada. "
        "(2) Motivo SL > 55% de salidas: el cierre sobre el nivel no probaría agotamiento. "
        "(3) Exceso sobre largos al azar del mismo régimen <= 0 pese a E > 0. "
        "(4) Variante u=2.8 negativa: borde solo en un valor exacto = sobreajuste. "
        "(5) Racha perdedora muy por encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "RECLAMO",
    "calentamiento": 300,
    "variantes": [{"N": 48, "u": 2.0}, {"N": 48, "u": 2.8}],
    "deriva_de": "F004_reclamo",
}


def senales(df, N, u):
    """Barrido clímax intrabarra: perforación del mínimo de N barras con clímax de volumen
    y reclamo dentro de la misma hora. Solo largos; el banco filtra régimen BAJISTA."""
    o = df["o"].to_numpy()
    h = df["h"].to_numpy()
    l = df["l"].to_numpy()
    c = df["c"].to_numpy()
    vol = df["vol"].to_numpy()
    tbuy = df["tbuy"].to_numpy()
    a = atr(df, 14).to_numpy()

    piso = df["l"].rolling(N).min().shift(1).to_numpy()
    techo = df["h"].rolling(N).max().shift(1).to_numpy()
    vmed = df["vol"].rolling(120).median().shift(1).to_numpy()

    hl = h - l
    pos = np.where(hl > 0, (c - l) / hl, np.nan)
    rtb = np.where(vol > 0, tbuy / vol, 0.5)

    barrido = (l < piso) & ((piso - l) >= 0.10 * a)
    climax = vol >= u * vmed
    reclamo = (c > piso) & (c > o) & (pos >= 0.50)
    candidatas = barrido & climax & reclamo

    result = []
    for i in np.flatnonzero(candidatas):
        q1 = int(pos[i] >= 0.70)
        q2 = int(rtb[i] >= 0.50)
        q3 = int(hl[i] >= 1.5 * a[i])
        Q = q1 + q2 + q3
        if Q == 0:
            continue
        colchon = 1.0 if Q >= 2 else 1.5
        sl = l[i] - colchon * a[i]
        R = c[i] - sl
        if R > 4.0 * a[i]:
            continue
        if c[i] > 0 and R / c[i] < 0.008:
            continue
        meta_i = (techo[i] + piso[i]) / 2.0
        if meta_i - c[i] < 1.2 * R:
            continue
        tp = c[i] + min(meta_i - c[i], 3.0 * R)
        result.append(Senal(int(i), 1, sl=float(sl), tp=float(tp), trail=float(R),
                            max_barras=72, tag="F116"))
    return result
