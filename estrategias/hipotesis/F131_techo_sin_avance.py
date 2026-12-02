from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F131_techo_sin_avance",
    "mecanismo": (
        "El techo del rango de 30 días se testea DOS veces. En el primer test entra posición nueva "
        "apostando a la ruptura: compra de ruptura a mercado más stops en reposo arriba del nivel. "
        "Que el OI esté igual o más alto en el segundo test dice que esa cohorte sigue cargada. "
        "El segundo test es su última tesis: si el precio vuelve al techo y no logra superar el "
        "máximo del primer test —máximo más bajo— y cierra rechazado en la mitad baja de su propia "
        "vela, esa cohorte compró el peor precio de 30 días, acumuló días de cupón y ya tiene la "
        "respuesta: el nivel no rompe. Su salida es venta a mercado y arrastra los stops que quedaron "
        "arriba del nivel. Es el Setup 2 de la fuente ('trampa alcista: OI sube en una zona estrecha "
        "de precio en máximos mientras el precio no avanza'). El otro lado natural del techo de un "
        "lateral es el carry delta-neutral, que cobra funding pero no empuja el precio al centro; "
        "el flujo que lo devuelve es la liquidación de la cohorte, y para cobrarlo hace falta saber "
        "que todavía está cargada: eso lo dice el OI, no el precio. Solo cortos: en el techo del "
        "lateral la cohorte apalancada está cargada y obligada; en el piso promedia y cobra. No es "
        "simetría. Calendario macro: la regla NO lo mira. El mecanismo es inventario acumulado en "
        "días, no repricing de información programada, y F130 ya prueba el filtro macro en RANGO: "
        "dejar esta ciega da el contraste limpio."
    ),
    "regla": (
        "RANGO 1h, solo cortos: primer test del techo de n_r barras confirmado (j = barra de máximo "
        "de h en [i-w, i-sep], h[j] >= techo - 0.25*ATR); segundo test fallido en i (h[i] en zona "
        "del techo, h[i] < h[j], cierre adentro, rechazo al cierre (c-l)/(h-l) <= 0.35); OI "
        "retenido (oi[i] >= oi[j], ambos finitos); movimiento líquido (rango vela >= 0.7*ATR, "
        "vol >= 0.9*mediana50, ATR <= p90 de las 500 barras previas); stop = max(h[j..i]) + colchón "
        "(1*ATR si Q limpia, 1.5*ATR si no); TP = min(l[j..i]); piso 1R; vigencia mb barras; "
        "trail opcional. Una señal por j y ninguna a menos de 12 barras de la anterior."
    ),
    "prediccion": (
        "n 130–350 en entrenamiento LATERAL sumando las 8 monedas (≈8–14 por moneda y año lateral; "
        "oi disponible ~2 años en 7 de las 8). E ≥ +0.35% neto por operación, PF ≥ 1.20, aciertos "
        "38–45%, payoff ~1.8 R, SR/op ≥ 0.20. R típico 1.2–2.5% del precio (el 0.12% pesa 5–10% "
        "de R). Racha perdedora esperada ≈ ln(200)/ln(1/0.60) ≈ 10, hasta 16–17 por correlación "
        "entre las 8 monedas en rango y signo de funding compartido."
    ),
    "refuta_si": (
        "(1) E ≤ 0 con n ≥ 100, o PF < 1.15. "
        "(2) El subconjunto excluido (oi[i] < oi[j]) rinde igual o mejor: la retención de OI no "
        "era el discriminante y esto es reversión genérica de techo (F047 corto E=-0.021%). "
        "(3) Quitar la condición de máximo más bajo (h[i] < h[j]) no cambia E: lo que se cobra es "
        "'vender arriba del rango', que vale 0.001% (mapa pos_rango). "
        "(4) Más del 55% de salidas por SL con colchón 1.5 ATR: el techo no sostenía, era ruptura real. "
        "(5) Racha perdedora muy por encima de 17 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "RANGO",
    "calentamiento": 1000,
    "variantes": [
        {"n_r": 720, "w": 240, "sep": 6, "mb": 120, "k_tr": 0.0},
        {"n_r": 720, "w": 240, "sep": 6, "mb": 120, "k_tr": 2.0},
        {"n_r": 480, "w": 240, "sep": 6, "mb": 120, "k_tr": 0.0},
    ],
    "fuente": "_fuentes/Interes Abierto Open Interest Absorption And Divergences.txt",
}


def senales(df, n_r, w, sep, mb, k_tr):
    """
    df: t (ms), o, h, l, c, vol, tbuy, oi (NaN donde no hay dato).
    Todo con barras cerradas <= i; entrada en la apertura de i+1.
    """
    h_s    = df["h"]
    l_s    = df["l"]
    c_s    = df["c"]
    vol_s  = df["vol"]
    tbuy_s = df["tbuy"]
    oi_s   = df["oi"]
    a_s    = atr(df, 14)

    techo_s = h_s.rolling(n_r).max().shift(1)

    h     = h_s.to_numpy()
    l     = l_s.to_numpy()
    c     = c_s.to_numpy()
    vol   = vol_s.to_numpy()
    tbuy  = tbuy_s.to_numpy()
    oi    = oi_s.to_numpy()
    a     = a_s.to_numpy()
    techo = techo_s.to_numpy()

    N      = len(h)
    result = []
    used_j = set()   # un solo disparo por primer-test j
    last_i = -13     # enforces 12-bar gap between signals

    for i in range(N):
        if np.isnan(techo[i]) or np.isnan(a[i]):
            continue

        # Ventana del primer test: [i-w, i-sep] (barras ya cerradas, j < i)
        lo = i - w
        hi = i - sep
        if lo < 0 or hi < lo:
            continue

        j = lo + int(np.argmax(h[lo:hi + 1]))

        # Condición 1: primer test llegó a la zona del techo
        if h[j] < techo[i] - 0.25 * a[i]:
            continue

        # Una sola señal por j (se consume cuando se genera, no antes)
        if j in used_j:
            continue

        # Condición 2a: segundo test fallido (precio en zona pero sin avance)
        if h[i] < techo[i] - 0.75 * a[i]:
            continue
        if h[i] >= h[j]:
            continue
        if c[i] > techo[i] - 0.25 * a[i]:
            continue
        bar_range = h[i] - l[i]
        if bar_range <= 0:
            continue
        if (c[i] - l[i]) / bar_range > 0.35:
            continue

        # Condición 2b: cohorte retenida (OI igual o más alto entre los dos tests)
        if not (np.isfinite(oi[i]) and np.isfinite(oi[j])):
            continue
        if oi[i] < oi[j]:
            continue

        # Condición 3: movimiento líquido / calidad Q
        a_win  = a[max(0, i - 500):i]
        a_fin  = a_win[np.isfinite(a_win)]
        if len(a_fin) < 50:
            continue
        p90_a = float(np.percentile(a_fin, 90))
        if a[i] > p90_a:
            continue

        if bar_range < 0.7 * a[i]:
            continue
        vol_med = float(np.median(vol[max(0, i - 50):i]))
        if np.isnan(vol_med) or vol_med <= 0:
            continue
        if vol[i] < 0.9 * vol_med:
            continue

        # Colchón según Q limpia o no
        p70_a   = float(np.percentile(a_fin, 70))
        q_limpia = (
            vol[i] > 0
            and bar_range >= 1.1 * a[i]
            and vol[i] >= 1.4 * vol_med
            and tbuy[i] / vol[i] <= 0.45
            and a[i] <= p70_a
        )
        colchon = 1.0 * a[i] if q_limpia else 1.5 * a[i]

        # Stop: AEL = máximo entre los dos tests
        ael = float(np.max(h[j:i + 1]))
        sl  = ael + colchon
        R   = sl - c[i]

        if c[i] <= 0:
            continue
        rr = R / c[i]
        if rr < 0.008 or rr > 0.050:
            continue

        # TP: mínimo entre los dos tests; piso de 1R
        tp = float(np.min(l[j:i + 1]))
        if c[i] - tp < R:
            continue

        # Gap de 12 barras entre señales (j no se consume si no pasa)
        if i - last_i < 12:
            continue

        trail = float(k_tr * a[i]) if k_tr > 0 else None
        result.append(Senal(
            int(i), -1,
            sl=float(sl),
            tp=float(tp),
            trail=trail,
            max_barras=mb,
            tag="F131",
        ))
        used_j.add(j)
        last_i = i

    return result
