from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F117_vendedor_agotado",
    "mecanismo": (
        "En backwardation profunda el corto paga cupón cada 8h; con OI cayendo durante la caída "
        "los contratos liquidados ya vendieron y ese inventario no se repite. Quedan dos cohortes "
        "obligadas a comprar: el corto tardío (paga cupón, stop sobre el mínimo del barrido) y el "
        "escritorio de basis (cubre su leg corta al desaparecer la prima). No se anticipa la "
        "cascada —F116—: se entra después, cuando el precio reclama y el cupón sigue a favor. "
        "Fuentes: funding - Crowded Longs Funding Tax Extremes and Open Interest Regimes.md; "
        "basis - Theory of Storage Convenience Yield and Crypto Basis Arbitrage.md."
    ),
    "regla": (
        "RECLAMO 1h: (A) mínimo de N barras dentro de las últimas J; "
        "(B) cierre > máx de R cierres previos y vela alcista; "
        "(C) fmed ≤ cuantil p_f de su historia 480 barras y fmed < 0, "
        "y OI ≤ (1-d)×media(W barras). Stop = piso − colchón Q. "
        "TP = máx h de las últimas 72 barras. max_barras=120."
    ),
    "prediccion": (
        "n ≈ 250 en entrenamiento (rango 150–450; 8 monedas capitulan juntas). "
        "Aciertos ≈ 40%, payoff ≈ 1.7R, E > +0.3% por operación, PF ≥ 1.25, "
        "duración mediana 25–45h. Racha perdedora ≈ 11, hasta 17–18 por correlación entre monedas."
    ),
    "refuta_si": (
        "E ≤ 0 o PF < 1.15; variante 2 no mejora a la 1 (mecanismo más extremo no aporta); "
        "quitar condición C deja E igual (funding/OI no contribuyen); "
        "SL ≥ 60% de salidas con E < −3%; racha perdedora muy por encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "RECLAMO",
    "calentamiento": 1000,
    "variantes": [
        {"N": 120, "J": 24, "R": 5, "p_f": 25, "W": 72, "d": 0.00, "trail_on": 0},
        {"N": 168, "J": 12, "R": 5, "p_f": 10, "W": 72, "d": 0.02, "trail_on": 0},
        {"N": 120, "J": 24, "R": 5, "p_f": 25, "W": 72, "d": 0.00, "trail_on": 1},
    ],
}


def senales(df, N, J, R, p_f, W, d, trail_on):
    """
    df: t (ms), o, h, l, c, vol, tbuy, oi, funding, etc. Barras cerradas al índice i.
    Señal generada en i; ejecución en apertura de i+1.
    """
    c = df["c"]
    o = df["o"]
    h = df["h"]
    l = df["l"]
    vol = df["vol"]
    tbuy = df["tbuy"]
    funding = df["funding"]
    oi = df["oi"]
    a = atr(df)

    # (A) el mínimo de N barras ocurrió dentro de las últimas J barras
    # rolling(J).min() <= rolling(N).min() solo puede cumplirse como igualdad (J <= N),
    # lo que indica que el mínimo de N barras cayó en la ventana más reciente de J barras.
    piso = l.rolling(J).min()
    pisoN = l.rolling(N).min()
    cond_a = piso <= pisoN

    # (B) reclamo: cierre es el máximo de las últimas R+1 barras (incluye la actual) y vela alcista
    cond_b = (c > c.shift(1).rolling(R).max()) & (c > o)

    # (C) apalancamiento: funding en backwardation extrema + OI en contracción
    # fmed: media de funding en ventana de 24 barras (mín 3 valores no-NaN)
    fmed = funding.rolling(24, min_periods=3).mean()
    # qf: cuantil p_f de fmed sobre las últimas 480 barras (mín 120 valores no-NaN)
    qf = fmed.rolling(480, min_periods=120).quantile(p_f / 100.0)
    cond_fund = (fmed <= qf) & (fmed < 0.0)

    oi_media = oi.rolling(W).mean()
    cond_oi = oi <= (1.0 - d) * oi_media

    cond_c = cond_fund & cond_oi

    senales_flag = cond_a & cond_b & cond_c

    # Calidad Q por señal: mediana de volumen sobre 20 barras
    vol_med20 = vol.rolling(20).median()

    # TP estructural: máximo de las últimas 72 barras de h (techo del tramo que originó la caída)
    tp_series = h.rolling(72).max()

    # Arrays numpy para el bucle
    flag_arr = senales_flag.to_numpy()
    cv = c.to_numpy()
    av = a.to_numpy()
    pisov = piso.to_numpy()
    volv = vol.to_numpy()
    tbuv = tbuy.to_numpy()
    vm20v = vol_med20.to_numpy()
    tpv = tp_series.to_numpy()

    result = []
    for i in np.flatnonzero(flag_arr):
        ai = av[i]
        if np.isnan(ai) or ai <= 0:
            continue

        # Calidad Q: colchón elegido por señal según agresión y volumen relativo
        vi = volv[i]
        ti = tbuv[i]
        vm = vm20v[i]
        agr = (ti / vi) if (vi > 0 and not np.isnan(ti) and not np.isnan(vi)) else np.nan
        vrel = (vi / vm) if (vm > 0 and not np.isnan(vm)) else np.nan

        if (not np.isnan(agr)) and (not np.isnan(vrel)) and agr >= 0.55 and vrel >= 1.2:
            colchon = 1.0 * ai
        else:
            colchon = 1.5 * ai

        sl = pisov[i] - colchon
        tp = tpv[i]
        ci = cv[i]

        if np.isnan(sl) or np.isnan(tp) or np.isnan(ci):
            continue

        # Rechazo: distancia al stop fuera de [1%, 6%] del precio
        dist = (ci - sl) / ci
        if dist < 0.010 or dist > 0.060:
            continue

        r_dist = ci - sl
        # Rechazo: TP no ofrece al menos 1R de recorrido sobre la entrada
        if tp - ci < 1.0 * r_dist:
            continue

        trail = float(r_dist) if trail_on == 1 else None

        result.append(Senal(int(i), 1, sl=float(sl), tp=float(tp),
                            trail=trail, max_barras=120, tag="F117"))
    return result
