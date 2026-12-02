from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F118_minimo_hueco",
    "mecanismo": (
        "Mínimo nuevo de N días sin venta agresiva neta (delta taker positivo en barrido+reclamo): "
        "la ruptura la hizo retiro del bid, no vendedores a mercado. Pierden: (a) el corto de ruptura "
        "atrapado cuando el nivel se recupera con cierre; (b) el proveedor de liquidez pasiva que quedó "
        "corto de inventario y debe recomprar sin referencia. No se arbitra porque exige aguantar un "
        "mínimo nuevo en bajista. El vendedor agresivo SÍ estuvo activo en las 24 h previas al barrido: "
        "empujó el precio pero se retiró del mínimo. Espejo medido de F116 (que compró el clímax y "
        "dio E −1.010%): acá se entra en el reclamo posterior sobre la ruptura sin oferta agresiva. "
        "Fuente: Liquidaciones Liquidation Cascades Branching And Timing."
    ),
    "regla": (
        "RECLAMO 1h, BTC bajista. "
        "Barrido del mínimo de N días (cierre bajo el nivel, 1ra vez) con movimiento líquido "
        "(penetración ≥ 0.25×ATR, vol relativo ≥ 1.2). "
        "Gatillo = 1ra vela en [j+1, j+S] que cierra sobre el nivel. "
        "Flujo: delta taker neto positivo en [j..i] y negativo en las 24 h previas a j. "
        "AEL = piso = min(l[j..i]). Colchón 1×ATR si Q ok, 1.5×ATR si no. "
        "Rechazo si R fuera de [0.8, 4.0]×ATR o R < 1% del precio. "
        "TP = min(cima de la pierna prevía, entrada+4R), exige recorrido ≥ 1.2R al techo. "
        "max_barras=96."
    ),
    "prediccion": (
        "110–220 operaciones en entrenamiento sumando las 8 monedas (334 días bajistas; "
        "las monedas capitulan juntas). Aciertos 36–42%, payoff ≈ 2.3 R, "
        "E > +0.30% neto de costos en régimen bajista, exceso sobre azar > +0.5% por operación, "
        "≥ 6/8 monedas sobre el azar. Racha perdedora esperada ≈ 11, hasta ~18 por sincronía."
    ),
    "refuta_si": (
        "E ≤ 0 o p_nulo > 0.10 en entrenamiento. "
        "Prueba del espejo: si el subconjunto con delta taker negativo (ruptura CON oferta agresiva) "
        "rinde igual o mejor, el signo del flujo no aporta nada y todo es 'barrido+reclamo', "
        "ya medido como negativo en F116. "
        "Racha perdedora muy por encima de 18 con R medio negativo. "
        "Mayoría de señales fuera de [0.8, 4.0]×ATR o sin recorrido al techo de 1.2×R."
    ),
    "tf": "1h",
    "seccion": "RECLAMO",
    "calentamiento": 760,
    "variantes": [
        {"n_dias": 10, "S": 4, "u": 0.04, "k_tr": 0.0},
        {"n_dias": 20, "S": 4, "u": 0.04, "k_tr": 0.0},
    ],
    "fuente": "_fuentes/Liquidaciones Liquidation Cascades Branching And Timing.txt",
}


def senales(df, n_dias, S, u, k_tr):
    """
    df columnas usadas: o, h, l, c, vol, tbuy.
    Ejecuta en la apertura de i+1; solo barras cerradas.
    """
    l_s = df["l"]
    h_s = df["h"]
    c_s = df["c"]
    vol_s = df["vol"]
    tbuy_s = df["tbuy"]
    a_s = atr(df)

    L = n_dias * 24

    # nivel[b] = min(l[b-L .. b-1])  — rolling(L).min().shift(1)
    nivel_s = l_s.rolling(L).min().shift(1)
    # mediana de volumen de las 20 barras anteriores
    vol_med_s = vol_s.rolling(20).median().shift(1)

    l_arr = l_s.to_numpy()
    h_arr = h_s.to_numpy()
    c_arr = c_s.to_numpy()
    vol_arr = vol_s.to_numpy()
    a_arr = a_s.to_numpy()
    nivel_arr = nivel_s.to_numpy()
    vol_med_arr = vol_med_s.to_numpy()
    # delta taker: 2*tbuy - vol > 0 → compradores agresivos netos
    dlt_arr = (2.0 * tbuy_s - vol_s).to_numpy()

    n = len(l_arr)
    result = []

    # eventos de barrido activos: (j, nivel_en_j, expiry=j+S)
    active_events = []

    for b in range(1, n):

        # ── procesar eventos activos: buscar el primer i > j con c > nivel_j ──
        still_active = []
        for (j, nj, expiry) in active_events:
            if b > expiry:
                continue  # ventana expirada, evento muerto

            if c_arr[b] > nj:
                # Primera barra con cierre sobre el nivel → gatillo i = b
                # (si falla alguna condición el evento también muere)

                # Regla 5a: flujo neto comprador en [j..i]
                vol_sum = np.sum(vol_arr[j : b + 1])
                if vol_sum <= 0.0:
                    continue
                dlt_sum = np.sum(dlt_arr[j : b + 1])
                if dlt_sum / vol_sum < u:
                    continue

                # Regla 5b: vendedor agresivo antes del barrido (24 h previas)
                if j < 24:
                    continue
                pre_vol = np.sum(vol_arr[j - 24 : j])
                if pre_vol <= 0.0:
                    continue
                if np.sum(dlt_arr[j - 24 : j]) / pre_vol >= 0.0:
                    continue  # no hubo presión vendedora antes

                # Regla 7: AEL, calidad Q y colchón
                i = b
                piso = float(np.min(l_arr[j : i + 1]))

                flow = dlt_sum / vol_sum
                q1 = flow >= 2.0 * u

                bar_range = max(h_arr[i] - l_arr[i], 1e-12)
                q2 = (c_arr[i] - l_arr[i]) / bar_range >= 0.66

                if i >= 119:
                    a_mean = float(np.mean(a_arr[i - 119 : i + 1]))
                    q3 = a_arr[i] / max(a_mean, 1e-12) <= 1.30
                else:
                    q3 = False

                colchon = 1.0 * a_arr[i] if (q1 and q2 and q3) else 1.5 * a_arr[i]
                sl = piso - colchon
                R = c_arr[i] - sl
                if R <= 0.0:
                    continue

                # Regla 8: rechazo por tamaño de R
                r_atr = R / max(a_arr[i], 1e-12)
                if r_atr < 0.8 or r_atr > 4.0:
                    continue
                if R / max(c_arr[i], 1e-12) < 0.010:
                    continue

                # Regla 9: techo de la pierna y recorrido mínimo
                if j < 72:
                    continue
                techo = float(np.max(h_arr[j - 72 : i + 1]))
                if techo - c_arr[i] < 1.2 * R:
                    continue
                tp = min(techo, c_arr[i] + 4.0 * R)

                trail = float(k_tr * a_arr[i]) if k_tr > 0.0 else None

                result.append(
                    Senal(
                        int(i),
                        1,
                        sl=float(sl),
                        tp=float(tp),
                        trail=trail,
                        max_barras=96,
                        tag="F118",
                    )
                )
                # evento consumido (no se agrega a still_active)

            else:
                still_active.append((j, nj, expiry))

        active_events = still_active

        # ── verificar si la barra b es un nuevo evento de barrido j ──
        if np.isnan(nivel_arr[b]) or np.isnan(nivel_arr[b - 1]):
            continue
        if np.isnan(a_arr[b]) or np.isnan(vol_med_arr[b]):
            continue

        # Regla 2: primera rotura del nivel (nivel intacto en b-1)
        if not (l_arr[b] < nivel_arr[b] and c_arr[b] < nivel_arr[b]):
            continue
        if l_arr[b - 1] < nivel_arr[b - 1]:
            continue  # el nivel ya estaba roto antes

        # Regla 3: movimiento líquido
        if (nivel_arr[b] - l_arr[b]) / max(a_arr[b], 1e-12) < 0.25:
            continue
        if vol_arr[b] / max(vol_med_arr[b], 1e-12) < 1.2:
            continue

        active_events.append((b, nivel_arr[b], b + S))

    return result
