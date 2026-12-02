from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F129_retroceso_perezoso",
    "mecanismo": (
        "Dentro de una tendencia propia alineada (D1 y H4), el retroceso lo produce oferta de "
        "UNA cohorte: el tenedor que cierra un ganador por efecto disposición (Odean 1998; "
        "Grinblatt y Han 2005). Ese inventario se agota y después tiene que recomprar más arriba. "
        "La pista que distingue esa oferta agotable de un vendedor nuevo informado no es el precio "
        "ni el volumen: es la FORMA del camino. Muchos vendedores chicos, descoordinados y a "
        "precios distintos devuelven el precio con un camino largo y solapado (baja eficiencia); "
        "un vendedor informado con tamaño lo devuelve con un camino limpio y direccional (alta "
        "eficiencia). La cantidad central es el cociente entre la eficiencia del retroceso y la "
        "del impulso que lo creó: escala libre, anclada a la propia moneda, sin umbral absoluto. "
        "No se arbitra porque en pantalla el estado se lee como 'la tendencia se está dando "
        "vuelta' justo cuando la oferta ya se gastó."
    ),
    "regla": (
        "RANGO 1h, ambos lados: alineación D1+H4 con medias propias, retroceso perezoso medido "
        "por eficiencia relativa impulso/retroceso, gatillo al cierre por encima del máximo "
        "anterior, stop bajo el piso del retroceso más colchón ATR por calidad Q."
    ),
    "prediccion": (
        "n 150–350 en entrenamiento (8 monedas, 420 días LATERAL, ~35% barras alineadas, ~1 "
        "evento cada 6 días-moneda alineados, ~6 por moneda y año). Aciertos 40–46%, payoff "
        "1.8–2.2 R. E > +0.25% neto por operación, PF >= 1.20, SR/op >= 0.25 en entrenamiento "
        "y >= 0.35 en walk-forward, exceso > +0.20% sobre entradas al azar del mismo lado dentro "
        "de LATERAL con p < 0.05 y en >= 6 de 8 monedas. Racha perdedora esperada "
        "~ln(250)/ln(1/0.57) ~ 10, hasta ~16 por correlación entre monedas."
    ),
    "refuta_si": (
        "(1) Con p=1.20 (retroceso igual o más eficiente que el impulso) rinde igual o mejor: "
        "la pereza no es lo que paga. (2) No le gana a entradas al azar del mismo lado en "
        "LATERAL: lo cobrado fue la deriva del lado. (3) Un lado positivo y el otro claramente "
        "negativo: el mecanismo se declara simétrico. (4) Más de la mitad de operaciones mueren "
        "por stop. (5) Racha perdedora muy por encima de 16 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "RANGO",
    "calentamiento": 1000,
    "variantes": [
        {"d": 2.0, "p": 0.60, "tr": 1.0},
        {"d": 2.0, "p": 0.45, "tr": 1.0},
        {"d": 2.0, "p": 0.60, "tr": 0.0},
    ],
    "fuente": "_fuentes/Conductual Disposition Effect Odean Momentum Lecture.txt",
}


def senales(df, d, p, tr):
    """
    df: t (ms), o, h, l, c, vol, tbuy y derivados.
    d  : multiplicador ATR para exigir pierna mínima (default 2.0).
    p  : techo de eficiencia relativa retroceso/impulso (default 0.60).
    tr : factor del trail en unidades de distancia entrada→AEL (0.0 = sin trailing).
    """
    c_s = df["c"]
    h_s = df["h"]
    l_s = df["l"]
    v_s = df["vol"]
    tb_s = df["tbuy"]
    a_s = atr(df)

    cv = c_s.to_numpy()
    hv = h_s.to_numpy()
    lv = l_s.to_numpy()
    vv = v_s.to_numpy()
    tbv = tb_s.to_numpy()
    av = a_s.to_numpy()

    n = len(cv)

    # Medias para alineación (precio)
    s_len = c_s.rolling(480).mean().to_numpy()   # ~20 días en 1h
    s_cor = c_s.rolling(120).mean().to_numpy()   # ~5 días en 1h

    result = []
    # Enfriamiento: última barra donde se generó señal por moneda (aquí es una moneda a la vez)
    last_signal_bar = -999

    for i in range(800, n):
        # --- LARGO ---
        # 1. Alineación D1 y H4
        if (i < 120 or np.isnan(s_len[i]) or np.isnan(s_cor[i])
                or np.isnan(s_len[i - 120]) or np.isnan(s_cor[i - 24])):
            # también intentamos el CORTO más abajo; aquí saltamos ambos
            pass
        else:
            long_aligned = (
                cv[i] > s_len[i]
                and s_len[i] > s_len[i - 120]
                and s_cor[i] > s_len[i]
                and s_cor[i] > s_cor[i - 24]
            )
            short_aligned = (
                cv[i] < s_len[i]
                and s_len[i] < s_len[i - 120]
                and s_cor[i] < s_len[i]
                and s_cor[i] < s_cor[i - 24]
            )

            for direction in (1, -1):
                aligned = long_aligned if direction == 1 else short_aligned
                if not aligned:
                    continue

                # Enfriamiento 12 barras
                if i - last_signal_bar < 12:
                    continue

                # 2. Pierna con ancla
                # Buscar último pivote confirmado con k=6 en las 240 barras previas
                # Para LARGO: pivote bajo; para CORTO: pivote alto
                i_piv = -1
                # j <= i-7 (confirmado con k=6: necesita j+6 <= i-1, es decir j <= i-7)
                search_start = max(6, i - 240)
                search_end = i - 7  # inclusive

                if search_end < search_start:
                    continue

                if direction == 1:
                    # Pivote bajo: l[j] == min(l[j-6:j+7])
                    best_val = np.inf
                    for j in range(search_start, search_end + 1):
                        if j < 6:
                            continue
                        window = lv[j - 6: j + 7]
                        if len(window) < 13:
                            continue
                        if lv[j] == window.min() and lv[j] < best_val:
                            best_val = lv[j]
                            i_piv = j
                else:
                    # Pivote alto: h[j] == max(h[j-6:j+7])
                    best_val = -np.inf
                    for j in range(search_start, search_end + 1):
                        if j < 6:
                            continue
                        window = hv[j - 6: j + 7]
                        if len(window) < 13:
                            continue
                        if hv[j] == window.max() and hv[j] > best_val:
                            best_val = hv[j]
                            i_piv = j

                if i_piv < 0:
                    continue

                # i_techo: índice del máximo de h (LARGO) o mínimo de l (CORTO)
                # en [i_piv, i-1], con i_techo >= i_piv + 3
                techo_start = i_piv + 3
                techo_end = i - 1  # inclusive

                if techo_end < techo_start:
                    continue

                if direction == 1:
                    i_techo = int(np.argmax(hv[techo_start: techo_end + 1])) + techo_start
                    P = hv[i_techo] - lv[i_piv]
                else:
                    i_techo = int(np.argmin(lv[techo_start: techo_end + 1])) + techo_start
                    P = lv[i_piv] - lv[i_techo]  # i_piv es pivote alto, i_techo es el min

                if av[i_techo] <= 0 or P < d * av[i_techo]:
                    continue

                # Pierna entera: desde i_piv hasta i-1, el precio no rompió el ancla
                if direction == 1:
                    # min(l[i_piv:i]) >= l[i_piv]  — la pierna no volvió a romper el pivote bajo
                    if lv[i_piv: i].min() < lv[i_piv]:
                        continue
                else:
                    # max(h[i_piv:i]) <= h[i_piv]  — la pierna no volvió a romper el pivote alto
                    if hv[i_piv: i].max() > hv[i_piv]:
                        continue

                # 3. Retroceso medido
                # piso = min(l[i_techo+1 : i]) para LARGO,
                #        max(h[i_techo+1 : i]) para CORTO
                # (solo barras cerradas, sin la barra i de gatillo)
                bars_in_ret = i - i_techo - 1  # número de barras entre techo+1 e i-1 inclusive
                if not (4 <= bars_in_ret <= 48):
                    continue

                ret_slice_l = lv[i_techo + 1: i]
                ret_slice_h = hv[i_techo + 1: i]

                if direction == 1:
                    piso = float(ret_slice_l.min())
                    r = (hv[i_techo] - piso) / P
                else:
                    piso = float(ret_slice_h.max())
                    r = (piso - lv[i_techo]) / P

                if not (0.25 <= r <= 0.70):
                    continue

                # 4. PEREZA (efficiency ratio)
                # er_ret = |c[i-1] - c[i_techo]| / camino(i_techo+1 .. i-1)
                # er_imp = |c[i_techo] - c[i_piv]| / camino(i_piv+1 .. i_techo)
                camino_ret = float(np.sum(np.abs(np.diff(cv[i_techo: i]))))  # diff de i_techo..i-1
                camino_imp = float(np.sum(np.abs(np.diff(cv[i_piv: i_techo + 1]))))

                if camino_imp <= 0:
                    continue

                er_ret = abs(cv[i - 1] - cv[i_techo]) / (camino_ret if camino_ret > 0 else 1e-9)
                er_imp = abs(cv[i_techo] - cv[i_piv]) / camino_imp

                if er_imp <= 0:
                    continue

                if er_ret > p * er_imp:
                    continue

                # 5. Gatillo tras cierre
                if direction == 1:
                    if not (cv[i] > hv[i - 1]):
                        continue
                else:
                    if not (cv[i] < lv[i - 1]):
                        continue

                # Descartar expansión
                if hv[i] - lv[i] > 2 * av[i]:
                    continue

                # 6. Calidad Q
                # (a) vol[i] >= mediana(vol[i-20:i])
                qa = int(vv[i] >= np.median(vv[max(0, i - 20): i])) if i >= 20 else 0
                # (b) tbuy[i] / vol[i] >= 0.55 (LARGO) o <= 0.45 (CORTO)
                if vv[i] > 0:
                    tbuy_ratio = tbv[i] / vv[i]
                    if direction == 1:
                        qb = int(tbuy_ratio >= 0.55)
                    else:
                        qb = int(tbuy_ratio <= 0.45)
                else:
                    qb = 0
                # (c) cierre en 2/3 superiores del rango de la barra (LARGO) o inferiores (CORTO)
                rng_i = hv[i] - lv[i]
                if rng_i > 0:
                    if direction == 1:
                        qc = int((cv[i] - lv[i]) / rng_i >= 0.66)
                    else:
                        qc = int((hv[i] - cv[i]) / rng_i >= 0.66)
                else:
                    qc = 0
                # (d) esfuerzo vs resultado: media(vol[i_techo+1:i]) <= media(vol[i_piv+1:i_techo+1])
                vol_ret = vv[i_techo + 1: i]
                vol_imp = vv[i_piv + 1: i_techo + 1]
                if len(vol_ret) > 0 and len(vol_imp) > 0:
                    qd = int(vol_ret.mean() <= vol_imp.mean())
                else:
                    qd = 0

                q_total = qa + qb + qc + qd

                if q_total <= 1:
                    continue

                if q_total == 4:
                    colchon = 1.0
                elif q_total == 3:
                    colchon = 1.25
                else:  # q_total == 2
                    colchon = 1.5

                # 7. Stop estructural
                if direction == 1:
                    sl = piso - colchon * av[i]
                    dist = cv[i] - sl
                else:
                    sl = piso + colchon * av[i]
                    dist = sl - cv[i]

                if dist <= 0:
                    continue
                if av[i] > 0 and not (1.0 * av[i] <= dist <= 4.0 * av[i]):
                    continue
                if cv[i] > 0 and dist / cv[i] < 0.008:
                    continue

                # 8. Salida
                if direction == 1:
                    tp_price = piso + 1.0 * P
                    rr = tp_price - cv[i]
                else:
                    tp_price = piso - 1.0 * P
                    rr = cv[i] - tp_price

                if rr < 1.3 * dist:
                    continue

                trail_dist = (tr * dist) if tr > 0 else None

                last_signal_bar = i
                result.append(
                    Senal(
                        int(i),
                        direction,
                        sl=float(sl),
                        tp=float(tp_price),
                        trail=trail_dist,
                        max_barras=240,
                        tag="F129",
                    )
                )

    return result
