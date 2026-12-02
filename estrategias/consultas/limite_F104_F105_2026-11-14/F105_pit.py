"""F105 reformulada con informacion hasta la barra k-1 en el momento del toque (orden limite en reposo).
Cambios respecto del original:
 - la zona muere si c[k-1] < zb (cierre ya conocido), no c[k] (el original la mata con el cierre de la
   propia barra de toque: solo sobreviven los toques que cierran de vuelta sobre zb).
 - ATR de k-1 para el colchon del stop y el tope de riesgo.
 - ref = niv (precio de la orden), no c[k]; tp = niv + 2*(niv - sl).
La creacion de zonas (BOS, vela de origen, calidad Q) no cambia: se decide al cierre de la barra k de
ruptura y la orden se coloca para k+1 en adelante.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np


def senales(df, e, V, d_imp, p, J):
    o_arr = df["o"].to_numpy()
    h_arr = df["h"].to_numpy()
    l_arr = df["l"].to_numpy()
    c_arr = df["c"].to_numpy()
    vol_arr = df["vol"].to_numpy()
    tbuy_arr = df["tbuy"].to_numpy()
    a_arr = atr(df).to_numpy()
    n = len(c_arr)
    vol_med = df["vol"].rolling(20).median().shift(1).to_numpy()
    result = []
    zones = []
    for k in range(p + 1, n):
        ck = c_arr[k]
        cprev = c_arr[k - 1]
        zones = [z for z in zones if z["vigencia_fin"] >= k and cprev >= z["zb"]]
        lk = l_arr[k]
        touched = [z for z in zones if lk <= z["niv"]]
        if touched:
            touched.sort(key=lambda z: z["k_born"], reverse=True)
            chosen = touched[0]
            zones = [z for z in zones if z not in touched]
            a_p = a_arr[k - 1]
            ref = chosen["niv"]
            sl = chosen["zb"] - chosen["colchn"] * a_p
            risk = ref - sl
            if risk > 0:
                risk_pct = risk / ref
                if 0.008 <= risk_pct <= 0.06 and risk <= 4.0 * a_p:
                    tp = ref + 2.0 * risk
                    result.append(Senal(k, 1, sl=sl, tp=tp, trail=None, max_barras=96,
                                        tag="niv=%.10g" % ref))
        # --- creacion de zonas: identica al original ---
        sh = np.nan
        j_lo = max(p, k - 120)
        j_hi = k - p
        for j in range(j_hi, j_lo - 1, -1):
            left = j - p
            right = j + p
            if left < 0 or right >= n:
                continue
            if h_arr[j] == np.max(h_arr[left: right + 1]):
                sh = h_arr[j]
                break
        if np.isnan(sh):
            continue
        if not (ck > sh and c_arr[k - 1] <= sh):
            continue
        b_found = -1
        b_lo = max(0, k - J)
        for b in range(k - 1, b_lo - 1, -1):
            if c_arr[b] < o_arr[b]:
                if ck > h_arr[b] and (ck - l_arr[b]) >= d_imp * a_arr[b]:
                    b_found = b
                    break
        if b_found == -1:
            continue
        b = b_found
        zt = h_arr[b]
        zb = l_arr[b]
        niv = zt - e * (zt - zb)
        q1 = 1 if (not np.isnan(vol_med[b]) and vol_arr[b] >= vol_med[b]) else 0
        if k > b + 1:
            seg_tbuy = np.sum(tbuy_arr[b + 1: k + 1])
            seg_vol = np.sum(vol_arr[b + 1: k + 1])
            q2 = 1 if (seg_vol > 0 and seg_tbuy / seg_vol >= 0.55) else 0
        else:
            q2 = 0
        q3 = 1 if (ck - sh) >= 0.25 * a_arr[k] else 0
        Q = q1 + q2 + q3
        if Q == 0:
            continue
        colchn = 1.0 if Q >= 2 else 1.5
        zones.append({"zt": zt, "zb": zb, "niv": niv, "colchn": colchn, "k_born": k, "vigencia_fin": k + V})
    return result
