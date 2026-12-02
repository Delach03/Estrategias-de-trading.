"""F104 reformulada con informacion hasta la barra i-1 (orden limite que ya descansa en el libro).
Cambios respecto del original (todo lo demas identico):
 - ventana de la pierna: barras [i-M, i-1] (M barras que terminan en i-1), no [i-M+1, i].
 - ATR de la barra i-1 (no de i) para el filtro de pierna y el colchon del stop.
 - c[i]<hi se reemplaza por c[i-1]<hi.
 - ref (precio de referencia para el riesgo y el 2R) = niv (el precio de la orden), no c[i].
 - el stop/objetivo se fijan con el nivel, no con el cierre de la barra de toque.
La maquina de estados (huecos, consumo al tocar, separacion de 6 barras) no cambia.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np


def senales(df, e, V, g_min, M):
    h_ = df["h"].to_numpy()
    l_ = df["l"].to_numpy()
    c_ = df["c"].to_numpy()
    o_ = df["o"].to_numpy()
    v_ = df["vol"].to_numpy()
    tb = df["tbuy"].to_numpy()
    a_ = atr(df).to_numpy()
    med20 = df["vol"].rolling(20).median().shift(1).to_numpy()
    N = len(df)
    out = []
    last_i = -99
    gap_active = []
    for i in range(2, N):
        a_i = a_[i]
        a_i1 = a_[i - 1]
        if (not np.isnan(a_i) and a_i > 0 and not np.isnan(a_i1) and a_i1 > 0 and l_[i] > h_[i - 2]):
            zb = h_[i - 2]
            zt = l_[i]
            g = (zt - zb) / a_i
            if g >= g_min:
                m20 = med20[i - 1]
                disp = c_[i - 1] - o_[i - 1]
                if (not np.isnan(m20) and m20 > 0 and disp >= 0.5 * a_i1 and v_[i - 1] >= 1.2 * m20):
                    q = 0
                    tb_i1 = tb[i - 1]
                    v_i1 = v_[i - 1]
                    if (not np.isnan(tb_i1) and v_i1 > 0 and tb_i1 / v_i1 >= 0.58):
                        q += 1
                    rng = h_[i - 1] - l_[i - 1]
                    if rng > 0 and h_[i - 1] - c_[i - 1] <= 0.33 * rng:
                        q += 1
                    if g >= 0.50:
                        q += 1
                    if q >= 1:
                        cushion = 1.0 if q >= 2 else 1.5
                        niv = zt - e * (zt - zb)
                        gap_active.append({'k': i, 'zb': zb, 'zt': zt, 'niv': niv, 'cushion': cushion})
        gap_active = [gp for gp in gap_active if i - gp['k'] <= V]
        touched = [gp for gp in gap_active if gp['k'] < i and l_[i] <= gp['niv']]
        if touched:
            if i - last_i >= 6:
                best = max(touched, key=lambda gp: gp['k'])
                zb = best['zb']
                niv = best['niv']
                cushion = best['cushion']
                # --- solo barras <= i-1 ---
                start = max(0, i - M)
                h_w = h_[start:i]
                l_w = l_[start:i]
                if len(h_w) > 0:
                    p_rel = int(np.argmax(h_w))
                    hi = float(h_w[p_rel])
                    lo = float(np.min(l_w[:p_rel + 1]))
                    a_p = a_[i - 1]
                    if (not np.isnan(a_p) and a_p > 0 and hi - lo >= 4.0 * a_p):
                        mitad = (hi + lo) / 2.0
                        if niv <= mitad and c_[i - 1] < hi:
                            sl = zb - cushion * a_p
                            ref = niv
                            if ref > sl:
                                d1r = (ref - sl) / ref
                                if d1r < 0.008:
                                    sl = ref * (1.0 - 0.008)
                                    d1r = 0.008
                                if d1r <= 0.05:
                                    tp = ref + 2.0 * (ref - sl)
                                    out.append(Senal(i, 1, sl=float(sl), tp=float(tp), trail=None,
                                                     max_barras=72, tag="niv=%.10g" % niv))
                                    last_i = i
            touched_ks = {gp['k'] for gp in touched}
            gap_active = [gp for gp in gap_active if gp['k'] not in touched_ks]
    return out
