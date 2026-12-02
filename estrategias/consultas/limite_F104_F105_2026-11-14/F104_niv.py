from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F104_hueco_limite",
    "mecanismo": (
        "Un FVG alcista de 1h sin llenar es la huella de una banda donde la compra a mercado se "
        "comió todo el ask visible. Dos partes quedan debiendo compra: el proveedor de liquidez "
        "corto de inventario (su bid = su punto de empate dentro de la banda) y el comprador "
        "direccional con límites en reposo. Se exige vol[k-1] >= 1.2*med20 y desplazamiento "
        ">= 0.5 ATR: hay inventario de alguien, lo que distingue estos huecos de F014_vacio "
        "(baja densidad, tesis inversa) y F070_vacio_oferta (mismo inventario, medido con "
        "cociente de flujos). El filtro del 50% de la pierna de 4h separa la pila de bids bajo "
        "el descuento de comprar en el techo de la pierna. Paga quien vende el retroceso en la "
        "mitad de descuento, delante de esa pila, con el stop más allá del borde distal del "
        "hueco."
    ),
    "regla": (
        "FVG alcista 1h (l[k]>h[k-2]) con vol[k-1]>=1.2*med20 y c[k-1]-o[k-1]>=0.5*ATR; "
        "Q(0-3) por señal fija colchón (Q=0 descarta); entrada límite en niv=zt-e*(zt-zb) "
        "en la primera barra i>k con l[i]<=niv e i-k<=V; solo si niv<=mitad del impulso de "
        "las últimas M barras; stop=zb-colchón*ATR (piso 0.8%, techo 5% de R); objetivo 2R; "
        "max_barras=72."
    ),
    "prediccion": (
        "n esperada 160-400 en entrenamiento ALCISTA (8 monedas, ~4900 días-moneda alcistas; "
        "pide hueco con volumen + retorno al borde en V barras + niv <= 50% pierna). "
        "E>+0.30% neto/op, PF>=1.25, aciertos 40-46%, payoff 2R, SR/op>=0.25. "
        "R típico 1-2.5% (0.12% = 5-12% de R). Duración 6-40h, ~8-14 ops/moneda/año alcista. "
        "Racha perdedora esperada ~10, hasta ~18 (8 monedas correlacionadas)."
    ),
    "refuta_si": (
        "Huecos sin vol sobre mediana rinden igual o mejor (mecanismo falso, es patrón de 3 "
        "velas sin inventario). Entradas con niv>mitad rinden igual (filtro 50% no aporta, "
        "es comprar cualquier retroceso). Exceso sobre azar<=0 pese a E positiva (es beta "
        "alcista). Mayoría muere en SL atravesando el hueco completo (pila no existía). "
        "n<150 en entrenamiento. Racha perdedora muy por encima de 18 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 300,
    "variantes": [
        {"e": 0.00, "V": 72, "g_min": 0.20, "M": 120},
        {"e": 0.50, "V": 72, "g_min": 0.20, "M": 120},
        {"e": 0.00, "V": 96, "g_min": 0.40, "M": 120},
    ],
}


def senales(df, e, V, g_min, M):
    """
    df columnas: t, o, h, l, c, vol, tbuy (y derivados opcionales).
    Solo barras ya cerradas; el motor entra en la apertura de i+1.
    """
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
    gap_active = []  # [{k, zb, zt, niv, cushion}, ...]

    for i in range(2, N):
        # --- A: registrar hueco formado en la barra k=i ---
        a_i = a_[i]
        a_i1 = a_[i - 1]
        if (not np.isnan(a_i) and a_i > 0 and
                not np.isnan(a_i1) and a_i1 > 0 and
                l_[i] > h_[i - 2]):
            zb = h_[i - 2]
            zt = l_[i]
            g = (zt - zb) / a_i
            if g >= g_min:
                m20 = med20[i - 1]
                disp = c_[i - 1] - o_[i - 1]
                if (not np.isnan(m20) and m20 > 0 and
                        disp >= 0.5 * a_i1 and
                        v_[i - 1] >= 1.2 * m20):
                    # Calidad Q (0-3) medida en k-1 y k
                    q = 0
                    tb_i1 = tb[i - 1]
                    v_i1 = v_[i - 1]
                    if (not np.isnan(tb_i1) and v_i1 > 0 and
                            tb_i1 / v_i1 >= 0.58):
                        q += 1
                    rng = h_[i - 1] - l_[i - 1]
                    if rng > 0 and h_[i - 1] - c_[i - 1] <= 0.33 * rng:
                        q += 1
                    if g >= 0.50:
                        q += 1
                    if q >= 1:
                        cushion = 1.0 if q >= 2 else 1.5
                        niv = zt - e * (zt - zb)
                        gap_active.append({
                            'k': i,
                            'zb': zb,
                            'zt': zt,
                            'niv': niv,
                            'cushion': cushion,
                        })

        # --- B: expirar huecos fuera de vigencia ---
        gap_active = [gp for gp in gap_active if i - gp['k'] <= V]

        # --- C: detectar toques en barra i (solo huecos con k < i) ---
        touched = [gp for gp in gap_active
                   if gp['k'] < i and l_[i] <= gp['niv']]
        if touched:
            if i - last_i >= 6:
                # emitir la señal del hueco más reciente
                best = max(touched, key=lambda gp: gp['k'])
                zb = best['zb']
                niv = best['niv']
                cushion = best['cushion']

                # pierna de 4h y filtro del 50% sobre las últimas M barras cerradas
                start = max(0, i - M + 1)
                h_w = h_[start:i + 1]
                l_w = l_[start:i + 1]
                p_rel = int(np.argmax(h_w))
                p_abs = start + p_rel

                # el máximo debe estar antes de la barra actual
                if p_abs < i:
                    hi = float(h_w[p_rel])
                    # lo = mínimo de l en [start, p] (previo al máximo)
                    lo = float(np.min(l_w[:p_rel + 1]))
                    a_ii = a_[i]
                    if (not np.isnan(a_ii) and a_ii > 0 and
                            hi - lo >= 4.0 * a_ii):
                        mitad = (hi + lo) / 2.0
                        if niv <= mitad and c_[i] < hi:
                            sl = zb - cushion * a_ii
                            ref = c_[i]
                            if ref > sl:
                                d1r = (ref - sl) / ref
                                # piso de 0.8% de R
                                if d1r < 0.008:
                                    sl = ref * (1.0 - 0.008)
                                    d1r = 0.008
                                # techo de 5% de R
                                if d1r <= 0.05 and c_[i] > sl:
                                    tp = ref + 2.0 * (ref - sl)
                                    out.append(Senal(
                                        i, 1,
                                        sl=float(sl),
                                        tp=float(tp),
                                        trail=None,
                                        max_barras=72,
                                        tag="niv=%.10g" % niv,
                                    ))
                                    last_i = i

            # consumir todos los huecos tocados (primera vez = zona virgen gastada)
            touched_ks = {gp['k'] for gp in touched}
            gap_active = [gp for gp in gap_active
                          if gp['k'] not in touched_ks]

    return out
