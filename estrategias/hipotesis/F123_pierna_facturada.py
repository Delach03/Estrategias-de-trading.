from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F123_pierna_facturada",
    "mecanismo": (
        "Rebote en bajista con OI subiendo (contratos nuevos largos) y tasa de funding positiva "
        "en percentil alto. La fatiga de carry añade el filtro temporal: si casi todos los pagos "
        "de las últimas 72 h fueron positivos (persistencia 0,815 por período), el largo marginal "
        "ya acumula costo real y reduce por costo, no por stop. El corto cobra el cupón que deja "
        "de pagar más la presión vendedora del que se baja. No se arbitra: el costo acumulado "
        "no es observable en precio, solo en el historial de funding."
    ),
    "regla": (
        "VENTAS bajista: rebote desde mínimo de pierna (p) con OI[i]>OI[p] y tasa media 24h "
        ">= percentil q_f de su historia; fatiga: >=f_pos de los pagos en 72h positivos; "
        "fracaso: cierre en zona baja del rebote. Corto al cierre; SL sobre h[jh]+colchón; "
        "TP bajo el origen extendido; sin stop móvil; cierre por tiempo en mb barras."
    ),
    "prediccion": (
        "n 150–250 (bajista 2022-2023, derivados desde 2021-12); aciertos 35–42%; "
        "payoff 2,2–3,0 R; E > +0,35%/op; PF >= 1,20; racha ~12–14."
    ),
    "refuta_si": (
        "E <= +0,10%/op; o variante f_pos .75 rinde igual o mejor (fatiga no existe); "
        "o SL en >55% de las salidas; o TP en <15%; o p_nulo >= 0,05; o racha >> 14 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "VENTAS",
    "calentamiento": 720,
    "variantes": [
        {"lb": 144, "b": 3.0, "u": 0.75, "q_f": 0.75, "f_pos": 0.85, "e": 0.5, "mb": 96},
        {"lb": 144, "b": 3.0, "u": 0.75, "q_f": 0.75, "f_pos": 0.75, "e": 0.5, "mb": 144},
        {"lb": 72,  "b": 3.0, "u": 0.75, "q_f": 0.75, "f_pos": 0.85, "e": 0.5, "mb": 96},
        {"lb": 144, "b": 2.5, "u": 0.60, "q_f": 0.85, "f_pos": 0.85, "e": 0.8, "mb": 96},
    ],
    "deriva_de": "F121_rebote_atrapado",
    "fuente": "_fuentes/funding - Crowded Longs Funding Tax Extremes and Open Interest Regimes.txt",
}


def senales(df, lb, b, u, q_f, f_pos, e, mb):
    c    = df["c"].to_numpy()
    h    = df["h"].to_numpy()
    l    = df["l"].to_numpy()
    vol  = df["vol"].to_numpy()
    tbuy = df["tbuy"].to_numpy()
    oi   = df["oi"].to_numpy()
    fund = df["funding"].to_numpy()

    a_s   = atr(df)
    a     = a_s.to_numpy()
    medv  = df["vol"].rolling(120).median().to_numpy()
    atrm  = a_s.rolling(120).mean().to_numpy()

    fund_s    = df["funding"]
    tasa_s    = fund_s.rolling(24, min_periods=1).mean()
    tasa_arr  = tasa_s.to_numpy()
    tasaq_arr = tasa_s.rolling(480, min_periods=360).quantile(q_f).to_numpy()
    tasaq85   = tasa_s.rolling(480, min_periods=360).quantile(0.85).to_numpy()

    N = len(c)
    result = []

    for i in range(max(lb, 480), N):
        if not (np.isfinite(a[i]) and np.isfinite(medv[i]) and np.isfinite(atrm[i])):
            continue
        if not (np.isfinite(oi[i]) and np.isfinite(fund[i])):
            continue
        if not (np.isfinite(tasa_arr[i]) and np.isfinite(tasaq_arr[i])):
            continue

        # 1. p = argmin de l en [i-lb+1, i]
        win_start = i - lb + 1
        p = win_start + int(np.argmin(l[win_start:i + 1]))
        if i - p < 4 or not np.isfinite(oi[p]):
            continue

        # 2. jh = argmax de h en [p+1, i]; AEL confirmado (i-jh >= 2)
        if p + 1 > i:
            continue
        jh = (p + 1) + int(np.argmax(h[p + 1:i + 1]))
        if jh - p < 2 or i - jh < 2:
            continue

        # 3. Rebote suficiente
        rebote = h[jh] - l[p]
        if rebote < b * a[i]:
            continue

        # 4. Fracaso: cierre en la zona baja del rebote (arriba del piso pero bajo u*rebote)
        if not (c[i] > l[p] and c[i] <= l[p] + u * rebote):
            continue

        # 5. OI subiendo desde el piso: contratos nuevos largos
        if oi[i] <= oi[p]:
            continue

        # 6. Tasa de funding positiva y en percentil alto
        if not (tasa_arr[i] > 0 and tasa_arr[i] >= tasaq_arr[i]):
            continue

        # 7. Fatiga de carry: en las últimas 72 barras, >= f_pos de los pagos son positivos
        fat = fund[max(0, i - 71):i + 1]
        finite_fat = fat[np.isfinite(fat)]
        nf = len(finite_fat)
        if nf < 60:
            continue
        if np.sum(finite_fat > 0) / nf < f_pos:
            continue

        # 8. Calidad Q (>= 1 para entrar)
        denom_q = vol[i] + vol[i - 1]
        q1 = int(denom_q > 0 and (tbuy[i] + tbuy[i - 1]) / denom_q <= 0.47)
        q2 = int(vol[i] >= medv[i])
        q3 = int(rebote >= 3.5 * a[i])
        q4 = int(np.isfinite(tasaq85[i]) and tasa_arr[i] >= tasaq85[i])
        Q  = q1 + q2 + q3 + q4

        if Q < 1:
            continue

        expande = a[i] > 1.5 * atrm[i]
        colchon = a[i] if (Q >= 2 and not expande) else 1.5 * a[i]

        # 9. SL y banda de riesgo
        sl     = h[jh] + colchon
        riesgo = sl - c[i]
        if riesgo <= 0:
            continue
        if riesgo < 0.8 * a[i] or riesgo > 4.0 * a[i]:
            continue
        if riesgo < 0.008 * c[i]:
            continue

        # 10. TP estructural; sin trail
        tp = l[p] - e * rebote
        if c[i] - tp < 1.2 * riesgo:
            continue

        result.append(Senal(int(i), -1, sl=float(sl), tp=float(tp),
                            trail=None, max_barras=int(mb), tag="F123"))

    return result
