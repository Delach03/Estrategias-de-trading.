from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F125_rezago_btc",
    "mecanismo": (
        "En bajista, BTC conduce ~74% del movimiento de las 8 monedas. La moneda que NO acompaña "
        "el rebote de BTC —cierra en la parte baja de su rango de W2 h mientras BTC cierra fuerte "
        "en el suyo de W1 h— es donde un vendedor distribuye contra el único bid disponible: el "
        "comprador de beta que la compra porque BTC sube. Si además OI[i] >= OI[i-W2], esa cohorte "
        "todavía no se liquidó. Cuando el rebote de BTC se apaga, la rezagada no tiene bid propio "
        "y encabeza la pierna siguiente. Pierden el comprador indexado y el creador de mercado "
        "que se quedó el inventario. No se arbitra: nada fuerza la convergencia del rezagado "
        "y en perpetuos el corto sobre la débil no cobra prima por tomarlo."
    ),
    "regla": (
        "VENTAS bajista: BTC cierra fuerte en su rango de W1 h y por encima de W1 h antes; "
        "moneda cierra en la parte baja de su rango de W2 h y por debajo de W2 h antes; "
        "OI sin reducir. Q >= 2 (tbuy bajo norma, volumen, posición extrema, funding positivo). "
        "Corto al cierre; SL sobre h[jr]+colchón; TP menor entre piso extendido y rm*riesgo; "
        "trail opcional según variante."
    ),
    "prediccion": (
        "n 200–400 (bajista 2022-2023, derivados desde 2021-12); aciertos 36–44%; "
        "payoff 1,8–2,4 R; E > +0,25%/op; PF >= 1,18; racha ~14–16."
    ),
    "refuta_si": (
        "Sacar condición BTC fuerte (solo débil en su rango) rinde igual; "
        "o exceso sobre cortos al azar <= 0 en BTC y en >= 3 alts (sería beta bajista); "
        "o E <= 0 con n >= 200; o p_nulo >= 0,05; o racha >> 16."
    ),
    "tf": "1h",
    "seccion": "VENTAS",
    "calentamiento": 720,
    "variantes": [
        {"W1": 6,  "W2": 24, "z": 0.25, "m": 12, "e": 0.5, "rm": 2.0, "mb": 72, "tr": 0},
        {"W1": 6,  "W2": 48, "z": 0.25, "m": 12, "e": 0.5, "rm": 2.0, "mb": 72, "tr": 0},
        {"W1": 12, "W2": 24, "z": 0.35, "m": 12, "e": 0.5, "rm": 2.0, "mb": 72, "tr": 0},
        {"W1": 6,  "W2": 24, "z": 0.25, "m": 12, "e": 0.5, "rm": 2.0, "mb": 72, "tr": 1.5},
    ],
}


def senales(df, W1, W2, z, m, e, rm, mb, tr):
    c    = df["c"].to_numpy()
    h    = df["h"].to_numpy()
    l    = df["l"].to_numpy()
    vol  = df["vol"].to_numpy()
    tbuy = df["tbuy"].to_numpy()
    oi   = df["oi"].to_numpy()
    fund = df["funding"].to_numpy()

    btc_h = df["btc_h"].to_numpy()
    btc_l = df["btc_l"].to_numpy()
    btc_c = df["btc_c"].to_numpy()

    a_s   = atr(df)
    a     = a_s.to_numpy()
    medv  = df["vol"].rolling(120).median().to_numpy()
    atrm  = a_s.rolling(120).mean().to_numpy()

    ratio_s   = df["tbuy"] / df["vol"].replace(0, np.nan)
    med_ratio = ratio_s.rolling(480, min_periods=360).median().to_numpy()

    N = len(c)
    result = []

    min_start = max(W1, W2, m, 240, 480)

    for i in range(min_start, N):
        if not (np.isfinite(a[i]) and np.isfinite(medv[i]) and np.isfinite(atrm[i])):
            continue
        if not (np.isfinite(oi[i]) and np.isfinite(fund[i])):
            continue
        if not np.isfinite(med_ratio[i]):
            continue
        if not (np.isfinite(btc_h[i]) and np.isfinite(btc_l[i]) and np.isfinite(btc_c[i])):
            continue
        if not np.isfinite(btc_c[i - W1]):
            continue
        if not (np.isfinite(oi[i - W2]) and np.isfinite(c[i - W2])):
            continue

        # 1. BTC fuerte: cierra en la parte alta de su rango de W1 h
        btc_h6 = np.max(btc_h[i - W1 + 1:i + 1])
        btc_l6 = np.min(btc_l[i - W1 + 1:i + 1])
        btc_rg = btc_h6 - btc_l6
        if btc_rg <= 0:
            continue
        if not (btc_c[i] >= btc_l6 + (1 - z) * btc_rg and btc_c[i] > btc_c[i - W1]):
            continue

        # Verificar que btc_h6/btc_l6 no contengan NaN
        if not (np.isfinite(btc_h6) and np.isfinite(btc_l6)):
            continue

        # 2. Rezagada: cierra en la parte baja de su rango de W2 h
        h24 = np.max(h[i - W2 + 1:i + 1])
        l24 = np.min(l[i - W2 + 1:i + 1])
        rg  = h24 - l24
        if rg <= 0:
            continue
        if not (c[i] <= l24 + z * rg and c[i] < c[i - W2]):
            continue

        # 3. Cohorte sin liquidar: OI no cayó en la ventana W2
        if oi[i] < oi[i - W2]:
            continue

        # 4. jr = argmax de h en [i-m+1, i]; AEL confirmado
        jr_start = max(0, i - m + 1)
        jr = jr_start + int(np.argmax(h[jr_start:i + 1]))
        if i - jr < 2:
            continue

        # 5. Calidad Q (>= 2 para entrar)
        q1_ratio = tbuy[i] / vol[i] if vol[i] > 0 else np.nan
        q1 = int(np.isfinite(q1_ratio) and q1_ratio <= med_ratio[i] - 0.01)
        q2 = int(vol[i] >= medv[i])
        q3 = int(c[i] <= l24 + 0.20 * rg)
        q4 = int(fund[i] > 0)
        Q  = q1 + q2 + q3 + q4

        if Q < 2:
            continue

        expande = a[i] > 1.5 * atrm[i]
        colchon = a[i] if (Q >= 3 and not expande) else 1.5 * a[i]

        # 6. SL y banda de riesgo
        sl     = h[jr] + colchon
        riesgo = sl - c[i]
        if riesgo <= 0:
            continue
        if riesgo < 0.8 * a[i] or riesgo > 3.5 * a[i]:
            continue
        if riesgo < 0.008 * c[i]:
            continue

        # 7. TP: el menor entre el piso extendido y rm*riesgo
        piso = np.min(l[max(0, i - 239):i + 1])
        tp   = min(piso - e * a[i], c[i] - rm * riesgo)

        trail = float(tr * riesgo) if tr > 0 else None

        result.append(Senal(int(i), -1, sl=float(sl), tp=float(tp),
                            trail=trail, max_barras=int(mb), tag="F125"))

    return result
