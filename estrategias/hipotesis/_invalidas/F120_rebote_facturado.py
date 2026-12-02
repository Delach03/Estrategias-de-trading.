from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F120_rebote_facturado",
    "seccion": "VENTAS",
    "deriva_de": "F119_saturado_rechazado",
    "fuente": "_fuentes/funding - Crowded Longs Funding Tax Extremes and Open Interest Regimes.txt",
    "mecanismo": "En un rebote dentro de un mercado bajista, OI que sube desde el piso del rebote "
                 "son contratos NUEVOS (si cayera serían cortos recomprando). Una tasa de funding "
                 "positiva por encima del percentil normal de la moneda dice que esos contratos son "
                 "LARGOS que pagan cupón cada 8 h. Su costo promedio estimado está cerca del 50% de "
                 "la pierna del rebote. Cuando el precio cierra por debajo de ese nivel, toda la "
                 "cohorte pasa a estar bajo el agua y además sigue pagando el alquiler: pierde por "
                 "precio y por cupón a la vez. Su liquidación es venta a mercado contra el bid fino "
                 "de un bajista. No se arbitra porque exige vender después de dos días verdes y "
                 "exige NO vender el rebote barato (funding ≤ 0 u OI cayendo), que es la mayoría y "
                 "el que más tienta. Diagnóstico F119: con funding saturado a dos colas, largos "
                 "n=96 E=-0.700% vs cortos n=341 E=+0.199%; el mecanismo pedía de antemano "
                 "quedarse con el lado que cobra de quien paga, en régimen bajista con pierna que "
                 "da AEL y objetivo. Fuente: estado 1 de la ficha de funding (percentil alto de "
                 "historia rodante + OI subiendo + precio que se estanca o cae). Lo nuevo respecto "
                 "a F007/F015: el disparo es el cruce del costo promedio de la cohorte y el stop y "
                 "el objetivo salen de la misma pierna que la define.",
    "regla": "1h, solo cortos, BTC bajista a 90 días. p=índice del mínimo de l en las últimas lb "
             "barras; exigir i-p>=4. jh=índice del máximo de h en [p+1,i]; exigir jh-p>=2 y "
             "i-jh>=2 (AEL confirmado: dos barras cerradas que no superaron h[jh]). "
             "rebote=h[jh]-l[p]>=b*ATR. Gatillo: c[i]<mid y c[i-1]>=mid donde "
             "mid=(h[jh]+l[p])/2. Factura: tasa24=funding.rolling(24).mean()>0 y "
             ">=tasa24.rolling(480).quantile(q_f); oi[i]>oi[p]>0 (ambos finitos). "
             "Veto absorción: tbuy[i]/vol[i]>=0.55 → sin señal. "
             "Calidad Q (5 ítems, sumar 1 cada uno): rebote>=1.8*ATR; "
             "tasa24>=tasa24.rolling(480).quantile(0.85); oi[i]/oi[p]-1>=0.02; "
             "vol>=1.2*mediana(120); cierre en tercio inferior del rango. "
             "Q=0→sin señal; Q=1→colchón 1.5ATR; Q>=2→colchón 1.0ATR; "
             "si ATR>1.5*media(120)→colchón 1.5ATR. SL=h[jh]+colchón*ATR; "
             "riesgo=SL-c[i]; descartar si riesgo fuera de [0.8,4.0]*ATR o <0.8% del precio. "
             "TP=l[p]; descartar si c[i]-TP<1.0*riesgo. trail=tr*riesgo; max_barras=120.",
    "prediccion": "n esperada 150-280 en entrenamiento sumando 8 monedas (bajista útil 2022-2023, "
                  "~1 señal por moneda cada 12-15 días bajistas) y 50-120 en walk-forward (solo "
                  "42 días bajistas: C1 puede quedar corta ahí y no se compensa aflojando umbrales). "
                  "Acierto 40-46%, payoff 1.8-2.4 R, mayoría de salidas por tp/trail y no por "
                  "tiempo. E>+0.35% neto por operación en LOS DOS tramos, PF>=1.20, SR/op>=0.25 "
                  "en entrenamiento y >=0.35 en walk-forward. Exceso sobre cortos al azar del mismo "
                  "lado, régimen y duración >+0.30% con p<0.05 y en >=6 de 8 monedas. Racha "
                  "perdedora esperada ~10, hasta ~16 porque las 8 monedas rebotan juntas.",
    "refuta_si": "(1) La regla con factura INVERTIDA (tasa24<0, los largos cobran) rinde igual o "
                 "mejor: el cupón no aportaría nada y lo que se cobra es vender rebotes en bajista "
                 "sin cohorte (eso es F051, que fue negativo). (2) Exceso sobre cortos al azar con "
                 "p>=0.05. (3) Salidas por SL pasan del 55%: por encima del máximo del rebote la "
                 "cohorte vuelve a ganar, debería ser raro justo tras el cruce. (4) El tp (mínimo "
                 "de origen) se alcanza en menos del 20% de las operaciones: la venta forzada no "
                 "existe. (5) Racha perdedora muy por encima de 16 con R medio negativo.",
    "tf": "1h",
    "calentamiento": 720,
    "variantes": [
        {"lb": 72,  "b": 1.2, "q_f": 0.55, "tr": 1.0},
        {"lb": 72,  "b": 1.8, "q_f": 0.55, "tr": 1.0},
        {"lb": 120, "b": 1.2, "q_f": 0.70, "tr": 1.0},
        {"lb": 72,  "b": 1.2, "q_f": 0.55, "tr": 0.0},
    ],
}

_WINDOW_FUND = 24    # tasa24: media del funding de las últimas 24 barras (3 períodos de 8 h)
_PERC_FUND   = 480   # ventana del percentil de tasa24: 20 días de historia propia
_MED_VOL     = 120   # mediana de volumen para el ítem de Q (5 días)
_ATR_EXPAND  = 120   # media del ATR para detectar expansión de volatilidad (5 días)
_MAX_B       = 120   # 5 días = 15 cobros de funding: vigencia del mecanismo


def senales(df, lb=72, b=1.2, q_f=0.55, tr=1.0):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados. La barra i solo mira barras <= i."""
    h, l, c, vol = df["h"], df["l"], df["c"], df["vol"]
    tbuy, oi, funding = df["tbuy"], df["oi"], df["funding"]
    a = atr(df)

    # --- familia (b): el cupón de la cohorte larga ---
    tasa24    = funding.rolling(_WINDOW_FUND).mean()
    q_fund    = tasa24.rolling(_PERC_FUND).quantile(q_f)
    q_fund_hi = tasa24.rolling(_PERC_FUND).quantile(0.85)   # para el ítem de Q de funding

    # --- veto de absorción: agresión compradora en la barra del fracaso ---
    tbuy_r = (tbuy / vol).where(vol > 0)

    # --- Q auxiliares ---
    med_v = vol.rolling(_MED_VOL).median()
    atr_m = a.rolling(_ATR_EXPAND).mean()

    # puerta primaria: funding positivo sobre su percentil y sin absorción
    gate = ((tasa24 > 0) & (tasa24 >= q_fund) & (tbuy_r < 0.55)).to_numpy()

    cv  = c.to_numpy(float)
    hv  = h.to_numpy(float)
    lv  = l.to_numpy(float)
    av  = a.to_numpy(float)
    oiv = oi.to_numpy(float)
    vv  = vol.to_numpy(float)
    mvv = med_v.to_numpy(float)
    t24 = tasa24.to_numpy(float)
    qhv = q_fund_hi.to_numpy(float)
    amv = atr_m.to_numpy(float)
    lb  = int(lb)

    out = []
    for i in np.flatnonzero(gate):
        i = int(i)
        if i < lb:
            continue
        if not (np.isfinite(av[i]) and av[i] > 0 and np.isfinite(mvv[i]) and mvv[i] > 0):
            continue

        # pierna bajista: mínimo de las últimas lb barras
        p = i - lb + 1 + int(np.argmin(lv[i - lb + 1:i + 1]))
        if i - p < 4:
            continue

        # pico del rebote: máximo en [p+1, i] con AEL confirmado (i-jh >= 2)
        jh = p + 1 + int(np.argmax(hv[p + 1:i + 1]))
        if jh - p < 2 or i - jh < 2:
            continue

        rebote = hv[jh] - lv[p]
        if rebote < b * av[i]:
            continue

        # gatillo: cruce del 50% de la pierna (costo promedio estimado de la cohorte)
        mid = (hv[jh] + lv[p]) / 2.0
        if not (cv[i] < mid and cv[i - 1] >= mid):
            continue

        # OI: signo confirma contratos nuevos largos (no cortos recomprando)
        oi_p = oiv[p]
        if not (np.isfinite(oiv[i]) and np.isfinite(oi_p) and oi_p > 0 and oiv[i] > oi_p):
            continue

        # calidad Q: 5 ítems independientes, elige colchón o descarta la entrada
        rango = hv[i] - lv[i]
        q = int(sum([
            rebote >= 1.8 * av[i],
            bool(np.isfinite(qhv[i])) and bool(t24[i] >= qhv[i]),
            oiv[i] / oi_p - 1 >= 0.02,
            vv[i] >= 1.2 * mvv[i],
            rango > 0 and (cv[i] - lv[i]) <= 0.33 * rango,
        ]))
        if q == 0:
            continue
        colchon = 1.0 if q >= 2 else 1.5
        # expansión de volatilidad: sube el colchón aunque Q sea alta
        if np.isfinite(amv[i]) and amv[i] > 0 and av[i] > 1.5 * amv[i]:
            colchon = 1.5

        sl     = hv[jh] + colchon * av[i]
        riesgo = sl - cv[i]
        if riesgo <= 0:
            continue
        if not (0.8 * av[i] <= riesgo <= 4.0 * av[i]):
            continue
        if riesgo < 0.008 * cv[i]:
            continue

        tp = lv[p]
        if cv[i] - tp < 1.0 * riesgo:
            continue

        out.append(Senal(i, -1, sl=float(sl), tp=float(tp),
                         trail=float(tr * riesgo) if tr > 0 else None,
                         max_barras=_MAX_B, tag="F120"))
    return out
