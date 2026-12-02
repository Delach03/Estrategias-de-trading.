from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F127_factura_del_rebote",
    "mecanismo": (
        "Rebote dentro de una pierna bajista con OI subiendo desde el piso p: contratos NUEVOS largos "
        "(si fueran cortos recomprando, el OI caería). F121 midió TRAIL n=221 E=-1.448% vs "
        "TP n=28 E=+5.885% y TIEMPO n=20 E=+8.434%: el trailing cortaba una tesis que tarda días. "
        "El elemento nuevo es la factura acumulada de carry: la cohorte que compró el rebote lleva "
        "sum(funding[p+1..i])/8 de cupón pagado como fracción de la ganancia bruta del rebote. "
        "Cuando esa fracción (erosion) es alta y el rebote ya se giró, el largo marginal está en "
        "pérdida de precio Y con la factura cobrada; su cierre es venta a mercado con stops debajo "
        "de la base p. El carry delta-neutral cobra el mismo cupón pero no empuja el precio: "
        "no arbitra el flujo. F126 quitó el trailing pero cambió la entrada a quiebre de 3 mínimos "
        "y quedó en n=54; acá se conserva la entrada de F121 (estado de fracaso sobre la base) "
        "que dio n=271. Fuente: funding acumulado como costo contrafactual (H2 de la ficha)."
    ),
    "regla": (
        "Corto en 1h: pierna larga >= g*ATR + rebote >= b*ATR confirmado (i-jh>=2); "
        "precio en zona de fracaso l[p] < c <= l[p]+u*rebote; "
        "funding_rolling_24 > 0 y >= percentil q_f sobre 720 barras (min 480); "
        "erosion = sum(funding[p+1..i])/8 / (rebote/l[p]) >= u_e (>= 50% barras con dato); "
        "oi[i] > oi[p] y oi[i] >= 0.98*max(oi[p..i]). "
        "Q >= 1 (tbuy bajo, vol alto, cierre bajo, erosion doble). "
        "Stop = h[jh] + colchon (1.0 o 1.5 ATR). TP = l[p] - e*rebote. "
        "trail=None siempre. max_barras=mb."
    ),
    "prediccion": (
        "n 140-220 en entrenamiento sumando 8 monedas (solo régimen bajista; derivados desde 2021-12; "
        "F121 llegó a 271 con q_f=0.60 y sin erosión). "
        "Aciertos 38-45%, payoff 2.0-2.6 R, E > +0.35% neto por operación (variante sin trailing "
        "de F121 midió +0.38%), PF >= 1.25, SR/op >= 0.25 entrenamiento y >= 0.35 walk-forward. "
        "Exceso > +0.30% sobre cortos al azar, p < 0.05, >= 6 de 8 monedas. "
        "Racha perdedora esperada ~10, hasta 16 reales (8 monedas caen juntas). "
        "Variante 4 (u_e=0) como control: si rinde igual o mejor que variante 1, "
        "la factura acumulada no agrega nada sobre el nivel de funding."
    ),
    "refuta_si": (
        "1. E <= 0 con n >= 140, o E <= +0.03% (lo de F121 con trailing): "
        "el trailing no era el problema y la entrada no tiene ventaja. "
        "2. Variante 4 (u_e=0) rinde igual o mejor que variante 1: "
        "la factura acumulada no agrega nada sobre el nivel de funding. "
        "3. SL en > 55% de salidas con colchon 1.5 ATR: h[jh] no era AEL confirmado. "
        "4. TP alcanzado en < 15% de ops: la venta forzada bajo la base no existe. "
        "5. Exceso sobre nulo <= 0 en > 3 de 8 monedas, o p_nulo >= 0.05. "
        "6. Racha perdedora muy por encima de 16 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "VENTAS",
    "calentamiento": 960,
    "variantes": [
        {"lb": 168, "b": 2.0, "u": 0.75, "q_f": 0.75, "u_e": 0.02, "g": 4.0, "e": 0.5, "mb": 168},
        {"lb": 168, "b": 2.0, "u": 0.75, "q_f": 0.85, "u_e": 0.02, "g": 4.0, "e": 0.5, "mb": 168},
        {"lb": 120, "b": 2.5, "u": 0.60, "q_f": 0.75, "u_e": 0.04, "g": 4.0, "e": 0.5, "mb": 168},
        {"lb": 168, "b": 2.0, "u": 0.75, "q_f": 0.75, "u_e": 0.00, "g": 4.0, "e": 0.5, "mb":  96},
    ],
    "deriva_de": "F121_rebote_atrapado",
    "fuente": "_fuentes/Funding Crowded Longs Funding Tax And Backtest.txt",
}


def senales(df, lb, b, u, q_f, u_e, g, e, mb):
    """df: t, o, h, l, c, vol, tbuy, oi, funding (NaN where absent).
    Señales cortas (dir=-1); el motor aplica el filtro de régimen BAJISTA."""
    c_arr    = df["c"].to_numpy()
    h_arr    = df["h"].to_numpy()
    l_arr    = df["l"].to_numpy()
    vol_arr  = df["vol"].to_numpy()
    tbuy_arr = df["tbuy"].to_numpy()
    oi_arr   = df["oi"].to_numpy()
    fund_arr = df["funding"].to_numpy()

    a_s      = atr(df)
    a_arr    = a_s.to_numpy()

    tasa_s   = df["funding"].rolling(24).mean()
    tasa     = tasa_s.to_numpy()
    pct_arr  = tasa_s.rolling(720, min_periods=480).quantile(q_f).to_numpy()
    medv_arr = df["vol"].rolling(120).median().to_numpy()
    atrm_arr = a_s.rolling(120).mean().to_numpy()

    n = len(c_arr)
    result = []

    for i in range(1, n):
        # Regla 13: datos mínimos requeridos (sin finito = sin señal)
        if not (np.isfinite(a_arr[i]) and np.isfinite(tasa[i]) and np.isfinite(pct_arr[i])
                and np.isfinite(oi_arr[i]) and np.isfinite(medv_arr[i])
                and np.isfinite(atrm_arr[i])):
            continue

        # Regla 6: funding positivo y sobre percentil q_f
        if not (tasa[i] > 0 and tasa[i] >= pct_arr[i]):
            continue

        # Regla 1: encontrar p = mínimo de l en [i-lb+1, i]
        win_start = max(0, i - lb + 1)
        p = win_start + int(np.argmin(l_arr[win_start: i + 1]))
        if not (i - p >= 8 and p - win_start >= 12):
            continue

        # Regla 13: oi[p] finito
        if not np.isfinite(oi_arr[p]):
            continue

        # Regla 2: encontrar jh = máximo de h en [p+1, i]
        if p + 1 > i:
            continue
        jh = p + 1 + int(np.argmax(h_arr[p + 1: i + 1]))
        if not (jh - p >= 2 and i - jh >= 2):
            continue

        rebote = h_arr[jh] - l_arr[p]

        # Regla 3
        if rebote < b * a_arr[i]:
            continue

        # Regla 4: pierna larga
        pierna = float(np.max(h_arr[win_start: p + 1])) - l_arr[p]
        if pierna < g * a_arr[i]:
            continue

        # Regla 5: estado de fracaso
        base = l_arr[p]
        if not (base < c_arr[i] <= base + u * rebote):
            continue

        # Regla 7: erosión por carry
        fund_slice = fund_arr[p + 1: i + 1]
        n_slice = len(fund_slice)
        if n_slice == 0:
            continue
        n_finite = int(np.sum(np.isfinite(fund_slice)))
        if n_finite < 0.5 * n_slice:
            continue
        carry = float(np.nansum(fund_slice)) / 8.0
        gross_ret = (h_arr[jh] - l_arr[p]) / l_arr[p]  # > 0 siempre (rebote > 0, l[p] > 0)
        erosion = carry / gross_ret
        if erosion < u_e:
            continue

        # Regla 8: cohorte intacta
        if not (oi_arr[i] > oi_arr[p]):
            continue
        oi_slice = oi_arr[p: i + 1]
        oi_max = float(np.nanmax(oi_slice))  # finito: al menos oi[p] e oi[i] son finitos
        if oi_arr[i] < 0.98 * oi_max:
            continue

        # Regla 9: calidad Q
        q1 = 0
        dv = vol_arr[i] + vol_arr[i - 1]
        if (np.isfinite(tbuy_arr[i]) and np.isfinite(tbuy_arr[i - 1])
                and np.isfinite(vol_arr[i]) and np.isfinite(vol_arr[i - 1]) and dv > 0):
            q1 = int((tbuy_arr[i] + tbuy_arr[i - 1]) / dv <= 0.47)

        q2 = int(np.isfinite(vol_arr[i]) and vol_arr[i] >= medv_arr[i])

        bar_range = h_arr[i] - l_arr[i]
        q3 = int(bar_range > 0 and (c_arr[i] - l_arr[i]) / bar_range <= 0.40)

        q4 = int(erosion >= 2.0 * u_e)

        Q = q1 + q2 + q3 + q4
        if Q < 1:
            continue

        # Colchón: 1.5 ATR si Q==1 o volatilidad en expansión; 1.0 ATR si Q>=2 y sin expansión
        expanding = bool(a_arr[i] > 1.5 * atrm_arr[i])
        colchon = 1.5 * a_arr[i] if (Q == 1 or expanding) else 1.0 * a_arr[i]

        # Regla 10: stop
        sl = h_arr[jh] + colchon
        riesgo = sl - c_arr[i]

        # Regla 11: TP (trail=None siempre, nunca se pasa)
        tp = base - e * rebote

        # Regla 12: porteros
        if not (0.8 <= riesgo / a_arr[i] <= 4.0):
            continue
        if riesgo < 0.008 * c_arr[i]:
            continue
        if c_arr[i] - tp < 1.2 * riesgo:
            continue

        result.append(Senal(int(i), -1,
                            sl=float(sl),
                            tp=float(tp),
                            trail=None,
                            max_barras=int(mb),
                            tag="F127"))

    return result
