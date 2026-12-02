# -*- coding: utf-8 -*-
"""G013 — Retest Mitigado en Compras: ruptura con intención + testeo seco del nivel roto (1h, COMPRAS).

Propuesta para revisión externa (6-nov-2026) siguiendo LEEME_GEMINI (R1-R11) y el Manual de 9 pasos:
- Sección: COMPRAS (BTC 90d > +15%, opera únicamente largos dir = 1).
- Confluencia REAL de 3 filas distintas de la hoja Confluencias (priorizando eventos verdes):
  1. Impulso / desplazamiento: ruptura previa del techo de n_brk horas con rango >= 0,95 ATR,
     cierre en tercio superior y agresión compradora taker (tbuy/vol >= 0,52).
  2. Retest del nivel roto (VERDE, 0 usos previos): regreso posterior a la banda del techo roto
     con contracción de volumen (media de 3h < 0,95x volumen de la ruptura), sin perforar el
     origen del impulso y sin sobrecarga extrema de funding (<= cuantil 0,85 de 336h).
  3. Ruptura de estructura (gatillo tras cierre, segundo movimiento): primera vela de 1h que
     recupera el máximo de las m_g horas previas con cierre alcista y mayoría compradora taker.
- Datos desde 2020-01 en las 8 monedas (OHLCV + tbuy + funding), sin depender de oi/largos_*
  (que faltan en 2020-2021), cubriendo los 616 días alcistas de entrenamiento.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "G013_retest_mitigado",
    "seccion": "COMPRAS",
    "deriva_de": None,
    "mecanismo": (
        "En régimen ALCISTA (sección COMPRAS), cuando una vela de intención rompe el techo de "
        "n_brk horas con agresión compradora taker, dos cohortes quedan comprometidas: (1) el "
        "proveedor de liquidez que vendió órdenes límite en el techo y quedó corto bajo el agua, "
        "necesitando mitigar su inventario en empate si el precio regresa al nivel roto; y (2) el "
        "comprador impaciente de ruptura que entró extendido y se rinde en el retroceso. Cuando el "
        "precio vuelve a testear la banda del techo roto con volumen menor al de la ruptura "
        "(< 0,95x el volumen del quiebre) y sin euforia de funding, el vendedor pasivo cierra su "
        "corto residual y la oferta se agota. El gatillo es el segundo movimiento: el cierre horario "
        "que recupera el máximo de las últimas m_g horas con agresión compradora taker. No se arbitra "
        "con órdenes límite ciegas porque apoyar el nivel sin esperar el secado del testeo y la "
        "recuperación cerrada expone a absorber quiebres falsos cuando el flujo vendedor sigue activo."
    ),
    "regla": (
        "En 1h (sección COMPRAS, solo largos): (1) Ruptura con desplazamiento hace entre 2 y w_mem "
        "barras: cierre > máximo previo de n_brk horas con rango >= 0,95 ATR(14), cierre en el tercio "
        "alto (>= 0,55) y tbuy/vol >= 0,52. (2) Retest del nivel roto: tras la ruptura, el mínimo toca "
        "la banda del techo roto ([-0,8 ATR, +0,6 ATR] alrededor del nivel) con volumen medio de 3h "
        "< 0,95x el volumen de la barra de ruptura y funding <= cuantil(0,85, 336h). (3) Gatillo: "
        "primera vela tras el retest cuyo cierre supera el máximo de m_g barras previas con c > o "
        "y tbuy/vol >= 0,51 -> largo en la apertura siguiente. Stop en mínimo confirmado del retest "
        "(AEL) menos colchón Q (1,0 ATR si Q >= 3; 1,5 ATR si Q == 2; descarta si Q <= 1), con 1R en "
        "[0,6%, 5,5%]. TP en extensión 1,618 de la pierna acotado a [1,8R, 3,6R], vigencia max_b barras."
    ),
    "confluencia": [
        {
            "evento": "Impulso / desplazamiento",
            "medida": "Ruptura del máximo de n_brk horas con (h - l) >= 0,95 * atr(df, 14), (c - l)/(h - l) >= 0,55 y tbuy/vol >= 0,52",
        },
        {
            "evento": "Retest del nivel roto",
            "medida": "Mínimo posterior en [nivel_roto - 0,8*ATR, nivel_roto + 0,6*ATR] con media(vol, 3) < 0,95 * vol_ruptura y funding <= cuantil(0,85, 336h)",
        },
        {
            "evento": "Ruptura de estructura",
            "medida": "Segundo movimiento (gatillo): primer cierre post-retest > max(h, m_g) previo con c > o y tbuy/vol >= 0,51",
        },
    ],
    "prediccion": (
        "En entrenamiento 2020-2023 (8 monedas, 616 días alcistas con datos completos desde 2020-01): "
        "n esperada entre 520 y 680 operaciones (~16-21 ops por moneda y año; cumple n >= 150 en COMPRAS "
        "y supera la vara del DSR n >= (4,52 / 0,20)^2 = 511), E neta >= +0,38% por operación, "
        "SR_op esperado >= 0,20 (t >= 4,55), PF >= 1,22, aciertos 42-47% con payoff ~1,9R, "
        "duración media ~20h y exceso positivo sobre el nulo alcista en >= 6 de 8 monedas. "
        "Racha perdedora esperada ~10 por azar (~16 en el pool de 8 monedas)."
    ),
    "refuta_si": (
        "Muestra en entrenamiento n < 150, expectativa neta E <= +0,20% por operación, p_nulo >= 0,05 "
        "contra entradas largas al azar en régimen ALCISTA, menos de 6 de 8 monedas sobre el nulo, o "
        "racha perdedora > 18 seguidas con R medio negativo."
    ),
    "tf": "1h",
    "calentamiento": 600,
    "variantes": [
        {"n_brk": 24, "w_mem": 18, "m_g": 3, "max_b": 60},
        {"n_brk": 36, "w_mem": 24, "m_g": 4, "max_b": 60},
    ],
}

VENT_FUND = 336
VENT_VOL = 240
MIN_1R = 0.006
MAX_1R = 0.055
TP_MIN = 1.8
TP_MAX = 3.6
EXT_FIB = 1.618


def senales(df: pd.DataFrame, n_brk: int = 24, w_mem: int = 18, m_g: int = 3, max_b: int = 60) -> list[Senal]:
    """Genera señales largas en 1h tras ruptura líquida y retest seco del nivel roto. Solo mira barras <= i."""
    o, h, l, c, vol, tbuy = df["o"], df["h"], df["l"], df["c"], df["vol"], df["tbuy"]
    a = atr(df, 14)

    techo_prev = h.rolling(n_brk).max().shift(1)
    rango = h - l
    pos_cierre = ((c - l) / rango).where(rango > 0, 0.5)
    ratio_tb = (tbuy / vol).where(vol > 0, 0.5)

    # 1. Impulso / desplazamiento que rompe estructura
    impulso = (
        (c > techo_prev)
        & (c.shift(1) <= techo_prev.shift(1))
        & (rango >= 0.95 * a)
        & (pos_cierre >= 0.55)
        & (ratio_tb >= 0.52)
    )

    # Filtro de carry no eufórico (si funding es NaN al inicio de serie, no bloquea el precio)
    f = df["funding"]
    f_q85 = f.rolling(VENT_FUND, min_periods=VENT_FUND // 2).quantile(0.85).shift(1)
    carry_ok = f.isna() | f_q85.isna() | (f <= f_q85)

    vol_med3 = vol.rolling(3).mean()
    vol_norm = vol.rolling(VENT_VOL, min_periods=VENT_VOL // 2).median().shift(1)
    max_mg = h.rolling(m_g).max().shift(1)

    gatillo_cand = (c > max_mg) & (c.shift(1) <= max_mg.shift(1)) & (c > o) & (ratio_tb >= 0.51) & carry_ok

    ov, hv, lv, cv = o.to_numpy(float), h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    av, vv, v3v, vnv = a.to_numpy(float), vol.to_numpy(float), vol_med3.to_numpy(float), vol_norm.to_numpy(float)
    tv, mgv = techo_prev.to_numpy(float), max_mg.to_numpy(float)
    pcv, tbv = pos_cierre.to_numpy(float), ratio_tb.to_numpy(float)
    imp_v = impulso.to_numpy(bool)

    out: list[Senal] = []
    w_m = int(w_mem)

    for i in np.flatnonzero(gatillo_cand.to_numpy()):
        i = int(i)
        ci, ai = cv[i], av[i]
        if not (np.isfinite(ci) and np.isfinite(ai) and ci > 0 and ai > 0):
            continue

        # Buscamos en la ventana acotada [i - w_m, i - 2] el último impulso de ruptura
        j0 = max(0, i - w_m)
        j_imp = -1
        for j in range(i - 2, j0 - 1, -1):
            if imp_v[j]:
                j_imp = j
                break
        if j_imp < 0:
            continue

        niv = tv[j_imp]
        vol_brk = vv[j_imp]
        piso_imp = lv[j_imp]
        if not (np.isfinite(niv) and np.isfinite(vol_brk) and niv > 0 and vol_brk > 0):
            continue

        # Verificamos el tramo (j_imp + 1 .. i): sin invalidar origen, con retest seco y primer disparo
        invalido = False
        hubo_retest_seco = False
        ya_disparo_antes = False
        for k in range(j_imp + 1, i + 1):
            ak = av[k]
            if not np.isfinite(ak) or cv[k] < niv - 1.0 * ak or lv[k] < piso_imp - 0.6 * ak:
                invalido = True
                break
            if (niv - 0.8 * ak) <= lv[k] <= (niv + 0.6 * ak) and v3v[k] < 0.95 * vol_brk:
                hubo_retest_seco = True
            if k < i and hubo_retest_seco and cv[k] > mgv[k] and cv[k] > ov[k] and tbv[k] >= 0.51:
                ya_disparo_antes = True
                break

        if invalido or not hubo_retest_seco or ya_disparo_antes:
            continue

        # AEL: mínimo confirmado del retroceso en barras cerradas previas (j_imp + 1 .. i - 1)
        tramo_pb = lv[j_imp + 1 : i]
        if len(tramo_pb) == 0 or not np.isfinite(tramo_pb).all():
            continue
        ael = float(tramo_pb.min())
        max_tramo = float(hv[j_imp : i + 1].max())

        # Calidad Q calculada por señal
        desp_g = (hv[i] - lv[i]) / ai
        vol_rel = vv[i] / vnv[i] if (np.isfinite(vnv[i]) and vnv[i] > 0) else 1.0
        q = 0
        q += 1 if (ci - ov[i]) >= 0.45 * ai else 0
        q += 1 if vol_rel >= 0.85 else 0
        q += 1 if pcv[i] >= 0.58 else 0
        q += 1 if tbv[i] >= 0.53 else 0
        if q <= 1 or (vol_rel >= 2.6 and desp_g < 0.75):
            continue
        colchon = 1.0 if q >= 3 else 1.5

        sl = ael - colchon * ai
        d1r = (ci - sl) / ci
        if d1r < MIN_1R:
            d1r = MIN_1R
            sl = ci * (1.0 - d1r)
        if d1r > MAX_1R:
            continue

        proy = ael + EXT_FIB * max(ai, max_tramo - ael)
        dtp = max(TP_MIN * d1r, min(TP_MAX * d1r, (proy - ci) / ci))
        out.append(
            Senal(
                int(i),
                1,
                sl=float(sl),
                tp=float(ci * (1.0 + dtp)),
                trail=None,
                max_barras=int(max_b),
                tag="G013_L",
            )
        )

    return out
