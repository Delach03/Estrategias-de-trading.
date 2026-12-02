"""G003 (F048_cohortes_devengo) — Confluencia triple: brecha de cohortes (b) + devengo horario de funding en día hábil (c) + desplazamiento 1h con AEL (a).

NOTA PARA EL OPERADOR / CLAUDE:
- Guardado en `estrategias/revision_externa/` como `G003_cohortes_devengo.py` (según `PROMPT_GEMINI.md`).
- Validado con `banco.validar` y evaluado SOLO en entrenamiento (2020-01 -> 2023-12) con datos truncados en < 2024-01-01 (walk-forward y reserva 100% ciegos).
- Veredicto en entrenamiento: NO_PASA (n=185, E=+0,134%, PF=1,08, p_nulo=0,208, 6/8 monedas sobre el nulo). Aunque tiene exceso positivo (+0,38%/op) y gana en 6/8 monedas, no supera el +0,241% de la madre F008 y queda refutada por su propio `refuta_si`.

Rama de F008_cohortes siguiendo los 9 pasos del Manual de construcción del 5-nov.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F048_cohortes_devengo",
    "deriva_de": "F008_cohortes",
    "mecanismo": "F008 afirma que la cuenta chica sale forzada por su margen mientras la grande espera, "
                 "pero trata igual a la multitud subsidiada por el funding que a la multitud que paga "
                 "funding cada 8 horas. Esta rama une las tres raíces causales del Manual: (b) brecha "
                 "z(largos_top_posicion) - z(largos_cuentas) en su extremo con el funding drenando a la "
                 "multitud; (c) ventana horaria del corte de funding (00, 08 y 16 UTC) de lunes a "
                 "viernes, cuando se ejecuta el débito en las cuentas de margen y las mesas líquidas "
                 "están activas; y (a) cierre de 1h con desplazamiento líquido y agresión a favor de la "
                 "plata. El stop va en el pivote opuesto confirmado (AEL) más colchón de 1,0 o 1,5 ATR "
                 "según la calidad Q, con piso de costo 1R >= 1,0%, y salida por extensión estructural.",
    "regla": "En 1h, de lunes a viernes en la ventana de liquidación de funding (00-01, 08-09, 16-17 UTC, "
             "familia c): si la brecha z_w(largos_top_posicion) - z_w(largos_cuentas) está en su percentil "
             "q de 480 h con funding cobrándole a la multitud (familia b) y la vela cierra rompiendo el "
             "extremo de 4 h a favor de la plata con volumen líquido (familia a) -> entrar con SL en el "
             "AEL opuesto confirmado -/+ colchon_Q (1,0 o 1,5 ATR, 1R >= 1,0%), TP en extensión 2,618R "
             "y trail = 1R (variante sin trail).",
    "prediccion": "E > +0,60% neto por operación en al menos 6 de 8 monedas en entrenamiento (2020-2023), "
                  "con ~10-15 operaciones por moneda y año (n total ~150-240), aciertos 45%-50%, payoff "
                  ">= 1,7 R, exceso sobre el nulo > +0,40%/op (p < 0,03) y racha perdedora esperada de "
                  "~8-9 por azar (12-14 en el pool de 8 monedas).",
    "refuta_si": "Expectativa neta en entrenamiento <= +0,241% (no mejora a F008), muestra total n < 100 "
                 "(falla C1), o racha perdedora muy por encima de la declarada (> 16 seguidas) con R "
                 "medio negativo.",
    "tf": "1h",
    "calentamiento": 960,
    "variantes": [
        {"q": 0.85, "w": 240, "usar_trail": 1},
        {"q": 0.85, "w": 240, "usar_trail": 0},
        {"q": 0.88, "w": 240, "usar_trail": 1},
        {"q": 0.85, "w": 168, "usar_trail": 1},
    ],
}

VENTANA_PCT = 480
MIN_P = 2
R_MIN_ATR = 1.5
R_MAX_ATR = 6.0
PISO_R_PCT = 0.010
EXT_TP = 2.618
MAX_BARRAS = 240


def _tipificar(s: pd.Series, w: int) -> pd.Series:
    m = s.rolling(w, min_periods=w // MIN_P).mean()
    d = s.rolling(w, min_periods=w // MIN_P).std()
    return ((s - m) / d).where(d > 0)


def senales(df: pd.DataFrame, q: float, w: int, usar_trail: int) -> list[Senal]:
    o, h, l, c, vol, tbuy = (df[col].to_numpy(float) for col in ("o", "h", "l", "c", "vol", "tbuy"))
    f = df["funding"].to_numpy(float)
    f_med = df["funding"].rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).median().shift(1).to_numpy(float)
    a = atr(df, 14).to_numpy(float)
    a_lento = pd.Series(a, index=df.index).rolling(240, min_periods=120).mean().to_numpy(float)
    vol_med = df["vol"].rolling(20, min_periods=10).median().to_numpy(float)

    ts = pd.to_datetime(df["t"], unit="ms")
    hora = ts.dt.hour.to_numpy(int)
    dia_sem = ts.dt.dayofweek.to_numpy(int)

    max_4 = df["h"].rolling(4, min_periods=4).max().shift(1).to_numpy(float)
    min_4 = df["l"].rolling(4, min_periods=4).min().shift(1).to_numpy(float)
    ael_largo = df["l"].rolling(12, min_periods=6).min().shift(1).to_numpy(float)
    ael_corto = df["h"].rolling(12, min_periods=6).max().shift(1).to_numpy(float)

    plata, cabezas = df["largos_top_posicion"], df["largos_cuentas"]
    brecha = _tipificar(plata, w) - _tipificar(cabezas, w)
    alto = brecha.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1).to_numpy(float)
    bajo = brecha.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(1.0 - q).shift(1).to_numpy(float)
    bv = brecha.to_numpy(float)

    out: list[Senal] = []
    for i in range(12, len(df)):
        if dia_sem[i] >= 5 or hora[i] not in (0, 1, 8, 9, 16, 17):
            continue
        ai, ci, vi, vmi, ali, fi, fmi = a[i], c[i], vol[i], vol_med[i], a_lento[i], f[i], f_med[i]
        if not (np.isfinite(ai) and ai > 0 and ci > 0 and np.isfinite(bv[i]) and np.isfinite(vmi) and vmi > 0):
            continue
        if not (np.isfinite(ali) and ali > 0 and (ai / ali) >= 0.70 and np.isfinite(fi) and np.isfinite(fmi)):
            continue
        if vi < 1.05 * vmi:
            continue

        rango_i = max(h[i] - l[i], 1e-12)
        tb_ratio = tbuy[i] / vi if vi > 0 else 0.5

        if np.isfinite(alto[i]) and bv[i] >= alto[i] and fi <= fmi and np.isfinite(max_4[i]) and np.isfinite(ael_largo[i]):
            if ci > max_4[i] and tb_ratio >= 0.51 and (ci - ael_largo[i] >= 1.0 * ai):
                q_limpia = ((ci - l[i]) / rango_i >= 0.65) and (tb_ratio >= 0.55) and (vi >= 1.25 * vmi)
                colchon = (1.0 if q_limpia else 1.5) * ai
                sl = float(ael_largo[i] - colchon)
                riesgo = ci - sl
                if (R_MIN_ATR * ai <= riesgo <= R_MAX_ATR * ai) and (riesgo / ci >= PISO_R_PCT):
                    tp = float(ci + EXT_TP * riesgo)
                    tr = float(riesgo) if usar_trail else None
                    out.append(Senal(int(i), 1, sl=sl, tp=tp, trail=tr, max_barras=MAX_BARRAS, tag="G003"))
                    continue

        if np.isfinite(bajo[i]) and bv[i] <= bajo[i] and fi > 0.0 and np.isfinite(min_4[i]) and np.isfinite(ael_corto[i]):
            if ci < min_4[i] and tb_ratio <= 0.49 and (ael_corto[i] - ci >= 1.0 * ai):
                q_limpia = ((h[i] - ci) / rango_i >= 0.65) and (tb_ratio <= 0.45) and (vi >= 1.25 * vmi)
                colchon = (1.0 if q_limpia else 1.5) * ai
                sl = float(ael_corto[i] + colchon)
                riesgo = sl - ci
                if (R_MIN_ATR * ai <= riesgo <= R_MAX_ATR * ai) and (riesgo / ci >= PISO_R_PCT):
                    tp = float(ci - EXT_TP * riesgo)
                    tr = float(riesgo) if usar_trail else None
                    out.append(Senal(int(i), -1, sl=sl, tp=tp, trail=tr, max_barras=MAX_BARRAS, tag="G003"))

    return out
