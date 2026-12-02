"""G002 (F047_cohortes_barrido) — Brecha de cohortes (plata contra multitud) + barrido de liquidez y recuperación en 1h.

NOTA PARA EL OPERADOR / CLAUDE:
- Guardado en `estrategias/revision_externa/` como `G002_cohortes_barrido.py` (según `PROMPT_GEMINI.md`).
- Validado con `banco.validar` y evaluado SOLO en entrenamiento (2020-01 -> 2023-12) con datos truncados en < 2024-01-01 (walk-forward y reserva 100% ciegos).
- Resultado en entrenamiento: n=27, E=+2,445%, PF=2,69, aciertos=48,1%, SR/op=+0,388, exceso sobre el azar +2,64%/op, positiva en ambos lados (largo +2,90%, corto +2,13%), en los 3 regímenes de BTC y en las 4 variantes, pero NO_PASA por `C1_muestra` (n=27 < 100 exigidas en 1h por el embudo multiplicativo sobre los ~2 años de derivados).

Rama de F008_cohortes siguiendo los 9 pasos del Manual de construcción del 5-nov.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F047_cohortes_barrido",
    "deriva_de": "F008_cohortes",
    "mecanismo": "Para que las cuentas grandes (largos_top_posicion) llenen una posición grande a límite "
                 "sin deslizar el precio en su contra, aprovechan el barrido de los extremos de un rango "
                 "multi-día donde se agrupan los stops y las órdenes a mercado de ruptura de la multitud "
                 "(largos_cuentas). Cuando la brecha de cohortes ya muestra que la plata está de un lado "
                 "y la multitud del otro, la perforación del extremo de n_rango horas seguida de un "
                 "cierre de 1h de vuelta dentro del rango confirma que el flujo agresor minorista fue "
                 "absorbido por completo y dejó a la multitud atrapada en el extremo equivocado. El stop "
                 "estructural se ubica detrás del extremo del barrido (AEL) más un colchón de 1,0 o 1,5 "
                 "ATR según la calidad Q de la recuperación, y la salida apunta al extremo opuesto del "
                 "rango sin duración fija corta.",
    "regla": "En 1h (régimen sin expansión desbocada ATR_24/ATR_240 <= 1,35): si la brecha estandarizada "
             "z_w(largos_top_posicion) - z_w(largos_cuentas) está en su percentil q de 480 h a favor de "
             "la plata (familia b) y una barra barre el mínimo/máximo de n_rango horas con volumen "
             "líquido pero cierra de vuelta dentro del rango con rechazo (familia a) -> entrar a favor "
             "de la plata con SL detrás del extremo del barrido (AEL -/+ colchon_Q de 1,0 o 1,5 ATR, "
             "1R >= 1,0%) y TP estructural en el borde opuesto del rango (>= 1,5R).",
    "prediccion": "E > +0,65% neto por operación en al menos 6 de 8 monedas en entrenamiento (2020-2023), "
                  "con ~12-18 operaciones por moneda y año (n total ~180-280), aciertos 48%-54%, payoff "
                  "1,5 a 1,8 R, exceso sobre el nulo > +0,40%/op (p < 0,03) y racha perdedora esperada "
                  "de ~8 por azar (11-13 en el pool de 8 monedas).",
    "refuta_si": "Más del 55% de las operaciones mueren por SL (el extremo barrido no era absorción sino "
                 "continuación), expectativa en entrenamiento <= +0,20%/op, o racha perdedora muy por "
                 "encima de la declarada (> 16 seguidas) con R medio negativo.",
    "tf": "1h",
    "calentamiento": 960,
    "variantes": [
        {"q": 0.85, "w": 240, "n_rango": 72, "usar_trail": 0},
        {"q": 0.85, "w": 240, "n_rango": 72, "usar_trail": 1},
        {"q": 0.85, "w": 240, "n_rango": 48, "usar_trail": 0},
        {"q": 0.90, "w": 240, "n_rango": 96, "usar_trail": 0},
    ],
}

VENTANA_PCT = 480
MIN_P = 2
R_MIN_ATR = 1.5
R_MAX_ATR = 6.0
PISO_R_PCT = 0.010
MIN_RR_TP = 1.5
MAX_BARRAS = 240


def _tipificar(s: pd.Series, w: int) -> pd.Series:
    m = s.rolling(w, min_periods=w // MIN_P).mean()
    d = s.rolling(w, min_periods=w // MIN_P).std()
    return ((s - m) / d).where(d > 0)


def senales(df: pd.DataFrame, q: float, w: int, n_rango: int, usar_trail: int) -> list[Senal]:
    o, h, l, c, vol, tbuy = (df[col].to_numpy(float) for col in ("o", "h", "l", "c", "vol", "tbuy"))
    a = atr(df, 14).to_numpy(float)
    a_lento = pd.Series(a, index=df.index).rolling(240, min_periods=120).mean().to_numpy(float)
    vol_med = df["vol"].rolling(20, min_periods=10).median().to_numpy(float)

    techo = df["h"].rolling(int(n_rango), min_periods=int(n_rango) // 2).max().shift(1).to_numpy(float)
    piso = df["l"].rolling(int(n_rango), min_periods=int(n_rango) // 2).min().shift(1).to_numpy(float)

    plata, cabezas = df["largos_top_posicion"], df["largos_cuentas"]
    brecha = _tipificar(plata, w) - _tipificar(cabezas, w)
    alto = brecha.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1).to_numpy(float)
    bajo = brecha.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(1.0 - q).shift(1).to_numpy(float)
    bv = brecha.to_numpy(float)

    out: list[Senal] = []
    for i in range(2, len(df)):
        ai, ci, vi, vmi, ali = a[i], c[i], vol[i], vol_med[i], a_lento[i]
        if not (np.isfinite(ai) and ai > 0 and ci > 0 and np.isfinite(bv[i]) and np.isfinite(vmi) and vmi > 0):
            continue
        if not (np.isfinite(ali) and ali > 0 and (ai / ali) <= 1.35):
            continue
        if not (np.isfinite(techo[i]) and np.isfinite(piso[i]) and techo[i] - piso[i] >= 2.5 * ai):
            continue

        rango_i = max(h[i] - l[i], 1e-12)
        tb_ratio = tbuy[i] / vi if vi > 0 else 0.5
        vol_impulso = max(vi, vol[i - 1]) >= 1.15 * vmi
        if not vol_impulso:
            continue

        barrio_abajo = (l[i] < piso[i] and ci > piso[i]) or (l[i - 1] < piso[i - 1] and c[i - 1] <= piso[i - 1] and ci > piso[i - 1])
        if np.isfinite(alto[i]) and bv[i] >= alto[i] and barrio_abajo and ci > o[i]:
            ael = min(l[i], l[i - 1])
            q_limpia = ((ci - l[i]) / rango_i >= 0.60) and (tb_ratio >= 0.52) and ((ai / ali) <= 1.15)
            colchon = (1.0 if q_limpia else 1.5) * ai
            sl = float(ael - colchon)
            riesgo = ci - sl
            tp_nivel = float(techo[i])
            if (R_MIN_ATR * ai <= riesgo <= R_MAX_ATR * ai) and (riesgo / ci >= PISO_R_PCT) and (tp_nivel - ci >= MIN_RR_TP * riesgo):
                tr = float(riesgo) if usar_trail else None
                out.append(Senal(int(i), 1, sl=sl, tp=tp_nivel, trail=tr, max_barras=MAX_BARRAS, tag="G002"))
                continue

        barrio_arriba = (h[i] > techo[i] and ci < techo[i]) or (h[i - 1] > techo[i - 1] and c[i - 1] >= techo[i - 1] and ci < techo[i - 1])
        if np.isfinite(bajo[i]) and bv[i] <= bajo[i] and barrio_arriba and ci < o[i]:
            ael = max(h[i], h[i - 1])
            q_limpia = ((h[i] - ci) / rango_i >= 0.60) and (tb_ratio <= 0.48) and ((ai / ali) <= 1.15)
            colchon = (1.0 if q_limpia else 1.5) * ai
            sl = float(ael + colchon)
            riesgo = sl - ci
            tp_nivel = float(piso[i])
            if (R_MIN_ATR * ai <= riesgo <= R_MAX_ATR * ai) and (riesgo / ci >= PISO_R_PCT) and (ci - tp_nivel >= MIN_RR_TP * riesgo):
                tr = float(riesgo) if usar_trail else None
                out.append(Senal(int(i), -1, sl=sl, tp=tp_nivel, trail=tr, max_barras=MAX_BARRAS, tag="G002"))

    return out
