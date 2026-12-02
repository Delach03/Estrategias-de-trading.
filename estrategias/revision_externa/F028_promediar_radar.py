"""F028 — Promediar en contra con Impuesto de Funding y Dimensionamiento por Radar (Rama 2 de F017).

Raíz: F017_promediar (efecto disposición en `largos_cuentas`) + F027_promediar_funding (impuesto de funding)
      + radar.py (Ronda 5, A1 y A2: rango esperado HAR sobre rango normal de 60 días).

Por qué el Radar debe dimensionar la salida y NO filtrar la entrada:
- Tal como documenta `radar.py` ("es una ayuda para dimensionar stops, no una señal de entrada"), si se
  exige que el rango relativo ya esté alto para abrir la operación, se descartan las cohortes que quedan
  atrapadas durante compresiones previas al estallido de volatilidad (lo que destruye el entrenamiento
  en 2022: E = -0,07%, PF = 0,97).
- En cambio, si usamos la fórmula exacta de `radar.py` (`esperado = 0,4*rng_1d + 0,4*rng_7d + 0,2*rng_28d`
  dividido por el rango normal de 60 días `m60`, acotado en [0,85, 1,35]) para ESCALAR el stop loss y el
  trailing stop de `F027`:
  1. Cuando el Radar prevé más movimiento que lo normal (`escala > 1`), amplía el stop y el trailing para
     no salir sacudido por el ruido y cobrar la cascada completa.
  2. Cuando el Radar prevé menos movimiento que lo normal (`escala < 1`), ajusta el stop y el trailing
     para asegurar antes el recorrido disponible.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F028_promediar_radar",
    "mecanismo": "Une las tres piezas validadas del laboratorio: (1) el efecto disposición de F017 medido por la "
                 "divergencia entre la rotación de largos_cuentas y el tramo de precio; (2) el filtro de impuesto "
                 "de funding de F027 (funding >= 0 en cortos contra largos atrapados; funding <= mediana de 180 "
                 "barras en largos contra cortos atrapados); y (3) el predictor de magnitud del Radar (ronda 5, "
                 "A1/A2: promedio ponderado 0,4*rango_1d + 0,4*rango_7d + 0,2*rango_28d sobre el rango normal de "
                 "60 días) aplicado a su función natural: dimensionar la distancia del stop y del trailing stop "
                 "entre 0,85x y 1,35x según la energía esperada para esa moneda hoy.",
    "regla": "En 4h: cuando el precio se mueve >= 1,5 ATR en n barras, la rotación de largos_cuentas es de signo "
             "opuesto al precio y >= percentil q de 180 barras, y la cohorte atrapada no cobra funding (funding >= 0 "
             "para corto; funding <= mediana 180b para largo) -> entrada a favor del tramo de precio con stop = "
             "2,2 * escala_radar * ATR, trailing = 2,6 * escala_radar * ATR (donde escala_radar = clip(esperado_HAR / "
             "normal_60d, 0,85, 1,35)) y vigencia 32 barras.",
    "prediccion": "Supera tanto a F017 como a F027 en ambos tramos: E > +0,40% y PF > 1,20 en entrenamiento "
                  "(ganando en 8/8 monedas sobre el nulo con p < 0,02) y E > +0,70% y PF > 1,35 en walk-forward "
                  "(ganando en >= 7/8 monedas con p < 0,005).",
    "refuta_si": "Escalar el stop y el trailing con el cociente del Radar reduce el Profit Factor o la expectativa "
                 "respecto de F027 (escala fija = 1,0) en cualquiera de los dos tramos.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"n": 12, "q": 0.85},
                  {"n": 12, "q": 0.90},
                  {"n": 8, "q": 0.85},
                  {"n": 18, "q": 0.85}],
}

VENTANA_PCT = 180
MOV_MIN = 1.5
K_SL = 2.2
K_TRAIL = 2.6
MAX_BARRAS = 32
MIN_P = 2


def senales(df, n, q):
    c = df["c"]
    a = atr(df)
    multitud = df["largos_cuentas"]
    f = df["funding"]

    # Radar HAR-RV (equivalente en 4h a 1d=6b, 7d=42b, 28d=168b, 60d=360b de radar.py)
    rng = (df["h"] - df["l"]) / df["o"]
    r1d = rng.rolling(6, min_periods=3).mean()
    r7d = rng.rolling(42, min_periods=21).mean()
    r28d = rng.rolling(168, min_periods=84).mean()
    m60 = rng.rolling(360, min_periods=120).mean()
    esperado = 0.4 * r1d + 0.4 * r7d + 0.2 * r28d
    escala = (esperado / m60).clip(0.85, 1.35).fillna(1.0).to_numpy(float)

    rota = multitud - multitud.shift(n)
    corte = rota.abs().rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1)
    f_med = f.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).median().shift(1)

    tramo = c - c.shift(n)
    material = tramo.abs() >= MOV_MIN * a
    pozo = (tramo < 0) & (rota >= corte) & material & (f >= 0.0)
    techo = (tramo > 0) & (rota <= -corte) & material & (f <= f_med)

    lado = np.zeros(len(df), dtype=int)
    lado[(pozo & ~pozo.shift(1, fill_value=False)).to_numpy()] = -1
    lado[(techo & ~techo.shift(1, fill_value=False)).to_numpy()] = 1
    cv, av = c.to_numpy(float), a.to_numpy(float)
    return [Senal(int(i), int(lado[i]),
                  sl=float(cv[i] - lado[i] * K_SL * escala[i] * av[i]),
                  trail=float(K_TRAIL * escala[i] * av[i]),
                  max_barras=MAX_BARRAS, tag="F028")
            for i in np.flatnonzero(lado)]