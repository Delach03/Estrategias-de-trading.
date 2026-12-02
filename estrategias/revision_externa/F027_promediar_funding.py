"""F027 — Promediar en contra con impuesto de funding y desarme amplio (Rama 1 de F017).

Raíz: F017_promediar (efecto disposición medido en `largos_cuentas` de Binance).
Cambio de mecanismo:
1. Impuesto de funding sobre la cohorte atrapada: en F017 bastaba con que las cuentas chicas
   compraran en una caída o vendieran en una subida. Aquí exigimos que el mercado de perpetuos
   siga cobrando carry a la cohorte atrapada (`funding >= 0` cuando los largos promedian a la
   baja; `funding <= mediana_180` cuando las cuentas venden la subida). Si el funding ya se dio
   vuelta en extremo a favor de los atrapados, el desarme forzado ya ocurrió y no entramos.
2. Respiración del vaciamiento: una cohorte apalancada que además paga funding tarda entre 3 y
   5 días en capitular por completo; ampliar el stop a 2,2 ATR, el trailing de 2,0 a 2,6 ATR y
   la vigencia de 30 a 32 barras evita que el rebote de alivio intradiario corte la operación
   antes de la cascada.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F027_promediar_funding",
    "mecanismo": "Combina el efecto disposición de F017 (Odean 1998; Grinblatt y Han 2005) medido por la "
                 "rotación de largos_cuentas contra el tramo de precio con el impuesto periódico de funding "
                 "en futuros perpetuos. Cuando el precio cae al menos 1,5 ATR y la fracción de cuentas en "
                 "largo sube por encima de su percentil q de 180 barras mientras el funding permanece no "
                 "negativo (>= 0), la cohorte minorista atrapada no solo tiene su precio de equilibrio por "
                 "encima del mercado y su margen más cerca de la liquidación, sino que además paga cada 8 "
                 "horas por sostener una pérdida. En el espejo alcista, el precio sube >= 1,5 ATR, las "
                 "cuentas en largo bajan con fuerza y el funding sigue en o debajo de su mediana de 180 "
                 "barras, exprimiendo a los cortos atrapados. Al darle 2,2 ATR de stop, 2,6 ATR de trailing "
                 "y 32 barras de vigencia se captura el vaciamiento completo de la cohorte sin salir en el "
                 "primer rebote hacia el punto de equilibrio.",
    "regla": "En 4h: si el precio se movió al menos 1,5 ATR en n barras, la rotación de largos_cuentas fue "
             "de signo contrario al precio y en magnitud >= percentil q de 180 barras, y el funding confirma "
             "que la cohorte atrapada no cobra carry (funding >= 0 para corto; funding <= mediana 180 barras "
             "para largo) -> entrada en la apertura siguiente a favor del tramo de precio; stop 2,2 ATR, "
             "trailing 2,6 ATR, vigencia 32 barras.",
    "prediccion": "Supera a F017 en entrenamiento y walk-forward al eliminar las entradas donde el mercado "
                  "de perpetuos ya descontó el posicionamiento: E > +0,30% en entrenamiento y > +0,50% en "
                  "walk-forward, PF >= 1,15 en ambos tramos, p_nulo < 0,05 y réplica en >= 6/8 monedas en "
                  "ambos tramos.",
    "refuta_si": "Exigir la condición de funding reduce la expectativa por operación respecto de F017, o "
                 "el p_nulo contra entradas al azar supera 0,05 en entrenamiento, o gana en menos de 6 de "
                 "las 8 monedas.",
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
    return [Senal(int(i), int(lado[i]), sl=float(cv[i] - lado[i] * K_SL * av[i]),
                  trail=float(K_TRAIL * av[i]), max_barras=MAX_BARRAS, tag="F027")
            for i in np.flatnonzero(lado)]