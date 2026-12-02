"""F008v5 (variante en Pruebas, 1-dic-2026) — F008v4 sin abrir CORTOS cuando BTC ya cayó (%B de Bollinger bajo).

Filtro nuevo: Bollinger (20, 2) DIARIO de BTC (último día UTC cerrado antes de la entrada, armado con las 6 velas de
4 h de `btc_h/l/c`). %B = (cierre − banda inferior) / (superior − inferior). Los cortos solo entran si %B >= pctb_min:
no se vende un mercado que ya cayó (ahí el rebote saca los stops). Los largos no se tocan.

Base F008v4: F008v1 (5 días) que no entra contra una tendencia FUERTE de BTC.

Filtro: ADX 14 de Wilder de BTC en DIARIO (último día UTC cerrado antes de la entrada, armado con las 6 velas de 4 h
de `btc_h/l/c`). Con ADX >= umbral: «no_entrar» no entra; «solo_a_favor» entra solo del lado del DI dominante.

Base F008v1: igual que F008 pero aguanta 5 días.

F008 — Plata contra cabezas: la brecha entre el tamaño grande y la multitud de cuentas.

Binance publica dos cosas que miden el mismo posicionamiento con unidades distintas:

- `largos_top_posicion`: qué fracción del TAMAÑO de las posiciones de las cuentas más grandes está
  en largo. Una cuenta grande pesa lo que pesa su posición: es plata.
- `largos_cuentas`: qué fracción de TODAS las cuentas está en largo. Acá cada cuenta vale uno, así
  que la mide la multitud: es cabezas.

Cuando las dos se mueven juntas no hay información. Lo que importa es la BRECHA: el tamaño grande
rotando hacia un lado mientras la multitud de cuentas rota hacia el otro. Ese estado tiene una
consecuencia mecánica, no una opinión: el inventario que la multitud necesita para cerrar está en
manos del tamaño grande, y los dos lados no son igual de resistentes. La cuenta chica opera
apalancada contra un colateral que es casi todo la propia posición, así que su salida la decide el
margen y no su criterio: es flujo obligado y taker. La cuenta grande tiene balance para esperar y
sale a límite. Cuando el precio empuja contra la multitud, la multitud compra (o vende) a cualquier
precio y el tamaño grande es el único que tiene qué venderle.

Quién pierde: la cuenta chica que está del lado contrario al inventario y que no elige cuándo sale.

Por qué no se arbitra: es el dato de un solo exchange, ruidoso, reportado con retraso, y sin
normalizar no dice nada —cada moneda tiene su sesgo estructural de largos (hay monedas donde el
retail está 70% largo siempre), así que un umbral absoluto como el que mira todo el mundo es
inservible; acá cada cohorte se mide contra su PROPIA media y dispersión recientes. Y además hay que
aguantar días de posición mientras el posicionamiento se deshace.

No hay disparador de precio en esta hipótesis: ni ruptura, ni rango, ni volumen, ni barra grande. La
decisión es enteramente de posicionamiento y el precio solo escala el riesgo. Deliberadamente no uso
`largos_top_cuentas`: mezcla plata y cabezas y es justo el contraste que quiero medir limpio.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F008v5_cohortes_bollinger",
    "deriva_de": "F008v4_cohortes_adx",
    "cambio": "F008v4 + sin CORTOS cuando el %B de Bollinger (20, 2) diario de BTC está bajo pctb_min (0,0 / 0,1 / 0,2 / 0,3). Pedido del operador (1-dic: «sigamos con Bollinger»; «la estrategia pierde cuando el mercado se pone en rojo… cae después de una lateralización»). Medido antes en las entradas de F008v4 (pruebas/mediciones/medir_f008v4_aciertos_caidas_bollinger.py, solo ventana): cortos con %B < 0,2: −0,259 R · 83 (2024 −0,147, 2025 −0,613; 2023 +0,222); largos en esa zona +0,605. Elección con 2024–2025 (familias.json, elegir_desde). Base F008v4: F008v1 + filtro por FUERZA de tendencia de BTC: ADX 14 diario de BTC (último día cerrado). Con ADX >= umbral (25 o 30; la FICHA admite hasta 4 variantes y el tramo 20–25 ya rinde +0,195 en la ventana) no entra (no_entrar) o entra solo del lado del DI dominante (solo_a_favor). Pedido del operador (30-nov, «procederemos con ADX»). Medido antes en las entradas de F008v1 (pruebas/mediciones/medir_f008v1_adx.py, solo ventana): con ADX diario >= 25 rinden menos en 2023, 2024 y 2025 (−0,016 contra +0,587; +0,055 contra +0,124; −0,139 contra +0,105) y lo peor es ADX alto yendo contra el DI (−0,202, n 432). Base F008v1: Salida a 5 días: sin stop móvil (k_tr=0), se mantiene el stop inicial de 2 ATR y el cierre a las 30 "
              "barras de 4h. La medición del 30-nov (bitácora §46, solo entrenamiento) mostró que la señal rinde "
              "+0,54 % bruto a 24 h y +1,10 % a 5 días, y que el stop móvil de 1,5 ATR la cerraba en ~1 día. "
              "Alternativa en la segunda variante: stop móvil amplio de 3 ATR.",
    "mecanismo": "Binance publica el posicionamiento largo medido por TAMAÑO de las cuentas grandes y por "
                 "CANTIDAD de todas las cuentas. La brecha entre las dos (cada una contra su propia media "
                 "y dispersión recientes, porque cada moneda tiene su sesgo estructural de largos) dice "
                 "cuándo la plata está de un lado y las cabezas del otro. Consecuencia mecánica, no "
                 "opinión: la cuenta chica tiene como colateral su propia posición, así que su salida la "
                 "decide el margen y es taker obligada; la grande tiene balance, espera y sale a límite. "
                 "El inventario que la multitud necesita para cerrar está en manos del tamaño grande. "
                 "Vamos del lado de la plata. Pierde la cuenta chica que no elige cuándo sale. No se "
                 "arbitra porque es dato de un solo exchange, ruidoso y con retraso, inservible en nivel "
                 "absoluto (que es como lo mira todo el mundo) y hay que aguantar días. Sin disparador de "
                 "precio: el precio solo escala el riesgo.",
    "regla": "En 4h: estandarizar el largo por tamaño de las cuentas grandes y el largo por cantidad de "
             "todas las cuentas contra su media y desvío de w barras; cuando la brecha (grande menos "
             "multitud) cruza por primera vez su percentil q de 180 barras -> largo en la apertura "
             "siguiente, y cuando cruza su percentil 1-q -> corto; stop 2 ATR, SIN trailing (k_tr=0; la segunda "
             "variante prueba trailing de 3 ATR), vigencia 30 barras (5 días).",
    "prediccion": "E > +0,30% neto por operación en las 8 monedas en ambos tramos, con acierto 35-45% y "
                  "ganadoras al menos el doble de grandes que las perdedoras (el trailing cobra el "
                  "desarme completo del posicionamiento), y exceso sobre entradas al azar de igual "
                  "dirección y duración > +0,20% en al menos 6 de las 8 monedas: el mecanismo es de "
                  "estructura de cuentas, no de mercado. Los dos lados positivos.",
    "refuta_si": "El lado de la multitud es el que gana: entonces las cuentas grandes de Binance no son "
                 "plata informada ni dueñas del inventario y el mecanismo está dado vuelta (queda "
                 "refutado aunque el backtest invertido diera plata). También la mata que la brecha rinda "
                 "igual que el nivel de las cuentas grandes solo (sin restarle la multitud no habría "
                 "contraste de cohortes, sería seguir a un sentimiento cualquiera) o que el exceso sobre "
                 "el nulo sea <= 0 en más de 3 monedas.",
    "tf": "4h",
    "calentamiento": 600,
    "variantes": [{"q": 0.90, "w": 120, "k_tr": 0.0, "umbral": 25, "modo": "no_entrar", "pctb_min": p}
                  for p in (0.0, 0.1, 0.2, 0.3)],
}

VENTANA_PCT = 180       # 30 días de 4h: cuán extrema es la brecha para esta moneda
K_SL = 2.0              # el posicionamiento tarda días: el stop no puede ser de intradía
K_TRAIL = 1.5           # el desarme no tiene objetivo conocido; se acompaña y se protege
MAX_BARRAS = 30         # 5 días: si en una semana el posicionamiento no se deshizo, no había squeeze
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, q, w, k_tr=0.0, umbral=25, modo="no_entrar", pctb_min=-9.0):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, largos_*, funding (NaN donde no hay dato).

    Todo con barras <= i. Sin dato de las cohortes las comparaciones dan False y no hay señal."""
    c = df["c"]
    a = atr(df)
    plata, cabezas = df["largos_top_posicion"], df["largos_cuentas"]
    brecha = _tipificar(plata, w) - _tipificar(cabezas, w)
    alto = brecha.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(q).shift(1)
    bajo = brecha.rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(1 - q).shift(1)
    arriba, abajo = brecha >= alto, brecha <= bajo
    # solo el cruce: el evento es que la plata se separe de la multitud, no que siga separada
    largo = arriba & ~arriba.shift(1, fill_value=False)
    corto = abajo & ~abajo.shift(1, fill_value=False)
    adx, di = adx_btc_diario(df)
    fuerte = adx >= umbral                       # sin dato (NaN) da False: no filtra
    if modo == "no_entrar":
        largo, corto = largo & ~fuerte, corto & ~fuerte
    else:
        largo, corto = largo & (~fuerte | (di > 0)), corto & (~fuerte | (di < 0))
    pctb = pctb_btc_diario(df)
    corto = corto & ~(pctb < pctb_min)             # sin dato (NaN) da False: no filtra
    cv, av = c.to_numpy(float), a.to_numpy(float)
    out = [Senal(int(i), 1, sl=float(cv[i] - K_SL * av[i]), trail=(float(k_tr * av[i]) if k_tr > 0 else None),
                 max_barras=MAX_BARRAS, tag="F008v5")
           for i in np.flatnonzero(np.asarray(largo))]
    out += [Senal(int(i), -1, sl=float(cv[i] + K_SL * av[i]), trail=(float(k_tr * av[i]) if k_tr > 0 else None),
                  max_barras=MAX_BARRAS, tag="F008v5")
            for i in np.flatnonzero(np.asarray(corto))]
    return sorted(out, key=lambda s: s.i)


def _tipificar(s, w):
    """Cada cohorte contra su propia historia: el sesgo estructural de largos de la moneda se va."""
    m = s.rolling(w, min_periods=w // MIN_P).mean()
    d = s.rolling(w, min_periods=w // MIN_P).std()
    return ((s - m) / d).where(d > 0)


DIA = 86_400_000
BARRA = 4 * 3_600_000


def _adx_dmi(h, l, c, n=14):
    """ADX de Wilder y +DI/−DI (medias RMA, alpha 1/n). Recursivo: cada valor usa solo barras <= i."""
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    rma = lambda x: x.ewm(alpha=1 / n, adjust=False).mean()
    at = rma(tr)
    pdi, mdi = 100 * rma(pdm) / at, 100 * rma(mdm) / at
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return rma(dx.fillna(0)), pdi, mdi


def adx_btc_diario(df):
    """Para cada barra de 4 h i: ADX y signo del DI del último día UTC de BTC CERRADO antes de la apertura de i+1."""
    t = df["t"].to_numpy(np.int64)
    g = pd.DataFrame({"d": t // DIA, "h": df["btc_h"].to_numpy(float), "l": df["btc_l"].to_numpy(float),
                      "c": df["btc_c"].to_numpy(float)}).dropna()
    g = g.groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("c", "size"))
    g = g[g["n"] == 6]
    if len(g) < 30:
        return np.full(len(df), np.nan), np.zeros(len(df))
    a, p, m = _adx_dmi(g["h"], g["l"], g["c"])
    cierre = (g.index.to_numpy(np.int64) + 1) * DIA
    k = np.searchsorted(cierre, t + BARRA, side="right") - 1
    ok = k >= 0
    k = np.where(ok, k, 0)
    return np.where(ok, a.to_numpy()[k], np.nan), np.where(ok, np.sign(p.to_numpy()[k] - m.to_numpy()[k]), 0)


def _dias_btc(df):
    t = df["t"].to_numpy(np.int64)
    g = pd.DataFrame({"d": t // DIA, "h": df["btc_h"].to_numpy(float), "l": df["btc_l"].to_numpy(float),
                      "c": df["btc_c"].to_numpy(float)}).dropna()
    g = g.groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("c", "size"))
    return t, g[g["n"] == 6]


def pctb_btc_diario(df, n=20, k=2.0):
    """Para cada barra de 4 h i: %B de Bollinger (n, k) del último día UTC de BTC CERRADO antes de la apertura de i+1."""
    t, g = _dias_btc(df)
    if len(g) < n + 5:
        return np.full(len(df), np.nan)
    c = g["c"]
    mid, sd = c.rolling(n).mean(), c.rolling(n).std(ddof=0)
    pb = ((c - (mid - k * sd)) / (2 * k * sd)).to_numpy()
    cierre = (g.index.to_numpy(np.int64) + 1) * DIA
    j = np.searchsorted(cierre, t + BARRA, side="right") - 1
    return np.where(j >= 0, pb[np.clip(j, 0, None)], np.nan)
