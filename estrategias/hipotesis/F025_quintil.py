from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F025_quintil",
    "mecanismo": (
        "Version mas fiel de la unica estrategia que la fuente desarrolla con reglas (CAP 12): "
        "momentum cross-seccional, formacion 6 meses, largo el quintil superior y corto el "
        "inferior, tenencia 1 mes, rotacion mensual. La fuente no da mecanismo ('the trend to "
        "continue' es supuesto, no resultado). El mecanismo que lo sostendria aca: el tramo de "
        "6 meses lo empuja flujo que se trabaja por semanas (asignacion, acumulacion, mandatos) "
        "y ese flujo no reacciona a un mes de ruido; por eso la literatura de acciones mide el "
        "momentum SALTANDO el ultimo mes (Jegadeesh y Titman 1993), para quedarse con la parte "
        "lenta y tirar la reversion de corto plazo. Quien pierde del otro lado es el que vende "
        "contra una acumulacion que todavia no termino. No se arbitra porque requiere tomar "
        "riesgo de precio durante un mes: no hay replicacion. Lo nuevo frente a lo ya muerto "
        "aca: el laboratorio midio momentum ENTRE monedas a 7 y 28 dias sin salto; 182 dias con "
        "salto de 21 es otra ventana y otro flujo. Como senales() ve UNA moneda, el ranking "
        "cross-seccional se traduce a percentil contra la propia historia reciente de la moneda "
        "(la traduccion que el laboratorio autoriza), no a umbrales absolutos."
    ),
    "regla": (
        "En D1, el primer dia de cada mes calendario: retorno log acumulado de los 182 dias que "
        "terminan 21 dias atras; si ese retorno esta en el quintil ALTO de sus propias lecturas "
        "del ultimo ano, largo; si esta en el quintil BAJO, corto; tenencia fija 21 barras, stop "
        "ancho de 6 ATR (la fuente no pone stop) y sin objetivo."
    ),
    "prediccion": (
        "E > +0,5% por operacion sumando las 8 monedas y, lo que de verdad decide, exceso sobre "
        "entradas al azar de igual direccion y duracion > +0,3% por operacion con p < 0,05. Si E "
        "sale positiva pero el exceso no, el momentum de 6 meses es beta y no senal."
    ),
    "refuta_si": (
        "El exceso sobre el nulo no se distingue de cero (p >= 0,05), igual que paso con el "
        "momentum de 7 y 28 dias (p 0,12-0,24). Tambien la mata que el resultado viva de 2020-21 "
        "y 2024 (regimen, no flujo) o que el salto de 21 dias no agregue nada contra la variante "
        "sin salto: ahi la ventana de 6 meses no separa flujo lento de ruido rapido."
    ),
    "tf": "1d",
    "calentamiento": 750,
    "variantes": [
        {"form": 182, "salto": 21, "vent": 365, "q": 0.20},
        {"form": 182, "salto": 21, "vent": 365, "q": 0.30},
        {"form": 126, "salto": 21, "vent": 365, "q": 0.20},
        {"form": 182, "salto": 0, "vent": 365, "q": 0.20},
    ],
    "fuente": "_fuentes/Trading Quant.txt",
}

ATR_STOP = 6.0
TENENCIA = 21


def _pct_movil(v, vent):
    """Percentil de v[i] dentro de las vent barras ANTERIORES (nunca mira i ni mas alla)."""
    out = np.full(v.size, np.nan)
    for i in range(vent, v.size):
        x = v[i]
        if not np.isfinite(x):
            continue
        w = v[i - vent:i]
        if not np.isfinite(w).all():
            continue
        out[i] = np.mean(w < x)
    return out


def senales(df, form, salto, vent, q):
    c = df["c"]
    lc = pd.Series(np.log(c.to_numpy(dtype=float)), index=c.index)
    # retorno de formacion saltando el ultimo mes: queda solo la parte lenta del tramo
    r = (lc.shift(salto) - lc.shift(salto + form)).to_numpy()
    pct = _pct_movil(r, vent)

    ts = pd.to_datetime(df["t"], unit="ms")
    mes = (ts.dt.year * 12 + ts.dt.month).to_numpy()
    rota = np.concatenate(([False], mes[1:] != mes[:-1]))

    cv, av = c.to_numpy(dtype=float), atr(df).to_numpy(dtype=float)
    out = []
    for i in np.flatnonzero(rota):
        p, a = pct[i], av[i]
        if not np.isfinite(p) or not np.isfinite(a) or a <= 0:
            continue
        if p >= 1.0 - q:
            d = 1
        elif p <= q:
            d = -1
        else:
            continue
        out.append(Senal(int(i), d, sl=float(cv[i] - d * ATR_STOP * a),
                         max_barras=TENENCIA, tag="F025"))
    return out
