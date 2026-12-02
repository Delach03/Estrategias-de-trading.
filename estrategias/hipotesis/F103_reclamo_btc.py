# -*- coding: utf-8 -*-
"""F103 — El reclamo de F004, pero solo cuando BTC mismo también rompió su mínimo (4h, COMPRAS).

Viene del diagnóstico de ENTRENAMIENTO de F004_reclamo, no de un ajuste de parámetros. Con BTC en
ALCISTA a 90 días, en las 8 monedas, el reclamo del nivel roto precedido por una ruptura del mínimo de
BTC en los 2 días previos dio n≈62–80 y E entre +1,1% y +1,8% (tolerancias de flujo 0,03–0,05), contra
≈0–0,3% cuando BTC no había roto nada. En 33 monedas la misma partición dio n=135 E=+4,67% con ruptura de
BTC contra n=133 E=+1,11% sin ella (tolerancia 0). La señal de la moneda es la de F004; lo único nuevo es
una condición de MERCADO, conocida en la barra de la señal: que BTC haya perdido su propio mínimo de 30
barras (5 días) dentro de las últimas w barras, la actual incluida.

Y la tolerancia del filtro de flujo, que en F004 era la constante 0, pasa a parámetro: el diagnóstico
mostró que la pendiente del flujo importa cuando hay ruptura de BTC, y una variante por tolerancia deja
medirla en vez de suponerla.

Declaración de múltiples miradas: antes de escribirla se miraron en entrenamiento unas 75 celdas (54 del
mapa de parámetros de F004/F053 y ~20 del diagnóstico de amplitud y régimen), que no están en el registro
del banco: el DSR real es más exigente que el que el banco calcule.
"""
import numpy as np
import pandas as pd
from estrategias.catalogo import atr
from estrategias.motor import Senal

FICHA = {
    "nombre": "F103_reclamo_btc",
    "seccion": "COMPRAS",
    "deriva_de": "F004_reclamo",
    "mecanismo": (
        "En tendencia alcista de BTC, cuando BTC mismo rompe su mínimo de 5 días hay una cascada de "
        "liquidaciones de largos apalancados en todo el mercado, y esa venta forzada es común a todas las "
        "monedas. Quien recompra la moneda cuando su propio nivel roto se recupera compra después de que "
        "el vendedor forzado se agotó: el flujo taker del flush no se aceleró respecto de su base y el "
        "precio volvió dentro del rango, o sea el pasivo tenía inventario suficiente para frenarlo. Un "
        "flush AISLADO de una moneda no trae esa venta forzada común: puede ser una noticia propia, y "
        "recomprarlo es apostar contra información. Viene del diagnóstico de entrenamiento de F004: en las "
        "8 monedas, con BTC ALCISTA, el reclamo con ruptura de BTC en los 2 días previos dio n≈62–80 y E "
        "entre +1,1% y +1,8% (tolerancias 0,03–0,05), contra ≈0–0,3% sin ruptura de BTC; en 33 monedas, "
        "n=135 E=+4,67% contra n=133 E=+1,11% (tolerancia 0). No se arbitra porque exige comprar contra "
        "la fuerza en el peor momento, aceptar inventario y renunciar a la mejor entrada en precio para "
        "comprar certeza. Antes de escribirla se miraron en entrenamiento unas 75 celdas (54 del mapa de "
        "parámetros de F004/F053 y ~20 del diagnóstico de amplitud y régimen), que no están en el "
        "registro del banco: el DSR real es más exigente que el que el banco calcule."),
    "regla": (
        "En 4h, con BTC en ALCISTA a 90 días (lo filtra el banco): cierre por debajo del mínimo de n "
        "barras con el flujo taker neto de m barras no más vendedor que la mediana de 180 barras de la "
        "propia moneda menos una tolerancia tol (absorción) y rango previo de al menos 3 ATR, y con BTC "
        "habiendo cerrado por debajo de su propio mínimo de 30 barras en alguna de las últimas w barras; "
        "si en las q barras siguientes el cierre vuelve por encima del mínimo roto, y esa barra de "
        "recuperación sigue dentro de la ventana de w barras con ruptura de BTC → largo en la apertura "
        "siguiente, stop 0,5·ATR por debajo del mínimo del flush, objetivo el medio del rango previo "
        "(con al menos 1 ATR de recorrido), vigencia 18 barras."),
    "prediccion": (
        "En entrenamiento ALCISTA, sumando las 8 monedas, n entre 60 y 85; E > +1,0% neto por operación; "
        "PF ≥ 1,5. El resultado se concentra en 2021 y en 2023 queda cerca de cero. La variante con "
        "tolerancia 0,03 rinde más por operación que la de 0,05 (la pendiente del flujo: más estricto "
        "rinde más)."),
    "refuta_si": (
        "No le gana a comprar al azar dentro del régimen alcista (el azar del banco para un especialista "
        "cae en barras ALCISTAS, donde comprar cualquier cosa ya gana); o la pendiente del flujo se "
        "invierte entre variantes (0,05 rinde más que 0,03); o la ganancia viene de una o dos monedas."),
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"n": 30, "m": 6, "q": 4, "tol": 0.04, "w": 12},
                  {"n": 30, "m": 6, "q": 4, "tol": 0.03, "w": 12},
                  {"n": 30, "m": 6, "q": 4, "tol": 0.05, "w": 12},
                  {"n": 30, "m": 6, "q": 4, "tol": 0.04, "w": 6}],
}

BASE_BARRAS = 180       # 30 días de 4h: nivel de agresión taker de la propia moneda
RANGO_MIN = 3.0         # el rango roto vale la pena: medio rango >> costo de ida y vuelta
RECORRIDO_MIN = 1.0     # al objetivo le queda >= 1·ATR desde la entrada
K_STOP = 0.5            # por debajo del mínimo del flush; si lo perfora no estaba absorbido
MAX_BARRAS = 18         # 3 días
NB_BTC = 30             # el mínimo de BTC que cuenta: 5 días de 4h


def _flujo_taker(df, m):
    """Agresión neta del empujón de m barras, en [-1, 1]: (taker comprador − vendedor) / volumen."""
    vol = df["vol"]
    total = vol.rolling(m).sum()
    return ((2 * df["tbuy"] - vol).rolling(m).sum() / total).where(total > 0)


def _btc_rompio(df, w):
    """True si BTC cerró bajo su mínimo previo de NB_BTC barras en alguna de las últimas w (la actual incluida)."""
    previo = df["btc_l"].rolling(NB_BTC).min().shift(1)
    roto = (df["btc_c"] < previo).astype(float)
    return roto.rolling(w).max() > 0


def senales(df, n, m, q, tol, w):
    """df: t (ms), o, h, l, c, vol, tbuy y las columnas btc_* de la misma barra. Todo con barras <= i."""
    c = df["c"]
    a = atr(df)
    techo = df["h"].rolling(n).max().shift(1)
    piso = df["l"].rolling(n).min().shift(1)
    flujo = _flujo_taker(df, m)
    umbral = flujo.rolling(BASE_BARRAS).median().shift(1) - tol
    amplio = (techo - piso) >= RANGO_MIN * a
    flush = (c < piso) & (flujo >= umbral) & amplio
    # el nivel roto y el medio del rango previo quedan vigentes q barras después del flush
    nivel = piso.where(flush).ffill(limit=q)
    meta = ((techo + piso) / 2).where(flush).ffill(limit=q)
    primera = (c > nivel) & ~(c.shift(1) > nivel.shift(1))
    suelo = df["l"].rolling(q + 1).min()
    entra = primera & _btc_rompio(df, w) & ((meta - c) >= RECORRIDO_MIN * a)
    stop = (suelo - K_STOP * a).to_numpy(float)
    objetivo = meta.to_numpy(float)
    return [Senal(int(i), 1, sl=float(stop[i]), tp=float(objetivo[i]), max_barras=MAX_BARRAS, tag="F103")
            for i in np.flatnonzero(entra.to_numpy())]
