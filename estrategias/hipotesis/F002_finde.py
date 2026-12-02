"""F002 — Lo que se mueve con el libro vacío se desarma cuando vuelve la liquidez.

Entre el viernes a la noche UTC y la apertura del lunes no están los que fijan el precio de
referencia: CME cierra, las mesas institucionales y los que cubren base/opciones no reponen
inventario, y los creadores de mercado bajan tamaño. La profundidad del libro de un perpetuo el
domingo es una fracción de la del miércoles. Con esa profundidad, el mismo flujo mueve mucho más
precio: el desplazamiento del fin de semana es liquidez, no información, y se deshace cuando el
lunes vuelve el capital que lo habría absorbido.

Quién pierde: el que TUVO que operar en la ventana fina (liquidaciones de fin de semana, retail que
persigue) y el creador de mercado que se corrió en lugar de absorber. No se arbitra porque tomar el
otro lado durante el fin de semana obliga a cargar riesgo sin poder cubrirlo — por eso el precio
paga por hacerlo. Esta hipótesis no cobra esa prima aguantando la ventana fina: entra DESPUÉS, el
lunes, apostando a la restitución.

No es la reversión a 1 día entre monedas (ya medida: existe pero los costos se la comen): acá la
condición es el calendario de liquidez y el filtro de volumen bajo, y el horizonte son 2 días.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F002_finde",
    "mecanismo": "El fin de semana desaparece la profundidad del libro (CME cerrado, mesas e "
                 "institucionales sin reponer inventario, creadores de mercado con menos tamaño). El "
                 "mismo flujo desplaza más precio, así que el movimiento del fin de semana es liquidez y "
                 "no información, y se revierte cuando el lunes vuelve el capital que lo habría "
                 "absorbido. Pierde quien tuvo que operar en la ventana fina; no se arbitra porque tomar "
                 "el otro lado el domingo obliga a cargar riesgo sin cobertura.",
    "regla": "En 4h: en la barra que cierra el lunes 00:00 UTC, si el movimiento desde el cierre del "
             "viernes 20:00 UTC (13 barras) supera u·ATR_viernes·√13 Y el volumen de esas 13 barras "
             "quedó por debajo de q·(volumen normal de 52 h de la moneda), entrar en contra en la "
             "apertura del lunes; stop ksl·ATR, objetivo la mitad del movimiento del fin de semana, "
             "vigencia 12 barras (hasta el miércoles 00:00).",
    "prediccion": "E > +0,25% neto por operación en las 8 monedas en ambos tramos (el movimiento típico "
                  "de 52 h es 2–4%, así que recuperar la mitad del exceso deja margen sobre el 0,12%), "
                  "y exceso sobre el nulo de igual dirección y duración > +0,20%.",
    "refuta_si": "El exceso sobre entradas al azar de igual duración es ≤ 0: querría decir que es "
                 "reversión de 2 días genérica y no el calendario de liquidez. También la mata que el "
                 "filtro de volumen bajo no cambie nada (si los findes de volumen ALTO revierten igual, "
                 "el mecanismo no es el libro vacío) o que la ventaja viva solo en 2020–2021, cuando el "
                 "libro de fin de semana era mucho más fino que hoy.",
    "tf": "4h",
    "calentamiento": 500,
    "variantes": [{"u": 0.8, "q": 1.0, "ksl": 2.5},
                  {"u": 1.2, "q": 1.0, "ksl": 2.5},
                  {"u": 0.8, "q": 0.8, "ksl": 2.5},
                  {"u": 0.5, "q": 1.0, "ksl": 3.0}],
}

BARRAS_FINDE = 13          # viernes 20:00 UTC -> lunes 00:00 UTC = 52 h = 13 barras de 4h
VENTANA_NORMAL = 273       # 21 ventanas de 52 h ~ 45 días: el volumen "normal" de 52 h
MAX_BARRAS = 12            # 2 días: la restitución de liquidez es el lunes y el martes
FRAC_TP = 0.5              # objetivo: deshacer la mitad del desplazamiento del fin de semana


def senales(df, u, q, ksl):
    """df: t (ms), o, h, l, c, vol, tbuy (volumen comprador taker). Todo con barras <= i."""
    c, vol = df["c"], df["vol"]
    a = atr(df)
    fecha = pd.to_datetime(df["t"], unit="ms", utc=True)
    dia, hora = fecha.dt.weekday, fecha.dt.hour
    # la barra que abre domingo 20:00 cierra lunes 00:00; 13 atrás tiene que ser viernes 16:00 (cierre
    # 20:00). Si faltan barras el calce de fecha falla y no hay señal: así los huecos no inventan nada.
    cierra_lunes = (dia == 6) & (hora == 20) & (dia.shift(BARRAS_FINDE) == 4) & (hora.shift(BARRAS_FINDE) == 16)
    tramo = c - c.shift(BARRAS_FINDE)                     # desplazamiento del fin de semana, en precio
    sigma = a.shift(BARRAS_FINDE) * np.sqrt(BARRAS_FINDE)  # lo normal para 52 h, medido el viernes
    v52 = vol.rolling(BARRAS_FINDE).sum()
    fino = v52 <= q * v52.rolling(VENTANA_NORMAL).median()
    grande = tramo.abs() > u * sigma
    cond = cierra_lunes & fino & grande
    cv, av, tv = c.to_numpy(float), a.to_numpy(float), tramo.to_numpy(float)
    out = []
    for i in np.flatnonzero(cond.to_numpy()):
        i = int(i)
        d = -1 if tv[i] > 0 else 1                         # en contra del fin de semana
        out.append(Senal(i, d, sl=float(cv[i] - d * ksl * av[i]), tp=float(cv[i] - FRAC_TP * tv[i]),
                         max_barras=MAX_BARRAS, tag="F002"))
    return out
