from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F026_acarreo",
    "mecanismo": (
        "La fuente cierra con la leccion 9 (CAP 17-18), que la ficha no alcanzo a leer: el precio "
        "de un futuro sale de un argumento de NO ARBITRAJE por replicacion, F = S*e^((r+s-c)T), y "
        "la prima tiene que converger al spot en el vencimiento. La replicacion que la fuente "
        "describe es asimetrica y ella misma lo dice: para el lado barato alcanza con comprar el "
        "activo y guardarlo (costo de almacenaje s), pero para el otro lado hay que 'borrow stock "
        "from somewhere else and immediately sell it'. Ese prestamo es la pata que falta. En un "
        "perpetuo el acarreo es el funding y no hay vencimiento, asi que la convergencia no la "
        "fuerza una fecha: la fuerza el pago cada 8 h. Consecuencia: el funding POSITIVO lo cierra "
        "capital neutro (comprar spot y vender el perpetuo solo necesita efectivo), mientras que "
        "el funding NEGATIVO no se puede arbitrar, porque la pata inversa exige prestarse la "
        "moneda y ese prestamo es caro, limitado y se seca justo cuando todos quieren estar "
        "cortos. Quien pierde del otro lado es el que necesita la cobertura YA (minero, mesa, "
        "tenedor que no puede vender su spot) y paga por estar corto en vez de esperar un "
        "prestamo; el largo cobra por prestar ese servicio. No se arbitra porque el canal de "
        "arbitraje esta cerrado del lado del prestamo, no porque nadie lo haya visto. Distinto de "
        "F007 (nivel alto de funding + oi intacto, mayormente corto) y de F010 (acarreo pagado "
        "contra resultado del precio): aca el mecanismo es la asimetria del arbitraje y por eso "
        "la hipotesis es de UN solo lado, largo, por construccion y no por ajuste."
    ),
    "regla": (
        "En H4, estar LARGO cuando el funding de la moneda esta en su propio decil bajo de los "
        "ultimos 90 dias Y es negativo en nivel Y el promedio del ultimo dia tambien es negativo "
        "(estado, no una impresion aislada); salida por tiempo a los 5 dias, stop 2,5 ATR, sin "
        "objetivo: el retorno esperado es el acarreo cobrado mas la convergencia."
    ),
    "prediccion": (
        "E > +0,4% por operacion neta en las 8 monedas. El acarreo solo ya aporta: 15 "
        "liquidaciones en 5 dias a la tasa del decil bajo valen del orden de 0,2% a 0,7%, contra "
        "0,12% de costo de ida y vuelta; el resto tiene que venir de la convergencia del precio. "
        "Aciertos esperados > 50% con ganancia media parecida a la perdida media (no es una "
        "estrategia de cola)."
    ),
    "refuta_si": (
        "La mata que E sea <= 0 con el funding ya cobrado dentro del resultado: eso significa que "
        "el precio se mueve en contra exactamente lo que paga el acarreo, que es lo que diria un "
        "mercado sin la asimetria (el backwardation seria informacion, no prima por un prestamo "
        "que no existe). Tambien la mata que el exceso sobre entradas al azar largas de igual "
        "duracion no se distinga de cero: ahi el resultado es rebote de mercado, no acarreo."
    ),
    "tf": "4h",
    "calentamiento": 700,
    "variantes": [
        {"vent": 540, "q": 0.10, "dias": 5},
        {"vent": 540, "q": 0.10, "dias": 3},
        {"vent": 540, "q": 0.15, "dias": 5},
        {"vent": 360, "q": 0.10, "dias": 5},
    ],
    "fuente": "_fuentes/Trading Quant.txt",
}

BARRAS_DIA = 6       # H4
PERSISTENCIA = 6     # 1 dia = 3 liquidaciones de funding
ATR_STOP = 2.5


def _pct_movil(v, vent):
    """Percentil del funding de la barra i dentro de las vent barras ANTERIORES.

    Tolera huecos (hay NaN antes de 2020-09 en BTC y de 2021-12 en las otras 7, y en los
    huecos del archivo): exige que la ventana tenga al menos 60% de dato para opinar.
    """
    minimo = int(0.6 * vent)
    out = np.full(v.size, np.nan)
    for i in range(vent, v.size):
        x = v[i]
        if not np.isfinite(x):
            continue
        w = v[i - vent:i]
        w = w[np.isfinite(w)]
        if w.size < minimo:
            continue
        out[i] = np.mean(w < x)
    return out


def senales(df, vent, q, dias):
    f = df["funding"]
    fv = f.to_numpy(dtype=float)
    pct = _pct_movil(fv, vent)
    medio = f.rolling(PERSISTENCIA, min_periods=PERSISTENCIA).mean().to_numpy(dtype=float)

    # las comparaciones con NaN dan False: sin dato de funding no hay senal
    cond = (pct <= q) & (fv < 0.0) & (medio < 0.0)

    c, a = df["c"].to_numpy(dtype=float), atr(df).to_numpy(dtype=float)
    out = []
    for i in np.flatnonzero(cond):
        if not np.isfinite(a[i]) or a[i] <= 0:
            continue
        out.append(Senal(int(i), 1, sl=float(c[i] - ATR_STOP * a[i]),
                         max_barras=dias * BARRAS_DIA, tag="F026"))
    return out
