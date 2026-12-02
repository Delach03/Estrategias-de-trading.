"""F040 — De noche el precio se corre sin que nadie compre: hay que mirar quién cruzó el spread.

Rama de F039_turno_mesa. Entrenamiento 2020-23 de la madre: n=763, E=+0,952%, PF=1,35, acierto 51%,
SR/op +0,115, DSR 0,66, p_nulo 0,00, 6/8 monedas sobre el nulo; falla solo C3 (Deflated Sharpe).
Lados simétricos (largo +0,697%, corto +1,164%) y positiva en los tres regímenes.

QUÉ CAMBIA Y POR QUÉ

La madre identifica a la cohorte atrapada con el PRECIO de la ventana fina: log(c/o) acumulado en
las barras de madrugada y del fin de semana. El mecanismo, en cambio, habla de otra cosa: de alguien
que "corrió el libro" y quedó cargado. Precio y carga no son lo mismo cuando el libro está fino, y
es justamente de noche cuando más se separan:

- El precio puede moverse de noche SIN que nadie se cargue de nada: un libro a una fracción de su
  profundidad deriva con órdenes chicas, con el retiro de los creadores de mercado o con el hueco
  entre barras. Esa noche la madre la cuenta como cohorte apalancada, y no hay cohorte: no hay nadie
  a quien apretar cuando vuelven las mesas, y la operación paga 0,12% por nada.
- Y al revés: una noche de precio casi plano puede esconder agresión fuerte de un lado absorbida por
  el otro. Ahí la cohorte EXISTE —pagó el spread, se cargó— y la madre no la ve porque mira el neto
  del precio, que quedó en cero.

`tbuy` responde la pregunta que el mecanismo siempre hizo: quién cruzó el spread. (tbuy − tsell) es
el volumen neto AGRESIVO de la barra, el que se ejecutó a mercado, el único que deja a alguien con
una posición nueva que no eligió el precio. Esta rama reemplaza la medición de la ventana fina: la
dirección de la cohorte nocturna ya no es el signo del precio de esa ventana sino el signo del flujo
taker neto acumulado en ella.

No es un filtro encima de la madre: es otro dato midiendo la misma cohorte, y por eso QUITA señales
(noches de deriva sin agresión) y AGREGA señales (noches de agresión absorbida con precio plano). Un
filtro solo puede quitar. Esa es la diferencia con F038, que le pedía al `oi` confirmar la noche de
la madre sin cambiar quién define la noche.

Dos detalles de medición, los dos exigidos por el mismo principio y no por calibración:

1. El flujo neto se divide por el volumen NORMAL de la moneda (media móvil de 30 días), no por el
   volumen de la barra. Dividir por el volumen de la barra da un cociente en [-1, 1] que pierde el
   tamaño: una noche muerta con desequilibrio extremo contaría igual que una noche cargada. Lo que
   importa es cuánto se compró agresivamente MEDIDO EN BARRAS NORMALES de esa moneda.
2. Cada moneda tiene su sesgo taker estructural (en un perpetuo con funding positivo crónico el
   agresor comprador domina en promedio), así que el flujo se mide como exceso sobre su propia
   mediana móvil. Es el mismo criterio que la madre usa para el precio con ATR: niveles relativos a
   la propia historia de la moneda, nunca umbrales absolutos.

Ventaja de muestra, no menor: `tbuy` existe desde 2020-01 en las 8 monedas. F038 tuvo que medir su
cohorte con `oi`, que arranca en 2021-12 para siete de las ocho, y se quedó con ~2 años de
entrenamiento y n=246. Esta rama se juzga con los 4 años completos y con el mismo n que la madre.

Quién pierde, dicho con esta medición: el que de madrugada —o un sábado, que es madrugada todo el
día— cruzó el spread en contra de la deriva que las mesas venían imprimiendo en sus propias horas.
Pagó el spread para entrar, quedó con posición nueva y en pérdida latente, y el día hábil siguiente
tiene que enfrentar al flujo lento que no se movió. No se arbitra porque exige atribuir el flujo
agresivo por hora del día y por calendario, moneda por moneda, y el caso más informativo es el día
de retorno total ≈ 0, donde la pantalla no muestra nada.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F040_turno_agresor",
    "deriva_de": "F039_turno_mesa",
    "mecanismo": "F039 identifica a la cohorte nocturna con el PRECIO de la ventana fina, pero su "
                 "mecanismo habla de alguien que corrió el libro y quedó cargado, y con el libro a una "
                 "fracción de su profundidad precio y carga se separan: una noche puede mover el precio "
                 "por pura deriva, con órdenes chicas y creadores de mercado retirados, sin que nadie se "
                 "cargue de nada (la madre cuenta una cohorte que no existe y paga 0,12% por nada), y una "
                 "noche de precio plano puede esconder agresión fuerte de un lado absorbida por el otro "
                 "(la cohorte existe, pagó el spread, y la madre no la ve). `tbuy` contesta la pregunta "
                 "que el mecanismo siempre hizo: quién CRUZÓ EL SPREAD. (tbuy − tsell) es el volumen neto "
                 "ejecutado a mercado, el único que deja a alguien con una posición nueva que no eligió el "
                 "precio. Esta rama reemplaza la medición de la ventana fina: la dirección de la cohorte "
                 "nocturna pasa a ser el signo del flujo taker neto acumulado en esa ventana, medido en "
                 "barras de volumen NORMAL de la moneda (no como cociente dentro de la barra, que pierde "
                 "el tamaño) y como exceso sobre su propia mediana móvil (cada perpetuo tiene su sesgo "
                 "taker estructural). Por eso no es un filtro: quita noches de deriva sin agresión y "
                 "AGREGA noches de agresión absorbida; un filtro solo puede quitar. Distinto de F038, que "
                 "le pedía al `oi` confirmar la noche de la madre sin cambiar quién define la noche, y con "
                 "una ventaja de muestra: `tbuy` existe desde 2020-01 en las 8 monedas, el `oi` desde "
                 "2021-12 en siete. Pierde el que de madrugada, o un sábado entero, cruzó el spread en "
                 "contra de la deriva que las mesas imprimían en sus horas y sus días.",
    "regla": "En 4h: deriva de MESA = retorno intrabarra log(c/o) acumulado de los últimos n días en las "
             "barras que abren h0 y h0+4 UTC de lunes a viernes. Flujo del AGRESOR = (2·tbuy − vol) "
             "dividido por el volumen medio de 30 días, menos su propia mediana de 30 días, acumulado "
             "sobre las mismas n días en la ventana fina (barras que abren 00:00 y 04:00 de días hábiles "
             "más todas las barras de sábado y domingo). En la barra que abre 20:00 UTC, si los dos "
             "acumulados tienen signo OPUESTO, cada uno es material frente al ruido de sus propias barras "
             "contadas (precio contra u·ATR/c·√barras_mesa, flujo contra u·desvío·√barras_finas) y el día "
             "siguiente es hábil, entrar en la apertura de las 00:00 en el sentido de la MESA; stop y "
             "trailing de 4 ATR, vigencia 30 barras (5 días), como la madre.",
    "prediccion": "E > +1,3% neto por operación sumando las 8 monedas en LOS DOS tramos, contra +0,952% "
                  "de la madre: se cambian noches sin cohorte por noches con cohorte verificada. n entre "
                  "500 y 900 (se pierden noches de deriva y se ganan noches de agresión absorbida, con "
                  "los 4 años completos de `tbuy`). Exceso sobre entradas al azar de igual dirección y "
                  "duración > +1,3% con p < 0,05 y en al menos 6 de las 8 monedas; SR/op >= 0,20. Los dos "
                  "lados positivos y de tamaño parecido: la asimetría entre poblaciones no tiene signo "
                  "propio.",
    "refuta_si": "La mata que E no supere a la madre: ahí el flujo taker neto de la ventana fina no "
                 "identifica mejor a la cohorte que el precio de esa misma ventana, y lo que paga en F039 "
                 "no es una población cargada sino una regularidad del reloj y el calendario. La mata que "
                 "las señales NUEVAS (precio nocturno plano con agresión fuerte de un lado) sean las "
                 "peores: ese es el caso donde las dos mediciones más se separan y donde esta rama apuesta "
                 "todo. La mata que el exceso sobre el nulo sea <= 0. Y la mata que convenga ir A FAVOR "
                 "del agresor nocturno, que diría que el que cruza el spread de madrugada está informado "
                 "y el flujo lento llega tarde.",
    "tf": "4h",
    "calentamiento": 500,
    "variantes": [{"n": 10, "u": 0.6, "h0": 12},
                  {"n": 20, "u": 0.6, "h0": 12},
                  {"n": 10, "u": 1.0, "h0": 12},
                  {"n": 10, "u": 0.6, "h0": 8}],
}

BARRAS_DIA = 6          # 24 h / 4 h
H_FINA = (0, 4)         # abren 00:00 y 04:00 UTC: sin TradFi en la mesa ningún día
H_DECIDE = 20           # la barra que abre 20:00 cierra 00:00: el último cierre del día UTC
SIN_MESA = (5, 6)       # sábado y domingo: no hay una sola hora con mesa abierta
VISPERA = (4, 5)        # decidir el viernes o el sábado a las 20:00 = entrar sin sesión por delante
V_BASE = 180            # 30 días: el volumen normal de la moneda, su sesgo taker y su dispersión
K = 4.0                 # stop y trailing: 5 días de tenencia necesitan aire (igual que la madre)
MAX_BARRAS = 30         # 5 días: lo que tarda el flujo lento en imponerse (igual que la madre)


def senales(df, n, u, h0):
    """df: t (ms, apertura de la barra), o, h, l, c, vol, tbuy y derivados. Todo con barras <= i."""
    o, c = df["o"], df["c"]
    a = atr(df)
    r = np.log(c / o)                                   # retorno producido DENTRO de la barra
    ts = pd.to_datetime(df["t"], unit="ms", utc=True)
    hora, dia = ts.dt.hour, ts.dt.dayofweek              # 0 = lunes ... 6 = domingo
    w = BARRAS_DIA * n                                  # la ventana de n días, en barras

    habil = ~dia.isin(SIN_MESA)
    mesa = hora.isin((h0, h0 + 4)) & habil              # el capital que fija la referencia, operando
    fina = hora.isin(H_FINA) | ~habil                   # madrugadas + el fin de semana entero

    # dirección: la deriva que imprimieron las mesas en sus propias horas y días (igual que la madre)
    r_mesa = r.where(mesa, 0.0).rolling(w).sum()
    barras_mesa = mesa.astype(float).rolling(w).sum()
    material = r_mesa.abs() >= u * (a / c) * np.sqrt(barras_mesa)

    # la cohorte: volumen neto AGRESIVO (el que cruzó el spread y quedó con posición nueva), medido
    # en barras de volumen normal de ESTA moneda para no perder el tamaño del flujo
    vol_normal = df["vol"].rolling(V_BASE, min_periods=V_BASE // 2).mean()
    flujo = (2.0 * df["tbuy"] - df["vol"]) / vol_normal.where(vol_normal > 0)
    # todo perpetuo tiene su sesgo taker estructural: lo que informa es el exceso sobre su mediana
    base = flujo.rolling(V_BASE, min_periods=V_BASE // 2).median()
    sd = flujo.rolling(V_BASE, min_periods=V_BASE // 2).std()
    # una barra sin dato de agresión no aporta ni a favor ni en contra; mientras `sd` sea NaN (arranque)
    # el test de materialidad da False y no hay señal: no se inventa una cohorte sin medirla
    exceso = (flujo - base).fillna(0.0)
    g = exceso.where(fina, 0.0).rolling(w).sum()
    barras_fina = fina.astype(float).rolling(w).sum()
    g_material = g.abs() >= u * sd * np.sqrt(barras_fina)

    disienten = np.sign(r_mesa) * np.sign(g) < 0        # las mesas y el agresor nocturno se contradicen
    hay_relevo = ~dia.isin(VISPERA)                     # mañana hay sesión que enfrentar

    # si faltan barras, la ventana no empieza en la barra de las 00:00 y no hay señal: los huecos no
    # inventan una atribución incompleta
    alineada = hora.shift(w - 1) == 0
    cond = ((hora == H_DECIDE) & alineada & hay_relevo
            & disienten & material & g_material)

    cv, av, mv = c.to_numpy(float), a.to_numpy(float), r_mesa.to_numpy(float)
    out = []
    for i in np.flatnonzero(cond.to_numpy()):
        i = int(i)
        d = 1 if mv[i] > 0 else -1                      # a favor de la deriva de la mesa abierta
        out.append(Senal(i, d, sl=float(cv[i] - d * K * av[i]), trail=float(K * av[i]),
                         max_barras=MAX_BARRAS, tag="F040"))
    return out
