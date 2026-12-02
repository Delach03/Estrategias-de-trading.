"""F037 — La cohorte que tiene que enfrentar la mesa es la de ANOCHE, y la mesa cierra a las 20:00.

Rama de F034_turno. Entrenamiento 2020-23 de la madre: n=794, E=+1,085%, PF=1,38, acierto 50%,
SR/op +0,118, DSR 0,73, p_nulo 0,00, 7/8 monedas sobre el nulo; falla solo C3. Reparto de salidas:
SL n=2 E=-9,576%, TIEMPO n=380 E=+4,244%, TRAIL n=412 E=-1,776%. Lados simétricos (largo +0,961%,
corto +1,194%) y positiva en los tres regímenes.

QUÉ CAMBIA Y POR QUÉ

Dos cosas, y las dos salen de la misma frase del mecanismo de la madre: "el apalancado que empujó en
la ventana fina tiene que enfrentar LA PRÓXIMA SESIÓN de TradFi con el flujo lento apretando para el
otro lado". Si eso es el mecanismo, entonces el objeto económico es un RELEVO de turno concreto —una
noche contra la sesión que viene— y no un promedio de diez noches contra un promedio de diez tardes.

1. LA COHORTE. F034 compara dos acumulados de n días: suma de retornos intrabarra de las barras
   líquidas contra suma de las barras finas. En ese acumulado la noche de hace diez días pesa igual
   que la de anoche, y la cohorte de hace diez días ya no existe: o la stopearon, o la liquidaron, o
   cobró. Acá se parte el cálculo en sus dos papeles naturales, que no son simétricos:
   - La DERIVA DEL FLUJO LENTO se mide como en la madre, acumulando n días de barras líquidas: eso
     sí es lento por definición y necesita la ventana larga para existir.
   - La COHORTE ATRAPADA se mide con la noche que acaba de cerrar y nada más: las barras que abren
     00:00 y 04:00 UTC del día en curso. Es la única cohorte que todavía está cargada cuando abren
     las mesas, y es la que el mecanismo nombra.
   La señal es el relevo: anoche corrió el libro en contra de la deriva de la mesa.

2. LA SALIDA Y LA ENTRADA pasan a estar ancladas a la sesión, no a un contador de barras, y
   desaparece el ratchet. El diagnóstico de la madre es inequívoco en esto: 412 de 794 operaciones
   murieron por trailing con E=-1,776% y las 380 que llegaron al vencimiento pagaron +4,244%. El
   trailing de 4 ATR es una segunda regla, de precio, que no pertenece al mecanismo: la tesis no dice
   nada sobre retrocesos de 4 ATR, dice que el flujo lento impone su dirección mientras está en la
   mesa. Entonces la posición se abre en la APERTURA de la sesión líquida (08:00 UTC, antes de que
   lleguen EE.UU. y el CME) y se cierra al CIERRE de la sesión líquida m sesiones después (20:00
   UTC), con un stop estático de 4 ATR que solo existe por catástrofe y sin ratchet.
   La variante m=1 es literalmente "cerrar al terminar la siguiente sesión líquida": entrar 08:00 y
   salir 20:00 del mismo día. No la pongo primera y conviene decir por qué: con 12 h de tenencia el
   0,12% de ida y vuelta —0,36% en C6, que exige deslizamiento triple— pide un bruto de ~0,4% por
   operación, y la madre produjo +1,2% bruto en 92 h. Si su ventaja estuviera repartida parejo en el
   tiempo, 12 h darían ~0,16% bruto y la rama moriría por costos sin decir nada sobre el mecanismo.
   La variante queda igual porque mide precisamente eso: si m=1 rinde parecido a m=5, la ventaja está
   concentrada en el relevo y todo lo demás es exposición regalada; si m=1 es negativa y m=5 no, el
   flujo lento tarda días en imponerse y la madre tenía razón en aguantar.

Quién pierde, dicho con esta medición: el que abrió o fue sacado de madrugada, en el libro fino,
empujando contra la deriva que las mesas vienen imprimiendo desde hace n días. A las 12:00 UTC
aparece el capital que fija el precio de referencia y encuentra el precio corrido en la dirección que
no viene sosteniendo. No se arbitra porque exige atribuir el retorno por hora del día, moneda por
moneda, y porque el estado más informativo es el día de retorno total ≈ 0, donde las dos ventanas se
cancelan y la pantalla no muestra nada.

Qué NO es. No es F002_finde (apostaba a la reversión del movimiento del fin de semana, con n=45; acá
se va A FAVOR de la ventana líquida y se opera todos los días). No es S1/momentum: la señal no es el
signo del retorno de n días sino la contradicción entre la deriva de las mesas y la noche que acaba
de cerrar, cuya suma puede ser cero. No es la reversión de 1 día entre monedas que murió por costos:
no se fadea el día entero ni se rankean monedas, se fadea UN SEGMENTO del día —la noche— solo cuando
contradice una deriva larga de otro subconjunto de barras, y se aguanta a través de las sesiones
líquidas. Y no es un recorte de ventanas de la madre: cambia qué dato mide la cohorte (una noche en
vez de diez), cuándo se entra (apertura de sesión en vez de medianoche) y cómo se sale (cierre de
sesión sin ratchet en vez de trailing de 4 ATR).
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F037_turno_relevo",
    "deriva_de": "F034_turno",
    "mecanismo": "F034 mostró que el retorno atribuido a la ventana líquida (12:00-20:00 UTC: CME, mesas "
                 "de EE.UU., cobertura de ETF) predice contra el atribuido a la ventana fina "
                 "(00:00-08:00 UTC: apalancado con el libro a una fracción), y falló solo por DSR. Esta "
                 "rama cambia dos piezas del mecanismo, no sus umbrales. (1) La cohorte atrapada se mide "
                 "con LA NOCHE QUE ACABA DE CERRAR, no con un acumulado de n noches: la de hace diez días "
                 "ya fue stopeada, liquidada o cobró, y la única que está cargada cuando abren las mesas "
                 "es la de anoche. El flujo lento sí se sigue midiendo con la ventana larga, porque es "
                 "lento por definición. (2) La posición existe para estar en el mercado cuando el capital "
                 "que fija la referencia está en la mesa: se abre en la apertura de la sesión líquida y se "
                 "cierra en su cierre m sesiones después, sin ratchet. El trailing de la madre es una "
                 "regla de precio ajena a la tesis y el diagnóstico la condena: 412 de 794 salidas por "
                 "trailing con E=-1,776% contra 380 por vencimiento con E=+4,244%. Pierde el que corrió el "
                 "libro fino de madrugada contra la deriva que las mesas vienen imprimiendo y tiene que "
                 "esperar sentado la sesión de TradFi. No se arbitra porque exige atribuir el retorno por "
                 "hora del día moneda por moneda y el caso más informativo es el día de retorno TOTAL ≈ 0.",
    "regla": "En 4h: deriva líquida = retorno intrabarra log(c/o) acumulado de n días en las barras que "
             "abren h0 y h0+4 UTC. Noche = log(c/o) de las dos barras que abren 00:00 y 04:00 del día en "
             "curso. En la barra que abre 04:00 (cierra 08:00), si los dos signos son OPUESTOS y cada uno "
             "es material frente al ruido de la moneda (|r| >= u·ATR/c·√barras), entrar en la apertura de "
             "las 08:00 en el sentido de la DERIVA LÍQUIDA; stop estático 4 ATR sin trailing; cierre "
             "forzado al cierre de la barra de 16:00 (20:00 UTC) de la m-ésima sesión líquida.",
    "prediccion": "E > +1,2% neto por operación sumando las 8 monedas en LOS DOS tramos (la madre dio "
                  "+1,085% con el ratchet entregando 412 de 794 salidas a -1,776%), exceso sobre entradas "
                  "al azar de igual dirección y duración > +1,3% con p < 0,05 y en al menos 6 de las 8 "
                  "monedas, SR/op >= 0,20 en entrenamiento. Reparto de salidas con TIEMPO por encima del "
                  "80% y SL por debajo del 15% (el stop de 4 ATR en 4-5 sesiones casi no debería tocarse: "
                  "en la madre fueron 2 de 794). Los dos lados positivos y de tamaño parecido: la "
                  "asimetría entre poblaciones no tiene signo propio. n >= 400.",
    "refuta_si": "La mata que el exceso sobre el nulo sea <= 0, o que quitar el ratchet NO mejore a la "
                 "madre (si el bucket de trailing a -1,776% reaparece como SL y la E baja, el que estaba "
                 "midiendo algo era el retroceso de precio y no el relevo de turno). La mata que la noche "
                 "de anoche rinda igual o peor que el acumulado de n noches de la madre: ahí la cohorte no "
                 "es identificable y lo que había era una regularidad horaria promedio. La mata que la "
                 "variante h0=8 (sesión europea) rinda lo mismo que h0=12: si cualquier partición del día "
                 "sirve, no hay dos poblaciones, hay ruido. Y la mata que gane el lado contrario (ir con "
                 "la noche), que querría decir que el flujo apalancado de la madrugada anticipa.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"n": 10, "u": 0.6, "m": 5, "h0": 12},
                  {"n": 10, "u": 0.6, "m": 1, "h0": 12},
                  {"n": 10, "u": 0.6, "m": 3, "h0": 12},
                  {"n": 10, "u": 0.6, "m": 5, "h0": 8}],
}

BARRAS_DIA = 6          # 24 h / 4 h
H_NOCHE = 0             # la barra que abre 00:00: primera de la ventana fina
H_DECIDE = 4            # la barra que abre 04:00 cierra 08:00 UTC: la noche acaba de terminar
BARRAS_NOCHE = 2        # 00:00 y 04:00: cubren 00:00-08:00, sin TradFi en la mesa
BARRAS_VENTANA = 2      # barras líquidas por día
K = 4.0                 # stop estático: existe por catástrofe, no para gestionar la tesis
CIERRE_SESION = 3       # desde la apertura de 08:00, la 3ª barra cierra 20:00: fin de la sesión líquida


def senales(df, n, u, m, h0):
    """df: t (ms, apertura de la barra), o, h, l, c, vol, tbuy y derivados. Todo con barras <= i."""
    o, c = df["o"], df["c"]
    a = atr(df)
    r = np.log(c / o)                                   # retorno producido DENTRO de la barra
    hora = pd.to_datetime(df["t"], unit="ms", utc=True).dt.hour
    w = BARRAS_DIA * n                                  # la ventana de n días, en barras

    liquida = hora.isin((h0, h0 + 4))
    r_liq = r.where(liquida, 0.0).rolling(w).sum()      # deriva del flujo lento: n días de mesa abierta
    r_noche = r + r.shift(1)                            # la noche que acaba de cerrar: 04:00 y 00:00

    # lo normal por barra en esta moneda, para que "material" signifique lo mismo en las 8 y en las dos
    # ventanas: cada acumulado se compara con el ruido de su propia cantidad de barras
    esc = a / c
    material_liq = r_liq.abs() >= u * esc * np.sqrt(BARRAS_VENTANA * n)
    material_noche = r_noche.abs() >= u * esc * np.sqrt(BARRAS_NOCHE)
    disienten = np.sign(r_liq) * np.sign(r_noche) < 0

    # sin barras contiguas no hay atribución: la noche tiene que ser 00:00 + 04:00 de verdad y la
    # ventana larga tiene que empezar en una barra de 08:00 (w barras = n días exactos)
    noche_entera = hora.shift(1) == H_NOCHE
    alineada = hora.shift(w - 1) == (H_DECIDE + 4) % 24
    cond = ((hora == H_DECIDE) & alineada & noche_entera
            & disienten & material_liq & material_noche)

    vigencia = CIERRE_SESION + BARRAS_DIA * (m - 1)     # cierre de la m-ésima sesión líquida
    cv, av, lv = c.to_numpy(float), a.to_numpy(float), r_liq.to_numpy(float)
    out = []
    for i in np.flatnonzero(cond.to_numpy()):
        i = int(i)
        d = 1 if lv[i] > 0 else -1                      # a favor de la deriva de la ventana líquida
        out.append(Senal(i, d, sl=float(cv[i] - d * K * av[i]),
                         max_barras=vigencia, tag="F037"))
    return out
