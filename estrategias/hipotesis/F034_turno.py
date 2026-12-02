"""F034 — El mismo movimiento vale distinto según quién estaba en la mesa cuando se hizo.

Un perpetuo cotiza 24 h pero no lo cotiza la misma gente a todas las horas. Entre las 12:00 y las
20:00 UTC está abierto el CME, están las mesas de EE.UU., están los creadores de mercado que cubren
creaciones y rescates de los ETF y están los flujos de fondos y tesorerías. Entre las 00:00 y las
08:00 UTC ese capital no está: queda el apalancado y el flujo asiático, con un libro que es una
fracción del libro de la tarde europea-americana.

De ahí la hipótesis, que no es sobre el movimiento sino sobre su ATRIBUCIÓN: el mismo
desplazamiento de precio significa cosas distintas según la ventana donde se produjo. Precio que se
movió en la ventana líquida = cambió de manos inventario con los participantes que fijan el precio
de referencia y que pueden sostenerlo (flujo lento, el que tiene impacto persistente). Precio que se
movió en la ventana fina = pocos participantes corrieron el libro y nadie con capacidad lo absorbió.

El estado que se opera es el día en que las dos ventanas se CONTRADICEN: la ventana líquida acumuló
hacia arriba mientras la fina acumuló hacia abajo, o al revés. Ahí uno de los dos lados está
equivocado y el mecanismo dice cuál: el que movió el precio sin el capital que fija la referencia.
La operación va en el sentido de la ventana líquida.

Quién pierde: el apalancado que empujó —o que fue empujado, por liquidación o por stop— en la
ventana fina, y que tiene que enfrentar la próxima sesión de TradFi con el flujo lento todavía
apretando para el otro lado. No se arbitra porque exige atribuir el retorno por hora del día, moneda
por moneda, y aguantar días: el dato no dice nada sobre el retorno TOTAL del día, que es lo único
que mira todo el mundo. De hecho el caso más informativo es el día de retorno total ≈ 0, donde las
dos ventanas se cancelan y la pantalla no muestra nada.

Diferencia con F002_finde, que murió: F002 apostaba a la REVERSIÓN del movimiento del fin de semana
una vez terminado, filtrada por volumen bajo, con n=45. Acá no se apuesta contra la ventana fina ni
a que se deshaga: se toma la dirección de la ventana LÍQUIDA, que es la construcción opuesta, pasa
todos los días (no 52 veces al año) y no depende del volumen total. Y diferencia con S1/momentum: la
señal no es el signo del retorno de n días —ese es el que ya está muerto— sino la discrepancia entre
dos subconjuntos de barras cuya suma puede ser cero.

Se mide con el retorno DENTRO de cada barra, log(c/o), así la atribución no se contamina con los
saltos entre barras. En 4h las barras abren 00, 04, 08, 12, 16 y 20 UTC (`t` es la apertura): la
ventana líquida son las que abren 12:00 y 16:00 y la fina las que abren 00:00 y 04:00. Se decide en
la barra que abre 20:00 —el último cierre del día UTC— y se entra en la apertura de las 00:00.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F034_turno",
    "mecanismo": "Un perpetuo cotiza 24 h pero no lo cotiza la misma gente a toda hora: de 12:00 a 20:00 "
                 "UTC están el CME, las mesas de EE.UU. y la cobertura de los ETF; de 00:00 a 08:00 UTC ese "
                 "capital no está y queda el apalancado con un libro mucho más fino. Entonces el mismo "
                 "desplazamiento de precio significa cosas distintas según la ventana donde se produjo: en "
                 "la líquida cambió de manos inventario con los que fijan el precio de referencia y pueden "
                 "sostenerlo; en la fina pocos corrieron el libro y nadie con capacidad absorbió. Se opera "
                 "el día en que las dos ventanas se CONTRADICEN, a favor de la líquida. Pierde el "
                 "apalancado que empujó o fue empujado (stop, liquidación) en la ventana fina y tiene que "
                 "enfrentar la próxima sesión de TradFi con el flujo lento apretando al otro lado. No se "
                 "arbitra porque exige atribuir el retorno por hora del día moneda por moneda y aguantar "
                 "días: el caso más informativo es el día de retorno TOTAL ≈ 0, donde las dos ventanas se "
                 "cancelan y la pantalla no muestra nada. Distinto de F002 (apostaba a la reversión del "
                 "fin de semana; acá se va A FAVOR de la ventana líquida) y de S1/momentum (la señal no es "
                 "el signo del retorno de n días sino la discrepancia entre dos subconjuntos de barras "
                 "cuya suma puede ser cero).",
    "regla": "En 4h: retorno intrabarra log(c/o) acumulado de los últimos n días por separado en la ventana "
             "líquida (barras que abren h0 y h0+4 UTC) y en la fina (barras que abren 00:00 y 04:00). En la "
             "barra que abre 20:00 UTC, si los dos acumulados tienen signo OPUESTO y el de la ventana "
             "líquida vale al menos u·ATR·√(2n) (es material frente al ruido de la moneda), entrar en la "
             "apertura de las 00:00 en el sentido de la ventana líquida; stop y trailing de 4 ATR, "
             "vigencia 30 barras (5 días).",
    "prediccion": "E > +0,30% neto por operación sumando las 8 monedas en LOS DOS tramos (la tenencia es de "
                  "5 días, donde el movimiento típico es 4-6%: el 0,12% de costo es ~2% del bruto) y, lo "
                  "que de verdad decide, exceso sobre entradas al azar de igual dirección y duración > "
                  "+0,25% con p < 0,05 y en al menos 6 de las 8 monedas. Los dos lados positivos y de "
                  "tamaño parecido: la asimetría entre poblaciones no tiene signo propio. El acierto "
                  "esperado es 40-48% con ganancia media mayor que la pérdida media, porque la salida es "
                  "por trailing.",
    "refuta_si": "La misma regla con el signo del retorno TOTAL de los n días (todas las barras, mismo "
                 "stop, misma tenencia) rinde igual o mejor: ahí la atribución por ventana no agrega nada y "
                 "esto es momentum de 10 días, ya muerto en S1. También la mata que el exceso sobre el nulo "
                 "sea ≤ 0, o que la variante con la ventana europea (h0=8) rinda lo mismo que la americana "
                 "(h0=12) Y que una ventana cualquiera también: si cualquier partición del día sirve, no "
                 "hay dos poblaciones, hay ruido. Y la mata que gane el lado contrario (ir con la ventana "
                 "FINA), que querría decir que el flujo apalancado de la madrugada anticipa y el lento "
                 "llega tarde.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"n": 10, "u": 0.6, "h0": 12},
                  {"n": 20, "u": 0.6, "h0": 12},
                  {"n": 10, "u": 1.0, "h0": 12},
                  {"n": 10, "u": 0.6, "h0": 8}],
}

BARRAS_DIA = 6          # 24 h / 4 h
H_FINA = (0, 4)         # abren 00:00 y 04:00 UTC: cubren 00:00-08:00, sin TradFi en la mesa
H_DECIDE = 20           # la barra que abre 20:00 cierra 00:00: el último cierre del día UTC
BARRAS_VENTANA = 2      # cuántas barras de 4h tiene cada ventana por día
K = 4.0                 # stop y trailing: 5 días de tenencia necesitan aire, no un stop de intradía
MAX_BARRAS = 30         # 5 días: lo que tarda el flujo lento en imponerse sobre la ventana fina


def senales(df, n, u, h0):
    """df: t (ms, apertura de la barra), o, h, l, c, vol, tbuy y derivados. Todo con barras <= i."""
    o, c = df["o"], df["c"]
    a = atr(df)
    r = np.log(c / o)                                   # retorno producido DENTRO de la barra
    hora = pd.to_datetime(df["t"], unit="ms", utc=True).dt.hour
    w = BARRAS_DIA * n                                  # la ventana de n días, en barras

    liquida = hora.isin((h0, h0 + 4))
    fina = hora.isin(H_FINA)
    r_liq = r.where(liquida, 0.0).rolling(w).sum()
    r_fin = r.where(fina, 0.0).rolling(w).sum()

    # lo normal para BARRAS_VENTANA·n barras de esta moneda: así "material" significa lo mismo en las 8
    sigma = (a / c) * np.sqrt(BARRAS_VENTANA * n)
    disienten = np.sign(r_liq) * np.sign(r_fin) < 0
    material = r_liq.abs() >= u * sigma
    # si faltan barras, la ventana no empieza en la barra de las 00:00 y no hay señal: los huecos no
    # inventan una atribución incompleta
    alineada = hora.shift(w - 1) == 0
    cond = (hora == H_DECIDE) & alineada & disienten & material

    cv, av, lv = c.to_numpy(float), a.to_numpy(float), r_liq.to_numpy(float)
    out = []
    for i in np.flatnonzero(cond.to_numpy()):
        i = int(i)
        d = 1 if lv[i] > 0 else -1                      # a favor de la ventana líquida
        out.append(Senal(i, d, sl=float(cv[i] - d * K * av[i]), trail=float(K * av[i]),
                         max_barras=MAX_BARRAS, tag="F034"))
    return out
