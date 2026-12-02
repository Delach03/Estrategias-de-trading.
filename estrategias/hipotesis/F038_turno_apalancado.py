"""F038 — Que la noche moviera el precio no dice si alguien quedó cargado. El interés abierto sí.

Rama de F034_turno. Entrenamiento 2020-23 de la madre: n=794, E=+1,085%, PF=1,38, acierto 50%,
SR/op +0,118, DSR 0,73, p_nulo 0,00, 7/8 monedas sobre el nulo; falla solo C3 (Deflated Sharpe).
Lados simétricos (largo +0,961%, corto +1,194%), positiva en los tres regímenes, costos 2% del bruto.

QUÉ CAMBIA Y POR QUÉ

La madre identifica al que pierde del otro lado SOLO POR EL RELOJ: supone que el precio que se movió
entre las 00:00 y las 08:00 UTC lo movió apalancado sin capacidad de sostenerlo. El reloj dice dónde
pasó el movimiento; no dice si alguien quedó cargado. Y son dos estados económicamente opuestos que
la madre mete en la misma bolsa:

- La noche movió el precio y el `oi` SUBIÓ: se abrieron contratos nuevos mientras el libro estaba
  fino, en contra de la deriva que vienen imprimiendo las mesas. Esa cohorte está entera, apalancada
  y en pérdida latente cuando a las 12:00 UTC aparece el capital que fija la referencia. Es
  exactamente el objeto que el mecanismo de F034 describe: hay combustible, y el relevo de turno lo
  enciende.
- La noche movió el precio y el `oi` BAJÓ: eran cierres y liquidaciones. El movimiento ERA la purga.
  La cohorte ya no existe, no queda nadie a quien apretar y la próxima sesión líquida no tiene de
  quién cobrar. La madre entra igual, y esas operaciones solo pueden aportar ruido.

El cambio es, entonces, el dato con que se mide la misma cohorte: a la atribución por horario se le
exige confirmación de QUIÉN empujó, con el único dato que distingue posicionamiento nuevo de
desarme. El `oi` se mide donde tiene que medirse —dentro de las barras finas, no en el día entero—,
en cambio relativo a su propio nivel (cada moneda tiene su escala) y contra su propia distribución
reciente de 30 días (cada moneda tiene su ritmo de apalancamiento).

Se mide sobre las últimas `mo` noches y no sobre las n de la ventana por dos razones. Una es del
mecanismo: `oi` es un NIVEL, y lo que importa es si la carga sigue puesta ahora; lo que se abrió hace
diez noches ya se stopeó, se liquidó o cobró, y sumarlo mezcla cohortes muertas con la viva. La otra
es de dato: los derivados tienen huecos, y un solo hueco anula una suma de diez días enteros (las
comparaciones con NaN dan False y no se genera señal, que es lo correcto, pero a costa de muestra).

Nota de muestra: hay derivados de BTC desde 2020-09 y de las otras siete desde 2021-12, así que esta
rama tiene ~2 años de entrenamiento contra los 4 de la madre. Eso baja n y hace que el DSR sea más
difícil, no más fácil: la rama no se propone para mejorar el número sino porque sin el `oi` no se
puede afirmar que del otro lado haya alguien.

La SALIDA queda idéntica a la madre a propósito (stop y trailing de 4 ATR, vigencia 30 barras), a
pesar de que su diagnóstico la condena (TRAIL n=412 E=-1,776% contra TIEMPO n=380 E=+4,244%). El
hermano F037 prueba la salida; si las dos ramas cambiaran a la vez, ninguna de las dos mediría nada.

Qué NO es. No es F007_sobrecarga (funding en percentil alto + `oi` que no cayó, sin ninguna
atribución horaria: es un estado de carga leído en el día entero). No es F009_desagote (precio que
cae con `oi` cayendo contra `oi` subiendo, en 1h, operando la continuación inmediata de la barra). No
es F011_combustible (ruptura de rango con `oi` creciendo como combustible del otro lado del borde).
En las tres, el `oi` es la señal. Acá el `oi` no genera ninguna entrada: solo certifica que la
población que el reloj supone existe de verdad, y la señal sigue siendo la contradicción entre dos
subconjuntos de barras cuya suma puede ser cero.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F038_turno_apalancado",
    "deriva_de": "F034_turno",
    "mecanismo": "F034 identifica al que pierde solo por el reloj: supone que el precio movido entre 00:00 "
                 "y 08:00 UTC lo movió apalancado sin capacidad de sostenerlo. El reloj dice dónde pasó el "
                 "movimiento, no si alguien quedó cargado, y mete en la misma bolsa dos estados opuestos: "
                 "noche que mueve el precio con el `oi` SUBIENDO (contratos nuevos abiertos con el libro "
                 "fino y en contra de la deriva de las mesas: cohorte entera, apalancada y en pérdida "
                 "latente cuando a las 12:00 UTC llega el capital que fija la referencia) y noche que "
                 "mueve el precio con el `oi` BAJANDO (cierres y liquidaciones: el movimiento ERA la "
                 "purga, no queda nadie a quien apretar). Esta rama le exige a la atribución horaria la "
                 "confirmación del único dato que distingue posicionamiento nuevo de desarme, medido "
                 "DENTRO de las barras finas, en cambio relativo al propio nivel y contra su propia "
                 "distribución de 30 días. Se mide sobre las últimas mo noches porque `oi` es un nivel y "
                 "lo que importa es si la carga sigue puesta: lo abierto hace diez noches ya se stopeó, se "
                 "liquidó o cobró. El `oi` no genera entradas: certifica que la población que el reloj "
                 "supone existe. No se arbitra por lo mismo que la madre: exige atribuir el retorno por "
                 "hora del día moneda por moneda y el caso más informativo es el día de retorno TOTAL ≈ 0.",
    "regla": "En 4h, igual que F034: retorno intrabarra log(c/o) acumulado de n días por separado en la "
             "ventana líquida (barras que abren h0 y h0+4 UTC) y en la fina (00:00 y 04:00); en la barra "
             "que abre 20:00, si los signos son OPUESTOS y el acumulado líquido vale al menos "
             "u·ATR/c·√(2n). Se agrega la confirmación: el cambio relativo de `oi` sumado sobre las barras "
             "finas de las últimas mo noches tiene que ser POSITIVO y estar por encima de su percentil q "
             "de los últimos 30 días. Entrada en la apertura de las 00:00 en el sentido de la ventana "
             "líquida; stop y trailing de 4 ATR, vigencia 30 barras (5 días), como la madre.",
    "prediccion": "n entre 120 y 300 (solo hay derivados desde 2021-12 en siete monedas: ~2 años, no 4) y "
                  "E > +1,8% neto por operación en LOS DOS tramos, contra +1,085% de la madre: si el "
                  "filtro saca las noches que eran purga, la E por operación tiene que SUBIR aunque n "
                  "baje. Exceso sobre entradas al azar de igual dirección y duración > +1,5% con p < 0,05 "
                  "y en al menos 6 de las 8 monedas; SR/op >= 0,20. Los dos lados positivos. Y el número "
                  "que de verdad juzga el mecanismo: E mayor que la de la madre restringida al MISMO "
                  "subperíodo con dato (2022-2023).",
    "refuta_si": "La mata que E no supere a la madre sobre el período con dato: ahí el `oi` de las barras "
                 "finas no distingue cohorte cargada de cohorte purgada y la atribución horaria de F034 "
                 "era todo lo que había. La mata que el subconjunto descartado (noches con `oi` cayendo) "
                 "rinda igual o mejor que el conservado, lo que invertiría el mecanismo: querría decir que "
                 "lo que paga es la purga ya hecha y no la carga viva. La mata que el exceso sobre el nulo "
                 "sea <= 0, o que no llegue a C1 con q = 0,5 (si con el filtro más laxo no hay 60 "
                 "operaciones, el estado es demasiado raro para medirlo con dos años).",
    "tf": "4h",
    "calentamiento": 500,
    "variantes": [{"n": 10, "u": 0.6, "q": 0.60, "mo": 3, "h0": 12},
                  {"n": 10, "u": 0.6, "q": 0.50, "mo": 3, "h0": 12},
                  {"n": 10, "u": 0.6, "q": 0.60, "mo": 5, "h0": 12},
                  {"n": 20, "u": 0.6, "q": 0.60, "mo": 3, "h0": 12}],
}

BARRAS_DIA = 6          # 24 h / 4 h
H_FINA = (0, 4)         # abren 00:00 y 04:00 UTC: cubren 00:00-08:00, sin TradFi en la mesa
H_DECIDE = 20           # la barra que abre 20:00 cierra 00:00: el último cierre del día UTC
BARRAS_VENTANA = 2      # barras de cada ventana por día
VENTANA_Q = 180         # 30 días: la distribución propia de la moneda para su ritmo de apalancamiento
K = 4.0                 # stop y trailing: 5 días de tenencia necesitan aire (igual que la madre)
MAX_BARRAS = 30         # 5 días: lo que tarda el flujo lento en imponerse (igual que la madre)


def senales(df, n, u, q, mo, h0):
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

    sigma = (a / c) * np.sqrt(BARRAS_VENTANA * n)       # lo normal para esa cantidad de barras, por moneda
    disienten = np.sign(r_liq) * np.sign(r_fin) < 0
    material = r_liq.abs() >= u * sigma

    # quién empujó de noche: contratos abiertos DENTRO de las barras finas, en cambio relativo al
    # propio nivel. Sin dato de oi la suma queda NaN y no hay señal: no se inventa una cohorte.
    doi = df["oi"].diff() / df["oi"].shift(1)
    carga = doi.where(fina, 0.0).rolling(BARRAS_DIA * mo).sum()
    piso = carga.rolling(VENTANA_Q, min_periods=VENTANA_Q // 3).quantile(q)
    construye = (carga > 0) & (carga >= piso)

    # si faltan barras, la ventana no empieza en la barra de las 00:00 y no hay señal: los huecos no
    # inventan una atribución incompleta
    alineada = hora.shift(w - 1) == 0
    cond = (hora == H_DECIDE) & alineada & disienten & material & construye

    cv, av, lv = c.to_numpy(float), a.to_numpy(float), r_liq.to_numpy(float)
    out = []
    for i in np.flatnonzero(cond.to_numpy()):
        i = int(i)
        d = 1 if lv[i] > 0 else -1                      # a favor de la ventana líquida
        out.append(Senal(i, d, sl=float(cv[i] - d * K * av[i]), trail=float(K * av[i]),
                         max_barras=MAX_BARRAS, tag="F038"))
    return out
