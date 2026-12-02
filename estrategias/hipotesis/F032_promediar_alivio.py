"""F032 — El overhang no empuja: TECHA. Vender el rebote de alivio, no el mínimo.

Rama de F017_promediar. Entrenamiento 2020-23 de la madre: n=1005, E=+0,118%, PF=1,07,
acierto 38% (ganancia media +4,563%, pérdida media -2,608%, dura 43 h), p_nulo 0,08,
6/8 monedas sobre el nulo. Falla C2 y C8: hay algo, pero la ventaja por operación no se
separa de entradas al azar de igual dirección y duración.

QUÉ CAMBIA Y POR QUÉ
La fuente (Grinblatt y Han 2005, tal como la cita la transcripción) dice DÓNDE actúa la cohorte
atrapada, con estas palabras: ante una caída el minorista se niega a vender con pérdida, aguanta o
promedia, y eso crea "an overhang of underwater longs waiting to sell at breakeven ON ANY BOUNCE,
WHICH CAPS REBOUNDS and sustains downward momentum". El overhang no es una fuerza que empuje el
precio hacia abajo: es OFERTA QUEDADA EN UN PRECIO, y solo se ejecuta cuando el precio vuelve a
buscarla. Lo que el mecanismo predice, entonces, no es "va a seguir cayendo desde acá": es "el
próximo rebote se va a morir contra esa oferta".

F017 detectó la cohorte y entró en el acto, al cierre de la barra en que la cohorte termina de
formarse, es decir en el extremo del tramo: exactamente el único lugar del eje de precios donde la
oferta de alivio NO está (los atrapados ahí abajo están bajo el agua y, por el propio efecto
disposición, no venden). Y acto seguido pone un stop y un trailing de 2 ATR. O sea que la madre
vende donde no hay vendedores y después ofrece su posición al primer rebote — al mismo rebote que
su mecanismo predice y que es su activo más valioso.

El diagnóstico del hermano F029 (misma entrada que la madre, por construcción) muestra la forma de
ese problema: TRAIL n=713 con E=+0,129%, TIEMPO n=34 con E=+5,498%, SL n=53 con E=-4,106%. Nueve de
cada diez operaciones mueren por trailing con expectativa cero; la minoría que sobrevive a la
sacudida inicial paga cinco por ciento. No es que la salida esté mal calibrada: es que la entrada
está puesta en el punto de máxima excursión adversa del propio recorrido que el mecanismo describe.

Esta rama corrige el LUGAR de la entrada, que es la única cosa que el mecanismo de la madre tenía
escrita y no usó:

1. Se detecta la cohorte EXACTAMENTE igual que F017 (tramo de n barras >= 1,5 ATR, rotación de
   `largos_cuentas` de signo contrario y por encima de su percentil 0,85 de 180 barras). Mismos n y
   q que la variante juzgada de la madre, fijos: así cualquier diferencia es atribuible al lugar de
   entrada y no a otra calibración.
2. En vez de operar ahí, se ARMA la señal y se espera el rebote de alivio: que el precio vuelva
   r ATR desde el extremo alcanzado desde que la cohorte se formó, dentro de w barras. Ese retroceso
   es el único momento en que la oferta de los que llegan a la par se vuelve ejecutable. Se entra a
   favor del tramo original (corto en el rebote de una caída, largo en la recaída de una subida).
3. Si el rebote recupera TODO el tramo (el precio vuelve al precio donde empezó la caída), la señal
   se cancela: ahí ya nadie quedó bajo el agua, la oferta de alivio se descargó sin frenar al precio
   y el objeto económico que justificaba la operación no existe. No es un stop: es la negación de la
   premisa, y por eso cancela en vez de perder plata.

La salida queda IDÉNTICA a la madre (stop 2 ATR, trailing 2 ATR, vigencia 30 barras) a propósito.
El punto no es que esa salida sea buena, es que entrando después del rebote el stop de 2 ATR queda
por ENCIMA de la zona de alivio en lugar de debajo de ella: la misma gestión, medida desde un precio
donde la tesis todavía no fue puesta a prueba.

Esto es una afirmación distinta y contrastable contra la madre. F017 dice "cuando se forma la cohorte
el precio sigue en la dirección del tramo". F032 dice "la cohorte no imprime deriva, imprime un
techo: el rebote es donde está el dinero, y si el rebote no llega en un día la cohorte ya no es la
misma". Si F032 no mejora a F017 con los MISMOS estados, el overhang no está localizado en un precio.

Qué NO es. No es F029_promediar_ancla: ahí el precio de equilibrio ponderado de la cohorte se
calculaba para usarlo como INVALIDACIÓN y el filtro pedía distancia a ese nivel; acá no se estima
ningún precio de la cohorte, se espera un retroceso medido en ATR desde el extremo del tramo y lo
que cambia es el momento de entrar. No es F030 (persistencia de la rotación + oi) ni F031 (carga del
libro contra el flujo): la medición de la cohorte queda intacta. No es un pullback de tendencia tipo
S1/F018: sin la divergencia de signos entre precio y rotación de cuentas no hay señal, y el
retroceso no se mide contra una media ni contra un rango sino contra el extremo del tramo que dejó
gente bajo el agua. No toca funding (F027) ni dimensiona por volatilidad esperada (F028).

Nota de muestra: `largos_cuentas` arranca en 2020-09 para BTC y 2021-12 para las 7 alts, así que el
entrenamiento efectivo son ~2 años.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F032_promediar_alivio",
    "deriva_de": "F017_promediar",
    "fuente": "_fuentes/Conductual Disposition Effect Odean Momentum Lecture.txt",
    "mecanismo": "La fuente (Grinblatt y Han 2005) dice dónde actúa la cohorte atrapada: los largos bajo el "
                 "agua son 'an overhang of underwater longs waiting to sell at breakeven on any bounce, "
                 "which caps rebounds'. El overhang no es una fuerza que empuje el precio: es oferta quedada "
                 "en un precio, y solo se ejecuta cuando el precio vuelve a buscarla. F017 detecta esa "
                 "cohorte y entra en el acto, en el extremo del tramo, que es el único lugar donde esa "
                 "oferta NO está (los atrapados ahí abajo no venden, por el propio efecto disposición), y "
                 "después ofrece su posición al primer rebote con un trailing de 2 ATR: vende donde no hay "
                 "vendedores y se deja sacar por el mismo rebote que su mecanismo predice. Esta rama cambia "
                 "el LUGAR de la entrada, lo único que el mecanismo de la madre tenía escrito y no usó: "
                 "misma detección de la cohorte (mismos n y q), pero la señal se arma y se espera el rebote "
                 "de alivio (el precio vuelve r ATR desde el extremo alcanzado desde que la cohorte se "
                 "formó, dentro de w barras) para entrar a favor del tramo original contra esa oferta. Si el "
                 "rebote recupera todo el tramo la señal se cancela: ahí nadie quedó bajo el agua y la "
                 "premisa es falsa. Pierde el que promedió a la baja apalancado y sale a la par en el "
                 "rebote, igual que en la madre. No se arbitra porque hay que leer la rotación de cuentas "
                 "como flujo cruzado con el precio y después vender un rebote. Distinto de F029 (que "
                 "estimaba el precio de equilibrio de la cohorte y lo usaba como invalidación), de F030 y "
                 "F031 (que cambian cómo se mide la cohorte) y de un pullback de tendencia (sin divergencia "
                 "de signos entre precio y cuentas no hay señal).",
    "regla": "En 4h: cuando se forma el estado de F017 (tramo de 12 barras >= 1,5 ATR y rotación de "
             "largos_cuentas de signo contrario por encima de su percentil 0,85 de 180 barras) no se opera; "
             "se espera hasta w barras a que el precio retroceda r ATR desde el extremo alcanzado desde el "
             "estado y se entra ahí a favor del tramo, en la apertura siguiente; si antes el precio recupera "
             "el precio donde empezó el tramo, la señal se cancela. Stop 2 ATR, trailing 2 ATR, vigencia 30 "
             "barras (igual que la madre).",
    "prediccion": "Entre un tercio y la mitad de las operaciones de la madre (n 300-600 en las 8 monedas, "
                  "porque muchos estados no rebotan o rebotan de más) con E > +0,40% neto y PF >= 1,25 en "
                  "ambos tramos; acierto parecido o algo mayor al 38% de F017 y, sobre todo, un reparto de "
                  "salidas distinto: menos de la mitad muriendo por trailing con expectativa cero y una "
                  "fracción visible llegando a la vigencia. Exceso sobre entradas al azar de igual dirección "
                  "y duración > +0,30% con p < 0,05 y >= 6 de 8 monedas sobre el nulo. El lado corto más "
                  "numeroso: promediar a la baja en una caída es más frecuente que ponerse corto en una "
                  "subida.",
    "refuta_si": "La expectativa no mejora respecto de la madre con los MISMOS estados: querría decir que el "
                 "overhang no está localizado en un precio y que lo que medía F017, si medía algo, era "
                 "deriva y no un techo de órdenes. También la mata que mejore al achicar r hacia 0 (entonces "
                 "no es la zona de alivio: es simplemente demorar la entrada), que las señales canceladas "
                 "por recuperación completa del tramo hubieran sido igual de rentables (la premisa de 'quedó "
                 "gente bajo el agua' no discrimina nada) o que el resultado dependa de w, es decir que el "
                 "rebote sirva igual tres días después: la oferta de alivio de una cohorte recién formada no "
                 "puede ser indiferente al tiempo.",
    "tf": "4h",
    "calentamiento": 400,
    "variantes": [{"r": 0.75, "w": 6},
                  {"r": 0.50, "w": 6},
                  {"r": 1.00, "w": 6},
                  {"r": 0.75, "w": 12}],
}

N_TRAMO = 12            # fijo: la variante juzgada de la madre, para que la diferencia sea la entrada
Q_ROTA = 0.85           # fijo: idem
VENTANA_PCT = 180       # 30 días de 4h: cuán grande es la rotación para ESTA moneda
MOV_MIN = 1.5           # el tramo tiene que haberlos dejado bajo el agua de verdad, medido en ATR
K_SL = 2.0              # igual que la madre
K_TRAIL = 2.0           # igual que la madre
MAX_BARRAS = 30         # igual que la madre
MIN_P = 2               # fracción de ventana exigida: los derivados tienen huecos


def senales(df, r, w):
    """df: t (ms), o, h, l, c, vol, tbuy y derivados oi, largos_*, funding (NaN donde no hay dato).

    Todo con barras <= i: el estado en s usa barras <= s y el disparo en j usa barras <= j.
    Sin dato de las cuentas las comparaciones dan False y no hay estado."""
    c, h, l = df["c"], df["h"], df["l"]
    a = atr(df)
    multitud = df["largos_cuentas"]
    rota = multitud - multitud.shift(N_TRAMO)
    corte = rota.abs().rolling(VENTANA_PCT, min_periods=VENTANA_PCT // MIN_P).quantile(Q_ROTA).shift(1)
    tramo = c - c.shift(N_TRAMO)
    material = tramo.abs() >= MOV_MIN * a
    # promediaron a la baja: el precio cayó y la multitud SUMÓ largos -> hay oferta de alivio ARRIBA
    pozo = (tramo < 0) & (rota >= corte) & material
    # vendieron el ganador y se dieron vuelta: el precio subió y la multitud RESTÓ largos
    techo = (tramo > 0) & (rota <= -corte) & material

    estado = np.zeros(len(df), dtype=int)
    # solo el cruce: el evento es que la cohorte se forme, no que siga formada (igual que la madre)
    estado[(pozo & ~pozo.shift(1, fill_value=False)).to_numpy()] = -1
    estado[(techo & ~techo.shift(1, fill_value=False)).to_numpy()] = 1

    cv, hv, lv, av = (x.to_numpy(float) for x in (c, h, l, a))
    origen = c.shift(N_TRAMO).to_numpy(float)   # donde empezó el tramo: por encima de ahí no hay nadie bajo el agua
    nb = len(df)
    salida, vistas = [], set()
    for s in np.flatnonzero(estado):
        dire = int(estado[s])                   # a favor del tramo: -1 si cayó, +1 si subió
        ext = lv[s] if dire < 0 else hv[s]      # extremo del tramo alcanzado hasta ahora
        for j in range(s + 1, min(s + int(w), nb - 1) + 1):
            if dire < 0:
                ext = min(ext, lv[j])
                if cv[j] >= origen[s]:          # recuperó todo: la premisa es falsa, se cancela
                    break
                listo = cv[j] - ext >= r * av[j]
            else:
                ext = max(ext, hv[j])
                if cv[j] <= origen[s]:
                    break
                listo = ext - cv[j] >= r * av[j]
            if listo:
                if j not in vistas:             # un estado, una operación
                    vistas.add(j)
                    salida.append(Senal(int(j), dire, sl=float(cv[j] - dire * K_SL * av[j]),
                                        trail=float(K_TRAIL * av[j]), max_barras=MAX_BARRAS,
                                        tag="F032"))
                break
    return sorted(salida, key=lambda z: z.i)
