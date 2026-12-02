"""F045 — El rastro de una orden partida: agresión del mismo signo hora tras hora, con el precio cediendo.

Nadie ejecuta tamaño de una vez. Una orden grande se parte en cientos de pedazos y se trabaja durante
horas o días, porque ejecutarla de golpe cuesta más que el movimiento que uno espera capturar. La
consecuencia medida de eso es la propiedad más robusta de la microestructura: el SIGNO del flujo
agresor tiene memoria larga, con autocorrelación que decae como una potencia y sigue siendo positiva
días después (Lillo y Farmer sobre el origen de la memoria larga en el flujo de órdenes; Bouchaud y
coautores sobre el impacto cóncavo y su parte permanente). No es una afirmación sobre el precio: es
una afirmación sobre el flujo, y es casi tautológica una vez que se acepta que hay órdenes madre que
no terminan dentro de la hora. Lo que se opera acá es la consecuencia: si el flujo que viene es del
mismo signo que el que ya se vio, y el impacto tiene una componente permanente, el precio sigue
cediendo en ese sentido mientras la orden madre no termine.

Qué se mide y por qué así. No un promedio de desequilibrio en una ventana —eso ya se hizo (F004,
F016, F023, F040) y un promedio no distingue una hora violenta seguida de siete neutras de ocho horas
seguidas del mismo lado— sino una RACHA: k barras consecutivas de 1h en las que el agresor neto fue
el mismo. Una hora de desequilibrio es una noticia; ocho horas seguidas sin que ninguna se dé vuelta
es un programa de ejecución. La racha es la firma de la orden partida, y la distribución de rachas es
lo que la memoria larga del flujo describe.

Las dos condiciones que faltan, cada una por una razón distinta y ninguna redundante con la otra:

1. **El precio tiene que haber cedido, pero poco.** Si durante la racha el precio no se movió nada en
   el sentido de la agresión, lo que hay del otro lado es un vendedor pasivo con tamaño que está
   absorbiendo, y entonces el que gana es él: esa es la lectura de absorción, es la que escribió F016
   (que nunca generó señales y por lo tanto nunca se juzgó) y es la lectura CONTRARIA a esta. La
   hipótesis exige explícitamente que el precio esté cediendo —al menos 0,2 del recorrido normal de k
   barras— porque eso dice que no hay pared: el libro se corre. Y exige que haya cedido MENOS de b
   veces ese recorrido normal, porque si ya se movió todo lo que se tenía que mover, el impacto ya
   está pagado y nos estamos subiendo al final del programa y no a la mitad. El estado que se opera
   es «el libro se corre despacio», que es distinto de «el libro no se mueve» y distinto de «el libro
   explotó».
2. **El interés abierto tiene que estar subiendo.** La agresión sostenida de un lado puede ser una
   orden madre que abre posición o pueden ser cortos cubriéndose. Importa la diferencia, y es la
   diferencia que explica por qué F009 (precio cayendo con el oi cayendo) no continuó: el flujo de
   cobertura tiene final CONOCIDO y cercano —se termina cuando se terminan los cortos que quedaban— y
   por lo tanto no predice continuación, mientras que una orden que abre tiene un tamaño remanente
   detrás que nadie en el libro conoce. El oi subiendo durante la racha es lo que separa a las dos.

Quién pierde del otro lado: el creador de mercado que le da liquidez a la orden madre hora tras hora
y acumula inventario del lado contrario, y el que fadea una orden institucional lenta creyendo que un
desequilibrio de varias horas ya se agotó. No se arbitra porque la ventaja exige entrar A FAVOR de un
flujo que ya movió el precio en contra de uno (pagar peor precio que el agresor original), sostener
el ruido de varias horas con el 0,12% de costo adentro, y aceptar que no se sabe cuánto queda de la
orden: la incertidumbre sobre el tamaño remanente es exactamente la prima que se cobra.

Stop y salida. El AEL es el piso de la racha: el precio por debajo del cual la orden madre no dejó
que el libro bajara en k horas, más un colchón de 1 ATR. Si se pierde, la ejecución terminó o nunca
fue una ejecución, y el mecanismo no tiene nada que decir. No hay objetivo: el final de una orden
madre no es un precio, es un momento que no se publica, así que la salida es un trailing a la misma
distancia que entrada→AEL y una vigencia larga como interruptor. La operación dura lo que dure el
programa de ejecución.

Costo del dato: el oi existe desde 2020-09 en BTC y 2021-12 en las otras siete, así que hay ~2 años
de entrenamiento en vez de 4. La racha de `tbuy` existe desde 2020-01, pero sin el oi no se puede
distinguir una orden que abre de una cobertura, y esa distinción es el mecanismo. Se paga.
"""
from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F045_rastro",
    "mecanismo": "Nadie ejecuta tamaño de una vez: una orden grande se parte y se trabaja durante horas o "
                 "días porque ejecutarla de golpe cuesta más que el movimiento buscado. De ahí sale la "
                 "propiedad más robusta de la microestructura: el SIGNO del flujo agresor tiene memoria "
                 "larga, con autocorrelación que decae como potencia y positiva días después (Lillo y "
                 "Farmer sobre el origen de la memoria larga en el flujo; Bouchaud y coautores sobre el "
                 "impacto cóncavo y su parte permanente). Si el flujo que viene es del mismo signo que el "
                 "ya visto y el impacto tiene componente permanente, el precio sigue cediendo mientras la "
                 "orden madre no termine. Se mide con una RACHA de k barras consecutivas de 1h con el mismo "
                 "agresor neto, no con un promedio de ventana (F004, F016, F023, F040 ya usaron promedios, "
                 "que no distinguen una hora violenta más siete neutras de ocho horas seguidas del mismo "
                 "lado): una hora de desequilibrio es una noticia, ocho seguidas son un programa de "
                 "ejecución. Dos condiciones más, por razones distintas. (1) El precio tiene que haber "
                 "cedido pero poco: si no cedió nada hay un pasivo con tamaño absorbiendo y gana él —esa es "
                 "la lectura de absorción, la de F016, que es la CONTRARIA de esta—; si ya cedió todo, el "
                 "impacto está pagado y nos subimos al final del programa. El estado es 'el libro se corre "
                 "despacio'. (2) El oi tiene que subir: la agresión sostenida puede ser una orden que abre "
                 "o cortos cubriéndose, y la diferencia explica por qué F009 no continuó —la cobertura tiene "
                 "final conocido y cercano, se acaba cuando se acaban los cortos, mientras que una orden "
                 "que abre tiene tamaño remanente que nadie conoce. Del otro lado pierden el creador de "
                 "mercado que le da liquidez hora tras hora y acumula inventario contrario, y el que fadea "
                 "una orden lenta creyendo que ya se agotó. No se arbitra porque obliga a entrar a favor de "
                 "un flujo que ya movió el precio en contra de uno y a sostener el ruido con el costo "
                 "adentro, sin saber cuánto queda de la orden: esa incertidumbre es la prima.",
    "regla": "En 1h: desequilibrio taker de cada barra = (2·tbuy − vol)/vol. Cuando se completan k barras "
             "CONSECUTIVAS con el mismo signo de desequilibrio, y durante esas k barras el precio cedió en "
             "el sentido de la agresión entre 0,2 y b veces el recorrido normal de k barras (ATR·√k), y el "
             "oi al cierre es al menos (1+g) veces el de k barras antes → entrar en la apertura siguiente a "
             "FAVOR del agresor. Stop: el extremo de la racha en contra (mínimo de las k barras en un "
             "largo) menos 1 ATR. Sin objetivo (el final de una orden madre no es un precio): trailing de "
             "tr ATR y vigencia de 10 días como interruptor.",
    "prediccion": "n entre 300 y 900 en las 8 monedas (oi desde 2020-09 en BTC y 2021-12 en el resto: ~2 "
                  "años de entrenamiento), ~30 operaciones por moneda y año. E > +0,35% neto por operación "
                  "en LOS DOS tramos, acierto 35-45% y payoff 1,8-2,2 R, con el reparto de salidas dominado "
                  "por el trailing y una cola derecha gruesa: la forma de una deriva que a veces sigue "
                  "muchas horas. R ≈ 3 ATR de 1h ≈ 2,1% en BTC, con el 0,12% de costo ≈ 6% de R. PF >= "
                  "1,15, SR/op >= 0,20, exceso sobre entradas al azar de igual dirección y duración > "
                  "+0,30% con p < 0,05 y en al menos 6 de las 8 monedas. Racha perdedora esperada ≈ "
                  "ln(600)/ln(1/0,60) ≈ 12, y hasta ~20 porque las 8 monedas comparten el flujo. Los dos "
                  "lados positivos: la memoria del flujo no tiene signo preferido, y si solo gana el largo "
                  "lo que se está cobrando es la deriva de la muestra, no la orden partida.",
    "refuta_si": "La mata que la expectativa no dependa de la racha: si k=2 rinde lo mismo que k=8, no hay "
                 "orden partida, hay momentum de flujo de una hora y los costos lo comen (es lo que pasó con "
                 "F001, F005, F006, F009, F020 y F022 en 1h). La mata que rinda MEJOR cuando el precio no "
                 "cedió nada: eso invertiría el mecanismo entero y pondría la razón del lado de la "
                 "absorción, o sea del lado pasivo, y habría que operar F016 y no esto. La mata que el "
                 "filtro de oi sea indiferente: si continuar da lo mismo con oi subiendo que con oi "
                 "cayendo, lo que persiste no es una orden que abre sino cualquier desequilibrio, y "
                 "entonces el argumento del tamaño remanente es falso. La mata que las operaciones mueran "
                 "por stop en más de la mitad de los casos —el piso de la racha debería contener mientras el "
                 "programa siga— y una racha perdedora muy por encima de 20 con R medio negativo.",
    "tf": "1h",
    "calentamiento": 300,
    "variantes": [{"k": 8, "b": 0.8, "g": 0.0, "tr": 4.0},
                  {"k": 6, "b": 0.8, "g": 0.0, "tr": 4.0},
                  {"k": 12, "b": 0.8, "g": 0.0, "tr": 4.0},
                  {"k": 8, "b": 0.8, "g": 0.0, "tr": 0.0}],
}

MIN_CEDE = 0.2          # el libro se corre: sin esto es absorción y gana el pasivo (lectura de F016)
COLCHON = 1.0           # 1 ATR por detrás del piso que la ejecución defendió
R_MIN = 1.5             # menos riesgo que esto y el 0,12% pesa demasiado en R
R_MAX = 6.0             # más que esto la racha no fue una ejecución ordenada
MAX_BARRAS = 240        # 10 días: interruptor de emergencia, no una duración


def senales(df, k, b, g, tr):
    """df: t (ms), o, h, l, c, vol, tbuy (volumen comprador taker) y derivados. Todo con barras <= i."""
    c, vol = df["c"], df["vol"]
    a = atr(df)
    imb = (2 * df["tbuy"] - vol) / vol.where(vol > 0)     # desequilibrio taker de la barra, en [-1, 1]
    lado = np.sign(imb)                                   # quién cruzó el spread en ESA hora

    # racha: barras consecutivas con el mismo agresor. Una barra sin dato (vol 0) corta la racha, no
    # la continúa. Solo mira hacia atrás: el grupo se abre en el último cambio de signo.
    corte = lado.ne(lado.shift(1))
    racha = lado.groupby(corte.cumsum()).cumcount() + 1

    deriva = np.log(c / c.shift(k))                       # lo que cedió el precio durante la racha
    escala = (a / c) * np.sqrt(k)                         # el recorrido NORMAL de k barras de esta moneda
    cede = (lado * deriva >= MIN_CEDE * escala) & (lado * deriva <= b * escala)
    # el flujo abrió posición (hay tamaño remanente detrás) y no cerró cortos (final conocido y cercano)
    nuevo = (df["oi"] / df["oi"].shift(k) - 1.0) >= g

    cond = (racha == k) & cede & nuevo

    cv, av, lv = c.to_numpy(float), a.to_numpy(float), lado.to_numpy(float)
    piso = df["l"].rolling(k).min().to_numpy(float)
    techo = df["h"].rolling(k).max().to_numpy(float)
    out = []
    for i in np.flatnonzero(cond.to_numpy()):
        i = int(i)
        d = 1 if lv[i] > 0 else -1
        ael = piso[i] if d > 0 else techo[i]              # el extremo que la ejecución no dejó perforar
        sl = ael - d * COLCHON * av[i]
        riesgo = abs(cv[i] - sl)
        if not (R_MIN * av[i] <= riesgo <= R_MAX * av[i]):
            continue
        out.append(Senal(i, d, sl=float(sl),
                         trail=float(tr * av[i]) if tr > 0 else None,
                         max_barras=MAX_BARRAS, tag="F045"))
    return out
