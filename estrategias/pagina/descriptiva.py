"""Lectura estadística descriptiva (temas de Estadística 1) para los informes por estrategia. Solo ENTRENAMIENTO.

Pedido del operador (17-nov-2026): leer cada estrategia con las herramientas del ramo — tendencia central (media,
mediana, moda), posición (cinco números, RIC), dispersión (desviación, coeficiente de variación), forma (asimetría,
curtosis), covarianza, correlación, R² y regresión lineal simple. Describe; no decide nada: el veredicto es del banco.

Las fórmulas siguen el formulario del ramo (varianza y covarianza poblacionales, ÷ N; β1 = cov(x,y) / σ(x)²). Los
cuartiles se calculan con datos sin agrupar (interpolación lineal). La asimetría y la curtosis son las MISMAS que usa
el banco en el Sharpe deflactado (metricas.resumen), así que esta sección explica en palabras por qué falla C3.

Lo usa `pagina/informe.py`: `bloque(d, I)` es la sección por estrategia, `meses(d)` va en los datos del índice y
`correlaciones(regs, I)` es la sección del índice. `I` es el módulo del informe (para sus funciones de formato).
"""
from __future__ import annotations

import math

import numpy as np

ANCHO_CLASE_R = 0.5          # mismas clases del histograma del informe


# ------------------------------------------------------------------ cálculo
def _pob(x: np.ndarray) -> tuple[float, float]:
    """Media y desviación poblacional (÷ N), como en el formulario."""
    m = float(x.mean())
    return m, float(math.sqrt(max(float((x * x).mean()) - m * m, 0.0)))


def moda_agrupada(x: np.ndarray, ancho: float = ANCHO_CLASE_R) -> float | None:
    """Moda de datos agrupados: Mo = Li + C · Δ1 / (Δ1 + Δ2), con clases de `ancho` (fórmula del ramo)."""
    if len(x) < 3:
        return None
    lo, hi = math.floor(x.min() / ancho) * ancho, math.ceil(x.max() / ancho) * ancho
    if hi <= lo:
        hi = lo + ancho
    bordes = np.arange(lo, hi + ancho / 2, ancho)
    n, _ = np.histogram(x, bins=bordes)
    i = int(np.argmax(n))
    d1 = n[i] - (n[i - 1] if i > 0 else 0)
    d2 = n[i] - (n[i + 1] if i + 1 < len(n) else 0)
    return float(bordes[i] + ancho * (d1 / (d1 + d2) if d1 + d2 > 0 else 0.5))


def regresion(x: np.ndarray, y: np.ndarray) -> dict | None:
    """Modelo lineal simple y = β0 + β1·x con las fórmulas del ramo; r de Pearson y R² = r²."""
    if len(x) < 3:
        return None
    mx, sx = _pob(x)
    my, sy = _pob(y)
    cov = float((x * y).mean()) - mx * my
    if sx == 0 or sy == 0:
        return None
    b1 = cov / sx ** 2
    r = cov / (sx * sy)
    return {"b0": my - b1 * mx, "b1": b1, "cov": cov, "r": r, "r2": r * r, "n": len(x)}


def _grupo(dic: dict) -> dict | None:
    """Estabilidad entre grupos (monedas o años): media de los netos por operación de cada grupo y su dispersión."""
    v = np.array([g["E"] for g in dic.values() if g.get("n")], float)
    if len(v) < 2:
        return None
    m, s = _pob(v)
    return {"k": len(v), "pos": int((v > 0).sum()), "media": m, "desv": s, "min": float(v.min()), "max": float(v.max()),
            "cv": s / abs(m) if abs(m) > 1e-12 else None}


def calcular(d: dict) -> dict:
    x = d["ops"]["neto"].to_numpy(float)                         # fracción del nocional por operación
    rr = d["rr"]                                                 # resultado en R (finitos)
    m, s = _pob(x)
    c5 = np.percentile(x, [0, 25, 50, 75, 100])
    c5r = np.percentile(rr, [0, 25, 50, 75, 100]) if len(rr) else None
    meses = d["meses_todos"]
    y = np.array([d["mes_suma"].get(k, 0.0) for k in meses], float)
    reg = regresion(np.arange(len(y), dtype=float), y)
    return {"n": len(x), "media": m, "desv": s, "var": s * s, "cv": s / abs(m) if abs(m) > 1e-12 else None,
            "c5": c5, "ric": float(c5[3] - c5[1]), "c5r": c5r, "ric_r": float(c5r[3] - c5r[1]) if c5r is not None else None,
            "moda_r": moda_agrupada(rr), "media_r": float(rr.mean()) if len(rr) else None,
            "asim": float(d["res"].get("asimetria", 0.0)), "curt": float(d["res"].get("curtosis", 3.0)),
            "monedas": _grupo(d["por_moneda"]), "anios": _grupo(d["por_anio"]),
            "tend": reg, "meses_n": len(y), "y_mes": y}


# ------------------------------------------------------------------ lecturas en palabras
def lect_centro(c: dict) -> tuple[str, str]:
    med, m = c["c5"][2], c["media"]
    if m > 0 and med <= 0:
        return ("no", "La media es positiva pero la mediana no: la operación típica pierde y el resultado lo sostienen "
                      "pocas operaciones grandes (mire «Sin lo mejor» en «Cuán firme es el resultado»).")
    if m > 0 and med > 0:
        return ("si", "Media y mediana positivas: la operación típica también gana.")
    if m <= 0 and med > 0:
        return ("no", "La mediana es positiva pero la media no: la mayoría gana poco y unas pocas pérdidas grandes se lo "
                      "comen todo.")
    return ("no", "Media y mediana negativas o nulas: la operación típica pierde.")


def lect_forma(asim: float, curt: float) -> tuple[str, str]:
    a = ("cola larga a la derecha (pocas ganancias grandes)" if asim > 0.5 else
         "cola larga a la izquierda (pocas pérdidas grandes)" if asim < -0.5 else "casi simétrica")
    k = ("colas pesadas: los extremos pesan mucho más que en una campana normal" if curt > 4 else
         "colas cercanas a las de una campana normal" if curt >= 2 else "colas más livianas que una normal")
    return a, k


def lect_cv(cv: float | None) -> str:
    if cv is None:
        return "no se calcula (media cero)"
    if cv > 10:
        return "no informativo: la media está casi en cero y el CV se dispara; mirar la desviación o el RIC"
    if cv > 1:
        return "la dispersión supera a la media: el resultado de cada operación es muy incierto"
    return "dispersión menor que la media"


def lect_grupo(g: dict | None, que: str) -> str:
    if not g:
        return "un solo grupo: no hay con qué comparar"
    base = f"{g['pos']} de {g['k']} {que} con neto por operación positivo"
    if g["cv"] is None or g["cv"] > 10:
        return base + "; la media entre grupos está casi en cero, así que el CV no informa"
    if g["cv"] > 1:
        return base + f"; dispersión entre {que} mayor que su media (CV {g['cv'] * 100:.0f} %): resultado desparejo"
    return base + f"; dispersión entre {que} menor que su media (CV {g['cv'] * 100:.0f} %): resultado parejo"


def lect_tend(t: dict | None, I) -> str:
    if not t:
        return "sin datos suficientes para la recta"
    dir_ = "mejorando" if t["b1"] > 0 else "empeorando"
    fuerza = ("el tiempo explica casi nada de la variación mensual" if t["r2"] < 0.05 else
              "el tiempo explica una parte pequeña" if t["r2"] < 0.20 else "el tiempo explica una parte importante")
    return (f"La recta sube {I.num(abs(t['b1']) * 100 * 12, 2)} puntos por año en el resultado mensual "
            f"({dir_}); R² = {I.num(t['r2'] * 100, 1)} %: {fuerza}." if t["b1"] > 0 else
            f"La recta baja {I.num(abs(t['b1']) * 100 * 12, 2)} puntos por año en el resultado mensual "
            f"({dir_}); R² = {I.num(t['r2'] * 100, 1)} %: {fuerza}.")


# ------------------------------------------------------------------ SVG: caja (cinco números)
def svg_caja(rr: np.ndarray, I) -> str:
    if len(rr) < 5:
        return ""
    q0, q1, q2, q3, q4 = np.percentile(rr, [0, 25, 50, 75, 100])
    ric = q3 - q1
    bi, bs = max(q0, q1 - 1.5 * ric), min(q4, q3 + 1.5 * ric)
    fi, fs = int((rr < q1 - 1.5 * ric).sum()), int((rr > q3 + 1.5 * ric).sum())
    lo, hi = math.floor(min(bi, -1.5)), math.ceil(max(bs, 2.5))
    W, H, ml, mr = 820, 110, 20, 20
    X = lambda v: ml + (min(max(v, lo), hi) - lo) / (hi - lo) * (W - ml - mr)
    g = [f'<line class="base" x1="{X(0):.1f}" x2="{X(0):.1f}" y1="14" y2="78"/>']
    for t in range(int(lo), int(hi) + 1):
        g.append(f'<text class="eje" x="{X(t):.1f}" y="96" text-anchor="middle">{I.num(t, 0, True) if t else "0"} R</text>')
    g.append(f'<line x1="{X(bi):.1f}" x2="{X(q1):.1f}" y1="46" y2="46" stroke="var(--muted)"/>'
             f'<line x1="{X(q3):.1f}" x2="{X(bs):.1f}" y1="46" y2="46" stroke="var(--muted)"/>'
             f'<line x1="{X(bi):.1f}" x2="{X(bi):.1f}" y1="36" y2="56" stroke="var(--muted)"/>'
             f'<line x1="{X(bs):.1f}" x2="{X(bs):.1f}" y1="36" y2="56" stroke="var(--muted)"/>'
             f'<rect x="{X(q1):.1f}" y="26" width="{max(X(q3) - X(q1), 1):.1f}" height="40" fill="var(--accent)" opacity=".18" '
             f'stroke="var(--accent)"><title>Q1 {I.num(q1, 2, True)} R · Q3 {I.num(q3, 2, True)} R · RIC {I.num(ric, 2)} R</title></rect>'
             f'<line x1="{X(q2):.1f}" x2="{X(q2):.1f}" y1="26" y2="66" stroke="var(--accent)" stroke-width="3">'
             f'<title>Mediana {I.num(q2, 2, True)} R</title></line>'
             f'<circle cx="{X(float(rr.mean())):.1f}" cy="46" r="5" fill="var(--warn)"><title>Media {I.num(float(rr.mean()), 2, True)} R</title></circle>')
    if fi:
        g.append(f'<text class="eje" x="{ml}" y="12">{fi} atípicas abajo</text>')
    if fs:
        g.append(f'<text class="eje" x="{W - mr}" y="12" text-anchor="end">{fs} atípicas arriba</text>')
    return (f'<div class="grafico"><svg viewBox="0 0 {W} {H}" role="img" aria-label="Diagrama de caja del resultado en R">'
            + "".join(g) + "</svg></div>"
            '<p class="sub">Caja = del primer al tercer cuartil (la mitad central de las operaciones); raya gruesa = mediana; '
            'punto = media; bigotes hasta 1,5 RIC; lo que queda fuera son operaciones atípicas.</p>')


# ------------------------------------------------------------------ HTML de la sección
def bloque(d: dict, I) -> str:
    c = calcular(d)
    p = lambda v, dec=3: I.pct(v, dec)
    cl, fr = lect_centro(c)
    asim_t, curt_t = lect_forma(c["asim"], c["curt"])
    moda = c["moda_r"]
    tarj = I.tarjetas([
        ("Media por operación", p(c["media"]), "promedio aritmético", I._signo(c["media"])),
        ("Mediana por operación", p(c["c5"][2]), "la operación del medio", I._signo(c["c5"][2])),
        ("Moda (en R)", I.num(moda, 2, True) + " R" if moda is not None else "—", "clase más frecuente, datos agrupados"),
        ("Rango intercuartílico", I.num(c["ric"] * 100, 2, False, " pp"), "ancho de la mitad central"),
    ])
    q = c["c5"]
    filas5 = [["Neto por operación (%)"] + [p(v, 2) for v in q] + [I.num(c["ric"] * 100, 2, False, " pp")]]
    if c["c5r"] is not None:
        filas5.append(["Resultado en R"] + [I.num(v, 2, True) for v in c["c5r"]] + [I.num(c["ric_r"], 2)])
    cinco = I.tabla(["", "Mínimo", "Q1", "Mediana", "Q3", "Máximo", "RIC (Q3 − Q1)"], filas5)
    disp = I.tabla(["Medida", "Valor", "Lectura"], [
        ["Desviación estándar", I.num(c["desv"] * 100, 3, False, " pp"), "cuánto se aleja, en promedio, una operación de la media"],
        ["Coeficiente de variación", f'{I.num(c["cv"] * 100, 0)} %' if c["cv"] is not None else "—", I.e(lect_cv(c["cv"]))],
        ["Asimetría", I.num(c["asim"], 2, True), I.e(asim_t)],
        ["Curtosis (normal = 3)", I.num(c["curt"], 2), I.e(curt_t)],
    ], izq=[0, 2])
    nota_c3 = ('<p class="sub">La asimetría y la curtosis son las mismas que usa el banco en el Sharpe deflactado (C3). Con colas '
               'pesadas o asimetría negativa el banco exige más, porque el resultado depende de pocos extremos.</p>')
    gm, ga = c["monedas"], c["anios"]
    fil_g = []
    for nom, g, que in (("Entre monedas", gm, "monedas"), ("Entre años", ga, "años")):
        if g:
            fil_g.append([nom, p(g["media"]), I.num(g["desv"] * 100, 3, False, " pp"), f'{p(g["min"], 2)} a {p(g["max"], 2)}',
                          f'{g["pos"]} de {g["k"]}', I.e(lect_grupo(g, que))])
    grupos = (I.tabla(["", "Media de los grupos", "Desviación", "Peor a mejor", "Positivos", "Lectura"], fil_g, izq=[0, 5])
              if fil_g else '<p class="vacio">Un solo grupo.</p>')
    t = c["tend"]
    tend = ""
    if t:
        tend = (I.tabla(["β0 (intercepto)", "β1 (pendiente por mes)", "Covarianza (mes × puntos)","r de Pearson", "R²"],
                        [[I.num(t["b0"] * 100, 3, True, " pts"), I.num(t["b1"] * 100, 4, True, " pts"),
                          I.num(t["cov"] * 100, 2, True), I.num(t["r"], 3, True), f'{I.num(t["r2"] * 100, 1)} %']], izq=[])
                + f'<p class="aviso si">{I.e(lect_tend(t, I))}</p>'
                + f'<p class="sub">y = resultado neto de cada mes (puntos), x = número del mes (0 = {I.e(d["meses_todos"][0])}); '
                  f'{c["meses_n"]} meses, los meses sin operaciones cuentan como 0. Una pendiente negativa avisa que la estrategia '
                  f'se va apagando dentro del entrenamiento. Correlación no es causalidad: el tiempo no causa nada, solo resume la deriva.</p>')
    return I.sec("descriptiva", "Lectura estadística descriptiva",
                 "Las medidas de Estadística 1 aplicadas al resultado por operación: dónde está el centro, cuánto se dispersa, "
                 "qué forma tiene y si cambia con el tiempo. Describen; no prueban que haya ventaja (eso lo decide el banco).",
                 tarj + f'<p class="aviso {cl}">{I.e(fr)}</p>'
                 + "<h3>Cinco números</h3>" + cinco + svg_caja(d["rr"], I)
                 + "<h3>Dispersión y forma</h3>" + disp + nota_c3
                 + "<h3>Estabilidad entre monedas y entre años</h3>" + grupos
                 + ("<h3>Tendencia en el tiempo (regresión lineal simple)</h3>" + tend if tend else ""))


# ------------------------------------------------------------------ índice: correlación entre estrategias
def meses(d: dict) -> dict:
    """Resultado neto por mes (fracción del nocional) en todos los meses de entrenamiento; 0 si no operó."""
    return {k: round(float(d["mes_suma"].get(k, 0.0)), 7) for k in d["meses_todos"]}


def correlaciones(regs: list, I) -> str:
    rs = [r for r in regs if r.get("mes")]
    if len(rs) < 2:
        return ""
    ks = sorted(set().union(*(r["mes"].keys() for r in rs)))
    Y = [np.array([r["mes"].get(k, 0.0) for k in ks], float) for r in rs]
    n = len(rs)
    M = np.ones((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            g = regresion(Y[i], Y[j])
            M[i, j] = M[j, i] = g["r"] if g else 0.0
    tot = float(M.sum())
    n_ef = n * n / tot if tot > 0 else None
    cab = [""] + [r["nombre"].split("_")[0] for r in rs]
    filas = []
    for i, r in enumerate(rs):
        fila = [I.e(r["nombre"])]
        for j in range(n):
            v = M[i, j]
            if i == j:
                fila.append("—")
                continue
            a = min(abs(v), 1.0) * 0.55
            col = f"rgba(176,42,42,{a:.2f})" if v > 0 else f"rgba(26,107,42,{a:.2f})"
            fila.append(f'<span style="display:inline-block;min-width:52px;padding:1px 6px;border-radius:4px;background:{col}">'
                        f'{I.num(v, 2, True)}</span>')
        filas.append(fila)
    pares = sorted(((M[i, j], rs[i]["nombre"], rs[j]["nombre"]) for i in range(n) for j in range(i + 1, n)), reverse=True)
    alto = [f"{a} y {b} (r {I.num(v, 2, True)})" for v, a, b in pares if v >= 0.5]
    lect = ("Ningún par se mueve muy junto (r ≥ 0,5): cada estrategia aporta información propia." if not alto else
            "Se mueven juntas: " + "; ".join(alto) + ". Tenerlas a la vez se parece más a tener una sola.")
    nef = (f'N efectivo ≈ {I.num(n_ef, 1)} de {n}: cuántas estrategias independientes equivalen a estas, '
           f'según sus correlaciones (n² ÷ Σ r).') if n_ef else ""
    return (f'<section id="correlacion"><h2>Correlación entre estrategias</h2><p class="lead">r de Pearson entre los resultados '
            f'mensuales de entrenamiento ({len(ks)} meses; un mes sin operaciones cuenta como 0). Rojo: suben y bajan juntas; '
            f'verde: se compensan. r² × 100 es el porcentaje de variación que comparten.</p>'
            + I.tabla(cab, filas, izq=[0]) + f'<p class="aviso si">{I.e(lect)}</p>'
            + (f'<p class="sub">{I.e(nef)} Correlación no es causalidad: dos estrategias pueden moverse juntas porque las '
               f'mueve lo mismo (el mercado de BTC), no porque una dependa de la otra.</p>' if nef else "") + "</section>")


GLOSARIO = [
    ("Mediana", "La operación del medio al ordenarlas de peor a mejor. Si la media es positiva y la mediana negativa, el "
                "resultado depende de pocas operaciones grandes."),
    ("Moda (datos agrupados)", "Centro de la clase de 0,5 R con más operaciones, corregido con Mo = Li + C·Δ1/(Δ1+Δ2)."),
    ("Cinco números y RIC", "Mínimo, primer cuartil, mediana, tercer cuartil y máximo. RIC = Q3 − Q1: el ancho de la mitad central."),
    ("Desviación y coeficiente de variación", "Desviación estándar poblacional (÷ N) y CV = desviación ÷ |media|. El CV no "
                                              "sirve cuando la media está cerca de cero."),
    ("Asimetría y curtosis", "Forma de la distribución del resultado. Curtosis sobre 3 = colas más pesadas que una normal. "
                             "Son las mismas que usa el banco en el Sharpe deflactado."),
    ("Correlación r y R²", "r de Pearson = cov(x,y) ÷ (σx·σy), entre −1 y 1; R² = r² es la parte de la variación que comparten. "
                           "No indica causa."),
    ("Regresión lineal simple", "y = β0 + β1·x con β1 = cov(x,y) ÷ σx² y β0 = ȳ − β1·x̄. En el informe, x es el mes y y el "
                                "resultado de ese mes."),
]
