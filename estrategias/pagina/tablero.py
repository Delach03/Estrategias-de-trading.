"""Tablero del laboratorio (papel, sin dinero): una página con lo que está pasando, para leer sin ser programador.

    python -X utf8 -B -m estrategias.pagina.tablero [--abrir]     # escribe estrategias/vivo/tablero.html

Solo LEE (criterio.leer, banco.catalogo, fabrica.control, arbitro.integridad, laboratorio.json). No evalúa, no abre
operaciones, no lanza la fábrica. De cada hipótesis del banco muestra solo el tramo de ENTRENAMIENTO. Sin JavaScript,
sin recursos externos."""
import html as _h
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from estrategias import arbitro, banco, criterio, fabrica

SEMANA_MS = 7 * 86_400_000
SEMANAS_ENTRENAMIENTO = 208          # el entrenamiento cubre ~208 semanas: n/208 = operaciones por semana esperadas
PIE = "Papel, sin dinero. Nada de esto es una orden ni una recomendación."
TUBERIA = "OP_COMBINADO"
SIN = '<p class="vacio">Sin datos.</p>'


# ------------------------------------------------------------------ ayudantes
def e(x) -> str:
    return _h.escape("" if x is None else str(x), quote=True)


def ok(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def num(x, d=2, signo=False, suf="") -> str:
    if not ok(x):
        return "—"
    return (f"{x:+.{d}f}" if signo else f"{x:.{d}f}") + suf


def coma(s: str) -> str:
    return s.replace(".", ",")


def pct(x, d=2) -> str:
    return coma(num(x * 100, d, True, " %")) if ok(x) else "—"


def pval(p) -> str:
    return "—" if not ok(p) else ("&lt; 0,001" if p < 0.001 else coma(f"{p:.3f}"))


def fecha(ms, hora=True) -> str:
    if not ok(ms) or ms <= 0:
        return "—"
    return datetime.fromtimestamp(ms / 1000).strftime("%d-%m-%Y %H:%M" if hora else "%d-%m-%Y")


def corto(txt, n=170) -> str:
    t = " ".join(str(txt or "").split())
    if len(t) <= n:
        return t
    return t[:n].rsplit(" ", 1)[0] + "…"


def leer(nombre):
    try:
        return criterio.leer(nombre) or []
    except Exception:
        return []


def seccion_html(titulo, intro, f):
    """Cada sección en su propio try/except: si falla, dice «sin datos» y el resto se dibuja."""
    try:
        cuerpo = f()
    except Exception:
        cuerpo = SIN
    lead = f'<p class="lead">{e(intro)}</p>' if intro else ""
    return f"<section><h2>{e(titulo)}</h2>{lead}{cuerpo}</section>"


# ------------------------------------------------------------------ datos
def lab() -> dict:
    try:
        return json.loads((Path(criterio.VIVO) / "laboratorio.json").read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def regimen_hoy():
    """(régimen, retorno a 90 días) con la misma regla que fabrica.necesidad(); (None, None) si no hay datos."""
    try:
        import pandas as pd
        from estrategias import metricas
        d1 = criterio.klines("BTCUSDT", "1d", 120)
        c = d1["c"].to_numpy(float)
        cambio = float(c[-1] / c[-91] - 1)
        reg = str(metricas.tramo_90d(pd.Series([criterio._ahora_ms()]), d1).iloc[0])
        return (reg if reg in ("ALCISTA", "BAJISTA", "LATERAL") else None), cambio
    except Exception:
        return None, None


def entrenamiento(r):
    try:
        return fabrica._diag_entrenamiento(r) or {}
    except Exception:
        return {}


def stats_papel(nombre, desde_ms, ahora, cierres, aperturas):
    cs = sorted((c for c in cierres if c.get("estrategia") == nombre and c.get("estado") == "ok"
                 and (c.get("t_entrada") or 0) >= (desde_ms or 0)), key=lambda c: c.get("t_cierre") or 0)
    ids = {c.get("id") for c in cierres}
    abiertas = [a for a in aperturas if a.get("estrategia") == nombre and a.get("id") not in ids]
    rs = [c["r"] for c in cs if ok(c.get("r"))]
    meses = {}
    for c in cs:
        if ok(c.get("r")) and ok(c.get("t_cierre")):
            m = datetime.fromtimestamp(c["t_cierre"] / 1000).strftime("%Y-%m")
            meses[m] = meses.get(m, 0.0) + c["r"]
    return {"n": len(rs), "abiertas": len(abiertas), "r_total": sum(rs),
            "r_medio": sum(rs) / len(rs) if rs else None,
            "peor_mes": min(meses.values()) if meses else None,
            "semanas": (ahora - desde_ms) / SEMANA_MS if ok(desde_ms) else None}


# ------------------------------------------------------------------ A. cabecera
def indicadores(L, reg, cambio, ahora):
    items = []
    if reg:
        items.append(("Mercado de BTC hoy", reg, f"retorno a 90 días {pct(cambio, 1)}"))
    else:
        items.append(("Mercado de BTC hoy", "sin dato", "no se pudo calcular"))
    try:
        prob = arbitro.integridad()
        items.append(("Archivos firmados", "correcta" if not prob else "REVISAR ⚠",
                      "ninguna diferencia" if not prob else corto("; ".join(map(str, prob)), 80)))
    except Exception:
        items.append(("Archivos firmados", "sin dato", ""))
    try:
        c = fabrica.control()
        runs = leer("fabrica")
        ult = max(runs, key=lambda r: r.get("t_ms") or 0) if runs else None
        sub = f"quedan {int(c.get('tanda') or 0)} corridas en la tanda"
        if ult:
            sub += f"; última {fecha(ult['t_ms'])}, costo {coma(num((ult.get('propuesta') or {}).get('costo_usd'), 2))} USD"
        items.append(("Fábrica", "en pausa" if c.get("pausada") else "activa", sub))
    except Exception:
        items.append(("Fábrica", "sin dato", ""))
    ev = [v.get("evaluado_ms") for v in L.values() if isinstance(v, dict) and ok(v.get("evaluado_ms"))]
    items.append(("Última evaluación del árbitro", fecha(max(ev)) if ev else "sin dato",
                  coma(f"hace {(ahora - max(ev)) / 3_600_000:.1f} h") if ev else ""))
    return "".join(f'<div class="ind"><span class="et">{e(a)}</span><b class="num">{e(b)}</b><span class="sub">{e(c)}</span></div>'
                   for a, b, c in items)


# ------------------------------------------------------------------ B. tarjetas
def tarjeta(nombre, cfg, L, reg, ahora, cierres, aperturas, registros, tuberia=False):
    ev = L.get(nombre, {}) if isinstance(L.get(nombre), dict) else {}
    desde = ev.get("desde_ms") or cfg.get("desde_ms")
    s = stats_papel(nombre, desde, ahora, cierres, aperturas)
    sec = cfg.get("seccion")
    r = registros.get(nombre) or {}
    if tuberia:
        mercado, aviso, clase = "cualquiera (prueba de tubería)", "Opera siempre que haya señal", "si"
    elif sec in banco.SECCIONES:
        need = banco.SECCIONES[sec][0]
        mercado = f"{sec} → BTC {need.lower()}"
        if reg is None:
            aviso, clase = "Mercado de hoy desconocido", "no"
        elif reg == need:
            aviso, clase = "✓ Hoy puede operar", "si"
        else:
            aviso, clase = f"✗ Hoy no opera: espera mercado {need.lower()}", "no"
    else:
        mercado, aviso, clase = "cualquiera", "✓ Hoy puede operar (no depende del mercado)", "si"
    n = s["n"]
    sig = next((k for k in arbitro.REVISIONES if k > n), None)
    previo = max([k for k in arbitro.REVISIONES if k <= n], default=0)
    if sig:
        frac = (n - previo) / (sig - previo)
        barra = (f'<div class="barra" role="img" aria-label="{n} de {sig} operaciones"><i style="width:{max(0, min(1, frac)) * 100:.0f}%"></i></div>'
                 f'<span class="sub">{n} de {sig} operaciones para la próxima revisión</span>')
    else:
        barra = f'<span class="sub">{n} operaciones: ya pasó todas las revisiones</span>'
    rev = ev.get("revisiones") or (ev.get("metricas") or {}).get("revisiones") or {}
    revtxt = "; ".join((f"a las {k}: omitida, {v.get('omitida')}" if v.get("omitida") else f"a las {k}: p = {pval(v.get('p'))}")
                       for k, v in sorted(rev.items(), key=lambda kv: int(kv[0]))
                       if isinstance(v, dict)) or "ninguna revisión hecha todavía"
    x = entrenamiento(r) if r else {}
    res = x.get("resumen") or {}
    if res:
        ref = (f'ganancia media {pct(res.get("expectativa"))} por operación; '
               f'{coma(num((res.get("n") or 0) / SEMANAS_ENTRENAMIENTO, 1))} operaciones por semana esperadas '
               f'({e(res.get("n"))} en entrenamiento); p contra el azar {pval(x.get("p_nulo"))}')
    else:
        ref = "sin referencia de entrenamiento"

    def fila(txt, estado, det=""):
        mk = {"ok": "✓", "mal": "✗", "falta": "falta"}[estado]
        d = f' <span class="sub">({e(det)})</span>' if det else ""
        return f'<li class="{estado}"><span class="mk">{mk}</span> {e(txt)}{d}</li>'
    sem = s["semanas"]
    rq = [fila("8 semanas en papel", "ok" if ok(sem) and sem >= arbitro.SEMANAS_MIN else "falta", f"van {coma(num(sem, 1))}"),
          fila(f"{arbitro.N_MIN} operaciones cerradas", "ok" if n >= arbitro.N_MIN else "falta", f"van {n}"),
          fila("R medio positivo", "falta" if s["r_medio"] is None else ("ok" if s["r_medio"] > 0 else "mal"),
               coma(num(s["r_medio"], 3, True)))]
    cruces = [k for k, v in rev.items() if isinstance(v, dict) and ok(v.get("p")) and v["p"] < arbitro.P_REVISION
              and (v.get("r_medio") or 0) > 0]
    hechas = len(rev)
    rq.append(fila(f"una revisión con p < {coma(str(arbitro.P_REVISION))}",
                   "ok" if cruces else ("mal" if hechas >= len(arbitro.REVISIONES) else "falta"),
                   f"cruzó en la de {min(cruces, key=int)}" if cruces else f"{hechas} de {len(arbitro.REVISIONES)} revisiones hechas"))
    pm = s["peor_mes"]
    rq.append(fila(f"ningún mes peor que {arbitro.MES_MIN:.0f} R".replace(".", ","),
                   "falta" if pm is None else ("ok" if pm > arbitro.MES_MIN else "mal"), coma(num(pm, 2, True, " R"))))
    estado = ev.get("estado") or "sin evaluar"
    cuando = (f' <span class="sub">(evaluación del {fecha(ev["evaluado_ms"])}; las operaciones de arriba '
              f'están al día)</span>' if ok(ev.get("evaluado_ms")) else "")
    motivo = ev.get("motivo") or ""
    marca = '<span class="ins">prueba de tubería (no es candidata)</span>' if tuberia else ""
    return f"""<article class="tarjeta{' tub' if tuberia else ''}">
<header><h3>{e(nombre)}</h3>{marca}</header>
<p class="que">{e(corto(r.get('mecanismo')) or ('Opera señales de setups clásicos sin una hipótesis detrás: sirve solo para comprobar que el papel abre y cierra operaciones.' if tuberia else 'Sin descripción disponible.'))}</p>
<p class="aviso {clase}">{e(aviso)}</p>
<dl class="kv">
<div><dt>Temporalidad</dt><dd>{e(cfg.get('tf') or '1h')}</dd></div>
<div><dt>Opera en</dt><dd>{e(mercado)}</dd></div>
<div><dt>En papel desde</dt><dd class="num">{fecha(desde, False)} · {e(coma(num(sem, 1)))} de 8 semanas</dd></div>
<div><dt>Operaciones</dt><dd class="num">{n} cerradas · {s['abiertas']} abiertas</dd></div>
<div><dt>R medio / R total</dt><dd class="num">{e(coma(num(s['r_medio'], 3, True)))} / {e(coma(num(s['r_total'], 2, True)))}</dd></div>
</dl>
<div class="avance">{barra}</div>
<p class="est"><b>Árbitro: {e(estado)}.</b> {e(motivo)}{cuando}<br><span class="sub">Revisiones: {e(revtxt)}</span></p>
<p class="ref"><span class="sub">Referencia de entrenamiento:</span> {ref}</p>
<ul class="req">{''.join(rq)}</ul>
</article>"""


def sec_tarjetas(L, reg, ahora):
    cierres, aperturas = leer("papel_cierres"), leer("papel")
    registros = {r.get("nombre"): r for r in leer("banco")}
    out = [tarjeta(c["nombre"], c, L, reg, ahora, cierres, aperturas, registros) for c in banco.catalogo()]
    if not out:
        out.append('<p class="vacio">No hay estrategias en el catálogo todavía.</p>')
    return f'<div class="rejilla">{"".join(out)}</div>'


def sec_tuberia(L, reg, ahora):
    """29-nov (operador: «me confundía»): la prueba de tubería va aparte, plegada y fuera de la curva y los totales."""
    cierres, aperturas = leer("papel_cierres"), leer("papel")
    if not (TUBERIA in L or any(a.get("estrategia") == TUBERIA for a in aperturas)):
        return '<p class="vacio">No hay prueba de tubería activa.</p>'
    cfg = {"tf": "1h", "desde_ms": (L.get(TUBERIA) or {}).get("desde_ms")}
    t = tarjeta(TUBERIA, cfg, L, reg, ahora, cierres, aperturas, {}, tuberia=True)
    ids = {c.get("id") for c in cierres}
    ab = [a for a in aperturas if a.get("estrategia") == TUBERIA and a.get("id") not in ids]
    cs = [c for c in cierres if c.get("estrategia") == TUBERIA and c.get("estado") == "ok"]
    return (f'<details><summary>Ver la prueba de tubería ({len(cs)} cerradas, {len(ab)} abiertas)</summary>'
            f'<div class="rejilla">{t}</div>{lista_cerradas(TUBERIA, cs, abierta=False)}</details>')


# ------------------------------------------------------------------ C. curva
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4", "#6250d6", "#eda100"]
DASH = ["", "6 3", "2 3", "8 3 2 3", "1 4", "10 4"]


def _da(d):
    return f' stroke-dasharray="{d}"' if d else ""


def sec_curva():
    cierres = [c for c in leer("papel_cierres") if c.get("estado") == "ok" and ok(c.get("r")) and ok(c.get("t_cierre"))
               and c.get("estrategia") != TUBERIA]                  # la prueba de tubería no es resultado
    if not cierres:
        return SIN
    cierres.sort(key=lambda c: c["t_cierre"])
    por = {}
    for c in cierres:
        por.setdefault(c["estrategia"], []).append(c)
    series, notas = [], []
    for nm, cs in por.items():
        if len(cs) < 2:
            notas.append(f"{nm}: con {len(cs)} cierre no se dibuja.")
            continue
        acc, pts = 0.0, []
        for c in cs:
            acc += c["r"]
            pts.append((c["t_cierre"], acc))
        series.append((nm, pts))
    try:
        sin_cierres = [c["nombre"] for c in banco.catalogo() if c["nombre"] not in por]
    except Exception:
        sin_cierres = []
    if sin_cierres:
        notas.append("Todavía sin cierres: " + ", ".join(sin_cierres) + ".")
    acc, tot = 0.0, []
    for c in cierres:
        acc += c["r"]
        tot.append((c["t_cierre"], acc))
    if len(tot) < 2:
        return "<p class='vacio'>Hay menos de 2 cierres en total: aún no se puede dibujar la curva.</p>"
    todas = [("Total", tot)] + series
    xs = [t for _, p in todas for t, _ in p]
    ys = [y for _, p in todas for _, y in p] + [0.0]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    pad = (y1 - y0) * 0.08 or 1
    y0, y1 = y0 - pad, y1 + pad
    W, H, ml, mr, mt, mb = 760, 320, 52, 100, 14, 34

    def X(t): return ml + (t - x0) / ((x1 - x0) or 1) * (W - ml - mr)
    def Y(v): return mt + (y1 - v) / (y1 - y0) * (H - mt - mb)
    g = []
    paso = max(1, round((y1 - y0) / 5))
    v = math.ceil(y0 / paso) * paso
    while v <= y1:
        g.append(f'<line class="rej" x1="{ml}" x2="{W - mr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text class="eje" x="{ml - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:+.0f}</text>')
        v += paso
    g.append(f'<line class="base" x1="{ml}" x2="{W - mr}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    for i in range(5):
        t = x0 + (x1 - x0) * i / 4
        g.append(f'<text class="eje" x="{X(t):.1f}" y="{H - 12}" text-anchor="middle">{e(datetime.fromtimestamp(t / 1000).strftime("%d-%m %Hh"))}</text>')
    leyenda = []
    for i, (nm, p) in enumerate(todas):
        col = "var(--ink)" if nm == "Total" else COL[(i - 1) % len(COL)]
        da = "" if nm == "Total" else DASH[(i - 1) % len(DASH)]
        d = " ".join(f"{'M' if k == 0 else 'L'}{X(t):.1f} {Y(y):.1f}" for k, (t, y) in enumerate(p))
        w = 2.6 if nm == "Total" else 2
        g.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linejoin="round"{_da(da)}>'
                 f'<title>{e(nm)}: {p[-1][1]:+.2f} R</title></path>')
        g.append(f'<circle cx="{X(p[-1][0]):.1f}" cy="{Y(p[-1][1]):.1f}" r="4" fill="{col}" stroke="var(--surface)" stroke-width="2"/>')
        g.append(f'<text class="dir" x="{X(p[-1][0]) + 8:.1f}" y="{Y(p[-1][1]) + 4 + (-9 if nm != "Total" else 0):.1f}">{e(nm[:12])} {coma(f"{p[-1][1]:+.1f}")}</text>')
        leyenda.append(f'<li><svg width="30" height="10" aria-hidden="true"><line x1="0" x2="30" y1="5" y2="5" stroke="{col}" '
                       f'stroke-width="3"{_da(da)}/></svg> {e(nm)} <span class="num">{coma(f"{p[-1][1]:+.2f}")} R</span> '
                       f'<span class="sub">({len(por.get(nm, tot)) if nm != "Total" else len(tot)} cierres)</span></li>')
    svg = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="R acumulado en papel a lo largo del tiempo, por estrategia y total">'
           + "".join(g) + "</svg>")
    filas = "".join(f"<tr><td>{e(nm)}</td><td class=num>{len(p)}</td><td class=num>{p[-1][1]:+.2f}</td></tr>" for nm, p in todas)
    tabla = ('<details><summary>Ver como tabla</summary><div class="scroll"><table><thead><tr><th>Serie</th><th>Cierres</th>'
             f'<th>R acumulado</th></tr></thead><tbody>{filas}</tbody></table></div></details>')
    notas.append("La prueba de tubería no entra en esta curva ni en el total: está aparte, al final de la página.")
    return (f'<ul class="leyenda">{"".join(leyenda)}</ul><div class="grafico">{svg}</div>'
            + "".join(f'<p class="sub">{e(n)}</p>' for n in notas) + tabla)


# ------------------------------------------------------------------ D. operaciones
def lado(d):
    return "LARGO ▲" if d == 1 else "CORTO ▼" if d == -1 else "—"


NOM_SALIDA = {"TP": "objetivo (TP)", "SL": "stop (SL)", "TIEMPO": "tiempo", "TRAIL": "stop móvil"}


def _motivo(c):
    a, b = c.get("motivo_a"), c.get("motivo_b")
    return NOM_SALIDA.get(a, a) if a == b else f"{NOM_SALIDA.get(a, a)} / {NOM_SALIDA.get(b, b)}"


def lista_cerradas(nombre, cs, abierta=False):
    """Todas las cerradas de una estrategia, la más reciente arriba, plegadas bajo un resumen (29-nov, pedido del operador)."""
    cs = sorted(cs, key=lambda c: c.get("t_cierre") or 0, reverse=True)
    rs = [c["r"] for c in cs if ok(c.get("r"))]
    gan = sum(r > 0 for r in rs)
    res = (f"{e(nombre)} — {len(cs)} cerradas · R total {coma(num(sum(rs), 2, True))} · R medio "
           f"{coma(num(sum(rs) / len(rs), 3, True)) if rs else '—'} · ganadoras {gan} de {len(rs)}")
    if not cs:
        return f'<details><summary>{e(nombre)} — sin operaciones cerradas todavía</summary></details>'
    filas = "".join(
        f"<tr><td>{e(c.get('id'))}</td><td>{e(c.get('simbolo'))}</td><td>{lado(c.get('dir'))}</td>"
        f"<td class=num>{fecha(c.get('t_entrada'))}</td><td class=num>{fecha(c.get('t_cierre'))}</td>"
        f"<td class=num>{e(num(c.get('entrada'), 4))}</td><td class=num>{pct(c.get('neto'))}</td>"
        f"<td class=num>{e(coma(num(c.get('r'), 2, True)))} {'▲' if (c.get('r') or 0) > 0 else '▼'}</td>"
        f"<td>{e(_motivo(c))}</td></tr>" for c in cs)
    return (f'<details{" open" if abierta else ""}><summary>{res}</summary><div class="scroll"><table><thead><tr>'
            '<th>Id</th><th>Moneda</th><th>Lado</th><th>Entrada</th><th>Cierre</th><th>Precio de entrada</th>'
            f'<th>Resultado</th><th>R</th><th>Salida</th></tr></thead><tbody>{filas}</tbody></table></div></details>')


def sec_operaciones():
    aperturas, cierres = leer("papel"), leer("papel_cierres")
    ids = {c.get("id") for c in cierres}
    ab = sorted((a for a in aperturas if a.get("id") not in ids and a.get("estrategia") != TUBERIA),
                key=lambda a: a.get("t_apertura") or 0, reverse=True)
    f1 = "".join(f"<tr><td>{e(a.get('id'))}</td><td>{e(a.get('estrategia'))}</td><td>{e(a.get('simbolo'))}</td><td>{lado(a.get('dir'))}</td>"
                 f"<td class=num>{fecha(a.get('t_apertura'))}</td><td class=num>{e(num(a.get('entrada_ref'), 4))}</td>"
                 f"<td class=num>{e(num(a.get('sl'), 4))}</td><td class=num>{e(num(a.get('tp1'), 4))}</td></tr>" for a in ab)
    if ab:
        t1 = (f'<h3>Abiertas ahora ({len(ab)})</h3><div class="scroll"><table><thead><tr><th>Id</th><th>Estrategia</th><th>Moneda</th>'
              f'<th>Lado</th><th>Apertura</th><th>Entrada</th><th>Stop</th><th>Objetivo</th></tr></thead><tbody>{f1}</tbody></table></div>')
    else:
        t1 = '<h3>Abiertas ahora (0)</h3><p class="vacio">No hay operaciones abiertas.</p>'
    try:
        nombres = [c["nombre"] for c in banco.catalogo()]
    except Exception:
        nombres = []
    nombres += sorted({c.get("estrategia") for c in cierres} - set(nombres) - {TUBERIA, None})
    bloques = [lista_cerradas(nm, [c for c in cierres if c.get("estrategia") == nm and c.get("estado") == "ok"])
               for nm in nombres]
    t2 = ('<h3>Cerradas por estrategia</h3><p class="sub">Toque una estrategia para ver todas sus operaciones. '
          'Resultado = ganancia o pérdida en % del tamaño, con costos y funding.</p>'
          + ("".join(bloques) or '<p class="vacio">Aún no hay operaciones cerradas.</p>'))
    return t1 + t2


# ------------------------------------------------------------------ E. fábrica
def sec_fabrica(ahora):
    todos = leer("banco")
    regs = [r for r in todos if r.get("veredicto") != "INVALIDA"]
    inval = len(todos) - len(regs)
    ult = sorted(regs, key=lambda r: r.get("t_ms") or 0, reverse=True)[:10]
    filas = []
    for r in ult:
        x = entrenamiento(r)
        s = x.get("resumen") or {}
        filas.append(f"<tr><td>{e(r.get('nombre'))}</td><td>{e(r.get('seccion') or '—')}</td><td>{e(r.get('tf') or '—')}</td>"
                     f"<td class=num>{e(s.get('n', '—'))}</td><td class=num>{pct(s.get('expectativa'))}</td>"
                     f"<td class=num>{e(coma(num(s.get('pf'), 2)))}</td><td class=num>{pval(x.get('p_nulo'))}</td>"
                     f"<td>{e(r.get('veredicto'))}</td></tr>")
    if filas:
        tabla = ('<div class="scroll"><table><thead><tr><th>Hipótesis</th><th>Sección</th><th>Temp.</th><th>Operaciones</th>'
                 '<th>Ganancia media</th><th>PF</th><th>p contra el azar</th><th>Veredicto</th></tr></thead>'
                 f'<tbody>{"".join(filas)}</tbody></table></div>')
    else:
        tabla = '<p class="vacio">Aún no hay hipótesis juzgadas.</p>'
    runs = leer("fabrica")
    rec = [r for r in runs if (r.get("t_ms") or 0) >= ahora - 86_400_000]
    c24 = sum((r.get("propuesta") or {}).get("costo_usd") or 0 for r in rec)
    txt = [f"<b>{len(regs)}</b> hipótesis juzgadas en total (más {inval} descartadas por inválidas)",
           f'costo de las últimas 24 h: <b class="num">{e(coma(num(c24, 2)))} USD</b> en {len(rec)} corridas']
    if runs:
        u = max(runs, key=lambda r: r.get("t_ms") or 0)
        p = u.get("propuesta") or {}
        if ok(p.get("costo_director")) or ok(p.get("costo_constructor")):
            txt.append(f"última corrida ({fecha(u['t_ms'])}): director {coma(num(p.get('costo_director'), 2))} USD, "
                       f"constructor {coma(num(p.get('costo_constructor'), 2))} USD"
                       + ("" if p.get("ok") else " — esa corrida no terminó bien"))
        elif p.get("ok") is False:
            txt.append(f"la última corrida ({fecha(u['t_ms'])}) no terminó bien")
    return (f'<ul class="datos">{"".join(f"<li>{t}</li>" for t in txt)}</ul>'
            f'<h3>Últimas 10 juzgadas (solo datos de entrenamiento)</h3>{tabla}')


# ------------------------------------------------------------------ F. glosario
GLOSARIO = [
    ("R", "La unidad de ganancia o pérdida: 1 R es lo que se arriesga en una operación hasta su stop. +2 R es ganar el doble de lo arriesgado."),
    ("Régimen", "El tipo de mercado de BTC en los últimos 90 días: ALCISTA si subió más de 15 %, BAJISTA si bajó más de 15 %, LATERAL si quedó en medio."),
    ("Revisión del árbitro", "Un control estadístico hecho al llegar a 30, 60, 120 y 200 operaciones: pregunta qué tan probable es obtener ese resultado por pura suerte (p). Se pide un p menor que 0,0182."),
    ("Reserva", "Un tramo de datos que nadie ha mirado. Solo el operador lo abre, y solo para una estrategia que ya cumplió todos los requisitos."),
    ("Papel", "Operar de mentira: el laboratorio anota qué habría hecho, sin dinero y sin enviar órdenes."),
    ("Cuarentena", "Estado de toda estrategia nueva mientras acumula operaciones en papel."),
]


def sec_glosario():
    return '<dl class="glosario">' + "".join(f"<dt>{e(a)}</dt><dd>{e(b)}</dd>" for a, b in GLOSARIO) + "</dl>"


# ------------------------------------------------------------------ página
CSS = """
:root{--bg:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--muted:#52514e;--line:#e1e0d9;--base:#c3c2b7;--accent:#256abf;
--ok:#006300;--ok-bg:#e3f1e3;--bad:#a82a2a;--bad-bg:#f8e3e3;--warn:#8a5a00;--warn-bg:#fbefd2}
@media (prefers-color-scheme:dark){:root{--bg:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--muted:#c3c2b7;
--line:#2c2c2a;--base:#383835;--accent:#6da7ec;--ok:#5fd35f;--ok-bg:#12301a;--bad:#ff8c8c;--bad-bg:#3a1a1a;--warn:#f0c060;--warn-bg:#352a10;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,sans-serif;padding:24px 16px 56px}
main{max-width:1180px;margin:0 auto;display:grid;gap:30px}
h1{font-size:clamp(24px,4vw,34px);margin:0 0 4px}h2{font-size:20px;margin:0 0 6px}h3{font-size:15px;margin:8px 0 0}
p{margin:0}.lead,.sub,.vacio{color:var(--muted)}.sub{font-size:12.5px}
.num{font-variant-numeric:tabular-nums}
.inds{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-top:14px}
.ind{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:12px;display:grid;gap:2px}
.ind .et{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}.ind b{font-size:20px}
.rejilla{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:14px;margin-top:10px}
.tarjeta{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:14px;display:grid;gap:9px;align-content:start;min-width:0}
.tarjeta.tub{border-style:dashed}.tarjeta h3{margin:0;display:inline}.ins{font-size:12px;color:var(--warn);background:var(--warn-bg);border-radius:4px;padding:1px 6px;margin-left:6px}
.que{font-size:13.5px}.aviso{font-weight:600;padding:5px 9px;border-radius:5px}.aviso.si{color:var(--ok);background:var(--ok-bg)}.aviso.no{color:var(--bad);background:var(--bad-bg)}
.kv{margin:0;display:grid;gap:3px}.kv div{display:flex;justify-content:space-between;gap:10px;border-bottom:1px solid var(--line);padding-bottom:2px}
.kv dt{color:var(--muted);font-size:13px}.kv dd{margin:0;text-align:right;font-size:13.5px}
.barra{height:10px;background:var(--line);border-radius:5px;overflow:hidden}.barra i{display:block;height:100%;background:var(--accent)}
.avance{display:grid;gap:3px}.est,.ref{font-size:13.5px}
.req{list-style:none;margin:0;padding:0;display:grid;gap:2px;font-size:13.5px}.req .mk{display:inline-block;min-width:3.2em;font-weight:700}
.req .ok .mk{color:var(--ok)}.req .mal .mk{color:var(--bad)}.req .falta .mk{color:var(--warn)}
.scroll{overflow-x:auto;margin-top:6px}table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:5px 9px;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--muted);font-weight:600;font-size:12.5px}
.grafico svg{width:100%;height:auto;background:var(--surface);border:1px solid var(--line);border-radius:8px}
.rej{stroke:var(--line)}.base{stroke:var(--base);stroke-width:1.5}.eje{fill:var(--muted);font-size:11px}.dir{fill:var(--ink);font-size:11.5px}
.leyenda{list-style:none;display:flex;flex-wrap:wrap;gap:6px 18px;padding:0;margin:8px 0}
details{margin-top:8px}summary{cursor:pointer;color:var(--accent)}
.datos{margin:6px 0 12px;padding-left:20px}.glosario dt{font-weight:700;margin-top:8px}.glosario dd{margin:0;color:var(--muted)}
footer{border-top:1px solid var(--line);padding-top:14px;font-weight:600}
"""


def html() -> str:
    ahora = criterio._ahora_ms()
    try:
        L = lab()
    except Exception:
        L = {}
    reg, cambio = regimen_hoy()
    try:
        cab = f'<div class="inds">{indicadores(L, reg, cambio, ahora)}</div>'
    except Exception:
        cab = SIN
    cuerpo = [
        seccion_html("Estrategias en papel",
                     "Cada tarjeta es una estrategia que el laboratorio sigue sin dinero. Solo se la considera para la reserva si cumple todos los requisitos.",
                     lambda: sec_tarjetas(L, reg, ahora)),
        seccion_html("Curva de resultado", "R acumulado de las operaciones en papel, en el tiempo.", sec_curva),
        seccion_html("Operaciones", "", sec_operaciones),
        seccion_html("Fábrica de hipótesis", "La fábrica propone ideas nuevas y un banco las juzga con reglas fijas. Aquí solo se ve el tramo de entrenamiento.",
                     lambda: sec_fabrica(ahora)),
        seccion_html("Prueba de tubería (no es una estrategia)",
                     "OP_COMBINADO opera setups clásicos sin hipótesis detrás, solo para comprobar que el papel abre y cierra "
                     "operaciones. Su resultado no dice nada de las estrategias y no entra en la curva ni en los totales.",
                     lambda: sec_tuberia(L, reg, ahora)),
        seccion_html("Glosario breve", "", sec_glosario),
    ]
    return ('<!DOCTYPE html>\n<html lang="es"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>Tablero del laboratorio</title><style>{CSS}</style></head><body><main>'
            f'<header><h1>Tablero del laboratorio — papel, sin dinero</h1>'
            f'<p class="sub">Generado el {e(fecha(ahora))} (hora local)</p>{cab}</header>'
            + "".join(cuerpo) + f'<footer>{e(PIE)}</footer></main></body></html>\n')


def main() -> int:
    dest = Path(criterio.VIVO) / "tablero.html"
    Path(criterio.VIVO).mkdir(parents=True, exist_ok=True)
    pagina = html()
    dest.write_text(pagina, encoding="utf-8")
    print(dest, round(len(pagina.encode()) / 1024), "KB")
    # 29-nov: el seguimiento completo (fila del papel) y las pruebas se rehacen con el tablero; solo leen archivos
    from estrategias import pruebas, seguimiento
    for m in (seguimiento, pruebas):
        try:
            print(m.pagina())
        except Exception as ex:
            print(f"{m.__name__}: no se pudo rehacer la página ({type(ex).__name__}: {ex})")
    if "--abrir" in sys.argv:
        os.startfile(str(dest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
