"""Página del operador "Banco de hipótesis" (pedido 4-nov): todo lo juzgado, con su idea, resultados, criterios,
anatomía y un mezclador que arma el tema para el botón BUSCAR AHORA. Solo lee; no la ve la fábrica.

    python -X utf8 -B estrategias/pagina/construir.py      # escribe estrategias/vivo/banco_hipotesis.html

Se publica como Artifact desde una conversación con Claude (no hay publicación automática)."""
import ast, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from estrategias import anatomia, banco, criterio, fabrica

def limpio(x):
    if isinstance(x, float):
        return None if not math.isfinite(x) else round(x, 6)
    if isinstance(x, dict):
        return {k: limpio(v) for k, v in x.items()}
    if isinstance(x, list):
        return [limpio(v) for v in x]
    return x

def ficha(ruta):
    """FICHA leída del árbol, sin ejecutar el archivo."""
    try:
        for n in ast.parse(ruta.read_text(encoding="utf-8")).body:
            if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "FICHA" for t in n.targets):
                return ast.literal_eval(n.value)
    except Exception:
        pass
    return {}

temas = {}
for run in criterio.leer("fabrica"):
    for nm in run.get("juzgadas") or []:
        temas[nm] = {"tema": run.get("tema") or "", "manual": bool(run.get("manual")), "t_ms": run["t_ms"]}

anat = anatomia.guardadas()
out = []
for r in criterio.leer("banco"):
    if r["veredicto"] == "INVALIDA":
        continue
    ruta = banco.HIPOTESIS / r.get("archivo", f"{r['nombre']}.py")
    f = ficha(ruta) if ruta.is_file() else {}
    tr = {}
    for t in ("entrenamiento", "walkforward"):
        x = fabrica._diag_entrenamiento(r) if t == "entrenamiento" else r.get("tramos", {}).get(t, {})
        x = dict(x); x.pop("mensual", None)
        if t == "walkforward" and r["veredicto"] != "PASA":       # WF ciego (5-nov): solo el bit
            x = {"oculto": True, "criterios": {"sobrevive": (x.get("criterios") or {}).get("sobrevive")}}
        tr[t] = x
    out.append({
        "nombre": r["nombre"], "tf": r.get("tf"), "veredicto": r["veredicto"], "t_ms": r["t_ms"],
        "deriva_de": r.get("deriva_de") or f.get("deriva_de"), "regimen": r.get("regimen"),
        "mecanismo": f.get("mecanismo") or r.get("mecanismo", ""), "regla": f.get("regla", ""),
        "prediccion": f.get("prediccion", ""), "refuta_si": f.get("refuta_si", ""),
        "variantes": f.get("variantes", []), "fuente": f.get("fuente"),
        "ingredientes": sorted(fabrica.ingredientes(ruta)) if ruta.is_file() else [],
        "tramos": tr, "por_moneda": [m for m in r.get("por_moneda", [])
                                     if r["veredicto"] == "PASA" or m.get("tramo") != "walkforward"],
        "exceso_ent": anatomia._exceso_entrenamiento(r),
        "anatomia": anat.get(r["nombre"]), **temas.get(r["nombre"], {}),
    })
probadas = fabrica._probadas_por_fuente()
fuentes = []
for p in fabrica.fuentes():
    md = fabrica._ficha_de(p).read_text(encoding="utf-8") if fabrica.estudiada(p) else ""
    fuentes.append({"archivo": p.name, "estudiada": bool(md), "probadas": probadas.get(p.name, []),
                    "titulo": next((l[2:].strip() for l in md.splitlines() if l.startswith("# ")), p.stem),
                    "trata": fabrica._seccion(md, "De qué trata", 500),
                    "no_creer": fabrica._seccion(md, "Afirmaciones que no se pueden creer sin probar", 500),
                    "parecido": fabrica._seccion(md, "Ya se probó algo parecido", 400),
                    "candidatas": fabrica._seccion(md, "Hipótesis candidatas", 900)})
datos = {"generado": criterio._ahora_ms(), "hipotesis": out, "aprendizaje": anatomia.aprendizaje(), "fuentes": fuentes,
         "muertas": fabrica.MUERTAS, "biblioteca": fabrica.biblioteca()["ingredientes"],
         "pbo": fabrica.pbo()}
js = json.dumps(limpio(datos), ensure_ascii=False).replace("</", "<\\/")      # no cerrar el <script> por accidente
pagina = (Path(__file__).parent / "plantilla.html").read_text(encoding="utf-8").replace("__DATOS__", js)
# documento completo: el servidor de Artifacts exige <!DOCTYPE html> (el anterior ponía el esqueleto él)
cabeza, cuerpo = pagina.split("</style>", 1)
html = ('<!DOCTYPE html>\n<html lang="es">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        '<style>:root{color-scheme:light;padding-top:env(safe-area-inset-top,0px);'
        'padding-bottom:env(safe-area-inset-bottom,0px)}body{margin:0}[hidden]{display:none!important}</style>\n'
        + cabeza + "</style>\n</head>\n<body>" + cuerpo + "\n</body>\n</html>\n")
dest = criterio.VIVO / "banco_hipotesis.html"
dest.write_text(html, encoding="utf-8")
print(dest, len(out), "hipótesis,", round(len(html.encode()) / 1024), "KB")
