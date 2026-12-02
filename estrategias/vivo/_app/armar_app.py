"""Arma vivo/CODEX_estrategias.html: una sola ventana con menú lateral que abre las páginas del
laboratorio (planta, tablero, papel, candidatas, banco, pruebas y laboratorio interno). Solo lee nombres y fechas de archivos;
no toca código del laboratorio ni usa el modelo. Se corre desde cualquier carpeta:
    python armar_app.py            (detecta vivo/ como la carpeta padre de _app/)
"""
import json, sys, time
from datetime import datetime
from pathlib import Path

VIVO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
SALIDA = VIVO / "CODEX_estrategias.html"
MESES = "ene feb mar abr may jun jul ago sep oct nov dic".split()


def fecha(p):
    if not p.exists():
        return None, None
    t = p.stat().st_mtime
    d = datetime.fromtimestamp(t)
    return f"{d.day}-{MESES[d.month - 1]} {d:%H:%M}", int(t * 1000)


def item(id_, ruta, titulo, nota=""):
    f, t = fecha(VIVO / ruta)
    return {"id": id_, "src": ruta.replace("\\", "/"), "t": titulo, "nota": nota, "fecha": f, "ms": t,
            "existe": (VIVO / ruta).exists()}


def informes(carpeta):
    out = [item("indice", f"{carpeta}/index.html", "Resumen"),
           item("todo", f"{carpeta}/todo.html", "Todo en uno")]
    for p in sorted((VIVO / carpeta).glob("F*.html")):
        cod, _, resto = p.stem.partition("_")
        out.append(item(p.stem, f"{carpeta}/{p.name}", f"{cod} · {resto.replace('_', ' ')}"))
    return out


MODULOS = [
    {"id": "planta", "n": "1", "t": "Planta", "sub": "La fábrica en marcha",
     "d": "Esquema animado de la fábrica, la historia de cada hipótesis, el mapa de lo explorado y qué criterios frenan.",
     "frec": "foto: se regenera a mano", "items": [item("planta", "planta.html", "Planta de estrategias")]},
    {"id": "tablero", "n": "2", "t": "Tablero", "sub": "Estado del laboratorio",
     "d": "Fábrica, banco, papel y árbitro de un vistazo. Lo rehace la tarea horaria de señales.",
     "frec": "cada hora", "items": [item("tablero", "tablero.html", "Tablero del laboratorio")]},
    {"id": "papel", "n": "3", "t": "Papel", "sub": "Estrategias en observación",
     "d": "Informe de cada estrategia del catálogo: cómo opera, sus números de entrenamiento y lo que lleva en papel.",
     "frec": "con informes.cmd",
     "items": [item("seguimiento", "seguimiento.html", "Seguimiento completo 2020 → hoy",
                    "Simulación hasta la entrada al papel y, aparte, las operaciones reales del papel")] + informes("informes")},
    {"id": "candidatas", "n": "4", "t": "Candidatas", "sub": "Las que quedaron cerca",
     "d": "Informes de las hipótesis que casi pasan. Ojo: no avisan si la familia ya cayó en la reserva.",
     "frec": "con informes.cmd", "items": informes("informes_candidatas")},
    {"id": "banco", "n": "5", "t": "Banco", "sub": "Archivo de hipótesis",
     "d": "Banco de hipótesis con el detalle de cada criterio. Es una foto vieja: hoy el banco vive en banco.jsonl.",
     "frec": "no se regenera", "items": [item("banco", "banco_hipotesis.html", "Banco de hipótesis")]},
    {"id": "pruebas", "n": "6", "t": "Pruebas", "sub": "Variantes, aparte",
     "d": "Banco de pruebas aislado: variantes medidas solo en entrenamiento, sin tocar el banco, la fábrica ni el papel.",
     "frec": "cada hora y al probar", "items": [item("pruebas", "pruebas.html", "Pruebas de variantes")]},
    {"id": "laboratorio", "n": "7", "t": "Laboratorio", "sub": "Familias y variantes",
     "d": "Laboratorio interno (30-nov): protocolo para trabajar una estrategia, formato del informe, lecciones del método y "
          "una página por familia con sus variantes como subtemas, su historia de trabajo y sus fundamentaciones.",
     "frec": "al trabajar en el laboratorio",
     "items": [item("lab_indice", "laboratorio/index.html", "Protocolo y método")]
              + [item("lab_" + p.stem, f"laboratorio/{p.name}", f"Familia {p.stem.replace('_', ' ')}")
                 for p in sorted((VIVO / "laboratorio").glob("F*.html"))]},
]

datos = {"modulos": MODULOS, "armado": fecha(Path(__file__))[0],
         "ahora": datetime.now().strftime("%d-%m-%Y %H:%M"), "ahora_ms": int(time.time() * 1000)}
plantilla = (Path(__file__).parent / "app_plantilla.html").read_text(encoding="utf-8")
html = plantilla.replace("__DATOS__", json.dumps(datos, ensure_ascii=False).replace("</", "<\\/"))
SALIDA.write_text(html, encoding="utf-8")
print(SALIDA, sum(len(m["items"]) for m in MODULOS), "páginas")
