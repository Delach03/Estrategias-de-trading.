"""Laboratorio interno: expediente, archivo y familia de cada estrategia (30-nov-2026, pedido del operador).

    python -X utf8 -B -m estrategias.expedientes estado                               # familias, quién está en papel y quién archivada
    python -X utf8 -B -m estrategias.expedientes cohesion F008v1_cohortes_5d [...]    # grado de cohesión (solo lee)
    python -X utf8 -B -m estrategias.expedientes archivar F008v2_cohortes_flujo --motivo "…"   # la saca del papel con su expediente
    python -X utf8 -B -m estrategias.expedientes restaurar F008v2_cohortes_flujo      # la vuelve al papel (cuenta de nuevo desde hoy)
    python -X utf8 -B -m estrategias.expedientes leccion F008_cohortes leccion "texto" [--estrategia F008v1_cohortes_5d]
    python -X utf8 -B -m estrategias.expedientes familia F008_cohortes                # rehace la carpeta de la familia y sus páginas
    python -X utf8 -B -m estrategias.expedientes protocolo F008v1_cohortes_5d [--idea "…"]   # paso 0: diagnóstico + borrador de plan
    python -X utf8 -B -m estrategias.expedientes sesion F008_cohortes --json s.json   # anota una conversación en HISTORIA.md
    python -X utf8 -B -m estrategias.expedientes plan F008v3_cohortes_oi plan.md plan  # guarda un plan (/plan) en planes/
    python -X utf8 -B -m estrategias.expedientes paginas                              # vivo/laboratorio/ y la app
    python -X utf8 -B -m estrategias.expedientes hechos F008v3_cohortes_oi            # base para fundamentar (solo lee)
    python -X utf8 -B -m estrategias.expedientes fundamentar F008_cohortes F008v3_cohortes_oi --json f.json
        # f.json: {"fuertes": [...], "debiles": [...], "riesgos": [...], "seguir": "mantener/ajustar/sacar: por qué", "aprendizaje": "..."}

Para qué. El operador quiere poder sacar del papel una estrategia sin perderla: que quede guardado cómo rindió con
esos parámetros, para volver a derivar variantes desde ella cuando quiera, y que cada familia (la madre y todas sus
variantes) tenga un lugar donde se va anotando qué se probó, qué se aprendió y qué falta probar.

Qué hace `archivar`. No borra nada:
- copia el código (`hipotesis/` y `pruebas/`) y junta en `laboratorio_interno/archivo/<nombre>/expediente.json` la
  entrada del catálogo, el veredicto del banco, sus pruebas, el estado del árbitro, sus cierres en papel y el grado
  de cohesión del día;
- mueve su seguimiento (`vivo/seguimiento/<nombre>.json`) y su informe (`vivo/informes/<nombre>.html`) al
  expediente, para que el papel, el seguimiento y la vista única dejen de mostrarla;
- la saca de `vivo/catalogo.json`, que es lo único que lee el papel. El archivo en `hipotesis/` y su registro en
  `banco.jsonl` quedan: el banco no la vuelve a juzgar y una variante nueva puede seguir usándola como madre
  (`"deriva_de": "<nombre>"` en `pruebas/`).
No archiva una estrategia con operaciones abiertas en papel: primero tienen que cerrarse.

Grado de cohesión. Mide qué tan pareja se sostiene la ventaja en pedazos que la estrategia no usó para armarse.
Descriptivo: no decide nada (deciden el banco y el árbitro). Cuatro piezas de 0 a 1, todas FUERA de muestra
(ene-2024 en adelante), y el grado es su promedio:
- años: fracción de años fuera de muestra (con 20 operaciones o más) con R medio positivo; exige 2 años o más;
- retención: R medio fuera de muestra / R medio de entrenamiento, entre 0 y 1;
- monedas: fracción de monedas sobre el azar fuera de muestra;
- regímenes: fracción de regímenes de BTC (alcista, lateral, bajista) con resultado positivo fuera de muestra.
70 o más: alta · 50: media · 30: baja · menos: nula. Si solo hay pruebas (sin seguimiento) el grado es «parcial».
Para una variante se agrega «la mejora se sostiene»: en cuántos años le gana a su madre.

Nada de esto va a la fábrica ni a Gemini: tiene números del tramo ciego y la reserva.
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import banco, criterio

RAIZ = Path(__file__).resolve().parent
LAB = RAIZ / "laboratorio_interno"
ANIO_FUERA = 2024                     # el tramo ciego empieza el 1-ene-2024 (`f1.WF`); una familia puede tener otro
WF_MS = 1_704_067_200_000             # 2024-01-01 UTC (`f1.WF`)
N_MIN_PEDAZO = 20
GRADOS = ((70, "alta"), (50, "media"), (30, "baja"), (0, "nula"))
TIPOS = ("leccion", "idea", "descartado", "decision", "fundamentacion")


def _archivo() -> Path:
    return LAB / "archivo"


def _seg_dir() -> Path:
    return criterio.VIVO / "seguimiento"


def _inf_dir() -> Path:
    return criterio.VIVO / "informes"


def _ahora_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_cache_jsonl: dict = {}


def _leer_jsonl(f: Path) -> list[dict]:
    """Lee un .jsonl una vez mientras no cambie (en Drive cada lectura cuesta)."""
    if not f.is_file():
        return []
    k = (str(f), f.stat().st_mtime_ns, f.stat().st_size)
    if k not in _cache_jsonl:
        for v in [x for x in _cache_jsonl if x[0] == str(f)]:
            del _cache_jsonl[v]
        _cache_jsonl[k] = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    return _cache_jsonl[k]


def _banco_reg() -> list[dict]:
    return _leer_jsonl(criterio.VIVO / "banco.jsonl")


def _anexar(f: Path, obj: dict) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, default=float) + "\n")


def _escribir_json(f: Path, obj) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(f)


def _pruebas_reg() -> list[dict]:
    return _leer_jsonl(criterio.VIVO / "pruebas" / "registro.jsonl")


# --------------------------------------------------------------------------- familias

_cache_padres: dict = {}


def _firma_padres() -> tuple:
    fs = [criterio.VIVO / "banco.jsonl", criterio.VIVO / "pruebas" / "registro.jsonl", _archivo()]
    return tuple((str(f), f.stat().st_mtime_ns if f.exists() else 0) for f in fs)


def _padres() -> dict[str, str | None]:
    """nombre → deriva_de, desde el banco y las pruebas. Se lee una vez mientras los archivos no cambien."""
    k = _firma_padres()
    if k not in _cache_padres:
        _cache_padres.clear()
        _cache_padres[k] = _leer_padres()
    return _cache_padres[k]


def _leer_padres() -> dict[str, str | None]:
    p: dict[str, str | None] = {}
    for r in list(_banco_reg()) + _pruebas_reg():
        if r.get("nombre") and not r.get("promovida"):
            p[r["nombre"]] = r.get("deriva_de") or p.get(r["nombre"])
    for d in _archivo().glob("*/expediente.json") if _archivo().is_dir() else []:
        x = json.loads(d.read_text(encoding="utf-8"))
        p.setdefault(x["nombre"], x.get("deriva_de"))
    return p


def familia_de(nombre: str) -> str:
    padres, visto = _padres(), set()
    while padres.get(nombre) and nombre not in visto:
        visto.add(nombre)
        nombre = padres[nombre]
    return nombre


def miembros(familia: str) -> list[str]:
    padres = _padres()
    ms = {n for n in padres if familia_de(n) == familia} | {familia}
    return sorted(ms, key=lambda n: (n != familia, n))


def estado_de(nombre: str) -> str:
    if any(c["nombre"] == nombre for c in banco.catalogo()):
        return "en papel"
    if (_archivo() / nombre / "expediente.json").is_file():
        return "archivada"
    if any(r.get("nombre") == nombre for r in _banco_reg()):
        return "juzgada, fuera del papel"
    return "solo en pruebas"


# --------------------------------------------------------------------------- cohesión

def _seguimiento(nombre: str) -> dict | None:
    for f in (_seg_dir() / f"{nombre}.json", _archivo() / nombre / "seguimiento.json"):
        if f.is_file():
            return json.loads(f.read_text(encoding="utf-8"))
    return None


def _frac(txt) -> float | None:
    try:
        a, b = str(txt).split("/")
        return int(a) / int(b) if int(b) else None
    except (ValueError, AttributeError):
        return None


def pedazos(nombre: str) -> dict:
    """Lo que hay medido de una estrategia, en un formato común (seguimiento completo o, si no, sus pruebas)."""
    d = _seguimiento(nombre)
    if d:
        tr = d["tramos"]
        anios: dict[int, dict] = {}
        for t in tr.values():
            for a, v in (t.get("por_anio") or {}).items():
                x = anios.setdefault(int(a), {"n": 0, "r_total": 0.0})
                x["n"] += v.get("n", 0)
                x["r_total"] += v.get("r_total", 0.0)
        fuera = [tr[k] for k in ("ciego", "reserva") if tr.get(k)]
        n_f = sum(t.get("n", 0) for t in fuera)
        reg: dict[str, dict] = {}
        for t in fuera:
            for k, v in (t.get("por_tramo") or {}).items():
                x = reg.setdefault(k, {"n": 0, "suma": 0.0})
                x["n"] += v.get("n", 0)
                x["suma"] += (v.get("expectativa") or 0.0) * v.get("n", 0)
        return {"fuente": "seguimiento", "params": d.get("params"),
                "entrenamiento": (tr.get("entrenamiento") or {}).get("r_medio"),
                "fuera": sum(t.get("r_total", 0.0) for t in fuera) / n_f if n_f else None, "n_fuera": n_f,
                "anios": {a: {"n": v["n"], "r_medio": v["r_total"] / v["n"] if v["n"] else None} for a, v in sorted(anios.items())},
                "monedas": [f for f in (_frac(t.get("monedas_sobre_nulo")) for t in fuera) if f is not None],
                "regimenes": {k: v["suma"] / v["n"] for k, v in reg.items() if v["n"] >= N_MIN_PEDAZO},
                "tramos": {k: {"n": t.get("n"), "r_medio": t.get("r_medio"), "p_nulo": t.get("p_nulo"),
                               "monedas_sobre_nulo": t.get("monedas_sobre_nulo")} for k, t in tr.items()},
                "fuera_desde": ANIO_FUERA}
    r = ultima_prueba(nombre)
    if not r:
        return {"fuente": None}
    if (r.get("ventana") or {}).get("hasta_ms", WF_MS) > WF_MS:
        return _pedazos_ventana(r)
    s = r.get("resumen") or {}
    anios = {int(a): {"n": v["n"], "r_medio": v["r_total"] / v["n"] if v.get("n") and v.get("r_total") is not None else None}
             for a, v in (s.get("por_anio") or {}).items()}
    for a, x in (r.get("por_anio_aparte") or {}).items():
        v = x.get("variante") or {}
        anios[int(a)] = {"n": v.get("n", 0), "r_medio": v.get("r_medio")}
    f = [v for a, v in anios.items() if a >= ANIO_FUERA and v["n"] and v["r_medio"] is not None]
    n_f = sum(v["n"] for v in f)
    return {"fuente": "pruebas", "params": r.get("params"), "entrenamiento": s.get("r_medio"),
            "fuera": sum(v["r_medio"] * v["n"] for v in f) / n_f if n_f else None, "n_fuera": n_f,
            "anios": dict(sorted(anios.items())), "monedas": [], "regimenes": {}, "tramos": {}, "fuera_desde": ANIO_FUERA}


def ultima_prueba(nombre: str) -> dict | None:
    return next((x for x in reversed(_pruebas_reg()) if x.get("nombre") == nombre and not x.get("promovida")), None)


def _anio_de(ms: int) -> int:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).year


def _pedazos_ventana(r: dict) -> dict:
    """Prueba con la ventana propia de su familia (`familias.json`): lo de adentro es entrenamiento y lo de
    afuera es la validación. Si la validación eligió otra variante, se usa la ventana de ESA variante."""
    va = r.get("validacion") or {}
    s = r.get("resumen") or {}
    params = r.get("params")
    if va and va.get("elegida") != r.get("params"):
        o = next((x for x in r.get("otras_variantes") or [] if x.get("params") == va["elegida"]), None)
        if o:
            s, params = {"r_medio": o.get("r_medio"), "por_anio": o.get("por_anio") or {}}, o["params"]
    anios = {int(a): {"n": v["n"], "r_medio": v.get("r_medio", v["r_total"] / v["n"] if v.get("n") else None)}
             for a, v in (s.get("por_anio") or {}).items()}
    vs = (va.get("variante") or {}).get("resumen") or {}
    for a, v in (vs.get("por_anio") or {}).items():
        anios[int(a)] = {"n": v["n"], "r_medio": v.get("r_medio")}
    pm = [m for m in (va.get("variante") or {}).get("por_moneda") or [] if "exceso" in m]
    return {"fuente": "pruebas", "params": params, "entrenamiento": s.get("r_medio"),
            "fuera": vs.get("r_medio"), "n_fuera": vs.get("n") or 0, "anios": dict(sorted(anios.items())),
            "monedas": [sum(m["exceso"] > 0 for m in pm) / len(pm)] if pm else [],
            "regimenes": {k: v["expectativa"] for k, v in (vs.get("por_tramo") or {}).items() if v.get("n", 0) >= N_MIN_PEDAZO},
            "tramos": {}, "fuera_desde": _anio_de(r["ventana"]["hasta_ms"])}


def cohesion(nombre: str, pz: dict | None = None) -> dict:
    pz = pz if pz is not None else pedazos(nombre)
    if not pz.get("fuente"):
        return {"nombre": nombre, "grado": None, "texto": "sin mediciones"}
    piezas: dict[str, float] = {}
    fd = pz.get("fuera_desde", ANIO_FUERA)
    af = [v["r_medio"] for a, v in pz["anios"].items() if a >= fd and (v["n"] or 0) >= N_MIN_PEDAZO
          and v["r_medio"] is not None]
    if len(af) >= 2:                                    # un solo año no dice si la ventaja es pareja
        piezas["años"] = sum(x > 0 for x in af) / len(af)
    e, f = pz.get("entrenamiento"), pz.get("fuera")
    if e is not None and f is not None:
        piezas["retención"] = max(0.0, min(1.0, f / e)) if e > 0 else 0.0
    if pz.get("monedas"):
        piezas["monedas"] = sum(pz["monedas"]) / len(pz["monedas"])
    if pz.get("regimenes"):
        piezas["regímenes"] = sum(v > 0 for v in pz["regimenes"].values()) / len(pz["regimenes"])
    if not piezas:
        return {"nombre": nombre, "grado": None, "texto": "sin datos fuera de muestra", "fuente": pz["fuente"]}
    g = 100 * sum(piezas.values()) / len(piezas)
    nivel = next(t for lim, t in GRADOS if g >= lim)
    return {"nombre": nombre, "grado": round(g), "nivel": nivel, "parcial": pz["fuente"] != "seguimiento",
            "piezas": {k: round(v, 3) for k, v in piezas.items()}, "fuente": pz["fuente"],
            "texto": f"{round(g)} ({nivel}{', parcial' if pz['fuente'] != 'seguimiento' else ''})"}


def mejora(nombre: str, madre: str) -> dict | None:
    """Años en que la variante le gana a la madre en R medio, dentro y fuera de muestra."""
    pa = pedazos(nombre)
    a, b, fd = pa.get("anios") or {}, pedazos(madre).get("anios") or {}, pa.get("fuera_desde", ANIO_FUERA)
    comun = [y for y in a if y in b and a[y]["r_medio"] is not None and b[y]["r_medio"] is not None]
    if not comun:
        return None
    def cuenta(ys):
        return {"gana": sum(a[y]["r_medio"] > b[y]["r_medio"] for y in ys), "de": len(ys)}
    return {"madre": madre, "entrenamiento": cuenta([y for y in comun if y < fd]),
            "fuera": cuenta([y for y in comun if y >= fd]), "fuera_desde": fd,
            "por_anio": {y: (round(a[y]["r_medio"], 3), round(b[y]["r_medio"], 3)) for y in comun}}


# --------------------------------------------------------------------------- archivar y restaurar

def _sin_del_catalogo(nombre: str) -> None:
    cat = [x for x in banco.catalogo() if x["nombre"] != nombre]
    _escribir_json(criterio.VIVO / "catalogo.json", cat)


def _estados_arbitro() -> tuple[Path, dict]:
    f = criterio.VIVO / "laboratorio.json"
    return f, (json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {})


def archivar(nombre: str, motivo: str, rehacer: bool = True, forzar: bool = False) -> Path:
    cat = {c["nombre"]: c for c in banco.catalogo()}
    if nombre not in cat:
        raise SystemExit(f"{nombre} no está en el catálogo (el papel no la opera): nada que archivar")
    from .papel import abiertas
    ab = [p["id"] for p in abiertas() if p.get("estrategia") == nombre]
    if ab:
        raise SystemExit(f"{nombre} tiene operaciones abiertas en papel ({', '.join(ab)}): archivar cuando cierren")
    falta = analizada(nombre)
    if falta and not forzar:
        raise SystemExit(f"no se da por muerta sin analizarla (pedido del operador, 30-nov): a {nombre} le falta "
                         + "; ".join(falta))
    dest = _archivo() / nombre
    if dest.exists():
        raise SystemExit(f"ya existe {dest}")
    e = cat[nombre]
    (dest / "codigo").mkdir(parents=True)
    for origen in (banco.HIPOTESIS, RAIZ / "pruebas"):
        src = origen / e["archivo"]
        if src.is_file():
            shutil.copy2(src, dest / "codigo" / f"{origen.name}__{src.name}")
    pz = pedazos(nombre)
    co = cohesion(nombre, pz)
    madre = familia_de(nombre)
    padre = _padres().get(nombre)
    mov = {}
    for src, nom in ((_seg_dir() / f"{nombre}.json", "seguimiento.json"), (_inf_dir() / f"{nombre}.html", "informe.html")):
        if src.is_file():
            shutil.move(str(src), str(dest / nom))
            mov[nom] = str(src)
    f_arb, est = _estados_arbitro()
    arb = est.pop(nombre, None)
    if arb is not None:
        _escribir_json(f_arb, est)
    exp = {"nombre": nombre, "familia": madre, "deriva_de": padre, "archivado_utc": _ahora_iso(), "motivo": motivo,
           "catalogo": e, "banco": next((r for r in reversed(_banco_reg()) if r.get("nombre") == nombre), None),
           "pruebas": [r for r in _pruebas_reg() if r.get("nombre") == nombre],
           "arbitro": arb, "papel_cierres": [c for c in criterio.leer("papel_cierres") if c.get("estrategia") == nombre],
           "pedazos": pz, "cohesion": co, "mejora": mejora(nombre, padre) if padre else None, "movidos": mov}
    _escribir_json(dest / "expediente.json", exp)
    _sin_del_catalogo(nombre)
    _anexar(LAB / "eventos.jsonl", {"t_utc": exp["archivado_utc"], "evento": "archivada", "nombre": nombre,
                                    "familia": madre, "motivo": motivo, "cohesion": co.get("texto")})
    if rehacer:
        rehacer_paginas(madre)
    return dest


def restaurar(nombre: str, rehacer: bool = True) -> dict:
    dest = _archivo() / nombre
    f = dest / "expediente.json"
    if not f.is_file():
        raise SystemExit(f"{nombre} no está archivada")
    exp = json.loads(f.read_text(encoding="utf-8"))
    e = dict(exp["catalogo"])
    ruta = banco.HIPOTESIS / e["archivo"]
    if not ruta.is_file() or banco.sha256(ruta) != e["sha256"]:
        raise SystemExit(f"{e['archivo']} ya no es el que juzgó el banco: no vuelve al papel")
    ahora = criterio._ahora_ms()
    e["desde_ms"] = ahora
    e["alta"] = f"{e.get('alta', '')} · restaurada desde el laboratorio interno el {_ahora_iso()[:10]}".strip(" ·")
    banco._agregar_catalogo(e)
    if (dest / "seguimiento.json").is_file():
        s = json.loads((dest / "seguimiento.json").read_text(encoding="utf-8"))
        s["papel_desde_ms"] = ahora
        _escribir_json(_seg_dir() / f"{nombre}.json", s)
    if (dest / "informe.html").is_file():
        _inf_dir().mkdir(parents=True, exist_ok=True)
        shutil.copy2(dest / "informe.html", _inf_dir() / f"{nombre}.html")
    viejo = _archivo() / "_restauradas" / f"{nombre}__{_ahora_iso()[:19].replace(':', '')}"
    viejo.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(dest), str(viejo))
    _anexar(LAB / "eventos.jsonl", {"t_utc": _ahora_iso(), "evento": "restaurada", "nombre": nombre,
                                    "familia": exp.get("familia")})
    if rehacer:
        rehacer_paginas(exp.get("familia"))
    return e


# --------------------------------------------------------------------------- lecciones y ficha de familia

def leccion(familia: str, tipo: str, texto: str, estrategia: str | None = None, forzar: bool = False) -> dict:
    if tipo not in TIPOS:
        raise SystemExit(f"tipo debe ser uno de {TIPOS}")
    if tipo == "descartado" and estrategia and not forzar:
        falta = analizada(estrategia)
        if falta:
            raise SystemExit(f"no se descarta {estrategia} sin analizarla: falta " + "; ".join(falta))
    r = {"t_utc": _ahora_iso(), "familia": familia, "tipo": tipo, "texto": texto, "estrategia": estrategia}
    _anexar(LAB / "lecciones.jsonl", r)
    return r


def hechos(nombre: str) -> dict:
    """Señales que salen solas de los números de la última prueba (o del seguimiento) para fundamentar: la base de
    «puntos fuertes, débiles y riesgos». El texto final lo escribe Claude: esto no reemplaza el juicio."""
    fu, de, ri = [], [], []
    r = ultima_prueba(nombre)
    pz = pedazos(nombre)
    fd = pz.get("fuera_desde", ANIO_FUERA)
    anios = {a: v for a, v in (pz.get("anios") or {}).items() if (v.get("n") or 0) >= N_MIN_PEDAZO and v.get("r_medio") is not None}
    dentro = {a: v for a, v in anios.items() if a < fd}
    fuera = {a: v for a, v in anios.items() if a >= fd}
    if dentro:
        pos = [a for a, v in dentro.items() if v["r_medio"] > 0]
        (fu if len(pos) == len(dentro) else de).append(
            f"Entrenamiento: R medio positivo en {len(pos)} de {len(dentro)} años con 20 operaciones o más"
            + ("" if len(pos) == len(dentro) else f" (negativos: {', '.join(str(a) for a in dentro if a not in pos)})"))
    for a, v in fuera.items():
        (fu if v["r_medio"] > 0 else de).append(f"Fuera de la ventana, {a}: R medio {_num(v['r_medio'])} en {v['n']} operaciones")
    padre = _padres().get(nombre) or (r or {}).get("deriva_de")
    if padre:
        mj = mejora(nombre, padre)
        if mj:
            for k, t in (("entrenamiento", "dentro"), ("fuera", "fuera")):
                x = mj[k]
                if x["de"]:
                    (fu if x["gana"] * 2 > x["de"] else de).append(f"Le gana a {padre} en {x['gana']} de {x['de']} años {t} de la ventana")
    if r:
        s = (r.get("ventana_elegida") or {}).get("resumen") or r.get("resumen") or {}   # la variante que se validó
        p = s.get("p_nulo")
        if p is not None:
            (fu if p < 0.10 else de).append(f"p contra el azar en la ventana {p:.3f}".replace(".", ","))
        m = _frac(s.get("monedas_sobre_nulo"))
        if m is not None:
            (fu if m >= 0.75 else de).append(f"Monedas sobre el azar: {s.get('monedas_sobre_nulo')}")
        for lado, v in (s.get("por_lado") or {}).items():
            if v.get("n", 0) >= N_MIN_PEDAZO and v.get("r_medio") is not None:
                (fu if v["r_medio"] > 0 else de).append(f"Lado {lado}: R medio {_num(v['r_medio'])} ({v['n']})")
        for k, v in (s.get("por_tramo") or {}).items():
            if v.get("n", 0) >= N_MIN_PEDAZO and v.get("expectativa") is not None and v["expectativa"] < 0:
                de.append(f"Con BTC {k.lower()} pierde en la ventana ({_num(v['expectativa'] * 100, 2)} % por operación, {v['n']})")
        ps5 = s.get("pf_sin_top5")
        if ps5 is not None and ps5 < 1:
            ri.append(f"Sin sus 5 mejores operaciones el PF queda en {ps5:.2f}: depende de pocas ganadoras grandes".replace(".", ","))
        if (s.get("racha_perdedora") or 0) >= 10:
            ri.append(f"Racha perdedora de {s['racha_perdedora']} operaciones seguidas en la ventana")
        if (s.get("aciertos") or 1) < 0.40:
            ri.append(f"Acierta {s['aciertos'] * 100:.0f} % de las veces: se vive perdiendo y la ganancia viene de pocas".replace(".", ","))
        if (r.get("ventana") or {}).get("hasta_ms", WF_MS) > WF_MS:
            ri.append("La ventana incluye años ya vistos con otras estrategias de la familia: la validación pesa menos que el papel")
        fam = familia_de(nombre)
        nv = len({x["nombre"] for x in _pruebas_reg() if x.get("nombre") and not x.get("promovida") and familia_de(x["nombre"]) == fam})
        if nv >= 3:
            ri.append(f"La familia {fam} ya lleva {nv} variantes probadas: con tantas, la mejor también puede ser suerte")
        va = r.get("validacion")
        if va:
            v = (va.get("variante") or {}).get("resumen") or {}
            for mn, mx in (va.get("madres") or {}).items():
                ms_ = (mx.get("resumen") or {})
                if v.get("r_medio") is not None and ms_.get("r_medio") is not None:
                    (fu if v["r_medio"] >= ms_["r_medio"] else de).append(
                        f"Validación: {_num(v['r_medio'])} R ({v.get('n')}) contra {_num(ms_['r_medio'])} ({ms_.get('n')}) de {mn}")
    return {"nombre": nombre, "fuertes": fu, "debiles": de, "riesgos": ri, "cohesion": cohesion(nombre).get("texto")}


CAMPOS_FUND = ("fuertes", "debiles", "riesgos", "seguir", "aprendizaje")


def fundamentar(familia: str, estrategia: str, d: dict) -> dict:
    """Guarda la fundamentación de un análisis: puntos fuertes, débiles, riesgos, por dónde seguir y aprendizaje."""
    falta = [k for k in CAMPOS_FUND if not d.get(k)]
    if falta:
        raise SystemExit(f"a la fundamentación le falta: {', '.join(falta)}")
    r = {"t_utc": _ahora_iso(), "familia": familia, "tipo": "fundamentacion", "estrategia": estrategia,
         "texto": str(d["seguir"]), **{k: d[k] for k in CAMPOS_FUND}}
    _anexar(LAB / "lecciones.jsonl", r)
    return r


def fundamentacion(familia: str, estrategia: str) -> dict | None:
    return next((r for r in reversed(lecciones(familia)) if r["tipo"] == "fundamentacion" and r.get("estrategia") == estrategia), None)


def lecciones(familia: str) -> list[dict]:
    return [r for r in _leer_jsonl(LAB / "lecciones.jsonl") if r.get("familia") == familia]


def _num(x, d=3) -> str:
    return "—" if x is None else f"{x:+.{d}f}".replace(".", ",")


def _cambio(nombre: str) -> str:
    for r in reversed(list(_banco_reg()) + _pruebas_reg()):
        if r.get("nombre") == nombre and (r.get("cambio") or r.get("mecanismo")):
            return str(r.get("cambio") or r.get("mecanismo"))
    return ""


def ficha_familia(familia: str) -> Path:
    ms = miembros(familia)
    padres = _padres()
    lin = [f"# Familia {familia} · laboratorio interno", "",
           "Se rehace sola con `python -X utf8 -B -m estrategias.expedientes familia " + familia + "`. Las lecciones se "
           "agregan con `expedientes leccion` (quedan en `lecciones.jsonl`). **Tiene números del tramo ciego y la reserva: "
           "no pasar a la fábrica ni a Gemini.**", "", f"Rehecha el {_ahora_iso()[:16].replace('T', ' ')} UTC.", "",
           "## Miembros", "",
           "| Estrategia | Deriva de | Estado | Parámetros | Entrenamiento R | Fuera de muestra R (n) | Cohesión | La mejora se sostiene |",
           "|---|---|---|---|---|---|---|---|"]
    detalle = []
    for n in ms:
        pz, co = pedazos(n), cohesion(n)
        mj = mejora(n, padres[n]) if padres.get(n) else None
        txt_mj = (f"fuera {mj['fuera']['gana']}/{mj['fuera']['de']} años · entrenamiento "
                  f"{mj['entrenamiento']['gana']}/{mj['entrenamiento']['de']}") if mj else "—"
        lin.append(f"| {n} | {padres.get(n) or '—'} | {estado_de(n)} | `{json.dumps(pz.get('params'), ensure_ascii=False)}` | "
                   f"{_num(pz.get('entrenamiento'))} | {_num(pz.get('fuera'))} ({pz.get('n_fuera') or 0}) | {co['texto']} | {txt_mj} |")
        anios = " · ".join(f"{a}: {_num(v['r_medio'])} ({v['n']})" for a, v in (pz.get("anios") or {}).items())
        reg = " · ".join(f"{k.lower()} {_num(v * 100, 2)} %" for k, v in (pz.get("regimenes") or {}).items())
        detalle += [f"### {n}", "", f"- Qué cambia: {_cambio(n) or '—'}", f"- Por año (R medio, n): {anios or '—'}"]
        if reg:
            detalle.append(f"- Fuera de muestra por régimen de BTC (resultado medio por operación): {reg}")
        if co.get("piezas"):
            detalle.append("- Piezas de la cohesión: " + ", ".join(f"{k} {v:.2f}".replace(".", ",") for k, v in co["piezas"].items()))
        fz = fundamentacion(familia, n)
        if fz:
            detalle += _bloque_fundamentacion(fz)
        detalle.append("")
    lin += ["", "Cohesión: qué tan pareja se sostiene la ventaja fuera de muestra (años, retención contra el "
            "entrenamiento, monedas sobre el azar y regímenes de BTC), de 0 a 100. Describe, no decide.", ""]
    lin += ["## Detalle", ""] + detalle
    por_tipo = {t: [r for r in lecciones(familia) if r["tipo"] == t] for t in TIPOS}
    titulos = {"leccion": "Lo aprendido", "idea": "Ideas por probar", "descartado": "Probado y descartado",
               "decision": "Decisiones del operador"}
    for t in TIPOS[:-1]:                                   # la fundamentación ya va en el detalle
        lin += [f"## {titulos[t]}", ""]
        lin += [f"- {r['t_utc'][:10]}{' · ' + r['estrategia'] if r.get('estrategia') else ''}: {r['texto']}"
                for r in por_tipo[t]] or ["- (nada todavía)"]
        lin.append("")
    ev = [r for r in _leer_jsonl(LAB / "eventos.jsonl") if r.get("familia") == familia]
    if ev:
        lin += ["## Movimientos", ""] + [f"- {r['t_utc'][:16].replace('T', ' ')} · {r['nombre']} {r['evento']}"
                                         f"{': ' + r['motivo'] if r.get('motivo') else ''}" for r in ev] + [""]
    lin += ["## Subtemas", "", "Cada estrategia de la familia tiene su archivo en `variantes/` y la historia de trabajo está en "
            "`HISTORIA.md` (misma carpeta).", ""]
    f = carpeta_familia(familia) / "FICHA.md"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(lin), encoding="utf-8")
    return f


def familias() -> list[str]:
    """Familias con algo en el laboratorio: en papel, con variantes en pruebas, archivadas o con lecciones."""
    fs = {familia_de(c["nombre"]) for c in banco.catalogo()}
    fs |= {familia_de(r["nombre"]) for r in _pruebas_reg() if r.get("nombre")}
    fs |= {r["familia"] for r in _leer_jsonl(LAB / "lecciones.jsonl")}
    if _archivo().is_dir():
        fs |= {familia_de(d.name) for d in _archivo().iterdir() if (d / "expediente.json").is_file()}
    return sorted(x for x in fs if x and not x.startswith(("OP_", "_")))


def seccion_html(T) -> str:
    """Sección «Laboratorio interno» para `vivo/pruebas.html`: familias con variantes, su estado y su cohesión."""
    e = T.e
    bloques = []
    for fam in familias():
        todos = miembros(fam)
        ms = [n for n in todos if estado_de(n) in ("en papel", "archivada") or pedazos(n).get("fuente")]
        resto = len(todos) - len(ms)
        if len(ms) < 2 and not lecciones(fam):
            continue
        padres = _padres()
        filas = []
        for n in ms:
            pz, co, mj = pedazos(n), cohesion(n), (mejora(n, padres[n]) if padres.get(n) else None)
            filas.append(f"<tr><td><b>{e(n)}</b></td><td>{e(estado_de(n))}</td><td class=num>{e(_num(pz.get('entrenamiento')))}</td>"
                         f"<td class=num>{e(_num(pz.get('fuera')))} <span class=sub>({pz.get('n_fuera') or 0})</span></td>"
                         f"<td>{e(co['texto'])}</td>"
                         f"<td>{e(str(mj['fuera']['gana']) + '/' + str(mj['fuera']['de']) + ' años fuera') if mj else '—'}</td></tr>")
        lec = lecciones(fam)
        ideas = [r for r in lec if r["tipo"] == "idea"]
        aprend = [r for r in lec if r["tipo"] in ("leccion", "descartado")]
        lis = "".join(f"<li>{e(T.corto(r['texto'], 220))}</li>" for r in aprend[-6:])
        seg = "".join(f"<li><b>{e(n)}</b>: {e(T.corto(fz['seguir'], 260))}</li>" for n in ms
                      for fz in [fundamentacion(fam, n)] if fz)
        lii = "".join(f"<li>{e(T.corto(r['texto'], 220))}</li>" for r in ideas[-4:])
        bloques.append(
            f"<h3>{e(fam)}</h3><div class=\"scroll\"><table><thead><tr><th>Estrategia</th><th>Estado</th><th>R entrenamiento</th>"
            f"<th>R fuera de muestra</th><th>Cohesión</th><th>Le gana a su madre</th></tr></thead><tbody>{''.join(filas)}</tbody></table></div>"
            + (f"<p class=sub>Y {resto} más de la familia juzgada{'s' if resto != 1 else ''} por el banco, fuera del papel y sin seguimiento.</p>" if resto else "")
            + (f"<p class=sub>Por dónde seguir (última fundamentación):</p><ul class=\"datos\">{seg}</ul>" if seg else "")
            + (f"<p class=sub>Lo aprendido (últimas):</p><ul class=\"datos\">{lis}</ul>" if lis else "")
            + (f"<p class=sub>Ideas por probar:</p><ul class=\"datos\">{lii}</ul>" if lii else ""))
    if not bloques:
        return ""
    return ('<section><h2>Laboratorio interno</h2><p class="lead">Cada familia (la estrategia original y sus variantes) con su '
            'estado y su grado de cohesión: qué tan pareja se sostiene la ventaja fuera de muestra, de 0 a 100. Las que se sacan '
            'del papel quedan archivadas con su expediente y se puede seguir derivando desde ellas. El detalle completo está en '
            '<code>estrategias/laboratorio_interno/</code>.</p>' + "".join(bloques) + "</section>")


def rehacer_paginas(familia: str | None = None) -> None:
    from . import pruebas, seguimiento
    from .pagina import informe as I
    seguimiento.pagina()
    d = _inf_dir()
    if (d / "index.html").is_file():
        (d / "index.html").write_text(I.indice(d), encoding="utf-8")
        (d / I.TODO).write_text(I.todo_en_uno(d), encoding="utf-8")
    pruebas.pagina()
    for fam in ([familia] if familia else familias()):
        rehacer_familia(fam)
    paginas()
    _armar_app()


# --------------------------------------------------------------------------- familias como carpetas (30-nov)
# Pedido del operador: «considerarlo dentro o como extensión de la estrategia F008, como un subtema de variantes».
# Cada familia tiene su carpeta `laboratorio_interno/familias/<familia>/`:
#   FICHA.md            resumen de la familia (miembros, detalle, lecciones)
#   variantes/<n>.md    un subtema por estrategia: qué cambia, resultados, validación, diagnóstico, fundamentaciones
#   HISTORIA.md         las sesiones de trabajo sobre la familia (pedido, qué se hizo, resultado, decisión)
#   planes/             los planes previos (/plan) y los borradores del protocolo
#   diagnosticos/       los diagnósticos de pérdidas (`estrategias.diagnostico`)

FAMILIA_METODO = "_metodo"            # lecciones del método, para todas las familias

FORMATO_REPORTE = (
    ("Respuesta directa", "una o dos frases que contestan lo que preguntó el operador"),
    ("Qué se hizo", "los pasos, en orden, con lo que se midió y en qué ventana"),
    ("Resultados", "tabla contra la madre: por año en la ventana y la validación aparte (R medio · n, p contra el azar)"),
    ("Criterio", "el criterio escrito antes de mirar y si se cumple, punto por punto"),
    ("Fundamentación", "puntos fuertes, puntos débiles, riesgos, por dónde seguir (mantener, ajustar o sacar) y aprendizaje"),
    ("Decisión y pregunta", "qué se propone y la pregunta concreta al operador"),
)

PROTOCOLO = (
    ("Leer la ficha", "Lo descartado no se repite igual; las ideas abiertas y las lecciones del método se miran primero."),
    ("Diagnosticar la madre", "`expedientes protocolo <estrategia>` corre `estrategias.diagnostico` (cómo pierde, rachas, "
                              "simultaneidad, contexto, lados contra el azar, inconcordancias) y deja un borrador de plan."),
    ("Plan previo (/plan)", "Modo plan: una sola idea que ataque una inconcordancia, de dónde sale, ventana, validación, "
                            "regla de elección, criterio de éxito escrito, qué la refuta y costo. Se arma recién con el sí del operador."),
    ("Medir antes de variar", "La idea se mide sobre las entradas de la madre, en la ventana de la familia, con cortes fijos."),
    ("Armar y probar", "Variante en `pruebas/` (una idea), `pruebas probar <nombre> --validar`; madre y raíz en la misma ventana."),
    ("Fundamentar", "Puntos fuertes, débiles, riesgos, por dónde seguir y aprendizaje (`expedientes fundamentar`)."),
    ("Registrar", "Lección, sesión de la familia (`expedientes sesion`), bitácora, HILO y buzón de Codex; páginas rehechas."),
    ("No dar por muerta sin análisis", "Archivar o descartar exige un diagnóstico y una fundamentación de esa estrategia. Si el "
                                       "árbitro la marca MUERTA, primero se corre el protocolo y se fundamenta."),
)


def carpeta_familia(familia: str) -> Path:
    return LAB / "familias" / familia


def sesion(familia: str, d: dict) -> dict:
    """Una sesión de trabajo sobre la familia: {fecha, titulo, pedido, hecho: [...], resultado, decision, bitacora, archivos}."""
    falta = [k for k in ("titulo", "pedido", "hecho", "resultado", "decision") if not d.get(k)]
    if falta:
        raise SystemExit(f"a la sesión le falta: {', '.join(falta)}")
    r = {"t_utc": _ahora_iso(), "familia": familia, **d}
    _anexar(LAB / "sesiones.jsonl", r)
    return r


def sesiones(familia: str) -> list[dict]:
    return [r for r in _leer_jsonl(LAB / "sesiones.jsonl") if r.get("familia") == familia]


def guardar_plan(familia: str, estrategia: str, ruta: Path, etiqueta: str = "plan") -> Path:
    dest = carpeta_familia(familia) / "planes" / f"{_ahora_iso()[:10]}_{estrategia}_{etiqueta}.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ruta, dest)
    return dest


def _l(x) -> list:
    return x if isinstance(x, list) else [x]


def _bloque_fundamentacion(fz: dict, nivel: str = "-") -> list[str]:
    out = [f"{nivel} **Fundamentación ({fz['t_utc'][:10]})**"]
    pad = "  " * (len(nivel) // 2 + 1)
    for k, t in (("fuertes", "Puntos fuertes"), ("debiles", "Puntos débiles"), ("riesgos", "Riesgos")):
        out.append(f"{pad}- {t}:")
        out += [f"{pad}  - {x}" for x in _l(fz[k])]
    out += [f"{pad}- Por dónde seguir: {fz['seguir']}", f"{pad}- Aprendizaje: {fz['aprendizaje']}"]
    return out


def ficha_variante(familia: str, nombre: str) -> Path:
    """Subtema de una estrategia dentro de su familia: todo lo que se sabe de ella en un archivo."""
    from . import diagnostico
    padres = _padres()
    pz, co = pedazos(nombre), cohesion(nombre)
    mj = mejora(nombre, padres[nombre]) if padres.get(nombre) else None
    r = ultima_prueba(nombre)
    lin = [f"# {nombre} · subtema de la familia {familia}", "",
           f"Estado: **{estado_de(nombre)}** · deriva de: {padres.get(nombre) or '—'} · cohesión: {co['texto']}", "",
           "## Qué cambia", "", _cambio(nombre) or "—", "",
           "## Resultados por año (R medio · operaciones)", ""]
    anios = pz.get("anios") or {}
    if anios:
        from . import pruebas
        cfg = pruebas.familias().get(familia) or {}
        if cfg.get("entrenamiento_hasta"):
            corte = int(cfg["entrenamiento_hasta"][:4])
            et = ("ventana de la familia", "validación")
        else:
            corte, et = ANIO_FUERA, ("entrenamiento", "fuera de muestra")
        lin += ["| Año | R medio | n | Tramo |", "|---|---|---|---|"]
        lin += [f"| {a} | {_num(v['r_medio'])} | {v['n']} | {et[a >= corte]} |" for a, v in anios.items()]
    else:
        lin.append("Sin mediciones todavía.")
    if mj:
        lin += ["", f"Le gana a {mj['madre']}: {mj['entrenamiento']['gana']} de {mj['entrenamiento']['de']} años dentro y "
                    f"{mj['fuera']['gana']} de {mj['fuera']['de']} fuera."]
    if r and r.get("validacion"):
        va = r["validacion"]
        v = (va.get("variante") or {}).get("resumen") or {}
        lin += ["", "## Validación", "", f"Regla: {va.get('regla')} · elegida: `{json.dumps(va.get('elegida'), ensure_ascii=False)}`", "",
                "| | R medio | n | p contra el azar | Monedas sobre el azar |", "|---|---|---|---|---|",
                f"| {nombre} | {_num(v.get('r_medio'))} | {v.get('n', 0)} | {v.get('p_nulo', '—')} | {v.get('monedas_sobre_nulo', '—')} |"]
        for k, x in (va.get("madres") or {}).items():
            s = x.get("resumen") or {}
            lin.append(f"| {k} | {_num(s.get('r_medio'))} | {s.get('n', 0)} | {s.get('p_nulo', '—')} | {s.get('monedas_sobre_nulo', '—')} |")
    dg = diagnostico.ultimo(nombre)
    if dg:
        lin += ["", "## Diagnóstico de pérdidas", "", "```", diagnostico.texto(dg), "```"]
    fzs = [x for x in lecciones(familia) if x["tipo"] == "fundamentacion" and x.get("estrategia") == nombre]
    if fzs:
        lin += ["", "## Fundamentaciones (la última primero)", ""]
        for fz in reversed(fzs):
            lin += _bloque_fundamentacion(fz) + [""]
    lec = [x for x in lecciones(familia) if x.get("estrategia") == nombre and x["tipo"] != "fundamentacion"]
    if lec:
        lin += ["", "## Lecciones, ideas y decisiones", ""] + [f"- {x['t_utc'][:10]} · {x['tipo']}: {x['texto']}" for x in lec]
    planes = sorted((carpeta_familia(familia) / "planes").glob(f"*_{nombre}_*.md"))
    if planes:
        lin += ["", "## Planes", ""] + [f"- `planes/{p.name}`" for p in planes]
    lin += ["", "## Archivos", ""]
    for ruta in (RAIZ / "pruebas" / f"{nombre}.py", banco.HIPOTESIS / f"{nombre}.py", _archivo() / nombre):
        if ruta.exists():
            lin.append(f"- `{ruta.relative_to(RAIZ).as_posix()}`")
    f = carpeta_familia(familia) / "variantes" / f"{nombre}.md"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(lin) + "\n", encoding="utf-8")
    return f


def historia(familia: str) -> Path:
    ss = sesiones(familia)
    lin = [f"# Historia de trabajo · familia {familia}", "",
           "Una entrada por conversación con el operador: qué pidió, qué se hizo, qué salió y qué se decidió. Sirve para "
           "retomar sin releer la bitácora entera y para que el sistema aprenda de lo que ya se probó.", ""]
    for i, s in enumerate(ss, 1):
        lin += [f"## {i}. {s.get('fecha', s['t_utc'][:10])} · {s['titulo']}", "", f"**Pedido:** {s['pedido']}", "",
                "**Qué se hizo:**", ""] + [f"- {x}" for x in _l(s["hecho"])] + [
                "", f"**Resultado:** {s['resultado']}", "", f"**Decisión:** {s['decision']}"]
        if s.get("bitacora"):
            lin.append(f"\nBitácora: {s['bitacora']}")
        if s.get("archivos"):
            lin.append("\nArchivos: " + ", ".join(f"`{a}`" for a in _l(s["archivos"])))
        lin.append("")
    f = carpeta_familia(familia) / "HISTORIA.md"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(lin) + "\n", encoding="utf-8")
    return f


def protocolo(nombre: str, idea: str | None = None) -> Path:
    """Paso 0 del ciclo: diagnóstico de la estrategia y borrador del plan previo, listo para llenar en modo plan."""
    from . import diagnostico
    fam = familia_de(nombre)
    d = diagnostico.diagnosticar(nombre)
    fd = diagnostico.guardar(d)
    h = hechos(nombre)
    lec = lecciones(fam)
    met = lecciones(FAMILIA_METODO)
    lin = [f"# Plan previo · {nombre} (familia {fam})", "",
           f"Borrador armado por `expedientes protocolo` el {_ahora_iso()[:16].replace('T', ' ')} UTC. Se completa en modo plan "
           "y la variante se arma recién con el sí del operador.", "",
           "## 1. Diagnóstico de la estrategia", "", "```", diagnostico.texto(d), "```", f"Detalle: `{fd.relative_to(RAIZ).as_posix()}`", "",
           "## 2. Señales para fundamentar (automáticas)", ""]
    for k, t in (("fuertes", "Fuertes"), ("debiles", "Débiles"), ("riesgos", "Riesgos")):
        lin += [f"**{t}:**", ""] + [f"- {x}" for x in h[k]] + [""]
    lin += ["## 3. Lo que ya se sabe de la familia", "", "**Probado y descartado:**", ""]
    lin += [f"- {x['texto']}" for x in lec if x["tipo"] == "descartado"] or ["- (nada)"]
    lin += ["", "**Ideas abiertas:**", ""] + ([f"- {x['texto']}" for x in lec if x["tipo"] == "idea"] or ["- (ninguna)"])
    lin += ["", "**Lecciones del método (todas las familias):**", ""] + ([f"- {x['texto']}" for x in met] or ["- (ninguna)"])
    v = None
    try:
        from . import pruebas
        mod_f = diagnostico._modulo(nombre)[1]
        v = pruebas.ventana_de(pruebas._linaje(mod_f))
    except SystemExit:
        pass
    lin += ["", "## 4. Plan (completar)", "",
            f"- **Idea (una sola):** {idea or '…'}",
            "- **Qué inconcordancia ataca y por qué:** …",
            "- **De dónde salió** (entrenamiento, operador, o vista en la validación: decirlo): …",
            f"- **Ventana y validación:** {('hasta ' + str(v['hasta_ms']) + ' ms; validación hasta ' + str(v.get('validacion_hasta_ms'))) if v else '…'}",
            "- **Regla de elección entre variantes:** …",
            "- **Criterio de éxito (escrito antes de mirar la validación):** …",
            "- **Qué la refutaría:** …",
            "- **Costo:** operaciones que quedarían, variantes que ya lleva la familia: …", "",
            "## 5. Formato del informe al operador", ""] + [f"{i}. **{t}:** {d_}" for i, (t, d_) in enumerate(FORMATO_REPORTE, 1)]
    f = carpeta_familia(fam) / "planes" / f"{_ahora_iso()[:10]}_{nombre}_borrador.md"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(lin) + "\n", encoding="utf-8")
    return f


def analizada(nombre: str) -> list[str]:
    """Qué le falta a una estrategia para poder darla por muerta (archivar o descartar): [] si nada."""
    from . import diagnostico
    fam = familia_de(nombre)
    falta = []
    if not fundamentacion(fam, nombre):
        falta.append("fundamentación (`expedientes fundamentar`)")
    if not diagnostico.ultimo(nombre):
        falta.append("diagnóstico de pérdidas (`expedientes protocolo` o `-m estrategias.diagnostico`)")
    return falta


def pendientes_de_analisis() -> list[dict]:
    """Estrategias que el árbitro marcó MUERTA (o que se descartaron) sin análisis completo."""
    out = []
    _, est = _estados_arbitro()
    for n, e in est.items():
        if e.get("estado") == "MUERTA" and not n.startswith("OP_"):
            falta = analizada(n)
            if falta:
                out.append({"nombre": n, "por": f"árbitro: {e.get('motivo', '')}", "falta": falta})
    return out


# --------------------------------------------------------------------------- páginas del módulo «Laboratorio» (app)

def _md_html(md: str, T) -> str:
    """Markdown simple (títulos, viñetas anidadas, tablas, negrita, código) a HTML con el estilo del laboratorio."""
    import re
    e = T.e

    def linea(x):
        x = e(x)
        x = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", x)
        return re.sub(r"`([^`]+)`", r"<code>\1</code>", x)
    out, pila, tabla, pre = [], [], [], False

    def cerrar_listas(hasta=0):
        while len(pila) > hasta:
            out.append("</ul>")
            pila.pop()

    def cerrar_tabla():
        if tabla:
            filas = [t for t in tabla if not re.match(r"^\|[-| ]+\|$", t)]
            cab, cuerpo = filas[0], filas[1:]
            celdas = lambda t: [c.strip() for c in t.strip("|").split("|")]
            out.append('<div class="scroll"><table><thead><tr>' + "".join(f"<th>{linea(c)}</th>" for c in celdas(cab))
                       + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{linea(c)}</td>" for c in celdas(t)) + "</tr>" for t in cuerpo)
                       + "</tbody></table></div>")
            tabla.clear()
    for raw in md.splitlines():
        if raw.startswith("```"):
            cerrar_listas(); cerrar_tabla()
            out.append("</pre>" if pre else "<pre>")
            pre = not pre
            continue
        if pre:
            out.append(e(raw))
            continue
        if raw.startswith("|"):
            cerrar_listas()
            tabla.append(raw)
            continue
        cerrar_tabla()
        m = re.match(r"^(\s*)- (.*)$", raw)
        if m:
            nivel = len(m.group(1)) // 2 + 1
            while len(pila) < nivel:
                out.append('<ul class="datos">')
                pila.append(1)
            cerrar_listas(nivel)
            out.append(f"<li>{linea(m.group(2))}</li>")
            continue
        cerrar_listas()
        m = re.match(r"^(#{1,4}) (.*)$", raw)
        if m:
            k = min(len(m.group(1)) + 1, 4)
            out.append(f"<h{k}>{linea(m.group(2))}</h{k}>")
        elif re.match(r"^\d+\. ", raw):
            out.append(f"<p>{linea(raw)}</p>")
        elif raw.strip():
            out.append(f"<p>{linea(raw)}</p>")
    cerrar_listas(); cerrar_tabla()
    if pre:
        out.append("</pre>")
    return "\n".join(out)


def _pagina(titulo: str, cuerpo: str, T) -> str:
    css = T.CSS + ("pre{white-space:pre-wrap;font-size:.85em;background:rgba(127,127,127,.12);color:inherit;padding:.6em;"
                   "border-radius:6px}details{margin:.4em 0}summary{cursor:pointer}")
    return ('<!DOCTYPE html>\n<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{T.e(titulo)}</title><style>{css}</style></head><body><main>{cuerpo}<footer>{T.e(T.PIE)}</footer></main></body></html>\n')


def paginas() -> list[Path]:
    """`vivo/laboratorio/`: índice (protocolo, formato, método, familias, pendientes) y una página por familia."""
    from .pagina import tablero as T
    e = T.e
    dest = criterio.VIVO / "laboratorio"
    dest.mkdir(parents=True, exist_ok=True)
    hechas = []
    fams = [f for f in familias() if (carpeta_familia(f) / "FICHA.md").is_file()]
    for fam in fams:
        c = carpeta_familia(fam)
        partes = [f"<header><h1>Familia {e(fam)}</h1><p class=\"lead\">La estrategia original y sus variantes como subtemas, "
                  "con lo que se probó, lo que se aprendió y cómo siguió el trabajo. Tiene números del tramo ciego y de la reserva: "
                  "no pasar a la fábrica ni a Gemini.</p>"
                  f"<p class=\"sub\">Rehecha el {e(T.fecha(criterio._ahora_ms()))}.</p></header>"]
        partes.append("<section>" + _md_html((c / "FICHA.md").read_text(encoding="utf-8").split("\n", 1)[1], T) + "</section>")
        vs = sorted((c / "variantes").glob("*.md"))
        if vs:
            partes.append("<section><h2>Subtemas: cada estrategia de la familia</h2>" + "".join(
                f"<details><summary><b>{e(v.stem)}</b> · {e(estado_de(v.stem))}</summary>"
                + _md_html(v.read_text(encoding="utf-8").split("\n", 1)[1], T) + "</details>" for v in vs) + "</section>")
        if (c / "HISTORIA.md").is_file():
            partes.append("<section><details open><summary><b>Historia de trabajo</b></summary>"
                          + _md_html((c / "HISTORIA.md").read_text(encoding="utf-8").split("\n", 1)[1], T) + "</details></section>")
        f = dest / f"{fam}.html"
        f.write_text(_pagina(f"Familia {fam}", "".join(partes), T), encoding="utf-8")
        hechas.append(f)
    met = lecciones(FAMILIA_METODO)
    pend = pendientes_de_analisis()
    filas = "".join(f"<tr><td><b>{e(fam)}</b></td><td>{len(miembros(fam))}</td>"
                    f"<td>{e(', '.join(n for n in miembros(fam) if estado_de(n) == 'en papel') or '—')}</td>"
                    f"<td>{e(', '.join(n for n in miembros(fam) if estado_de(n) == 'archivada') or '—')}</td>"
                    f"<td>{len(sesiones(fam))}</td></tr>" for fam in fams)
    cuerpo = ('<header><h1>Laboratorio interno</h1><p class="lead">Cómo se trabaja una estrategia para tener más certeza: '
              'el protocolo que se sigue siempre, el formato del informe y lo aprendido del método. Cada familia tiene su página '
              'con sus variantes como subtemas.</p>'
              f'<p class="sub">Rehecha el {e(T.fecha(criterio._ahora_ms()))}.</p></header>'
              '<section><h2>Familias</h2><div class="scroll"><table><thead><tr><th>Familia</th><th>Estrategias</th><th>En papel</th>'
              f'<th>Archivadas</th><th>Sesiones</th></tr></thead><tbody>{filas}</tbody></table></div></section>'
              '<section><h2>Protocolo (en orden, para cualquier estrategia)</h2><ol class="datos">'
              + "".join(f"<li><b>{e(t)}.</b> {_md_html(d_, T)[3:-4]}</li>" for t, d_ in PROTOCOLO) + "</ol></section>"
              '<section><h2>Formato del informe al operador</h2><ol class="datos">'
              + "".join(f"<li><b>{e(t)}:</b> {e(d_)}</li>" for t, d_ in FORMATO_REPORTE) + "</ol></section>"
              '<section><h2>Lecciones del método</h2><ul class="datos">'
              + ("".join(f"<li>{e(x['texto'])}</li>" for x in met) or "<li>(ninguna todavía)</li>") + "</ul></section>"
              '<section><h2>Pendientes de análisis antes de darlas por muertas</h2>'
              + ('<ul class="datos">' + "".join(f"<li><b>{e(p['nombre'])}</b> ({e(p['por'])}): falta {e('; '.join(p['falta']))}</li>"
                                                for p in pend) + "</ul>" if pend else '<p class="vacio">Ninguna.</p>') + "</section>")
    f = dest / "index.html"
    f.write_text(_pagina("Laboratorio interno", cuerpo, T), encoding="utf-8")
    return [f] + hechas


def _armar_app() -> None:
    import subprocess
    app = criterio.VIVO / "_app" / "armar_app.py"
    if app.is_file():
        subprocess.run([sys.executable, "-X", "utf8", "-B", str(app), str(criterio.VIVO)], capture_output=True, timeout=120)


def rehacer_familia(familia: str) -> list[Path]:
    hechos_ = [ficha_familia(familia), historia(familia)]
    hechos_ += [ficha_variante(familia, n) for n in miembros(familia)
                if estado_de(n) in ("en papel", "archivada") or pedazos(n).get("fuente")]
    return hechos_


# --------------------------------------------------------------------------- consola

def estado_txt() -> str:
    lin = ["Laboratorio interno", ""]
    for fam in familias():
        lin.append(f"• {fam}")
        for n in miembros(fam):
            lin.append(f"   {n}: {estado_de(n)} · cohesión {cohesion(n)['texto']}")
    return "\n".join(lin)


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = argv[0] if argv else ""
    if cmd == "estado":
        print(estado_txt())
        return 0
    if cmd == "cohesion" and len(argv) >= 2:
        for n in argv[1:]:
            print(json.dumps({**cohesion(n), "mejora": mejora(n, _padres()[n]) if _padres().get(n) else None},
                             ensure_ascii=False, default=float))
        return 0
    if cmd == "archivar" and len(argv) >= 2:
        motivo = argv[argv.index("--motivo") + 1] if "--motivo" in argv else "sin motivo anotado"
        print("archivada en", archivar(argv[1], motivo))
        return 0
    if cmd == "restaurar" and len(argv) == 2:
        print("vuelve al papel desde hoy:", restaurar(argv[1])["nombre"])
        return 0
    if cmd == "leccion" and len(argv) >= 4:
        est = argv[argv.index("--estrategia") + 1] if "--estrategia" in argv else None
        print(leccion(argv[1], argv[2], argv[3], est))
        print(ficha_familia(argv[1]))
        return 0
    if cmd == "hechos" and len(argv) == 2:
        print(json.dumps(hechos(argv[1]), ensure_ascii=False, indent=1))
        return 0
    if cmd == "fundamentar" and len(argv) >= 5 and argv[3] == "--json":
        d = json.loads(Path(argv[4]).read_text(encoding="utf-8"))
        print(fundamentar(argv[1], argv[2], d)["seguir"])
        print(ficha_familia(argv[1]))
        return 0
    if cmd == "familia" and len(argv) == 2:
        for f in rehacer_familia(argv[1]) + paginas():
            print(f)
        _armar_app()
        return 0
    if cmd == "protocolo" and len(argv) >= 2:
        idea = argv[argv.index("--idea") + 1] if "--idea" in argv else None
        print(protocolo(argv[1], idea))
        return 0
    if cmd == "sesion" and len(argv) >= 4 and argv[2] == "--json":
        sesion(argv[1], json.loads(Path(argv[3]).read_text(encoding="utf-8")))
        print(historia(argv[1]))
        return 0
    if cmd == "plan" and len(argv) >= 4:
        print(guardar_plan(familia_de(argv[1]), argv[1], Path(argv[2]), argv[3] if len(argv) > 3 else "plan"))
        return 0
    if cmd == "paginas":
        for fam in familias():
            rehacer_familia(fam)
        for f in paginas():
            print(f)
        _armar_app()
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
