"""Seguimiento completo de las estrategias que están en PAPEL (29-nov-2026, pedido del operador).

    python -X utf8 -B -m estrategias.seguimiento calcular F008_cohortes [--abrir]   # simula 2020 → entrada al papel
    python -X utf8 -B -m estrategias.seguimiento pagina                            # rehace vivo/seguimiento.html

Qué hace. Corre la estrategia CONGELADA (mismo archivo y mismos parámetros con que entró al catálogo; el sha256
tiene que coincidir) sobre toda la historia, en tres tramos simulados y uno real:

    entrenamiento   2020 → dic-2023        lo que el banco ya mostraba
    ciego           ene-2024 → jun-2025    el walk-forward que el banco solo informa como un bit
    reserva         jul-2025 → el día en que la estrategia entró al papel
    papel           desde la entrada al papel: las operaciones REALES de `papel_cierres.jsonl`, no simuladas

La simulación se corta en la entrada al papel a propósito (operador, 29-nov: «el cálculo sea diferido hasta que
empezó el papel… esas serían operaciones aparte porque se fueron probando casi a tiempo real y es la certeza mayor»).

La regla de aislamiento (el «harness»):
- Solo calcula para estrategias del catálogo (`banco.catalogo()`, las que están en papel). Cualquier otro nombre se
  rechaza: la fábrica, el banco y las hipótesis nuevas siguen sin ver nada después de 2023.
- Abrir el tramo ciego y la reserva de una familia es irreversible. La primera vez exige `--abrir` y lo anota en
  `ciego.json` (`reserva_gastada` y `wf_visto`), igual que se hizo con F017 y F034. Sus variantes futuras valen
  menos como evidencia en esos tramos: para ellas el examen limpio pasa a ser el papel.
- Los resultados quedan en `vivo/seguimiento/` y `vivo/seguimiento.html`, fuera de `hipotesis/`, que es lo único que
  el director y el constructor de la fábrica pueden leer (`fabrica.ALCANCE`, cwd = hipotesis/).
- No registra intentos (`registro_intentos.csv`), no escribe en `banco.jsonl` y no toca archivos firmados.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import banco, criterio, datos, metricas
from .f1 import RESERVA, WF
from .motor import simular

RAIZ = Path(__file__).resolve().parent
CIEGO = RAIZ / "ciego.json"
DIR = criterio.VIVO / "seguimiento"
PAGINA = criterio.VIVO / "seguimiento.html"
TRAMOS = ("entrenamiento", "ciego", "reserva")
TF_DATOS = ("1h", "4h", "1d")


def _ms(ts) -> int:
    return int(pd.Timestamp(ts).timestamp() * 1000)


def _entrada(nombre: str) -> dict:
    cat = {c["nombre"]: c for c in banco.catalogo()}
    if nombre not in cat:
        raise SystemExit(f"{nombre} no está en el catálogo (papel): el seguimiento completo es solo para estrategias en papel")
    c = cat[nombre]
    ruta = banco.HIPOTESIS / c["archivo"]
    if banco.sha256(ruta) != c["sha256"]:
        raise SystemExit(f"{ruta.name} cambió desde que entró al catálogo: no es la estrategia que está en papel")
    reg = c.get("regimen")
    return {**c, "ruta": ruta, "regimen": None if reg in (None, "None", "") else reg}


def _ciego() -> dict:
    return json.loads(CIEGO.read_text(encoding="utf-8"))


def abierta(nombre: str) -> bool:
    return nombre in _ciego().get("reserva_gastada", {})


def _marcar(nombre: str) -> None:
    c = _ciego()
    nota = ("29-nov-2026: abierta por el operador para el seguimiento completo (simulación hasta la entrada al papel; "
            "estrategias.seguimiento)")
    c.setdefault("reserva_gastada", {})[nombre] = nota
    c.setdefault("wf_visto", {})[nombre] = nota
    raw = CIEGO.read_bytes().decode("utf-8")
    txt = json.dumps(c, ensure_ascii=False, indent=1) + "\n"
    CIEGO.write_bytes((txt.replace("\n", "\r\n") if "\r\n" in raw else txt).encode("utf-8"))


def actualizar_datos(hasta_ms: int) -> None:
    """Baja las barras y el funding que falten hasta `hasta_ms` con los mismos actualizadores del laboratorio."""
    for sym in banco.MONEDAS:
        for tf in TF_DATOS:
            if int(datos.cargar(tf, sym)["t"].iloc[-1]) < hasta_ms:
                datos.actualizar_klines(tf, simbolo=sym)
        if int(datos.cargar_funding(sym)["t"].iloc[-1]) < hasta_ms:
            datos.actualizar_funding(simbolo=sym)


def _base(tf: str, sym: str, hasta: int) -> pd.DataFrame:
    """Lo mismo que `banco._base`, pero cortado en la entrada al papel en vez de en la reserva."""
    df = datos.cargar(tf, sym)
    df = df[df["t"] < hasta].reset_index(drop=True)
    met, fund = datos.cargar_derivados(sym)
    return datos.agregar_derivados(df, tf, met[met["t"] < hasta], fund[fund["t"] < hasta])


def _cargar(tf: str, sym: str, hasta: int, btc: dict) -> pd.DataFrame:
    df = _base(tf, sym, hasta)
    if sym == "BTCUSDT":
        return datos.agregar_macro(datos.agregar_btc(df, df), tf)
    if tf not in btc:
        btc[tf] = _base(tf, "BTCUSDT", hasta)
    return datos.agregar_macro(datos.agregar_btc(df, btc[tf]), tf)


def _tramo_de(t_ms: int) -> str:
    return "entrenamiento" if t_ms < _ms(WF) else "ciego" if t_ms < _ms(RESERVA) else "reserva"


def calcular(nombre: str, abrir: bool = False) -> dict:
    c = _entrada(nombre)
    if not abierta(nombre):
        if not abrir:
            raise SystemExit(f"{nombre}: su tramo ciego y su reserva siguen cerrados. Abrirlos es irreversible y lo "
                             "decide el operador: repetir con --abrir")
        _marcar(nombre)
    # 30-nov (operador): una variante que entró al papel después que su madre se simula solo hasta la entrada de la
    # madre (`simular_hasta_ms` del catálogo), para no mezclar con el período en que la madre ya operaba en papel
    hasta = int(c.get("simular_hasta_ms") or c["desde_ms"])
    actualizar_datos(hasta)
    mod = banco.cargar_modulo(c["ruta"])
    tf, reg, lado = c["tf"], c["regimen"], banco.lado_de(c)
    btc: dict = {}
    d1_btc = _cargar("1d", "BTCUSDT", hasta, btc)
    rng = np.random.default_rng(17)
    pool, nulos, por_moneda = {t: [] for t in TRAMOS}, {t: [] for t in TRAMOS}, []
    for sym in c.get("monedas") or banco.MONEDAS:
        df = _cargar(tf, sym, hasta, btc)
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < hasta].reset_index(drop=True)
        ok = banco.en_regimen(df["t"], d1_btc, reg)
        sen = [s for s in mod.senales(df, **c["params"]) if s.i + 1 < len(df) and (ok[s.i + 1] if reg else True)]
        if lado:
            sen = [s for s in sen if s.dir == lado]
        ops = simular(df, sen, fund, desliz=banco.DESLIZ)
        if not len(ops):
            continue
        ops["moneda"] = sym[:-4]
        ops["tramo"] = [_tramo_de(int(t)) for t in ops["t_entrada"]]
        t = df["t"].to_numpy(np.int64)
        lim = {"entrenamiento": (0, int(np.searchsorted(t, _ms(WF)))),
               "ciego": (int(np.searchsorted(t, _ms(WF))), int(np.searchsorted(t, _ms(RESERVA)))),
               "reserva": (int(np.searchsorted(t, _ms(RESERVA))), len(df))}
        for tr in TRAMOS:
            x = ops[ops["tramo"] == tr].reset_index(drop=True)
            pool[tr].append(x)
            fila = {"moneda": sym[:-4], "tramo": tr, "n": len(x)}
            a, b = lim[tr]
            if len(x) >= 5 and b - a > 50:
                nl = banco._nulo(df.iloc[:b].reset_index(drop=True), x, a, rng, ok[:b] if reg else None, fund)
                nulos[tr].append((x["neto"].to_numpy(float), nl))
                fila.update(real=float(x["neto"].mean()), nulo=float(nl.mean()), exceso=float(x["neto"].mean() - nl.mean()))
            por_moneda.append(fila)
    tramos = {}
    for tr in TRAMOS:
        xs = [x for x in pool[tr] if len(x)]
        ops = pd.concat(xs, ignore_index=True).sort_values("t_entrada").reset_index(drop=True) if xs else pd.DataFrame()
        r = metricas.resumen(ops, d1_btc)
        if r["n"]:
            real = np.concatenate([a for a, _ in nulos[tr]]) if nulos[tr] else np.empty(0)
            nl = np.concatenate([b for _, b in nulos[tr]], axis=1) if nulos[tr] else np.empty((500, 0))
            r["p_nulo"] = float((nl.mean(axis=1) >= real.mean()).mean()) if len(real) else None
            r["r_medio"], r["r_total"] = float(ops["r"].mean()), float(ops["r"].sum())
            exc = [m for m in por_moneda if m["tramo"] == tr and "exceso" in m]
            r["monedas_sobre_nulo"] = f"{sum(m['exceso'] > 0 for m in exc)}/{len(exc)}"
            fin = {"entrenamiento": _ms(WF), "ciego": _ms(RESERVA), "reserva": hasta}[tr]
            ini = {"entrenamiento": _ms("2020-01-01"), "ciego": _ms(WF), "reserva": _ms(RESERVA)}[tr]
            r["semanas"] = (fin - ini) / (7 * 86_400_000)
            anio = pd.to_datetime(ops["t_entrada"], unit="ms", utc=True).dt.year
            r["por_anio"] = {int(a): {"n": int(len(g)), "expectativa": float(g["neto"].mean()), "r_total": float(g["r"].sum())}
                             for a, g in ops.groupby(anio)}
            r["lados"] = {nm: {"n": int((ops["dir"] == d).sum()), "r_medio": float(ops.loc[ops["dir"] == d, "r"].mean())}
                          for nm, d in (("largo", 1), ("corto", -1)) if (ops["dir"] == d).any()}
        tramos[tr] = {k: v for k, v in r.items() if not (isinstance(v, float) and not np.isfinite(v))}
    out = {"nombre": nombre, "archivo": c["archivo"], "sha256": c["sha256"], "tf": tf, "params": c["params"],
           "seccion": c.get("seccion"), "regimen": reg, "papel_desde_ms": int(c["desde_ms"]),
           "simulado_hasta_ms": hasta, "simulado_hasta_nota": c.get("simular_hasta_nota"),
           "calculado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "tramos": tramos, "por_moneda": por_moneda}
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f"{nombre}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    with open(DIR / "registro.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t_utc": out["calculado_utc"], "nombre": nombre, "sha256": c["sha256"],
                            "n": {t: tramos[t].get("n", 0) for t in TRAMOS}}, ensure_ascii=False) + "\n")
    return out


# ------------------------------------------------------------------ página (se rehace con el tablero, cada hora)
def papel(nombre: str, desde_ms: int) -> dict:
    cs = [c for c in criterio.leer("papel_cierres") or [] if c.get("estrategia") == nombre and c.get("estado") == "ok"
          and (c.get("t_entrada") or 0) >= desde_ms]
    rs = [float(c["r"]) for c in cs if c.get("r") is not None]
    netos = [float(c["neto"]) for c in cs if c.get("neto") is not None]
    sem = (criterio._ahora_ms() - desde_ms) / (7 * 86_400_000)
    return {"n": len(rs), "r_total": sum(rs), "r_medio": sum(rs) / len(rs) if rs else None,
            "expectativa": sum(netos) / len(netos) if netos else None,
            "aciertos": sum(r > 0 for r in rs) / len(rs) if rs else None, "semanas": sem}


def pagina() -> Path:
    from .pagina import tablero as T
    e, num, pct, pval, coma, fecha = T.e, T.num, T.pct, T.pval, T.coma, T.fecha
    bloques = []
    for f in sorted(DIR.glob("F*.json")) if DIR.is_dir() else []:
        d = json.loads(f.read_text(encoding="utf-8"))
        p = papel(d["nombre"], d["papel_desde_ms"])
        filas = []
        etiquetas = {"entrenamiento": "Entrenamiento · 2020 → dic-2023 (simulado)",
                     "ciego": "Tramo ciego · ene-2024 → jun-2025 (simulado)",
                     "reserva": f"Reserva · jul-2025 → {fecha(d.get('simulado_hasta_ms') or d['papel_desde_ms'], False)} (simulado"
                                f"{'; corte en la ' + d['simulado_hasta_nota'] if d.get('simulado_hasta_nota') else ''})"}
        for tr in TRAMOS:
            r = d["tramos"].get(tr) or {}
            sem = r.get("semanas")
            filas.append(f"<tr><td>{e(etiquetas[tr])}</td><td class=num>{r.get('n', 0)}</td>"
                         f"<td class=num>{coma(num((r.get('n') or 0) / sem, 2)) if sem else '—'}</td>"
                         f"<td class=num>{pct(r.get('expectativa'))}</td><td class=num>{coma(num(r.get('r_medio'), 3, True))}</td>"
                         f"<td class=num>{coma(num(r.get('r_total'), 1, True))}</td><td class=num>{coma(num(r.get('pf'), 2))}</td>"
                         f"<td class=num>{pct(r.get('aciertos'), 0).replace('+', '')}</td><td class=num>{pval(r.get('p_nulo'))}</td>"
                         f"<td class=num>{e(r.get('monedas_sobre_nulo') or '—')}</td></tr>")
        filas.append(f"<tr class=real><td><b>Papel · desde {fecha(d['papel_desde_ms'], False)} (operaciones reales)</b></td>"
                     f"<td class=num><b>{p['n']}</b></td><td class=num>{coma(num(p['n'] / p['semanas'], 2)) if p['semanas'] else '—'}</td>"
                     f"<td class=num>{pct(p['expectativa'])}</td><td class=num><b>{coma(num(p['r_medio'], 3, True))}</b></td>"
                     f"<td class=num><b>{coma(num(p['r_total'], 1, True))}</b></td><td class=num>—</td>"
                     f"<td class=num>{pct(p['aciertos'], 0).replace('+', '')}</td><td class=num>—</td><td class=num>—</td></tr>")
        anios = {}
        for tr in TRAMOS:
            for a, v in ((d["tramos"].get(tr) or {}).get("por_anio") or {}).items():
                x = anios.setdefault(a, {"n": 0, "r": 0.0})
                x["n"] += v["n"]
                x["r"] += v["r_total"]
        fa = "".join(f"<tr><td>{a}</td><td class=num>{v['n']}</td><td class=num>{coma(num(v['r'], 1, True))}</td>"
                     f"<td class=num>{coma(num(v['r'] / v['n'], 3, True)) if v['n'] else '—'}</td></tr>"
                     for a, v in sorted(anios.items(), key=lambda kv: int(kv[0])))
        sec = f" · sección {d['seccion']} (BTC {d['regimen'].lower()})" if d.get("seccion") and d.get("regimen") else ""
        bloques.append(f"""<section><h2>{e(d['nombre'])}</h2>
<p class="sub">{e(d['tf'])}{e(sec)} · parámetros {e(d['params'])} · calculado {e(d['calculado_utc'][:16].replace('T', ' '))} UTC</p>
<div class="scroll"><table><thead><tr><th>Tramo</th><th>Operaciones</th><th>Por semana</th><th>Resultado medio</th><th>R medio</th>
<th>R total</th><th>PF</th><th>Ganadoras</th><th>p contra el azar</th><th>Monedas sobre el azar</th></tr></thead>
<tbody>{''.join(filas)}</tbody></table></div>
<details><summary>Por año (los tres tramos simulados)</summary><div class="scroll"><table><thead><tr><th>Año</th>
<th>Operaciones</th><th>R total</th><th>R medio</th></tr></thead><tbody>{fa}</tbody></table></div></details></section>""")
    if not bloques:
        bloques.append('<p class="vacio">Todavía no se calculó el seguimiento de ninguna estrategia.</p>')
    css = T.CSS + "tr.real td{background:var(--ok-bg)}"
    html = ('<!DOCTYPE html>\n<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>Seguimiento completo</title><style>{css}</style></head><body><main><header><h1>Seguimiento completo de las estrategias en papel</h1>'
            '<p class="lead">Cada estrategia tal como entró al papel, sin cambios. Los tres primeros tramos son simulación con costos '
            'y funding; la simulación se corta el día en que la estrategia entró al papel. Desde ahí cuenta la fila verde: las '
            'operaciones reales del papel, que son la prueba más fuerte porque se hicieron casi en tiempo real.</p>'
            f'<p class="sub">Página rehecha el {e(fecha(criterio._ahora_ms()))}. La fila del papel se actualiza cada hora; '
            'la simulación no cambia.</p></header>' + "".join(bloques)
            + '<section><h2>Cómo leerla</h2><ul class="datos"><li><b>R</b>: ganancia o pérdida en múltiplos de lo arriesgado hasta el stop.</li>'
            '<li><b>p contra el azar</b>: qué tan seguido entradas al azar del mismo lado y duración ganan lo mismo o más. Bajo es mejor.</li>'
            '<li><b>Tramo ciego y reserva</b>: años que la fábrica nunca vio. Abrirlos fue decisión del operador el 29-nov y quedó anotado; '
            'la fábrica y el banco siguen sin verlos.</li></ul></section>'
            f'<footer>{e(T.PIE)}</footer></main></body></html>\n')
    PAGINA.write_text(html, encoding="utf-8")
    return PAGINA


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "calcular":
        for nm in [a for a in argv[1:] if not a.startswith("--")]:
            d = calcular(nm, abrir="--abrir" in argv)
            print(nm, {t: (d["tramos"][t].get("n"), round(d["tramos"][t].get("r_medio") or 0, 3)) for t in TRAMOS})
        print(pagina())
        return 0
    if argv[:1] == ["pagina"]:
        print(pagina())
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
