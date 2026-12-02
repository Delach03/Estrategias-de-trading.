"""Sección Pruebas: un banco de pruebas aislado para probar variantes (29-nov-2026, pedido del operador).

    python -X utf8 -B -m estrategias.pruebas probar F008v1_cohortes_lento      # prueba estrategias/pruebas/<archivo>.py
    python -X utf8 -B -m estrategias.pruebas probar F008v1_cohortes_lento --anios 2023 2024   # + año por año, con la madre
    python -X utf8 -B -m estrategias.pruebas probar F008v3_cohortes_oi --validar  # ventana de su familia + validación
    python -X utf8 -B -m estrategias.pruebas pagina                           # rehace vivo/pruebas.html
    python -X utf8 -B -m estrategias.pruebas promover F008v1_cohortes_lento   # la pasa al banco de verdad (decide el operador)

Para sacar una del papel sin perderla, y para la ficha de cada familia: `estrategias/expedientes.py` (laboratorio interno).

Para qué. El operador quiere mejorar lo que ya funciona sin ensuciar lo que se va midiendo. Una variante se prueba
acá, aparte, y la estrategia original sigue en papel sin cambios.

Qué queda aislado:
- Las variantes viven en `estrategias/pruebas/`, fuera de `hipotesis/`: la fábrica no las lee, el banco no las juzga
  y el papel no las opera.
- Solo se mide el ENTRENAMIENTO (2020 → dic-2023), con las mismas monedas, costos, funding, filtro de régimen y de
  lado que el banco. Nunca el tramo ciego, la reserva ni el papel. Así una variante no se ajusta a los años que
  sirven para juzgarla.
- No escribe en `registro_intentos.csv` ni en `banco.jsonl`. Cada prueba se anota en `vivo/pruebas/registro.jsonl`
  y la página muestra cuántas variantes se probaron por familia: probar muchas y quedarse con la mejor también es
  suerte, y ese conteo es lo que lo deja a la vista.

Cómo sale de acá. `promover` copia el archivo a `hipotesis/`. Desde ese momento cuenta como una hipótesis más: el
banco la juzga con las reglas de siempre y, si entra al catálogo, va al papel COMO ESTRATEGIA NUEVA, al lado de la
original. Para las familias que ya abrieron su reserva (`ciego.json`), el examen que vale para la variante es el papel.
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import banco, criterio, datos, metricas
from .f1 import RESERVA, WF
from .motor import simular, verificar_sin_lookahead

RAIZ = Path(__file__).resolve().parent
CARPETA = RAIZ / "pruebas"
VIVO_P = criterio.VIVO / "pruebas"
REGISTRO = VIVO_P / "registro.jsonl"
PAGINA = criterio.VIVO / "pruebas.html"
WF_MS = int(WF.timestamp() * 1000)
RESERVA_MS = int(RESERVA.timestamp() * 1000)


def _ruta(nombre: str) -> Path:
    r = CARPETA / (nombre if nombre.endswith(".py") else f"{nombre}.py")
    if not r.is_file():
        raise SystemExit(f"no existe {r}")
    return r


def _ficha(ruta: Path):
    prob = banco.revisar_codigo(ruta.read_text(encoding="utf-8"))
    if prob:
        raise SystemExit("código no permitido: " + "; ".join(prob))
    mod = banco.cargar_modulo(ruta)
    try:
        f = banco._ficha(mod, ruta)
    except banco.Invalida as e:
        raise SystemExit(f"FICHA inválida: {e}")
    if (banco.HIPOTESIS / ruta.name).exists():
        raise SystemExit(f"ya hay una hipótesis {ruta.name} en hipotesis/: cambiar el nombre de la variante")
    return mod, f


def _madre(nombre: str | None) -> dict | None:
    """Entrenamiento de la estrategia de la que deriva, tal como lo dejó el banco (para comparar)."""
    if not nombre:
        return None
    rec = next((r for r in reversed(criterio.leer("banco") or []) if r.get("nombre") == nombre), None)
    t = ((rec or {}).get("tramos") or {}).get("entrenamiento") or {}
    s = t.get("resumen") or {}
    return {"nombre": nombre, "n": s.get("n"), "expectativa": s.get("expectativa"), "pf": s.get("pf"),
            "p_nulo": t.get("p_nulo"), "monedas_sobre_nulo": t.get("monedas_sobre_nulo")} if s else {"nombre": nombre}


def _anio(mod, f: dict, anio: int, tope_ms: int | None = None) -> dict:
    """La estrategia en UN año calendario (30-nov, pedido del operador: «pruébalo en 2023 y 2024»).

    Calienta con los datos previos y solo cuenta las operaciones que ENTRAN en ese año. Primera variante de la
    FICHA, mismos costos, funding, régimen y lado que el banco. Sin modelo nulo: es para comparar con la madre."""
    desde = int(pd.Timestamp(f"{anio}-01-01", tz="UTC").timestamp() * 1000)
    hasta = int(pd.Timestamp(f"{anio + 1}-01-01", tz="UTC").timestamp() * 1000)
    if tope_ms:                                       # no pasar de la entrada al papel de la familia
        hasta = min(hasta, tope_ms)
    reg, lado, p = f.get("regimen"), banco.lado_de(f), f["variantes"][0]
    btc: dict = {}
    d1 = _carga("1d", "BTCUSDT", hasta, btc)
    d1 = d1[d1["t"] < hasta].reset_index(drop=True)
    xs = []
    for sym in banco.MONEDAS:
        df = _carga(f["tf"], sym, hasta, btc)
        df = df[df["t"] < hasta].reset_index(drop=True)
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < hasta].reset_index(drop=True)
        t, ok = df["t"].to_numpy(np.int64), banco.en_regimen(df["t"], d1, reg)
        sen = [s for s in mod.senales(df, **p) if s.i + 1 < len(df) and t[s.i + 1] >= desde
               and (ok[s.i + 1] if reg else True) and (not lado or s.dir == lado)]
        ops = simular(df, sen, fund, desliz=banco.DESLIZ)
        if len(ops):
            xs.append(ops)
    if not xs:
        return {"n": 0}
    ops = pd.concat(xs, ignore_index=True)
    r = metricas.resumen(ops, d1)
    out = {k: r[k] for k in ("n", "expectativa", "pf", "aciertos", "barras_medias") if k in r}
    out.update(r_medio=float(ops["r"].mean()), r_total=float(ops["r"].sum()),
               por_tramo=r.get("por_tramo", {}), motivos=ops["motivo"].value_counts().to_dict())
    return {k: v for k, v in out.items() if not (isinstance(v, float) and not np.isfinite(v))}


def _anios(mod, f: dict, anios: list[int], linaje: list[str] | None = None, tope_ms: int | None = None) -> dict:
    """Variante y madre año por año. Un año de 2024 en adelante solo si la familia ya abrió ese tramo
    (`ciego.json`: `wf_visto` para 2024, `reserva_gastada` desde 2025): así una familia todavía a ciegas no gasta
    su tramo ciego ni su reserva en Pruebas. Nunca pasa de `tope_ms` (la entrada al papel de la familia)."""
    linaje = linaje or [f["nombre"]] + ([f["deriva_de"]] if f.get("deriva_de") else [])
    fin = int(pd.Timestamp(f"{max(anios) + 1}-01-01", tz="UTC").timestamp() * 1000)
    permitido(linaje, min(fin, tope_ms) if tope_ms else fin)
    madre = f.get("deriva_de")
    mm = mf = None
    if madre and (banco.HIPOTESIS / f"{madre}.py").is_file():
        mm = banco.cargar_modulo(banco.HIPOTESIS / f"{madre}.py")
        mf = banco._ficha(mm, banco.HIPOTESIS / f"{madre}.py")
    return {str(a): {"variante": _anio(mod, f, a, tope_ms), "madre": _anio(mm, mf, a, tope_ms) if mm else None} for a in anios}


def _carga(tf: str, sym: str, hasta_ms: int, btc: dict):
    """`banco._cargar` corta todo en la reserva (2025-07). Para medir más allá, el cargador del seguimiento, que corta
    en `hasta_ms` (mismas columnas: derivados, `btc_*`, `macro_*`). Hasta la reserva, el del banco, igual que siempre."""
    if hasta_ms > RESERVA_MS:
        from . import seguimiento
        return seguimiento._cargar(tf, sym, hasta_ms, btc)
    return banco._cargar(tf, sym)


def _ms(fecha: str) -> int:
    return int(pd.Timestamp(fecha, tz="UTC").timestamp() * 1000)


def _linaje(f: dict) -> list[str]:
    """La variante, su madre, la madre de su madre… hasta la raíz de la familia."""
    from . import expedientes
    padres = expedientes._padres()
    out, n = [f["nombre"]], f.get("deriva_de")
    while n and n not in out:
        out.append(n)
        n = padres.get(n)
    return out


def permitido(linaje: list[str], hasta_ms: int, ciego: dict | None = None) -> None:
    """Medir hasta `hasta_ms` exige que la familia (cualquiera de su linaje) ya haya abierto ese tramo:
    después de 2024-01 el tramo ciego (`wf_visto`), después de 2025-07 la reserva (`reserva_gastada`)."""
    c = ciego if ciego is not None else json.loads((RAIZ / "ciego.json").read_text(encoding="utf-8"))
    if hasta_ms > WF_MS and not any(x in c.get("wf_visto", {}) for x in linaje):
        raise SystemExit(f"{linaje[-1]} todavía tiene su tramo ciego cerrado: solo se puede medir hasta {WF.date()}")
    if hasta_ms > RESERVA_MS and not any(x in c.get("reserva_gastada", {}) for x in linaje):
        raise SystemExit(f"{linaje[-1]} todavía tiene su reserva cerrada: solo se puede medir hasta {RESERVA.date()}")


def familias() -> dict:
    """`laboratorio_interno/familias.json`: ventana de entrenamiento propia de una familia (30-nov, operador)."""
    from . import expedientes
    f = expedientes.LAB / "familias.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}


def ventana_de(linaje: list[str]) -> dict:
    fam = linaje[-1]
    c = familias().get(fam)
    if not c:
        return {"familia": fam, "hasta_ms": WF_MS, "validacion_hasta_ms": None, "elegir_desde": ELEGIR_DESDE}
    return {"familia": fam, "hasta_ms": _ms(c["entrenamiento_hasta"]), "validacion_hasta_ms": c.get("validacion_hasta_ms"),
            "motivo": c.get("motivo"), "elegir_desde": int(c.get("elegir_desde", ELEGIR_DESDE))}


def _resumir(pool: list, nulos: list, por_moneda: list, d1, params: dict) -> dict:
    xs = [x for x in pool if len(x)]
    ops = pd.concat(xs, ignore_index=True).sort_values("t_entrada").reset_index(drop=True) if xs else pd.DataFrame()
    r = metricas.resumen(ops, d1)
    if r["n"]:
        if nulos:
            real = np.concatenate([a for a, _ in nulos])
            nl = np.concatenate([b for _, b in nulos], axis=1)
            r["p_nulo"] = float((nl.mean(axis=1) >= real.mean()).mean()) if len(real) else None
            exc = [m for m in por_moneda if "exceso" in m]
            r["monedas_sobre_nulo"] = f"{sum(m['exceso'] > 0 for m in exc)}/{len(exc)}"
        r["r_medio"], r["r_total"] = float(ops["r"].mean()), float(ops["r"].sum())
        anio = pd.to_datetime(ops["t_entrada"], unit="ms", utc=True).dt.year
        r["por_anio"] = {int(a): {"n": int(len(g)), "r_total": float(g["r"].sum()), "r_medio": float(g["r"].mean())}
                         for a, g in ops.groupby(anio)}
        r["por_lado"] = {nom: {"n": int((ops["dir"] == d).sum()),
                               "r_medio": float(ops.loc[ops["dir"] == d, "r"].mean()) if (ops["dir"] == d).any() else None}
                         for nom, d in (("largo", 1), ("corto", -1))}
    limpio = {k: v for k, v in r.items() if not (isinstance(v, float) and not np.isfinite(v))}
    return {"params": params, "resumen": limpio, "por_moneda": por_moneda}


def _ventana(mod, f: dict, desde_ms: int, hasta_ms: int, variantes: list[int] | None = None,
             lookahead: bool = False) -> dict:
    """Simula la estrategia con datos < hasta_ms y cuenta las operaciones que ENTRAN desde desde_ms (calienta con lo
    previo). Mismos costos, funding, régimen y lado que el banco. El nulo (p contra el azar, monedas sobre el azar)
    se calcula para la primera variante pedida."""
    tf, reg, lado = f["tf"], f.get("regimen"), banco.lado_de(f)
    vs = list(range(len(f["variantes"]))) if variantes is None else variantes
    btc: dict = {}
    d1 = _carga("1d", "BTCUSDT", hasta_ms, btc)
    d1 = d1[d1["t"] < hasta_ms].reset_index(drop=True)
    rng = np.random.default_rng(17)
    pool, nulos, por_moneda = {k: [] for k in vs}, [], []
    for sym in banco.MONEDAS:
        df = _carga(tf, sym, hasta_ms, btc)
        df = df[df["t"] < hasta_ms].reset_index(drop=True)
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < hasta_ms].reset_index(drop=True)
        ok = banco.en_regimen(df["t"], d1, reg)
        t = df["t"].to_numpy(np.int64)
        desde_i = int(np.searchsorted(t, desde_ms))
        for k in vs:
            p = f["variantes"][k]
            sen = [s for s in mod.senales(df, **p) if s.i + 1 < len(df) and t[s.i + 1] >= desde_ms
                   and (ok[s.i + 1] if reg else True)]
            if lado:
                sen = [s for s in sen if s.dir == lado]
            ops = simular(df, sen, fund, desliz=banco.DESLIZ)
            pool[k].append(ops)
            if k == vs[0]:
                fila = {"moneda": sym[:-4], "n": len(ops)}
                if len(ops) >= 5:
                    nl = banco._nulo(df, ops, desde_i, rng, ok if reg else None, fund)
                    nulos.append((ops["neto"].to_numpy(float), nl))
                    fila.update(real=float(ops["neto"].mean()), exceso=float(ops["neto"].mean() - nl.mean()))
                por_moneda.append(fila)
            if lookahead and sym == "BTCUSDT" and k == vs[0] and len(df) > 400:
                prob = verificar_sin_lookahead(lambda x, p=p: mod.senales(x, **p), df.iloc[: len(df) // 2], cortes_al_azar=10)
                if prob:
                    raise SystemExit(f"la variante mira el futuro (lookahead): {prob[:2]}")
    return {k: _resumir(pool[k], nulos if k == vs[0] else [], por_moneda if k == vs[0] else [], d1, f["variantes"][k])
            for k in vs}


def _madres_en(linaje: list[str], desde_ms: int, hasta_ms: int) -> dict:
    """Cada antecesor que está en `hipotesis/`, medido en la MISMA ventana (su primera variante)."""
    out = {}
    for nm in linaje[1:]:
        ruta = banco.HIPOTESIS / f"{nm}.py"
        if ruta.is_file():
            mm = banco.cargar_modulo(ruta)
            out[nm] = _ventana(mm, banco._ficha(mm, ruta), desde_ms, hasta_ms, variantes=[0])[0]
    return out


def _compacta(nombre: str, x: dict) -> dict:
    s = x.get("resumen") or {}
    return {"nombre": nombre, "n": s.get("n"), "expectativa": s.get("expectativa"), "pf": s.get("pf"),
            "p_nulo": s.get("p_nulo"), "monedas_sobre_nulo": s.get("monedas_sobre_nulo"), "r_medio": s.get("r_medio")}


ELEGIR_DESDE = 2023        # regla de elección para la validación, escrita antes de mirarla: mejor R medio desde 2023


def medir(ruta: Path, registrar: bool = True, anios: list[int] | None = None, validar: bool = False,
          hasta_ms: int | None = None) -> dict:
    mod, f = _ficha(ruta)
    lin = _linaje(f)
    v = ventana_de(lin)
    hasta = hasta_ms or v["hasta_ms"]
    permitido(lin, hasta)
    res = _ventana(mod, f, 0, hasta, lookahead=True)
    r0 = res[0]
    extendida = hasta != WF_MS
    otras = [{"params": x["params"], "n": x["resumen"].get("n", 0), "expectativa": x["resumen"].get("expectativa"),
              "r_medio": x["resumen"].get("r_medio"), "p_nulo": x["resumen"].get("p_nulo"),
              "por_anio": x["resumen"].get("por_anio")} for k, x in res.items() if k != 0]
    fin = pd.Timestamp(hasta, unit="ms", tz="UTC") - pd.Timedelta(days=1)
    out = {"t_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "nombre": f["nombre"],
           "archivo": ruta.name, "sha256": banco.sha256(ruta), "deriva_de": f.get("deriva_de"), "tf": f["tf"],
           "seccion": f.get("seccion"), "cambio": f.get("cambio") or f.get("regla"), "params": f["variantes"][0],
           "tramo": f"entrenamiento 2020 → {fin.strftime('%d-%m-%Y')}", "ventana": {**v, "hasta_ms": hasta},
           "resumen": r0["resumen"], "otras_variantes": otras, "por_moneda": r0["por_moneda"],
           "madre": _madre(f.get("deriva_de"))}
    if extendida:                                    # la madre del banco se midió en otra ventana: se mide acá
        out["madres"] = _madres_en(lin, 0, hasta)
        if f.get("deriva_de") in out["madres"]:
            out["madre"] = _compacta(f["deriva_de"], out["madres"][f["deriva_de"]])
    if anios:
        out["por_anio_aparte"] = _anios(mod, f, anios, lin, v.get("validacion_hasta_ms"))
    if validar:
        vh = v.get("validacion_hasta_ms")
        if not vh or vh <= hasta:
            raise SystemExit(f"la familia {v['familia']} no tiene validación configurada en familias.json")
        permitido(lin, vh)

        def desde_elegir(x):
            pa = {int(a): y for a, y in (x["resumen"].get("por_anio") or {}).items() if int(a) >= v["elegir_desde"]}
            n = sum(y["n"] for y in pa.values())
            return sum(y["r_total"] for y in pa.values()) / n if n else float("-inf")
        k = max(res, key=lambda j: desde_elegir(res[j]))
        val = _ventana(mod, f, hasta, vh, variantes=[k])[k]
        if k != 0:                                    # el p de la ventana se calculó para la primera variante
            out["ventana_elegida"] = _ventana(mod, f, 0, hasta, variantes=[k])[k]
        out["validacion"] = {"desde_ms": hasta, "hasta_ms": vh,
                             "regla": f"variante con mejor R medio desde {v['elegir_desde']} dentro de la ventana",
                             "elegida": f["variantes"][k], "variante": val, "madres": _madres_en(lin, hasta, vh)}
    if registrar:
        VIVO_P.mkdir(parents=True, exist_ok=True)
        with open(REGISTRO, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(out, ensure_ascii=False, default=float) + "\n")
    return out


def promover(nombre: str) -> Path:
    ruta = _ruta(nombre)
    _ficha(ruta)
    dest = banco.HIPOTESIS / ruta.name
    shutil.copy2(ruta, dest)
    with open(VIVO_P / "registro.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"t_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "nombre": ruta.stem,
                             "promovida": True, "sha256": banco.sha256(ruta)}, ensure_ascii=False) + "\n")
    return dest


def _txt_anios(r: dict, e, num, coma) -> str:
    """Línea «2023: R medio · n (original) …» bajo el nombre de la variante, si se midió año por año."""
    pa = r.get("por_anio_aparte") or {}
    if not pa:
        return ""
    def uno(x):
        return f"{coma(num((x or {}).get('r_medio'), 3))} R · {(x or {}).get('n', 0)}" if (x or {}).get("n") else "sin operaciones"
    partes = [f"{e(a)}: <b>{uno(x.get('variante'))}</b> (original {uno(x.get('madre'))})" for a, x in pa.items()]
    return "<br><span class=sub>Por año, R medio · operaciones: " + " · ".join(partes) + "</span>"


def _txt_ventana(r: dict, e, num, coma) -> str:
    """Si la prueba usó la ventana propia de su familia, decirlo; y la validación, si la hubo."""
    v = r.get("ventana") or {}
    if v.get("hasta_ms", WF_MS) == WF_MS:
        return ""
    txt = f"<br><span class=sub>Ventana de la familia {e(v.get('familia'))}: {e(r.get('tramo', ''))}"
    va = r.get("validacion")
    if va:
        x, ms = (va.get("variante") or {}).get("resumen") or {}, va.get("madres") or {}
        m = "; ".join(f"{e(k)} {coma(num((y.get('resumen') or {}).get('r_medio'), 3))} R · {(y.get('resumen') or {}).get('n', 0)}"
                      for k, y in ms.items())
        fin = pd.Timestamp(va["hasta_ms"], unit="ms", tz="UTC").strftime("%d-%m-%Y")
        txt += (f" · <b>validación 01-01-2026 → {e(fin)}</b> con {e(va.get('elegida'))}: "
                f"<b>{coma(num(x.get('r_medio'), 3))} R · {x.get('n', 0)}</b> (p {coma(num(x.get('p_nulo'), 3))}; {m})")
    return txt + "</span>"


def _lab_interno(T) -> str:
    """Sección del laboratorio interno (familias, archivadas, cohesión). Si falla, la página sale igual."""
    try:
        from . import expedientes
        return expedientes.seccion_html(T)
    except Exception as ex:                                   # la página de pruebas no se cae por esto
        return f'<section><h2>Laboratorio interno</h2><p class="vacio">No se pudo armar: {T.e(type(ex).__name__)}</p></section>'


def pagina() -> Path:
    from .pagina import tablero as T
    e, num, pct, pval, coma = T.e, T.num, T.pct, T.pval, T.coma
    regs = criterio.leer_jsonl(REGISTRO) if hasattr(criterio, "leer_jsonl") else \
        ([json.loads(l) for l in REGISTRO.read_text(encoding="utf-8").splitlines() if l.strip()] if REGISTRO.is_file() else [])
    pruebas = [r for r in regs if not r.get("promovida")]
    promovidas = {r["nombre"] for r in regs if r.get("promovida")}
    familias: dict = {}
    for r in pruebas:
        familias.setdefault(r.get("deriva_de") or "—", set()).add(r["nombre"])
    filas = []
    for r in sorted(pruebas, key=lambda r: r["t_utc"], reverse=True):
        s, m = r.get("resumen") or {}, r.get("madre") or {}
        filas.append(f"<tr><td>{e(r['t_utc'][:16].replace('T', ' '))}</td><td><b>{e(r['nombre'])}</b>"
                     f"{' <span class=ins>promovida al banco</span>' if r['nombre'] in promovidas else ''}<br>"
                     f"<span class=sub>{e(T.corto(r.get('cambio'), 140))}</span>{_txt_anios(r, e, num, coma)}{_txt_ventana(r, e, num, coma)}</td>"
                     f"<td>{e(r.get('deriva_de') or '—')}</td>"
                     f"<td class=num>{s.get('n', 0)} <span class=sub>({e(m.get('n', '—'))})</span></td>"
                     f"<td class=num>{pct(s.get('expectativa'))} <span class=sub>({pct(m.get('expectativa'))})</span></td>"
                     f"<td class=num>{coma(num(s.get('pf'), 2))} <span class=sub>({coma(num(m.get('pf'), 2))})</span></td>"
                     f"<td class=num>{pval(s.get('p_nulo'))} <span class=sub>({pval(m.get('p_nulo'))})</span></td>"
                     f"<td class=num>{e(s.get('monedas_sobre_nulo') or '—')} <span class=sub>({e(m.get('monedas_sobre_nulo') or '—')})</span></td></tr>")
    tabla = ('<div class="scroll"><table><thead><tr><th>Fecha (UTC)</th><th>Variante y qué cambia</th><th>Deriva de</th>'
             '<th>Operaciones</th><th>Resultado medio</th><th>PF</th><th>p contra el azar</th><th>Monedas sobre el azar</th>'
             f'</tr></thead><tbody>{"".join(filas)}</tbody></table></div>'
             '<p class="sub">Entre paréntesis, la estrategia original en el mismo entrenamiento.</p>') if filas else \
        '<p class="vacio">Todavía no se probó ninguna variante.</p>'
    fam = "".join(f"<li><b>{e(k)}</b>: {len(v)} variante{'s' if len(v) != 1 else ''} probada{'s' if len(v) != 1 else ''}</li>"
                  for k, v in sorted(familias.items()))
    html = ('<!DOCTYPE html>\n<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>Pruebas de variantes</title><style>{T.CSS}</style></head><body><main><header><h1>Pruebas de variantes</h1>'
            '<p class="lead">Un banco de pruebas aparte para mejorar estrategias sin tocar las que están en papel. Cada variante se '
            'mide solo en el entrenamiento (2020 → dic-2023), con las mismas reglas de costos y mercado que el banco. No entra al '
            'banco, a la fábrica ni al papel hasta que el operador la promueve, y entonces va al papel como estrategia nueva, al lado '
            'de la original.</p></header>'
            f'<section><h2>Variantes probadas</h2>{tabla}</section>'
            '<section><h2>Cuántas se probaron por familia</h2><p class="lead">Probar muchas variantes y quedarse con la mejor '
            'también es suerte. Mientras más variantes de una familia, más alta tiene que ser la vara para creerle a la mejor.</p>'
            f'<ul class="datos">{fam or "<li>ninguna todavía</li>"}</ul></section>'
            + _lab_interno(T) +
            '<section><h2>Cómo se usa</h2><ol class="datos"><li>Copiar la estrategia original a <code>estrategias/pruebas/</code> '
            'con otro nombre (por ejemplo <code>F008v1_cohortes_lento.py</code>), cambiar <code>FICHA["nombre"]</code>, poner '
            '<code>"deriva_de"</code> y anotar en <code>"cambio"</code> qué se modificó.</li><li>Probarla: '
            '<code>python -m estrategias.pruebas probar F008v1_cohortes_lento</code>. También se le puede pedir a Claude.</li>'
            '<li>Si convence, el operador decide promoverla: <code>python -m estrategias.pruebas promover …</code>. Ojo: si la '
            'variante solo cambia números (parámetros) y no la lógica, el banco la rechaza por «misma lógica» que la original; '
            'en ese caso no se promueve como hipótesis nueva.</li></ol></section>'
            f'<footer>{e(T.PIE)}</footer></main></body></html>\n')
    PAGINA.write_text(html, encoding="utf-8")
    return PAGINA


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "probar":
        resto = argv[2:]
        validar = "--validar" in resto
        anios = [int(a) for a in resto[resto.index("--anios") + 1:] if a.isdigit()] if "--anios" in resto else None
        r = medir(_ruta(argv[1]), anios=anios, validar=validar)
        s = r["resumen"]
        print(r["nombre"], "n", s.get("n"), "E", s.get("expectativa"), "p", s.get("p_nulo"), "madre", r["madre"])
        for a, x in (r.get("por_anio_aparte") or {}).items():
            print(a, "variante", x["variante"], "| madre", x["madre"])
        for o in r.get("otras_variantes") or []:
            print("otra variante", o["params"], "n", o["n"], "R", o.get("r_medio"))
        for nm, x in (r.get("madres") or {}).items():
            print("madre en la misma ventana", _compacta(nm, x))
        if r.get("validacion"):
            va = r["validacion"]
            print("validación", va["elegida"], _compacta("variante", va["variante"]),
                  {k: _compacta(k, x) for k, x in va["madres"].items()})
        print(pagina())
        return 0
    if len(argv) == 2 and argv[0] == "promover":
        print("copiada a", promover(argv[1]), "— el banco la juzga en la próxima corrida")
        print(pagina())
        return 0
    if argv[:1] == ["pagina"]:
        print(pagina())
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
