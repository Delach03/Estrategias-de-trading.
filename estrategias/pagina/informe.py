"""Informe HTML del historial SIMULADO de una estrategia del laboratorio (papel, sin dinero). ENTRENAMIENTO (2020–2023).

29-nov-2026: si la estrategia está en el catálogo Y su reserva fue abierta por el operador (`seguimiento.abierta`), el
informe muestra la HISTORIA COMPLETA simulada (entrenamiento, tramo ciego y reserva) hasta el día en que entró al papel
(`desde_ms` del catálogo); desde ahí NO se simula: el papel real va aparte (`seguimiento.papel`). Todo lo demás
(candidatas, hipótesis fuera del catálogo) sigue igual: solo entrenamiento.

    python -X utf8 -B -m estrategias.pagina.informe F004 [F053 ...] [--catalogo] [--salida DIR] [--abrir]

Simula la variante principal de la ficha sobre las 8 monedas con la misma rama de entrenamiento del banco
(corte t < WF ANTES de llamar a `senales`, filtro de régimen y de lado, costos, funding, nulo con semilla 17)
y guarda TODAS las operaciones con su moneda. Nunca toca 2024-01 en adelante (tramo ciego ni reserva).
No llama a juzgar/pendientes/validar ni a registro.registrar; no escribe en vivo/ (salvo --salida por defecto,
que es vivo/informes/). HTML autocontenido: sin JavaScript ni recursos externos.
"""
from __future__ import annotations

import html as _h
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    from estrategias import banco, criterio, datos, fabrica, metricas, seguimiento
except ImportError:                                   # corrido como archivo suelto desde otra carpeta
    sys.path.insert(0, os.getcwd())
    from estrategias import banco, criterio, datos, fabrica, metricas, seguimiento
from estrategias.f1 import RESERVA
from estrategias.motor import simular
from estrategias.pagina import descriptiva          # 17-nov: lectura de Estadística 1

import numpy as np
import pandas as pd

WF_MS = int(banco.WF.timestamp() * 1000)
RES_MS = int(RESERVA.timestamp() * 1000)
INI_MS = int(pd.Timestamp("2020-01-01", tz="UTC").timestamp() * 1000)
MAX_OPS = 500                                         # lista de operaciones de los informes de historia completa
DIA = 86_400_000
BARRAS_H = {"1h": 1, "4h": 4, "1d": 24}
AVISO = ("Historia simulada 2020–2023 (entrenamiento), con costos y funding. No incluye el tramo ciego ni la reserva. "
         "No es una recomendación.")
REGS = ("ALCISTA", "BAJISTA", "LATERAL")
SESIONES = (("Asia", 0, 7), ("Londres", 7, 12), ("Londres + Nueva York", 12, 16), ("Nueva York", 16, 21), ("Cierre", 21, 24))
CRIT = {"C1_muestra": "Muestra suficiente", "C2_rentabilidad": "Rentable (E > 0 y factor de beneficio ≥ 1,15)",
        "C3_deflated_sharpe": "Sharpe deflactado ≥ 0,95", "C4_regimen": "Funciona en su régimen / en ≥ 2 regímenes",
        "C5_meseta": "Las variantes vecinas también ganan", "C6_costos": "Sigue ganando con más deslizamiento",
        "C7_sin_top5": "Sin las 5 mejores operaciones sigue ≥ 1", "C8_nulo": "Le gana al azar (p < 0,05)",
        "C9_replica": "Le gana al azar en ≥ 6 de 8 monedas"}


# ------------------------------------------------------------------ formato
def e(x) -> str:
    return _h.escape("" if x is None else str(x), quote=True)


def ok(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and math.isfinite(x)


def num(x, d=2, signo=False, suf="") -> str:
    if not ok(x):
        return "—"
    t = (f"{x:+.{d}f}" if signo else f"{x:.{d}f}").replace(".", ",") + suf
    if float(f"{x:.{d}f}") == 0:                                  # «-0,00» no existe: se muestra sin signo negativo
        t = t.replace("-", "")
    return t.replace("-", "−")


def pct(x, d=2, signo=True) -> str:
    """x es una fracción (0,02625 → «+2,625 %»)."""
    return num(x * 100, d, signo, " %") if ok(x) else "—"


def pval(p) -> str:
    return "—" if not ok(p) else ("menos de 0,001" if p < 0.001 else num(p, 3))


def fdt(ms, hora=True) -> str:
    if not ok(ms):
        return "—"
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M" if hora else "%Y-%m-%d")


def entero(x) -> str:
    return f"{int(x):,}".replace(",", ".") if ok(x) else "—"


def lado_txt(d) -> str:
    return "largo" if d == 1 else "corto" if d == -1 else "—"


# ------------------------------------------------------------------ datos
def resolver(nombre: str) -> Path:
    """`F004` o `F004_reclamo` → archivo en hipotesis/ (o hipotesis/_invalidas/)."""
    for carpeta in (banco.HIPOTESIS, banco.HIPOTESIS / "_invalidas"):
        exacto = carpeta / f"{nombre}.py"
        if exacto.is_file():
            return exacto
        c = sorted(carpeta.glob(f"{nombre}_*.py")) if carpeta.is_dir() else []
        if len(c) == 1:
            return c[0]
        if len(c) > 1:
            raise SystemExit(f"error: «{nombre}» es ambiguo: {[x.name for x in c]}")
    raise SystemExit(f"error: no existe hipótesis «{nombre}» en {banco.HIPOTESIS} ni en _invalidas/")


def _regimen_diario(d1: pd.DataFrame, ms: np.ndarray) -> list[str]:
    return metricas.tramo_90d(pd.Series(ms), d1).tolist()


def _regimen_vivo():
    """(régimen, retorno 90 d, serie diaria reciente) con la regla del tablero; (None, None, None) si no hay red."""
    try:
        d1 = criterio.klines("BTCUSDT", "1d", 400)
        c = d1["c"].to_numpy(float)
        cambio = float(c[-1] / c[-91] - 1)
        ahora = criterio._ahora_ms()
        reg = str(metricas.tramo_90d(pd.Series([ahora]), d1).iloc[0])
        dias = (np.arange(ahora // DIA - 200, ahora // DIA + 1) * DIA).astype(np.int64)
        diaria = dict(zip(dias.tolist(), _regimen_diario(d1, dias)))
        return (reg if reg in REGS else None), cambio, diaria
    except Exception:
        return None, None, None


def ultimo_registro_banco(nombre: str):
    cand = [r for r in criterio.leer("banco") if r.get("nombre") == nombre and r.get("veredicto") != "INVALIDA"]
    return cand[-1] if cand else None


def anatomia_de(nombre: str):
    cand = [a for a in criterio.leer("anatomia") if a.get("nombre") == nombre]
    return cand[-1] if cand else None


def simular_estrategia(mod, f, ruta, fin=None, monedas=None):
    """Rama de entrenamiento del banco (variante principal, 8 monedas). Devuelve (ops, d1, p_nulo).
    `fin` (solo estrategias en papel con la reserva abierta): simula toda la historia hasta ese instante (la entrada al
    papel) con la carga de `seguimiento._cargar`; sin `fin` es solo el entrenamiento, con el corte de siempre en WF."""
    p = f["variantes"][0]
    reg, lado, tf = f.get("regimen"), banco.lado_de(f), f["tf"]
    corte = WF_MS if fin is None else int(fin)
    btc: dict = {}
    carga = (lambda t, s_: banco._cargar(t, s_)) if fin is None else (lambda t, s_: seguimiento._cargar(t, s_, corte, btc))
    d1 = carga("1d", "BTCUSDT")
    d1 = d1[d1["t"] < corte].reset_index(drop=True)
    assert d1["t"].max() < corte
    rng = np.random.default_rng(17)
    partes, nulos = [], []
    for sym in (monedas or banco.MONEDAS):
        df = carga(tf, sym)
        df = df[df["t"] < corte].reset_index(drop=True)            # CORTE ANTES DE senales
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < corte].reset_index(drop=True)
        assert df["t"].max() < corte and (fund.empty or fund["t"].max() < corte)
        ok_r = banco.en_regimen(df["t"], d1, reg)
        sen = mod.senales(df, **p)
        if reg:
            sen = [s for s in sen if s.i + 1 < len(df) and ok_r[s.i + 1]]
        if lado:
            sen = [s for s in sen if s.dir == lado]
        ops = simular(df, sen, fund, desliz=banco.DESLIZ)
        if len(ops):
            assert int(ops["t_salida"].max()) < corte and int(ops["t_entrada"].max()) < corte
            ops = ops.assign(moneda=sym[:-4])
            partes.append(ops)
            if len(ops) >= 5:
                nl = banco._nulo(df, ops, 0, rng, ok_r[:len(df)] if reg else None, fund)
                nulos.append((ops["neto"].to_numpy(float), nl))
    ops = (pd.concat(partes, ignore_index=True).sort_values("t_entrada", kind="stable").reset_index(drop=True)
           if partes else pd.DataFrame())
    p_nulo = None
    if nulos:
        real = np.concatenate([x for x, _ in nulos])
        nl = np.concatenate([y for _, y in nulos], axis=1)
        p_nulo = float((nl.mean(axis=1) >= real.mean()).mean())
    return ops, d1, p_nulo


def aviso_ext(fin: int, nota: str | None = None) -> str:
    if nota:                                                   # 30-nov: variante cortada en la entrada de su madre
        return (f"Historia simulada 2020 → {fdt(fin, False)} ({nota}), con costos y funding: entrenamiento, tramo ciego y "
                "reserva (abiertos por el operador). Desde su propia entrada al papel cuentan las operaciones reales, "
                "aparte. No es una recomendación.")
    return (f"Historia simulada 2020 → {fdt(fin, False)} (entrada al papel), con costos y funding: entrenamiento, tramo ciego y "
            "reserva (abiertos por el operador el 29-nov-2026). Desde la entrada al papel cuentan las operaciones reales, "
            "aparte. No es una recomendación.")


def _stats(g: pd.DataFrame, sem: float) -> dict:
    r = g["r"].to_numpy(float)
    r = r[np.isfinite(r)]
    n = len(g)
    return {"n": n, "sem": sem, "E": float(g["neto"].mean()) if n else None, "r_medio": float(r.mean()) if len(r) else None,
            "r_total": float(r.sum()) if len(r) else None, "acierto": float((g["neto"] > 0).mean()) if n else None}


def tramos_ext(nom: str, ops: pd.DataFrame, fin: int, papel_desde: int | None = None) -> dict:
    """Entrenamiento / ciego / reserva (simulados, de `ops`) y papel real (`seguimiento.papel`), más la tabla por sesión."""
    t = ops["t_entrada"].to_numpy(np.int64)
    lim = {"entrenamiento": (INI_MS, WF_MS), "ciego": (WF_MS, RES_MS), "reserva": (RES_MS, fin)}
    tr = {k: _stats(ops[(t >= a) & (t < b)], (b - a) / (7 * DIA)) for k, (a, b) in lim.items()}
    papel_desde = fin if papel_desde is None else int(papel_desde)   # el papel real cuenta desde SU entrada
    p = seguimiento.papel(nom, papel_desde)
    tr["papel"] = {"n": p["n"], "sem": p["semanas"], "E": p["expectativa"], "r_medio": p["r_medio"], "r_total": p["r_total"],
                   "acierto": p["aciertos"]}
    cs = [c for c in criterio.leer("papel_cierres") or [] if c.get("estrategia") == nom and c.get("estado") == "ok"
          and (c.get("t_entrada") or 0) >= papel_desde]
    hora = (t // 3_600_000) % 24
    ses = []
    for nm, h0, h1 in SESIONES:
        fila = {"sesion": nm, "h0": h0, "h1": h1}
        for k, (a, b) in lim.items():
            m = (hora >= h0) & (hora < h1) & (t >= a) & (t < b)
            r = ops.loc[m, "r"].to_numpy(float)
            r = r[np.isfinite(r)]
            fila[k] = (int(m.sum()), float(r.mean()) if len(r) else None)
        rp = [float(c["r"]) for c in cs if h0 <= (int(c["t_entrada"]) // 3_600_000) % 24 < h1 and c.get("r") is not None]
        fila["papel"] = (len(rp), sum(rp) / len(rp) if rp else None)
        ses.append(fila)
    return {"tr": tr, "ses": ses}


def _dd(x: np.ndarray):
    """Curva acumulada y caída (>= 0) respecto del máximo previo (incluye el 0 inicial)."""
    eq = np.cumsum(x)
    pico = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    return eq, pico - eq


def _resumen_grupo(g: pd.DataFrame) -> dict:
    x = g.sort_values("t_salida", kind="stable")["neto"].to_numpy(float)
    if not len(x):
        return {"n": 0}
    return {"n": len(x), "E": float(x.mean()), "acierto": float((x > 0).mean()), "suma": float(x.sum()),
            "dd": float(_dd(x)[1].max())}


# ------------------------------------------------------------------ cálculos financieros
def _ys(g: pd.DataFrame) -> dict:
    """Estado de resultados de un grupo de operaciones (fracciones del nocional; las sumas son aditivas)."""
    n = len(g)
    if n == 0:
        return {"n": 0}
    b, c, f, x = (g[k].to_numpy(float) for k in ("bruto", "costos", "funding", "neto"))
    w = x > 0
    p = float(w.mean())
    G = float(x[w].mean()) if w.any() else 0.0
    L = float(-x[~w].mean()) if (~w).any() else 0.0
    gan, per = float(x[x > 0].sum()), float(-x[x < 0].sum())
    gb = float(b[b > 0].sum())
    bruto, costos, fund, neto = float(b.sum()), float(c.sum()), float(f.sum()), float(x.sum())
    return {"n": n, "gan_b": gb, "per_b": float(b[b <= 0].sum()), "bruto": bruto, "costos": costos, "fund": fund,
            "neto": neto, "E": neto / n, "p": p, "G": G, "L": L, "pf": gan / per if per > 0 else float("inf"),
            "margen": neto / bruto if bruto > 0 else None, "cf": (costos + fund) / gb if gb > 0 else None,
            "payoff": G / L if L > 0 else None}


def estado_resultados(ops: pd.DataFrame, anios) -> dict:
    por = {a: _ys(ops[ops["anio"] == a]) for a in anios}
    return {"anios": list(anios), "por": por, "total": _ys(ops)}


def varianzas(est: dict) -> list[dict]:
    """Descomposición exacta año contra año: volumen + tasa = Δ neto; tasa = acierto + ganancias + pérdidas."""
    umbral = 0.20 * abs(est["total"]["neto"])
    out = []
    ys = list(est["anios"])
    for a0, a1 in zip(ys[:-1], ys[1:]):
        s0, s1 = est["por"][a0], est["por"][a1]
        r = {"a0": a0, "a1": a1, "umbral": umbral}
        if not s0["n"] or not s1["n"]:
            r["sin_ops"] = True
            out.append(r)
            continue
        vol = (s1["n"] - s0["n"]) * s0["E"]
        tasa = (s1["E"] - s0["E"]) * s1["n"]
        ac = (s1["p"] - s0["p"]) * (s0["G"] + s0["L"]) * s1["n"]
        ga = s1["p"] * (s1["G"] - s0["G"]) * s1["n"]
        pe = -(1 - s1["p"]) * (s1["L"] - s0["L"]) * s1["n"]
        d = s1["neto"] - s0["neto"]
        r.update({"sin_ops": False, "delta": d, "vol": vol, "tasa": tasa, "ac": ac, "ga": ga, "pe": pe,
                  "material": abs(d) >= umbral, "err": abs(vol + tasa - d) + abs(ac + ga + pe - tasa)})
        r["frase"] = frase_varianza(r, s0, s1)
        out.append(r)
    return out


def frase_varianza(r, s0, s1) -> str:
    a0, a1, d = r["a0"], r["a1"], r["delta"]
    mov = (f"{a1} rindió {num(abs(d) * 100, 0)} puntos {'más' if d >= 0 else 'menos'} que {a0} "
           f"({'favorable' if d >= 0 else 'desfavorable'}): ")
    v, t = r["vol"] * 100, r["tasa"] * 100
    pv = (f"{num(abs(v), 0)} {'a favor' if v >= 0 else 'en contra'} por operar {'más' if s1['n'] >= s0['n'] else 'menos'} "
          f"({s0['n']} → {s1['n']} operaciones)")
    pt = (f"{num(abs(t), 0)} {'a favor' if t >= 0 else 'en contra'} por ganar {'más' if s1['E'] >= s0['E'] else 'menos'} en cada "
          f"operación ({num(s0['E'] * 100, 2, True)} → {num(s1['E'] * 100, 2, True)} % por operación)")
    cand = [(abs(r["ac"]), "acertar más a menudo" if r["ac"] >= 0 else "acertar menos a menudo"),
            (abs(r["ga"]), "ganancias más grandes" if r["ga"] >= 0 else "ganancias más chicas"),
            (abs(r["pe"]), "pérdidas más chicas" if r["pe"] >= 0 else "pérdidas más grandes")]
    cand.sort(reverse=True)
    tot_abs = sum(c[0] for c in cand)
    if tot_abs <= 0:
        causa = ""
    elif cand[0][0] >= 0.75 * tot_abs:
        causa = f"; casi todo el efecto por operación se debe a {cand[0][1]}"
    else:
        causa = f"; el efecto por operación viene sobre todo de {cand[0][1]} y de {cand[1][1]}"
    return mov + pv + " y " + pt + causa + "."


def concentracion(ops: pd.DataFrame, res: dict) -> dict:
    n, tot = len(ops), float(ops["neto"].sum())
    dia = ops["t_entrada"].to_numpy(np.int64) // DIA
    s = pd.Series(ops["neto"].to_numpy(float)).groupby(dia).agg(["sum", "count"])
    out = {"total": tot}
    for k in (5, 10):
        mej = s["sum"].sort_values(ascending=False).iloc[:k]
        car = s["count"].sort_values(ascending=False).iloc[:k]
        out[k] = {"gan_dias": float(mej.sum()), "frac_gan": float(mej.sum() / tot) if tot > 0 else None,
                  "frac_ops": float(car.sum() / n), "sin_dias": tot - float(mej.sum())}
    x = np.sort(ops["neto"].to_numpy(float))
    out["sin_top5_ops"] = tot - float(x[-5:].sum()) if n > 5 else None
    out["pf_sin_top5"] = res.get("pf_sin_top5")
    return out


def incertidumbre(ops: pd.DataFrame) -> dict:
    """Expectativa por operación: error típico con operaciones independientes y agrupando por día de entrada (bootstrap)."""
    x = ops["neto"].to_numpy(float)
    n = len(x)
    E = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    dia = ops["t_entrada"].to_numpy(np.int64) // DIA
    g = pd.Series(x).groupby(dia).agg(["sum", "count"])
    S, N = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    rng = np.random.default_rng(20261111)
    idx = rng.integers(0, len(S), size=(2000, len(S)))
    razon = S[idx].sum(axis=1) / N[idx].sum(axis=1)
    se_b = float(razon.std(ddof=1))
    return {"E": E, "se": se, "lo": E - 1.96 * se, "hi": E + 1.96 * se, "se_dia": se_b,
            "lo_dia": E - 1.96 * se_b, "hi_dia": E + 1.96 * se_b, "dias": len(S),
            "cruza": bool(E - 1.96 * se_b <= 0 <= E + 1.96 * se_b)}


def tiempo_mercado(ops: pd.DataFrame, t0: int, corte: int = WF_MS) -> dict:
    ent = ops["t_entrada"].to_numpy(np.int64)
    sal = np.minimum(ops["t_salida"].to_numpy(np.int64), corte)
    o = np.argsort(ent, kind="stable")
    ocupado, fin, ini = 0, None, None
    for a, b in zip(ent[o], sal[o]):
        if fin is None or a > fin:
            if fin is not None:
                ocupado += fin - ini
            ini, fin = a, b
        else:
            fin = max(fin, b)
    if fin is not None:
        ocupado += fin - ini
    t = np.concatenate([ent, sal])
    dl = np.concatenate([np.ones(len(ent), int), -np.ones(len(sal), int)])
    orden = np.lexsort((dl, t))                                   # a igual instante, primero las salidas
    return {"frac": ocupado / (corte - t0), "max_abiertas": int(np.cumsum(dl[orden]).max())}


def cuadratura(ops: pd.DataFrame, est, fidel) -> list[tuple]:
    """Siete controles: (descripción, ok, diferencia numérica)."""
    tot = est["total"]
    c = []
    dif = abs(float((ops["bruto"] - ops["costos"] - ops["funding"]).sum()) - float(ops["neto"].sum()))
    c.append(("Σ(bruto − costos − funding) = Σ neto", dif <= 1e-9, dif))
    s = sum(v["neto"] for v in est["por"].values() if v["n"])
    n = sum(v["n"] for v in est["por"].values())
    dd = abs(s - tot["neto"])
    c.append(("Suma de los años = total", dd <= 1e-9 and n == tot["n"], dd))
    for nom, key in (("monedas", "moneda"), ("regímenes (incluido «sin datos»)", "regimen"), ("lados", "dir"),
                     ("motivos de salida", "motivo")):
        g = ops.groupby(key)["neto"].agg(["sum", "count"])
        dd = abs(float(g["sum"].sum()) - tot["neto"])
        c.append((f"Suma de {nom} = total", dd <= 1e-9 and int(g["count"].sum()) == tot["n"], dd))
    dE = abs(fidel["E"] - fidel["E_banco"]) if ok(fidel.get("E_banco")) else float("nan")
    c.append(("n y expectativa iguales a los del banco" + (" (simulación de solo entrenamiento)" if fidel.get("solo_entren") else ""),
              bool(fidel["ok"]), dE))
    return c


def datos_de(nombre: str, catalogo_entrada: dict | None = None) -> dict:
    t0 = time.time()
    ruta = resolver(nombre)
    mod = banco.cargar_modulo(ruta)
    f = banco._ficha(mod, ruta)
    avisos = []
    nom = f["nombre"]
    tf = f["tf"]
    tfh = BARRAS_H[tf]
    reg = f.get("regimen")
    lado = banco.lado_de(f)
    cat = catalogo_entrada
    if cat is None:
        cat = next((c for c in banco.catalogo() if c["nombre"] == nom), None)
    # 29-nov: historia completa solo si está en el catálogo, con el mismo archivo, y su reserva ya fue abierta
    ext = bool(cat) and ok(cat.get("desde_ms")) and cat.get("sha256") == banco.sha256(ruta) and seguimiento.abierta(nom)
    fin = int(cat.get("simular_hasta_ms") or cat["desde_ms"]) if ext else WF_MS   # 30-nov: variante → corte de la madre
    if cat:
        if cat.get("params") and cat["params"] != f["variantes"][0]:
            avisos.append(f"Los params del catálogo {cat['params']} NO coinciden con la variante principal de la ficha "
                          f"{f['variantes'][0]}.")
        if cat.get("sha256") and cat["sha256"] != banco.sha256(ruta):
            avisos.append("El archivo de la hipótesis cambió desde que entró al catálogo (otro sha256).")
    reg_banco = ultimo_registro_banco(nom)
    diag = {}
    if reg_banco:
        diag = fabrica._diag_entrenamiento(reg_banco) or {}
        if reg_banco.get("sha256") and reg_banco["sha256"] != banco.sha256(ruta):
            avisos.append("El archivo de la hipótesis cambió desde que el banco la juzgó: la comprobación de "
                          "fidelidad puede no calzar.")
    else:
        avisos.append("El banco no tiene un registro válido de esta hipótesis (comprobación de fidelidad omitida).")

    ops, d1, p_nulo = simular_estrategia(mod, f, ruta, fin if ext else None, (cat or {}).get("monedas") if ext else None)
    if ops.empty:
        raise SystemExit(f"{nom}: sin operaciones en entrenamiento")
    n = len(ops)
    res = metricas.resumen(ops)                                   # en orden de entrada, como el banco
    ops_tr, res_tr = ops, res
    if ext:                                                       # lo que el banco registró: solo entrenamiento, con su corte
        ops_tr = simular_estrategia(mod, f, ruta)[0]
        res_tr = metricas.resumen(ops_tr)
        n_tr = int((ops["t_entrada"] < WF_MS).sum())
        if n_tr != len(ops_tr):
            avisos.append(f"Con la historia completa entran {n_tr} operaciones antes de 2024; con el corte del banco, {len(ops_tr)}.")
    t_ent = ops["t_entrada"].to_numpy(np.int64)
    ops["regimen"] = metricas.tramo_90d(ops["t_entrada"], d1).to_numpy()
    ops["barras"] = (ops["i_salida"] - ops["i_entrada"] + 1).astype(int)
    ops["anio"] = pd.to_datetime(ops["t_entrada"], unit="ms", utc=True).dt.year
    ops["mes"] = pd.to_datetime(ops["t_entrada"], unit="ms", utc=True).dt.strftime("%Y-%m")
    por_salida = ops.sort_values("t_salida", kind="stable").reset_index(drop=True)
    x = por_salida["neto"].to_numpy(float)
    eq, dd = _dd(x)
    rr = ops["r"].to_numpy(float)
    rr = rr[np.isfinite(rr)]
    perd = (x <= 0).astype(int)
    racha = mx = 0
    for v in perd:
        racha = racha + 1 if v else 0
        mx = max(mx, racha)
    ib, iw = int(ops["neto"].idxmax()), int(ops["neto"].idxmin())

    # --- rejilla diaria y régimen de BTC
    d0 = int(d1["t"].iloc[0]) // DIA * DIA
    dias = np.arange(d0, fin, DIA, dtype=np.int64)
    reg_dia = _regimen_diario(d1, dias)
    nd = len(dias)
    tiempo_reg = {k: sum(1 for r in reg_dia if r == k) for k in REGS}
    dias_con_dato = sum(tiempo_reg.values())
    por_reg = {}
    for k in REGS:
        g = ops[ops["regimen"] == k]
        meses = tiempo_reg[k] / 30.4375
        por_reg[k] = {"n": len(g), "E": float(g["neto"].mean()) if len(g) else None,
                      "dias": tiempo_reg[k], "frac": tiempo_reg[k] / dias_con_dato if dias_con_dato else None,
                      "por_mes": len(g) / meses if meses > 0 else None}
    n_sin = int((ops["regimen"] == "SIN_DATOS").sum())

    # --- espaciado entre operaciones
    di = ((t_ent - d0) // DIA).astype(int)
    cnt = np.bincount(di, minlength=nd)[:nd]
    gaps = np.diff(np.sort(t_ent)) / DIA
    meses_ini = pd.Timestamp(d0, unit="ms", tz="UTC").strftime("%Y-%m")
    ult_mes = pd.Timestamp(fin - 1, unit="ms", tz="UTC").strftime("%Y-%m")     # «2023-12» en el caso normal
    todos_meses = pd.period_range(meses_ini, ult_mes, freq="M").strftime("%Y-%m").tolist()
    hay = set(ops["mes"])
    sin_op = [m for m in todos_meses if m not in hay]
    sin_op_hab = None
    if reg:
        mes_dia = pd.to_datetime(dias, unit="ms", utc=True).strftime("%Y-%m")
        hab = pd.Series([r == reg for r in reg_dia]).groupby(np.asarray(mes_dia)).sum()
        sin_op_hab = [m for m in sin_op if hab.get(m, 0) >= 10]
    pre = np.concatenate([[0], np.cumsum(cnt)])
    en_reg = np.array([(r == reg) if reg else True for r in reg_dia], dtype=bool)
    pre_reg = np.concatenate([[0], np.cumsum(en_reg)])

    def ventanas(L):
        if L < 1 or L > nd:
            return {"L": L, "n": 0, "cero": 0}
        s = np.arange(0, nd - L + 1)
        vacio = (pre[s + L] - pre[s]) == 0
        valido = (pre_reg[s + L] - pre_reg[s]) == L if reg else np.ones(len(s), bool)
        return {"L": L, "n": int(valido.sum()), "cero": int((vacio & valido).sum())}
    tabla_vent = [ventanas(L) for L in (7, 14, 30, 60, 90)]

    # --- hoy
    reg_hoy, cambio, diaria_viva = _regimen_vivo()
    ahora = criterio._ahora_ms()
    desde = (cat or {}).get("desde_ms")
    dias_obs = (ahora - desde) / DIA if ok(desde) else None
    hoy = {"reg": reg_hoy, "cambio": cambio, "desde_ms": desde, "dias_obs": dias_obs,
           "necesita": reg, "puede": (None if reg_hoy is None else (True if not reg else reg_hoy == reg))}
    if dias_obs is not None:
        L = max(1, int(round(dias_obs)))
        hoy["L"] = L
        hoy["ventana"] = ventanas(L)
        if reg and diaria_viva:
            hoy_dia = ahora // DIA
            rec = [diaria_viva.get(int((hoy_dia - k) * DIA)) for k in range(L)]
            hab_d = sum(1 for r in rec if r == reg)
            hoy["dias_habilitantes"] = hab_d
            hoy["ventana_hab"] = ventanas(hab_d) if hab_d >= 1 else None
    # tramos de régimen (bandas) para el gráfico
    bandas, ini = [], 0
    for i in range(1, nd + 1):
        if i == nd or reg_dia[i] != reg_dia[ini]:
            bandas.append((int(dias[ini]), int(dias[i - 1] + DIA), reg_dia[ini]))
            ini = i

    # --- consistencia y comparación con el banco
    sb = diag.get("resumen") or {}
    fidel = {"n_banco": sb.get("n"), "E_banco": sb.get("expectativa"), "n": len(ops_tr), "E": res_tr["expectativa"],
             "p_nulo_banco": diag.get("p_nulo"), "p_nulo": p_nulo, "solo_entren": ext}
    fidel["ok"] = bool(sb) and sb.get("n") == len(ops_tr) and abs(sb["expectativa"] - res_tr["expectativa"]) < 1e-9

    anio_fin = pd.Timestamp(fin - 1, unit="ms", tz="UTC").year                 # 2023 en el caso normal
    anios = sorted(set(range(2020, anio_fin + 1)) | set(int(a) for a in ops["anio"].unique()))
    est = estado_resultados(ops, anios)
    cuad = cuadratura(ops, est, fidel)
    mes_ini = pd.Period(meses_ini, freq="M")
    meses_todos = [str(m) for m in pd.period_range(mes_ini, ult_mes, freq="M")]
    mes_suma = ops.groupby("mes")["neto"].sum().to_dict()
    consts = {k: v for k, v in vars(mod).items() if k.isupper() and not k.startswith("_")
              and isinstance(v, (int, float)) and not isinstance(v, bool)}
    return {
        "nombre": nom, "archivo": ruta.name, "doc": (mod.__doc__ or "").strip(), "tf": tf, "tfh": tfh,
        "seccion": f.get("seccion"), "regimen": reg, "lado": lado, "params": f["variantes"][0], "consts": consts,
        "ext": ext, "fin_ms": fin, "anios_hist": (4 if not ext else (fin - INI_MS) / (365.25 * DIA)),
        "rango": ("2020–2023" if not ext else f"2020 → {fdt(fin, False)}"), "aviso": (AVISO if not ext else aviso_ext(fin, (cat or {}).get("simular_hasta_nota"))),
        "tramos": (tramos_ext(nom, ops, fin, int(cat["desde_ms"])) if ext else None),
        "catalogo": cat, "avisos": avisos, "n": n, "res": res, "p_nulo": p_nulo, "diag": diag, "fidel": fidel,
        "ops": ops, "x_salida": x, "t_salida": por_salida["t_salida"].to_numpy(np.int64), "eq": eq, "dd": dd,
        "mejor": ops.loc[ib], "peor": ops.loc[iw], "racha_perd": mx,
        "dur_mediana_barras": float(ops["barras"].median()), "r_medio": float(rr.mean()) if len(rr) else None, "rr": rr,
        "dias": dias, "reg_dia": reg_dia, "bandas": bandas, "tiempo_reg": tiempo_reg, "dias_con_dato": dias_con_dato,
        "por_reg": por_reg, "n_sin_dato": n_sin, "estado": est, "varianzas": varianzas(est), "cuadratura": cuad,
        "conc": concentracion(ops, res), "incert": incertidumbre(ops), "mercado": tiempo_mercado(ops, d0, fin),
        "meses_todos": meses_todos, "mes_suma": mes_suma, "i_dd": int(np.argmax(dd)),
        "esp": {"dias_con_entrada": int((cnt > 0).sum()), "dias_totales": nd,
                "gap_med": float(np.median(gaps)) if len(gaps) else None,
                "gap_p90": float(np.percentile(gaps, 90)) if len(gaps) else None,
                "gap_max": float(gaps.max()) if len(gaps) else None,
                "meses_sin_op": sin_op, "meses_total": len(todos_meses), "meses_sin_op_hab": sin_op_hab,
                "ventanas": tabla_vent},
        "hoy": hoy, "anatomia": anatomia_de(nom), "segundos": time.time() - t0,
        "por_anio": {int(a): _resumen_grupo(g) for a, g in ops.groupby("anio")},
        "por_mes": ops.groupby("mes")["neto"].sum().to_dict(),
        "por_moneda": {m: _resumen_grupo(g) for m, g in ops.groupby("moneda")},
        "por_lado": {lado_txt(d): _resumen_grupo(g) for d, g in ops.groupby("dir")},
        "por_motivo": {m: _resumen_grupo(g) for m, g in ops.groupby("motivo")},
    }



# ------------------------------------------------------------------ SVG
def pts(x, d=1, signo=False) -> str:
    """x es una suma de fracciones del nocional → «puntos» (pp de nocional)."""
    return num(x * 100, d, signo) if ok(x) else "—"


def _ticks(lo, hi, k=5):
    span = hi - lo
    if not span > 0:
        return [lo]
    raw = span / k
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if raw <= m * mag * 1.0001)
    v = math.ceil(lo / step - 1e-9) * step
    out = []
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out


def _ms(a, m=1):
    return int(datetime(a, m, 1, tzinfo=timezone.utc).timestamp() * 1000)


def _eje_x_anual(x0, x1, X, y, g, top=10):
    """Rejilla en el 1-ene de cada año y rótulo del año centrado en su tramo (sin rotular lo posterior al corte)."""
    for a in range(2020, pd.Timestamp(int(x1) - 1, unit="ms", tz="UTC").year + 1):
        t, t2 = _ms(a), min(_ms(a + 1), x1)
        if x0 <= t < x1:
            g.append(f'<line class="rej" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top}" y2="{y}"/>')
            g.append(f'<text class="eje" x="{(X(max(t, x0)) + X(min(t2, x1))) / 2:.1f}" y="{y + 14}" text-anchor="middle">{a}</text>')


def _decimar(ts, v, X, ext):
    """Índices a dibujar. Solo en las historias completas (miles de puntos, el archivo tiene tope de tamaño): por columna
    de 1 px se conservan el mínimo y el máximo, que es lo único que se distingue a simple vista."""
    n = len(ts)
    if not ext or n < 1200:
        return range(n)
    col = np.floor([X(t) for t in ts]).astype(int)
    idx, i = {0, n - 1}, 0
    while i < n:
        j = i + 1
        while j < n and col[j] == col[i]:
            j += 1
        idx.update((i + int(np.argmin(v[i:j])), i + int(np.argmax(v[i:j]))))
        i = j
    return sorted(idx)


def _marcas_tramos(d, X, y, g, top=10):
    """Solo en las historias completas: líneas verticales en el inicio del tramo ciego y de la reserva."""
    if not d.get("ext"):
        return
    for t, et, nom in ((WF_MS, "tramo ciego →", "tramo ciego"), (RES_MS, "reserva →", "reserva")):
        if d["dias"][0] < t < d["fin_ms"]:
            g.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top}" y2="{y}" stroke="var(--warn)" stroke-width="1.5" '
                     f'stroke-dasharray="5 3"><title>Inicio del {nom} ({fdt(t, False)})</title></line>')
            g.append(f'<text class="eje" x="{X(t) + 4:.1f}" y="{top + 10}" style="fill:var(--warn)">{et}</text>')


COLBANDA = {"ALCISTA": "var(--ok)", "BAJISTA": "var(--bad)", "LATERAL": "var(--warn)"}


def svg_curva(d) -> str:
    W, ml, mr, mt = 820, 62, 16, 12
    ts = np.concatenate([[d["dias"][0]], d["t_salida"]]).astype(float)
    eq = np.concatenate([[0.0], d["eq"]]) * 100
    ddv = np.concatenate([[0.0], d["dd"]]) * 100
    x0, x1 = float(d["dias"][0]), float(d["fin_ms"])

    def X(t): return ml + (t - x0) / (x1 - x0) * (W - ml - mr)

    def bandas(g, top, h):
        for a, b, r in d["bandas"]:
            if r in COLBANDA:
                g.append(f'<rect x="{X(a):.1f}" y="{top}" width="{max(0.5, X(b) - X(a)):.1f}" height="{h}" '
                         f'fill="{COLBANDA[r]}" opacity="0.12"><title>BTC {r.lower()}</title></rect>')

    # ---- curva acumulada
    H, mb = 270, 26
    y0, y1 = min(eq.min(), 0), max(eq.max(), 0)
    pad = (y1 - y0) * 0.08 or 1
    y0, y1 = y0 - pad, y1 + pad

    def Y(v): return mt + (y1 - v) / (y1 - y0) * (H - mt - mb)
    g = []
    bandas(g, mt, H - mt - mb)
    for v in _ticks(y0, y1):
        g.append(f'<line class="rej" x1="{ml}" x2="{W - mr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text class="eje" x="{ml - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{num(v, 0)}</text>')
    g.append(f'<text class="eje" transform="rotate(-90)" x="{-(mt + (H - mt - mb) / 2):.0f}" y="13" text-anchor="middle">'
             f'puntos de nocional (suma acumulada)</text>')
    g.append(f'<line class="base" x1="{ml}" x2="{W - mr}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    _eje_x_anual(x0, x1, X, H - mb, g, mt)
    _marcas_tramos(d, X, H - mb, g, mt)
    # mejor mes (por mes de entrada)
    ms = d["mes_suma"]
    if ms:
        mb_ = max(ms, key=ms.get)
        a_, m_ = int(mb_[:4]), int(mb_[5:])
        ta, tb = _ms(a_, m_), (_ms(a_, m_ + 1) if m_ < 12 else _ms(a_ + 1))
        g.append(f'<rect x="{X(ta):.1f}" y="{mt}" width="{max(2.0, X(tb) - X(ta)):.1f}" height="{H - mt - mb}" fill="var(--accent)" '
                 f'opacity="0.22"><title>Mejor mes (por entrada): {mb_}, {pts(ms[mb_], 1, True)} puntos</title></rect>')
    ie = _decimar(ts, eq, X, d["ext"])
    pts_s = " ".join(f"{X(ts[k]):.1f},{Y(eq[k]):.1f}" for k in ie)
    g.append(f'<polyline points="{pts_s}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round">'
             f'<title>Suma acumulada del neto: {num(eq[-1], 1, True)} puntos</title></polyline>')
    # caída máxima: del máximo previo al fondo
    i = d["i_dd"] + 1
    ip = int(np.argmax(eq[:i + 1]))
    g.append(f'<line x1="{X(ts[ip]):.1f}" y1="{Y(eq[ip]):.1f}" x2="{X(ts[i]):.1f}" y2="{Y(eq[i]):.1f}" stroke="var(--bad)" '
             f'stroke-width="1.5" stroke-dasharray="4 3"/>')
    g.append(f'<circle cx="{X(ts[i]):.1f}" cy="{Y(eq[i]):.1f}" r="5" fill="var(--bad)" stroke="var(--surface)" stroke-width="2">'
             f'<title>Fondo de la caída máxima: −{num(ddv[i], 1)} puntos (cierre {fdt(ts[i], False)})</title></circle>')
    xl = X(ts[i])
    g.append(f'<text class="eje neg" x="{xl + (-8 if xl > W - 170 else 8):.1f}" y="{Y(eq[i]) + 16:.1f}" '
             f'text-anchor="{"end" if xl > W - 170 else "start"}">caída máx. −{num(ddv[i], 0)}</text>')
    # puntos de lectura mensual
    for m in d["meses_todos"]:
        a_, m_ = int(m[:4]), int(m[5:])
        tb = _ms(a_, m_ + 1) if m_ < 12 else _ms(a_ + 1)
        k = int(np.searchsorted(ts, tb, side="left")) - 1
        if k >= 0:
            g.append(f'<circle cx="{X(min(tb, x1)):.1f}" cy="{Y(eq[k]):.1f}" r="6" fill="var(--accent)" fill-opacity="0">'
                     f'<title>Al cierre de {m}: {num(eq[k], 1, True)} puntos acumulados</title></circle>')
    s1 = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Suma acumulada del resultado neto en puntos de nocional, con franjas '
          f'del régimen de BTC, caída máxima y mejor mes">' + "".join(g) + "</svg>")

    # ---- barras mensuales (mes de entrada)
    H3, mb3 = 120, 24
    vals = [d["mes_suma"].get(m, 0.0) * 100 for m in d["meses_todos"]]
    vm = max([abs(v) for v in vals] + [1e-9]) * 1.1

    def Y3(v): return 8 + (vm - v) / (2 * vm) * (H3 - 8 - mb3)
    g3 = []
    bandas(g3, 8, H3 - 8 - mb3)
    for v in (-vm / 1.1, 0, vm / 1.1):
        g3.append(f'<line class="rej" x1="{ml}" x2="{W - mr}" y1="{Y3(v):.1f}" y2="{Y3(v):.1f}"/>'
                  f'<text class="eje" x="{ml - 6}" y="{Y3(v) + 4:.1f}" text-anchor="end">{num(v, 0)}</text>')
    g3.append(f'<text class="eje" transform="rotate(-90)" x="{-(8 + (H3 - 8 - mb3) / 2):.0f}" y="13" text-anchor="middle">puntos por mes</text>')
    _eje_x_anual(x0, x1, X, H3 - mb3, g3, 8)
    _marcas_tramos(d, X, H3 - mb3, g3, 8)
    for m, v in zip(d["meses_todos"], vals):
        a_, m_ = int(m[:4]), int(m[5:])
        ta, tb = _ms(a_, m_), (_ms(a_, m_ + 1) if m_ < 12 else _ms(a_ + 1))
        if v == 0 and m not in d["mes_suma"]:
            continue
        ya, yb = sorted((Y3(0), Y3(v)))
        g3.append(f'<rect x="{X(ta) + 0.5:.1f}" y="{ya:.1f}" width="{max(1.0, X(tb) - X(ta) - 1):.1f}" height="{max(0.8, yb - ya):.1f}" '
                  f'fill="{"var(--ok)" if v >= 0 else "var(--bad)"}"><title>{m}: {num(v, 1, True)} puntos (operaciones que entraron ese mes)</title></rect>')
    s3 = (f'<svg viewBox="0 0 {W} {H3}" role="img" aria-label="Resultado neto por mes de entrada, en puntos de nocional">'
          + "".join(g3) + "</svg>")

    # ---- caída
    H2, m2 = 130, 24
    dmax = max(ddv.max(), 0.5) * 1.08

    def Y2(v): return 8 + v / dmax * (H2 - 8 - m2)
    g2 = []
    bandas(g2, 8, H2 - 8 - m2)
    g2.append(f'<line class="base" x1="{ml}" x2="{W - mr}" y1="{Y2(0):.1f}" y2="{Y2(0):.1f}"/>')
    for v in _ticks(0, dmax / 1.08, 2)[1:]:
        g2.append(f'<line class="rej" x1="{ml}" x2="{W - mr}" y1="{Y2(v):.1f}" y2="{Y2(v):.1f}"/>'
                  f'<text class="eje" x="{ml - 6}" y="{Y2(v) + 4:.1f}" text-anchor="end">−{num(v, 0)}</text>')
    g2.append(f'<text class="eje" transform="rotate(-90)" x="{-(8 + (H2 - 8 - m2) / 2):.0f}" y="13" text-anchor="middle">caída (puntos)</text>')
    _eje_x_anual(x0, x1, X, H2 - m2, g2, 8)
    _marcas_tramos(d, X, H2 - m2, g2, 8)
    area = f"M{X(ts[0]):.1f},{Y2(0):.1f} " + " ".join(f"L{X(ts[k]):.1f},{Y2(ddv[k]):.1f}" for k in _decimar(ts, ddv, X, d["ext"])) + \
           f" L{X(ts[-1]):.1f},{Y2(0):.1f} Z"
    g2.append(f'<path d="{area}" fill="var(--bad)" opacity="0.4" stroke="var(--bad)" stroke-width="1"><title>Caída respecto '
              f'del máximo previo; máxima −{num(ddv.max(), 1)} puntos</title></path>')
    s2 = (f'<svg viewBox="0 0 {W} {H2}" role="img" aria-label="Caída respecto del máximo previo de la curva acumulada, en puntos">'
          + "".join(g2) + "</svg>")
    leyenda = "".join(f'<li><svg width="16" height="12" aria-hidden="true"><rect width="16" height="12" fill="{COLBANDA[k]}" '
                      f'opacity="0.3"/></svg> BTC {k.lower()}</li>' for k in REGS)
    leyenda += ('<li><svg width="16" height="12" aria-hidden="true"><circle cx="8" cy="6" r="5" fill="var(--bad)"/></svg> fondo de la caída máxima</li>'
                '<li><svg width="16" height="12" aria-hidden="true"><rect width="16" height="12" fill="var(--accent)" opacity="0.3"/></svg> mejor mes</li>')
    return (f'<ul class="leyenda">{leyenda}</ul><div class="grafico">{s1}</div><div class="grafico">{s3}</div>'
            f'<div class="grafico">{s2}</div>')


def svg_anual(est: dict) -> str:
    """Cascada simple por año: bruto → comisiones y deslizamiento → funding → neto (puntos de nocional)."""
    ys = [a for a in est["anios"] if est["por"][a]["n"]]
    if not ys:
        return ""
    W, H, ml, mr, mt, mb = 820, 290, 62, 16, 22, 44
    segs = []
    lo = hi = 0.0
    for a in ys:
        s = est["por"][a]
        B, C, F, N = s["bruto"] * 100, s["costos"] * 100, s["fund"] * 100, s["neto"] * 100
        niv = [B, B - C, B - C - F]
        lo, hi = min(lo, B, *niv, N), max(hi, B, *niv, N)
        segs.append((a, B, C, F, N))
    pad = (hi - lo) * 0.1 or 1
    lo, hi = lo - pad * (lo < 0), hi + pad

    def Y(v): return mt + (hi - v) / (hi - lo) * (H - mt - mb)
    gw = (W - ml - mr) / len(ys)
    bw = min(40.0, gw / 5)
    g = []
    for v in _ticks(lo, hi):
        g.append(f'<line class="rej" x1="{ml}" x2="{W - mr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text class="eje" x="{ml - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{num(v, 0)}</text>')
    g.append(f'<text class="eje" transform="rotate(-90)" x="{-(mt + (H - mt - mb) / 2):.0f}" y="13" text-anchor="middle">puntos de nocional (suma de operaciones)</text>')
    g.append(f'<line class="base" x1="{ml}" x2="{W - mr}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    for k, (a, B, C, F, N) in enumerate(segs):
        cx = ml + gw * (k + 0.5)
        barras = [("Bruto", 0, B, "var(--accent)", f"Resultado bruto {a}: {num(B, 1, True)} puntos (movimiento de precio)"),
                  ("Costos", B, B - C, "var(--cost)", f"Comisiones y deslizamiento {a}: −{num(C, 1)} puntos"),
                  ("Funding", B - C, B - C - F, "var(--cost2)",
                   f"Funding {a}: {'−' if F >= 0 else '+'}{num(abs(F), 1)} puntos ({'pagado' if F >= 0 else 'cobrado'})"),
                  ("Neto", 0, N, "var(--ok)" if N >= 0 else "var(--bad)", f"Resultado neto {a}: {num(N, 1, True)} puntos")]
        for j, (et, va, vb, col, tit) in enumerate(barras):
            x = cx + (j - 1.5) * (bw + 6) - bw / 2
            ya, yb = sorted((Y(va), Y(vb)))
            g.append(f'<rect x="{x:.1f}" y="{ya:.1f}" width="{bw:.1f}" height="{max(1.0, yb - ya):.1f}" fill="{col}" rx="2"><title>{e(tit)}</title></rect>')
            val = vb if et != "Neto" and et != "Bruto" else vb
            txt = {"Bruto": num(B, 0, True), "Costos": "−" + num(C, 0), "Funding": ("−" if F >= 0 else "+") + num(abs(F), 0),
                   "Neto": num(N, 0, True)}[et]
            top = min(Y(va), Y(vb))
            g.append(f'<text class="eje" x="{x + bw / 2:.1f}" y="{top - 4:.1f}" text-anchor="middle">{txt}</text>')
            g.append(f'<text class="eje" x="{x + bw / 2:.1f}" y="{H - mb + 13}" text-anchor="middle" font-size="9.5">{et}</text>')
        g.append(f'<text class="eje" x="{cx:.1f}" y="{H - 8}" text-anchor="middle" font-weight="700">{a}</text>')
    return (f'<div class="grafico"><svg viewBox="0 0 {W} {H}" role="img" aria-label="Por año: resultado bruto, costos, funding y '
            f'resultado neto en puntos de nocional">' + "".join(g) + "</svg></div>")


def svg_hist(rr: np.ndarray) -> str:
    if not len(rr):
        return '<p class="vacio">Sin datos.</p>'
    lo, hi = np.percentile(rr, 1), np.percentile(rr, 99)
    lo, hi = math.floor(min(lo, -1.5) * 2) / 2, math.ceil(max(hi, 1.5) * 2) / 2
    bordes = np.arange(lo, hi + 0.5, 0.5)
    cl = np.clip(rr, lo, hi - 1e-9)
    h, _ = np.histogram(cl, bins=bordes)
    W, H, ml, mr, mt, mb = 820, 240, 52, 12, 18, 44
    top = max(h.max(), 1)
    bw = (W - ml - mr) / len(h)
    g = []
    for k in (0.5, 1.0):
        y = mt + (1 - k) * (H - mt - mb)
        g.append(f'<line class="rej" x1="{ml}" x2="{W - mr}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<text class="eje" x="{ml - 6}" y="{y + 4:.1f}" text-anchor="end">{int(round(top * k))}</text>')
    g.append(f'<text class="eje" transform="rotate(-90)" x="{-(mt + (H - mt - mb) / 2):.0f}" y="13" text-anchor="middle">operaciones</text>')
    for i, c in enumerate(h):
        hh = c / top * (H - mt - mb)
        izq = bordes[i]
        col = "var(--ok)" if izq >= 0 else "var(--bad)"
        g.append(f'<rect x="{ml + i * bw + 1:.1f}" y="{mt + (H - mt - mb) - hh:.1f}" width="{bw - 2:.1f}" height="{hh:.1f}" '
                 f'fill="{col}" opacity="0.8"><title>{num(izq, 1, True)} a {num(izq + 0.5, 1, True)} R: {int(c)} operaciones</title></rect>')
        if i % 2 == 0:
            etq = ("≤ " if i == 0 else "") + num(izq, 1)
            g.append(f'<text class="eje" x="{ml + i * bw:.1f}" y="{H - mb + 14}" text-anchor="middle">{etq}</text>')
    xz = ml + (0 - lo) / 0.5 * bw
    g.append(f'<line class="base" x1="{xz:.1f}" x2="{xz:.1f}" y1="{mt}" y2="{H - mb}"/>')
    m = float(np.clip(rr.mean(), lo, hi))
    xm = ml + (m - lo) / 0.5 * bw
    g.append(f'<line x1="{xm:.1f}" x2="{xm:.1f}" y1="{mt - 4}" y2="{H - mb}" stroke="var(--accent)" stroke-width="2" stroke-dasharray="5 3">'
             f'<title>Media: {num(rr.mean(), 3, True)} R</title></line>')
    g.append(f'<text class="eje" x="{xm + (6 if xm < W - 150 else -6):.1f}" y="{mt + 6}" text-anchor="{"start" if xm < W - 150 else "end"}" '
             f'style="fill:var(--accent)">media {num(rr.mean(), 2, True)} R</text>')
    g.append(f'<text class="eje" x="{(W + ml) / 2:.0f}" y="{H - 6}" text-anchor="middle">resultado de la operación en R '
             f'(los extremos agrupan los casos más allá del eje)</text>')
    return (f'<div class="grafico"><svg viewBox="0 0 {W} {H}" role="img" aria-label="Histograma del resultado por operación en R">'
            + "".join(g) + "</svg></div>")


# ------------------------------------------------------------------ HTML por bloques
def tabla(cab, filas, cls=None, izq=None, id_="") -> str:
    """Números a la derecha. `izq`: índices de columnas de texto (por defecto solo la primera). `cls`: clase por fila."""
    ncol = len(cab)
    izq = {0} if izq is None else (set(range(ncol)) if izq == "todo" else set(izq))
    th = "".join(f'<th class="{"t" if j in izq else "n"}">{e(c)}</th>' for j, c in enumerate(cab))
    tr = []
    for k, f in enumerate(filas):
        rc = f' class="{cls[k]}"' if cls and cls[k] else ""
        celdas = []
        for j, c in enumerate(f):
            c = str(c)
            k2 = "t" if j in izq else ("neg" if c.startswith("−") else "")
            celdas.append(f'<td class="{k2}">{c}</td>' if k2 else f"<td>{c}</td>")
        tr.append(f"<tr{rc}>" + "".join(celdas) + "</tr>")
    return f'<div class="scroll"><table>{"<thead><tr>" + th + "</tr></thead>" if any(cab) else ""}<tbody>{"".join(tr)}</tbody></table></div>'


def sec(id_, titulo, intro, cuerpo) -> str:
    return f'<section id="{id_}"><h2>{e(titulo)}</h2>{f"<p class=lead>{e(intro)}</p>" if intro else ""}{cuerpo}</section>'


def tarjeta(a, b, c="", signo=None) -> str:
    cl = "" if signo is None else (" pos" if signo > 0 else " neg" if signo < 0 else "")
    return (f'<div class="ind"><span class="et">{e(a)}</span><b class="num{cl}">{e(b)}</b><span class="sub">{e(c)}</span></div>')


def tarjetas(items) -> str:
    return '<div class="inds">' + "".join(tarjeta(*i) for i in items) + "</div>"


def _signo(x):
    return None if not ok(x) else (1 if x > 0 else -1 if x < 0 else 0)


def _primer_parrafos(doc: str):
    pars = [p for p in re.split(r"\n\s*\n", doc.strip()) if p.strip()]
    if not pars:
        return "", ""
    corto = len(pars[0]) < 220 and len(pars) > 1
    vis = pars[:2] if corto else pars[:1]
    return "\n\n".join(vis), "\n\n".join(pars[len(vis):])


def _tagline(doc: str) -> str:
    p1 = (doc.strip().split("\n\n")[0] if doc.strip() else "").replace("\n", " ")
    p1 = re.sub(r"^[A-Za-z0-9 /_]+—\s*", "", p1)                   # quita «F004 — »
    return p1.strip()


def papel_txt(d):
    cat = d["catalogo"]
    if not cat:
        return "fuera del catálogo (sin papel)", False
    return f"en papel desde {fdt(cat.get('desde_ms'), False)} (vía {cat.get('via')})", True


def puede_txt(hoy) -> str:
    if hoy["puede"] is None:
        return "no se sabe"
    if not hoy["necesita"]:
        return "sí (no depende del régimen)"
    return "sí" if hoy["puede"] else f"no: espera BTC {hoy['necesita'].lower()}"


def b_cabecera(d) -> str:
    sec_t = d["seccion"] or "sin sección"
    papel, en = papel_txt(d)
    chips = [f'<span class="chip">{e(d["tf"])}</span>',
             f'<span class="chip">{e(sec_t)}{" · BTC " + e(d["regimen"].lower()) if d["regimen"] else ""}</span>',
             f'<span class="chip {"chip-si" if en else "chip-no"}">{e(papel)}</span>']
    av = "".join(f'<p class="aviso no">⚠ {e(a)}</p>' for a in d["avisos"])
    tag = _tagline(d["doc"])
    return (f'<header id="inicio"><a class="volver" href="index.html">← Índice de informes</a>'
            f'<h1>{e(d["nombre"])}</h1><div class="chips">{"".join(chips)}</div>'
            f'{f"<p class=tagline>{e(tag)}</p>" if tag else ""}'
            f'<p class="nota-sim">{e(d["aviso"])}</p>{av}</header>')


def b_esencial(d) -> str:
    est, tot = d["estado"], d["estado"]["total"]
    inc, cn, es = d["incert"], d["conc"], d["esp"]
    anios = [a for a in est["anios"] if est["por"][a]["n"]]
    mej = max(anios, key=lambda a: est["por"][a]["neto"])
    pe = min(anios, key=lambda a: est["por"][a]["neto"])
    T = tot["neto"]
    sh = lambda v: (f" ({num(v / T * 100, 0)} % del total)" if T > 0 and ok(v) else "")
    b = [f'En la historia simulada, {entero(d["n"])} operaciones sumaron {pts(T, 0, True)} puntos de nocional. Cada una rindió en '
         f'promedio {pct(tot["E"], 3)}; con un intervalo del 95 % (agrupando por día) de {pct(inc["lo_dia"], 2)} a {pct(inc["hi_dia"], 2)}.']
    ms = d["mes_suma"]
    mm = max(ms, key=ms.get)
    b.append(f'La ganancia vino sobre todo de {mej} ({pts(est["por"][mej]["neto"], 0, True)} puntos{sh(est["por"][mej]["neto"])}); '
             f'el mejor mes fue {mm} ({pts(ms[mm], 0, True)} puntos{sh(ms[mm])}).')
    if len(anios) > 1:
        b.append(f'El peor año fue {pe}: {pts(est["por"][pe]["neto"], 0, True)} puntos.')
    b.append(f'La caída máxima de la curva acumulada fue de {pts(-float(d["dd"].max()), 0)} puntos '
             f'(de ese tamaño es el golpe más fuerte que habría sufrido).')
    sin_txt = f'; en la historia pasó hasta {num(es["gap_max"], 0)} días sin abrir nada' if ok(es["gap_max"]) else ""
    b.append(f'Opera unas {num(d["n"] / d["anios_hist"], 0)} veces al año (una entrada cada {num(es["gap_med"], 1)} días en la mediana{sin_txt}) y '
             f'está en el mercado el {num(d["mercado"]["frac"] * 100, 0)} % del tiempo. ¿Puede abrir hoy? {puede_txt(d["hoy"])}.')
    adv = []
    if inc["cruza"]:
        adv.append("el intervalo de la expectativa, agrupando por día, cruza cero: con estos datos no se puede descartar que "
                   "la ventaja real sea nula o negativa")
    if cn[5]["frac_gan"] is not None and cn[5]["frac_gan"] >= 0.5:
        adv.append(f"los 5 mejores días explican el {num(cn[5]['frac_gan'] * 100, 0)} % de la ganancia total")
    if cn["sin_top5_ops"] is not None and cn["sin_top5_ops"] <= 0:
        adv.append("sin las 5 mejores operaciones el resultado neto deja de ser positivo")
    b.append("Atención: " + "; ".join(adv) + "." if adv else
             f'Sin las 5 mejores operaciones, el resultado sigue siendo {pts(cn["sin_top5_ops"], 0, True)} puntos '
             f'(factor de beneficio {num(cn["pf_sin_top5"], 2)}).')
    return sec("esencial", "Lo esencial", "", "<ul class=\"esencial\">" + "".join(f"<li>{e(x)}</li>" for x in b) + "</ul>")


def b_tramos(d) -> str:
    """Solo historias completas: resultado por tramo y por sesión del día."""
    if not d["ext"]:
        return ""
    T, ses = d["tramos"]["tr"], d["tramos"]["ses"]
    et = {"entrenamiento": "Entrenamiento · 2020 → dic-2023 (simulado)", "ciego": "Tramo ciego · ene-2024 → jun-2025 (simulado)",
          "reserva": f"Reserva · jul-2025 → {fdt(d['fin_ms'], False)} (simulado)",
          "papel": f"Papel real · desde {fdt(d['fin_ms'], False)}"}
    filas, cls = [], []
    for k in ("entrenamiento", "ciego", "reserva", "papel"):
        r = T[k]
        filas.append([e(et[k]), entero(r["n"]), num(r["n"] / r["sem"], 2) if r["sem"] and r["sem"] > 0 else "—", pct(r["E"], 3),
                      num(r["r_medio"], 3, True), num(r["r_total"], 1, True), pct(r["acierto"], 0, False)])
        cls.append("tot" if k == "papel" else None)
    t1 = tabla(["Tramo", "Operaciones", "Por semana", "Resultado medio", "R medio", "R total", "Ganadoras"], filas, cls)
    f2 = []
    for x in ses:
        ch = f"{(x['h0'] - 3) % 24:02d}–{(x['h1'] - 3) % 24:02d}"
        f2.append([e(f"{x['sesion']} · {x['h0']:02d}–{x['h1']:02d} UTC ({ch} Chile)")]
                  + [c for k in ("entrenamiento", "ciego", "reserva", "papel") for c in (entero(x[k][0]), num(x[k][1], 3, True))])
    cab2 = ["Sesión (hora de entrada)"] + [f"{a} · {b}" for a in ("Entren.", "Ciego", "Reserva", "Papel real") for b in ("ops", "R medio")]
    t2 = tabla(cab2, f2)
    nota = ('<p class="sub">Hora de Chile = UTC−3. La tabla es descriptiva: elegir horarios mirando esta tabla es ajuste a lo '
            'ya visto, no una regla validada. Con pocas operaciones por casilla, el R medio es ruido.</p>'
            '<p class="sub">Las operaciones abiertas al cierre de 2023 aquí siguen hasta su salida real; el banco las cierra al '
            'corte del entrenamiento, por eso la cifra del entrenamiento puede diferir en milésimas de la del banco.</p>')
    ex = (f'<p class="aviso si">Papel real: operaciones cerradas con entrada desde {fdt(d["fin_ms"], False)}; no se simulan, '
          'son las del papel en tiempo real.</p>')
    return sec("tramos", "Historia completa por tramo", "La simulación va de 2020 hasta el día en que la estrategia entró al papel, "
               "en tres tramos; el papel real va aparte. Resultado medio = neto por operación, % del nocional.",
               t1 + ex + "<h3>Por sesión del día</h3>" + t2 + nota)


def b_que_hace(d) -> str:
    vis, resto = _primer_parrafos(d["doc"] or "(sin docstring)")
    p = tabla(["Parámetro", "Valor"], [[e(k), e(v)] for k, v in d["params"].items()], izq=[0, 1])
    c = tabla(["Constante del módulo", "Valor"], [[e(k), e(v)] for k, v in d["consts"].items()], izq=[0, 1]) if d["consts"] else \
        '<p class="vacio">El módulo no define constantes numéricas en mayúsculas.</p>'
    det = (f'<details><summary>Ver la descripción técnica completa</summary><pre class="doc">{e(resto)}</pre></details>'
           if resto else "")
    return sec("hace", "Qué hace", "Texto de la propia hipótesis, la variante principal que se simuló y las constantes que trae "
               "el módulo (sin tocar).", f'<pre class="doc">{e(vis)}</pre>{det}'
               f'<h3>Variante principal</h3>{p}<h3>Constantes</h3>{c}')


def b_resumen(d) -> str:
    r, dg = d["res"], d["diag"]
    tot, es, mer = d["estado"]["total"], d["esp"], d["mercado"]
    pf = r["pf"]
    mej, pe = d["mejor"], d["peor"]
    dur = d["dur_mediana_barras"]
    res_t = tarjetas([
        ("Resultado neto total", f"{pts(tot['neto'], 0, True)} puntos", "suma de los netos de todas las operaciones", _signo(tot["neto"])),
        ("Neto por operación", pct(r["expectativa"], 3), "media, % del nocional, ya con costos y funding", _signo(r["expectativa"])),
        ("Acierto", pct(r["aciertos"], 1, False), "operaciones con neto > 0"),
        ("Factor de beneficio", num(pf, 2) if ok(pf) else "sin pérdidas", "ganancias ÷ pérdidas (razón, no %)"),
        ("Mejor operación", pct(mej["neto"], 2), f"{mej['moneda']} {fdt(mej['t_entrada'], False)} ({lado_txt(mej['dir'])})", _signo(mej["neto"])),
        ("Peor operación", pct(pe["neto"], 2), f"{pe['moneda']} {fdt(pe['t_entrada'], False)} ({lado_txt(pe['dir'])})", _signo(pe["neto"])),
    ])
    rie_t = tarjetas([
        ("Caída máxima", f"{pts(-float(d['dd'].max()), 1)} puntos", "de la curva acumulada (suma del neto)", -1),
        ("Racha perdedora máx.", f"{d['racha_perd']} seguidas", "operaciones con neto ≤ 0, en orden de cierre"),
        ("p frente al azar", pval(d["p_nulo"]), "fracción de simulaciones al azar (misma moneda, lado y duración) que igualan "
                                                "o superan la media real; menor = mejor"),
        ("R medio", num(d["r_medio"], 3, True), "neto en múltiplos del riesgo inicial"),
    ])
    fre_t = tarjetas([
        ("Operaciones", entero(d["n"]), f"{num(d['n'] / d['anios_hist'], 1)} por año en promedio"),
        ("Duración mediana", f"{num(dur, 0)} barras", f"≈ {num(dur * d['tfh'], 0)} horas"),
        ("Tiempo en mercado", f"{num(mer['frac'] * 100, 1)} %", f"del tiempo {d['rango']} con al menos una operación abierta"),
        ("Máx. abiertas a la vez", entero(mer["max_abiertas"]), "entre las 8 monedas"),
    ])
    if dg.get("criterios"):
        fila = []
        for k, v in dg["criterios"].items():
            if k == "sobrevive":
                continue
            est = ('<span class="pos">✓ pasa</span>' if v is True else '<span class="neg">✗ no pasa</span>' if v is False
                   else "informativo" if v == "informativo" else "sin medir")
            fila.append([e(CRIT.get(k, k)), e(k.split("_")[0]), est])
        extra = (f'<p class="sub">Sharpe deflactado {num(dg.get("dsr"), 2)} · monedas sobre el azar '
                 f'{e(dg.get("monedas_sobre_nulo", "—"))} · p del banco {pval(dg.get("p_nulo"))}. '
                 'Solo se muestra el tramo de entrenamiento.</p>')
        crit = ("<h3>Lo que dice el banco del entrenamiento</h3>" + tabla(["Criterio", "Id", "Resultado"], fila, izq="todo") + extra)
    else:
        crit = '<p class="vacio">El banco no tiene diagnóstico de entrenamiento de esta hipótesis.</p>'
    return sec("cifras", "Cifras de resumen", "Cada recuadro dice qué mide. El neto descuenta comisión, deslizamiento y funding.",
               f"<h3>Resultado</h3>{res_t}<h3>Riesgo</h3>{rie_t}<h3>Frecuencia</h3>{fre_t}{crit}")


def b_estado(d) -> str:
    est = d["estado"]
    anios = est["anios"]
    cols = [est["por"][a] for a in anios] + [est["total"]]

    def fila(nombre, f, vacio_si_cero=True):
        return [nombre] + [("—" if not c["n"] else f(c)) for c in cols]
    filas = [
        fila("Operaciones (n)", lambda c: entero(c["n"])),
        fila("Ganancias brutas", lambda c: pts(c["gan_b"], 1)),
        fila("Pérdidas brutas", lambda c: pts(c["per_b"], 1)),
        fila("RESULTADO BRUTO (movimiento de precio)", lambda c: pts(c["bruto"], 1)),
        fila("Comisiones y deslizamiento", lambda c: pts(-c["costos"], 1)),
        fila("Funding (pagado resta, cobrado suma)", lambda c: pts(-c["fund"], 1)),
        fila("RESULTADO NETO", lambda c: pts(c["neto"], 1)),
        fila("Margen neto sobre bruto, %", lambda c: num(c["margen"] * 100, 1) if c["margen"] is not None else "—"),
        fila("Costos + funding como % de las ganancias brutas", lambda c: num(c["cf"] * 100, 1) if c["cf"] is not None else "—"),
        fila("Neto por operación (expectativa), % del nocional", lambda c: num(c["E"] * 100, 3)),
    ]
    cls = [None, None, None, "subt", None, None, "tot", "razon", "razon", "razon"]
    cab = ["Puntos de nocional"] + [str(a) for a in anios] + ["Total"]
    nota = ('<p class="aviso nota-unidad"><b>Cómo leer estas cifras.</b> Cada operación se simula con el mismo nocional y sin '
            'reinvertir: las sumas son aditivas y están en <b>puntos</b> (puntos porcentuales de nocional). '
            'No son la rentabilidad de una cuenta.</p>')
    nota2 = (f'<p class="sub">Los años se agrupan por fecha de entrada. Bruto = dirección × (salida − entrada) ÷ entrada. '
             f'Las filas de costos y funding se muestran con el signo con que afectan al resultado, de modo que cada columna suma: '
             f'bruto + costos + funding = neto.</p>')
    return sec("estado", "Estado de resultados de la estrategia", "De la ganancia de precio al resultado neto, año por año.",
               nota + tabla(cab, filas, cls) + nota2 + "<h3>Bruto, costos y neto por año</h3>" + svg_anual(est))


def b_varianza(d) -> str:
    vs = d["varianzas"]
    um = vs[0]["umbral"] if vs else 0.2 * abs(d["estado"]["total"]["neto"])
    filas, cls, frases = [], [], []
    for v in vs:
        nom = f"{v['a1']} vs {v['a0']}"
        if v["sin_ops"]:
            filas.append([nom, "sin operaciones", "—", "—", "—", "—", "—", "—"])
            cls.append(None)
            continue
        filas.append([nom, pts(v["delta"], 1, True), pts(v["vol"], 1, True), pts(v["tasa"], 1, True), pts(v["ac"], 1, True),
                      pts(v["ga"], 1, True), pts(v["pe"], 1, True),
                      '<b>material</b>' if v["material"] else "no"])
        cls.append("tot" if v["material"] else None)
        if v["material"]:
            frases.append((v["delta"] >= 0, v["frase"]))
    cab = ["Comparación", "Δ resultado neto", "Efecto volumen", "Efecto tasa", "…por acierto", "…por tamaño de ganancias",
           "…por tamaño de pérdidas", "¿Material?"]
    tx = (f'<p class="sub">Umbral de materialidad: 20 % del resultado neto total absoluto = {pts(um, 1)} puntos. '
          'Volumen = (n₁ − n₀) × E₀ · Tasa = (E₁ − E₀) × n₁ · volumen + tasa = Δ neto, exacto. La tasa se abre en tres: '
          'acierto = (p₁ − p₀)·(G₀ + L₀)·n₁ · ganancias = p₁·(G₁ − G₀)·n₁ · pérdidas = −(1 − p₁)·(L₁ − L₀)·n₁, con p = tasa de acierto, '
          'G = ganancia media de las ganadoras y L = pérdida media de las perdedoras. Todo en puntos de nocional.</p>')
    if frases:
        li = "".join(f'<li class="{"fav" if f else "desfav"}"><span class="etq">{"Favorable" if f else "Desfavorable"}</span> {e(t)}</li>'
                     for f, t in frases)
        fr = f'<ul class="varianzas">{li}</ul>'
    else:
        fr = f'<p class="aviso si">Ninguna variación año contra año supera el umbral de {pts(um, 1)} puntos.</p>'
    return sec("varianza", "Análisis de varianza año contra año", "Qué explica el cambio del resultado neto entre un año y el "
               "siguiente: operar más o menos, o ganar más o menos en cada operación.",
               tabla(cab, filas, cls) + tx + fr)


def b_indicadores(d) -> str:
    est = d["estado"]
    anios = est["anios"]
    ys = [est["por"][a] for a in anios]
    tot = est["total"]

    def cel(v, f, prev, fd, mejor_si_sube=True, unidad="", dec=2):
        if v is None:
            return "—"
        txt = f(v)
        if prev is None or fd is None:
            return neg_(txt)
        dd = fd(v, prev)
        sg = (dd > 0) - (dd < 0)
        flecha = "▲" if sg > 0 else "▼" if sg < 0 else "="
        cl = "d0" if sg == 0 else ("dok" if (sg > 0) == mejor_si_sube else "dbad")
        return f'{neg_(txt)}<small class="delta {cl}">{flecha} {num(dd, dec, True)}{unidad}</small>'

    def neg_(t): return f'<span class="neg">{t}</span>' if t.startswith("−") else t

    def fila(nombre, key, f, fdelta, mejor=True, unidad="", dec=2):
        celdas = []
        for i, s in enumerate(ys):
            if not s["n"] or s.get(key) is None:
                celdas.append("—")
                continue
            prev = None
            if i and ys[i - 1]["n"] and ys[i - 1].get(key) is not None and ok(ys[i - 1][key]) and ok(s[key]):
                prev = ys[i - 1][key]
            celdas.append(cel(s[key], f, prev, fdelta, mejor, unidad, dec))
        celdas.append(neg_(f(tot[key])) if tot.get(key) is not None else "—")
        return [nombre] + celdas
    pp = lambda a, b: (a - b) * 100
    filas = [
        fila("Operaciones", "n", lambda v: entero(v), lambda a, b: a - b, True, "", 0),
        fila("Acierto, %", "p", lambda v: num(v * 100, 1), pp, True, " pp", 1),
        fila("Neto por operación, % del nocional", "E", lambda v: num(v * 100, 3, True), pp, True, " pp", 2),
        fila("Factor de beneficio (razón)", "pf", lambda v: num(v, 2) if math.isfinite(v) else "sin pérdidas", lambda a, b: a - b, True, ""),
        fila("Margen neto sobre bruto, %", "margen", lambda v: num(v * 100, 1), pp, True, " pp", 1),
        fila("Costos + funding sobre ganancias brutas, %", "cf", lambda v: num(v * 100, 1), pp, False, " pp", 1),
        fila("Ganancia media ÷ pérdida media (razón de pago)", "payoff", lambda v: num(v, 2), lambda a, b: a - b, True, ""),
    ]
    por_anio = d["por_anio"]
    filas.append(["Peor caída dentro del año, puntos"] + [(pts(-por_anio[a]["dd"], 1) if a in por_anio else "—") for a in anios]
                 + [pts(-float(d["dd"].max()), 1)])
    # el cambio de «Operaciones» va sin decimales
    cab = ["Indicador"] + [str(a) for a in anios] + ["Total"]
    return sec("indicadores", "Indicadores clave con variación", "Cada año con su cambio contra el año anterior (▲ sube, ▼ baja; verde = "
               "mejora, rojo = empeora). «pp» = puntos porcentuales.", tabla(cab, filas))


def b_curva(d) -> str:
    return sec("curva", "Curva acumulada y caída", "Arriba: suma acumulada del neto en puntos de nocional, operación a operación en el "
               "momento de su cierre. Las franjas de fondo muestran el régimen de BTC (retorno de los 90 días previos: ALCISTA > +15 %, "
               "BAJISTA < −15 %, LATERAL en medio). En medio: resultado de cada mes (por mes de entrada). Abajo: cuánto cayó la curva "
               "desde su máximo previo. Pase el cursor sobre las marcas para ver el valor.", svg_curva(d))


def b_mapa(d) -> str:
    pm, anios = d["por_mes"], sorted(d["por_anio"])
    vmax = max([abs(v) for v in pm.values()] + [1e-9])
    filas = []
    for a in anios:
        cel = []
        for m in range(1, 13):
            v = pm.get(f"{a}-{m:02d}")
            if v is None:
                cel.append('<td class="mc vac"></td>')
            else:
                al = min(1.0, abs(v) / vmax) * 0.65
                col = f"rgba(40,160,60,{al:.2f})" if v > 0 else f"rgba(210,50,50,{al:.2f})"
                cel.append(f'<td class="mc num" style="background:{col}" title="{a}-{m:02d}: {num(v * 100, 1, True)} puntos">'
                           f'{num(v * 100, 1, True)}</td>')
        filas.append(f'<tr><th>{a}</th>{"".join(cel)}</tr>')
    cab = "".join(f"<th>{m}</th>" for m in ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"))
    esc = (f'<div class="escala"><span class="num">−{num(vmax * 100, 0)}</span><i style="background:linear-gradient(90deg,'
           f'rgba(210,50,50,.65),transparent,rgba(40,160,60,.65))"></i><span class="num">+{num(vmax * 100, 0)}</span>'
           f'<span class="sub">puntos por mes (escala simétrica)</span></div>')
    return sec("mapa", "Mapa año × mes", "Suma del neto (puntos de nocional) de las operaciones que entraron en cada mes. Verde gana, "
               "rojo pierde, más intenso = más grande; vacío = ninguna operación ese mes.",
               f'<div class="scroll"><table class="mapa"><thead><tr><th></th>{cab}</tr></thead><tbody>{"".join(filas)}</tbody></table></div>{esc}')


def b_firmeza(d) -> str:
    inc, cn = d["incert"], d["conc"]
    inter = tabla(["Método", "Neto por operación", "Error típico", "Intervalo del 95 %", "¿Cruza cero?"], [
        ["Operaciones como independientes (s ÷ √n)", pct(inc["E"], 3), num(inc["se"] * 100, 3, False, " pp"),
         f'{pct(inc["lo"], 3)} a {pct(inc["hi"], 3)}', "sí" if inc["lo"] <= 0 <= inc["hi"] else "no"],
        [f'Agrupando por día de entrada ({entero(inc["dias"])} días, bootstrap 2.000)', pct(inc["E"], 3),
         num(inc["se_dia"] * 100, 3, False, " pp"), f'{pct(inc["lo_dia"], 3)} a {pct(inc["hi_dia"], 3)}',
         "sí" if inc["cruza"] else "no"]])
    if inc["cruza"]:
        fr = ("El intervalo agrupado por día CRUZA cero: con estos datos no se puede descartar que la expectativa real sea nula o negativa.")
        cl = "no"
    else:
        fr = (f"El intervalo agrupado por día no cruza cero: queda entre {pct(inc['lo_dia'], 3)} y {pct(inc['hi_dia'], 3)} por operación.")
        cl = "si"
    nota = ('<p class="sub">Las operaciones del mismo día, sobre varias monedas, no son independientes entre sí. Por eso el segundo '
            'intervalo es el más honesto. Se remuestrean los días con reposición (2.000 veces, semilla fija) y se recalcula '
            'Σ neto ÷ Σ operaciones.</p>')
    f = lambda v: pct(v, 1, False) if v is not None else "—"
    conc = tabla(["Medida", "5 días", "10 días"], [
        ["% de la ganancia total que explican los días de MAYOR ganancia neta", f(cn[5]["frac_gan"]), f(cn[10]["frac_gan"])],
        ["% de las operaciones que concentran los días con MÁS operaciones", f(cn[5]["frac_ops"]), f(cn[10]["frac_ops"])],
        ["Resultado neto total sin esos mejores días, puntos", pts(cn[5]["sin_dias"], 1), pts(cn[10]["sin_dias"], 1)]])
    sin5 = tabla(["", "Puntos", "Factor de beneficio"], [
        ["Resultado neto total", pts(cn["total"], 1), num(d["res"]["pf"], 2) if math.isfinite(d["res"]["pf"]) else "—"],
        ["Sin las 5 mejores operaciones", pts(cn["sin_top5_ops"], 1), num(cn["pf_sin_top5"], 2)]])
    return sec("firmeza", "Cuán firme es el resultado", "Cuánto confiar en el neto por operación, y cuánto depende de pocos días.",
               "<h3>Incertidumbre del neto por operación</h3>" + inter + f'<p class="aviso {cl}">{e(fr)}</p>' + nota
               + "<h3>Concentración</h3>" + conc + "<h3>Sin lo mejor</h3>" + sin5 +
               '<p class="sub">Los días se cuentan por fecha de entrada. Un porcentaje sobre 100 % es posible: los demás días restan. Si el resultado total fuera ≤ 0 no se calcula el porcentaje de la ganancia.</p>')


def _filas_grupo(dic):
    return [[e(k), entero(g["n"]), pct(g["E"], 3), pct(g["acierto"], 1, False), pts(g["suma"], 1)] for k, g in dic.items()]


def b_grupos(d) -> str:
    cab = ["", "Operaciones", "Neto por operación", "Acierto", "Suma (puntos)"]
    c = lambda t: [t] + cab[1:]
    return sec("grupos", "Por moneda, por lado y por motivo de salida", "Cómo se reparte el resultado. Motivos: SL = stop, "
               "TP = objetivo, TRAIL = stop que se fue ajustando, TIEMPO = cierre por vigencia, FIN = fin de los datos.",
               "<h3>Por moneda</h3>" + tabla(c("Moneda"), _filas_grupo(d["por_moneda"]))
               + "<h3>Por lado</h3>" + tabla(c("Lado"), _filas_grupo(d["por_lado"]))
               + "<h3>Por motivo de salida</h3>" + tabla(c("Motivo de salida"), _filas_grupo(d["por_motivo"])))


def b_regimen(d) -> str:
    f = []
    for k in REGS:
        g = d["por_reg"][k]
        f.append([k, entero(g["n"]), pct(g["E"], 3) if g["n"] else "—", pct(g["frac"], 1, False),
                  entero(g["dias"]), num(g["por_mes"], 2) if g["por_mes"] is not None else "—"])
    if d["regimen"]:
        nota = (f'<p class="aviso si">Esta estrategia es de la sección {e(d["seccion"])}: solo puede abrir cuando BTC está '
                f'{e(d["regimen"].lower())}. Por eso las operaciones de los otros regímenes son cero por diseño, y las '
                f'operaciones por mes en su régimen son la cifra comparable.</p>')
    else:
        nota = '<p class="sub">Esta estrategia no tiene sección: puede abrir en cualquier régimen.</p>'
    if d["n_sin_dato"]:
        nota += f'<p class="sub">{d["n_sin_dato"]} operaciones entraron en los primeros 90 días, sin régimen calculable.</p>'
    return sec("regimen", "Por régimen de BTC al entrar", "Régimen de BTC en el momento de la entrada (mismo criterio del banco). "
               f"«Tiempo en ese régimen» es la fracción de los días {d['rango']} que BTC pasó en él; «operaciones por mes» cuenta solo "
               "los meses en que BTC estuvo en ese régimen.",
               nota + tabla(["Régimen", "Operaciones", "Neto por operación", "Tiempo en ese régimen", "Días", "Operaciones por mes en ese régimen"], f))


def b_espera(d) -> str:
    es, hoy, mer = d["esp"], d["hoy"], d["mercado"]
    anios = ", ".join(f"{a}: {g['n']}" for a, g in d["por_anio"].items())
    meses = es["meses_sin_op"]
    ms = (f"{len(meses)} de {es['meses_total']}" + (f" ({', '.join(meses)})" if 0 < len(meses) <= 12 else ""))
    items = [
        ("Operaciones por año", anios, ""),
        ("Días con al menos una entrada", f"{entero(es['dias_con_entrada'])} de {entero(es['dias_totales'])}",
         pct(es["dias_con_entrada"] / es["dias_totales"], 1, False) + " de los días"),
        ("Meses sin ninguna operación", ms, ""),
        ("Entre entradas consecutivas (días)", f"mediana {num(es['gap_med'], 2)} · p90 {num(es['gap_p90'], 2)} · "
                                               f"máx {num(es['gap_max'], 1)}", "con las 8 monedas juntas"),
        ("Tiempo en mercado", f"{num(mer['frac'] * 100, 1)} %", "del tiempo con al menos una operación abierta (unión de las 8 monedas)"),
        ("Máx. operaciones abiertas a la vez", entero(mer["max_abiertas"]), "entre las 8 monedas"),
    ]
    if es["meses_sin_op_hab"] is not None:
        items.insert(3, ("Meses vacíos con ≥ 10 días de régimen habilitante", f"{len(es['meses_sin_op_hab'])}",
                         "sequías que no se explican solo por el régimen"))
    c = tarjetas(items)
    vent = tabla(["Largo de la ventana (días)", "Ventanas válidas", "Con cero entradas", "Fracción"],
                 [[e(v["L"]), entero(v["n"]), entero(v["cero"]), pct(v["cero"] / v["n"], 1, False) if v["n"] else "—"]
                  for v in es["ventanas"]])
    nota_v = (f"Ventana deslizante diaria sobre {d['rango']}" + (f"; como la estrategia es de la sección {d['seccion']}, "
              f"solo cuentan las ventanas que caen enteras en BTC {d['regimen'].lower()} (régimen medido a las 00:00 UTC)"
              if d["regimen"] else "") + ". Las ventanas se solapan, así que no son independientes entre sí.")
    rtxt = f'{hoy["reg"]} (retorno a 90 días {pct(hoy["cambio"], 1)})' if hoy["reg"] else "no se pudo calcular (sin acceso a los datos de BTC)"
    filas_h = [["Régimen actual de BTC", e(rtxt)], ["¿Puede abrir hoy según su sección?", e(puede_txt(hoy))]]
    frase = ""
    if hoy["dias_obs"] is not None:
        filas_h.append(["Días en observación (desde el catálogo)", f"{num(hoy['dias_obs'], 1)} días (desde {fdt(hoy['desde_ms'], False)} UTC)"])
        v = hoy["ventana"]
        if v["n"]:
            fr = v["cero"] / v["n"]
            filas_h.append([f"Ventanas históricas de {hoy['L']} días sin entradas", f"{pct(fr, 1, False)} ({v['cero']} de {v['n']})"])
            frase = (f"Llevar {hoy['L']} días sin abrir pasó en el {num(fr * 100, 1)} % de las ventanas históricas de ese largo"
                     + (f" (solo ventanas dentro de BTC {d['regimen'].lower()})" if d["regimen"] else "") + ".")
        else:
            frase = (f"Ninguna ventana histórica de {hoy['L']} días cabe entera dentro de BTC {d['regimen'].lower()}: "
                     "no hay referencia directa.") if d["regimen"] else "No hay ventanas históricas de ese largo."
        if hoy.get("dias_habilitantes") is not None:
            filas_h.append(["Días de esa observación con el régimen habilitante", f"{hoy['dias_habilitantes']} de {hoy['L']}"])
            vh = hoy.get("ventana_hab")
            if vh and vh["n"]:
                fr2 = vh["cero"] / vh["n"]
                frase += (f" Contando solo los {hoy['dias_habilitantes']} días en que el régimen sí lo habilitaba, pasó en el "
                          f"{num(fr2 * 100, 1)} % de las ventanas de ese largo.")
    else:
        filas_h.append(["Días en observación", "no está en el catálogo: sin fecha de inicio"])
        frase = "Sin fecha de observación no se puede situar «hoy» frente a la historia; mire la tabla de ventanas."
    hoy_html = ('<h3>Hoy</h3>' + tabla(["", ""], filas_h, izq="todo") + (f'<p class="aviso si">{e(frase)}</p>' if frase else ""))
    return sec("espera", "Cuánto se espera entre operaciones", "Para saber si pasar días sin abrir es normal. Todo calculado sobre "
               + ("las entradas históricas simuladas (entrenamiento, tramo ciego y reserva)." if d["ext"]
                  else "las entradas históricas de entrenamiento."),
               c + "<h3>Ventanas históricas sin entradas</h3>" + vent + f'<p class="sub">{e(nota_v)}</p>' + hoy_html)


def b_hist(d) -> str:
    return sec("hist", "Histograma del resultado por operación", "Cuántas operaciones cayeron en cada tramo de 0,5 R, con la media "
               "marcada. Una estrategia sana tiene muchas pérdidas cerca de −1 R y una cola larga a la derecha.", svg_hist(d["rr"]))


def b_descriptiva(d) -> str:
    return descriptiva.bloque(d, sys.modules[__name__])


def b_anatomia(d) -> str:
    a = d["anatomia"]
    if not a or not a.get("n"):
        return ""
    out = []
    if a.get("rachas"):
        r = a["rachas"]
        out.append("<h3>Rachas</h3>" + tabla(["Ganadora máx.", "Ganadora mediana", "Perdedora máx.", "Perdedora mediana",
                                              "Perdedora esperada por azar"],
                                             [[e(r.get("max_ganadora")), num(r.get("mediana_ganadora"), 1), e(r.get("max_perdedora")),
                                               num(r.get("mediana_perdedora"), 1), num(r.get("perdedora_esperada_azar"), 1)]]))
    if a.get("partes"):
        out.append("<h3>Partes (ablación)</h3>" + tabla(
            ["Variación", "n", "Neto por operación", "Exceso sobre el azar", "Δ vs completa", "¿Claro?"],
            [[e(x["parte"]), entero(x.get("n")), pct(x.get("expectativa"), 3), pct(x.get("exceso"), 3), pct(x.get("delta_exceso"), 3),
              "sí" if x.get("claro") else "no"] for x in a["partes"] if x.get("n")]))
    if a.get("constantes"):
        fila = []
        for c in a["constantes"]:
            m, M = c.get("x0.5", {}), c.get("x1.5", {})
            fila.append([e(c["nombre"]), e(c["valor"]), f"{e(m.get('valor'))}: {pct(m.get('exceso'), 3)} (n {entero(m.get('n'))})",
                         f"{e(M.get('valor'))}: {pct(M.get('exceso'), 3)} (n {entero(M.get('n'))})"])
        out.append("<h3>Sensibilidad de constantes (exceso sobre el azar)</h3>"
                   + tabla(["Constante", "Valor", "×0,5", "×1,5"], fila))
    if a.get("cubos"):
        fila = []
        for col, lst in a["cubos"].items():
            for x in lst:
                fila.append([e(col), e(x["valor"]), entero(x.get("n")), pct(x.get("expectativa"), 3), pct(x.get("aciertos"), 0, False),
                             pct(x.get("exceso"), 3), pct(x.get("diferencia"), 3),
                             "sí" if x.get("contraste_claro") and x["valor"] != "sin dato" else "no"])
        out.append("<h3>Cubos: dónde acierta y dónde se equivoca</h3>"
                   + tabla(["Condición al entrar", "Grupo", "n", "Neto por operación", "Acierto", "Exceso", "Dif. vs resto", "¿Claro?"], fila, izq=[0, 1])
                   + '<p class="sub">«Claro» exige n ≥ 30 y una diferencia de más de 2,5 errores típicos; con muchos cubos '
                     'algún número grande sale por puro azar. Orienta el mecanismo; no es una lista de filtros.</p>')
    aviso = ""
    ruta_h = banco.HIPOTESIS / d["archivo"]
    if a.get("sha256") and ruta_h.is_file() and a["sha256"] != banco.sha256(ruta_h):
        aviso = '<p class="aviso no">⚠ La anatomía guardada es de otra versión del archivo.</p>'
    return sec("anatomia", "Anatomía guardada por el laboratorio", "Disección hecha por el laboratorio sobre el mismo entrenamiento "
               "(vivo/anatomia.jsonl). Se pliega porque es larga.",
               aviso + f'<details><summary>Ver rachas, partes, constantes y cubos</summary>{"".join(out)}</details>')


def b_cuadratura(d) -> str:
    cu = d["cuadratura"]
    filas = []
    for desc, okk, dif in cu:
        difs = "—" if not ok(dif) else ("0" if dif == 0 else f"{dif:.2e}".replace(".", ","))
        filas.append([e(desc), '<span class="pos">✓</span>' if okk else '<span class="neg">✗</span>', difs])
    todo = all(c[1] for c in cu)
    n_ok = sum(1 for c in cu if c[1])
    cab = f'<p class="aviso {"si" if todo else "no"}">{"Cuadratura OK" if todo else "CUADRATURA FALLA"} ({n_ok}/{len(cu)})</p>'
    return sec("cuadratura", "Cuadratura (control de calidad)", "Siete controles de que las cifras de este informe suman entre sí y "
               "coinciden con el banco. La diferencia es absoluta, en fracción del nocional.",
               f'<div class="cuadra {"ok" if todo else "mal"}">{cab}{tabla(["Control", "Resultado", "Diferencia"], filas, izq=[0])}</div>')


def b_ops(d) -> str:
    o = d["ops"]
    total = len(o)
    if d["ext"] and total > MAX_OPS:                              # el panel de la app no abre archivos grandes
        o = o.iloc[-MAX_OPS:]
    fila = []
    for r in o.itertuples():
        fila.append([fdt(r.t_entrada), e(r.moneda), lado_txt(r.dir), num(r.entrada, 4), num(r.salida, 4), e(r.motivo),
                     entero(r.barras), pct(r.neto, 3), num(r.r, 2, True)])
    parcial = len(o) < total
    nota_p = (f" Se muestran solo las últimas {entero(len(o))} de {entero(total)}; la lista completa se omite para que el "
              "archivo sea liviano." if parcial else "")
    return sec("ops", "Lista de operaciones", f"Las {entero(total)} operaciones simuladas, en orden de entrada. «Barras» cuenta "
               "desde la barra de entrada hasta la de salida, inclusive." + nota_p,
               f'<details><summary>Ver {"las últimas " + entero(len(o)) + " de " + entero(total) if parcial else "las " + entero(len(o))} operaciones</summary>'
               + tabla(["Entrada (UTC)", "Moneda", "Lado", "Precio entrada", "Precio salida", "Salida por", "Barras", "Neto", "R"], fila,
                       izq=[0, 1, 2, 5]) + "</details>")


GLOSARIO = [
    ("Puntos (pp de nocional)", "Unidad de las sumas. Cada operación se simula con el mismo nocional y sin reinvertir, así que "
                                "100 puntos = 100 % del nocional de una operación, sumado. No es la rentabilidad de una cuenta."),
    ("%", "Solo para porcentajes por operación (acierto, neto por operación, margen) y proporciones. Las sumas van en puntos."),
    ("Neto", "Resultado de una operación como fracción del nocional, después de comisión, deslizamiento y funding."),
    ("Neto por operación (expectativa)", "Neto medio por operación, en % del nocional."),
    ("Resultado bruto", "Movimiento de precio de la operación: dirección × (salida − entrada) ÷ entrada, antes de costos."),
    ("R", "Neto medido en múltiplos del riesgo inicial (distancia entrada–stop). −1 R es perder lo arriesgado."),
    ("Factor de beneficio (PF)", "Razón entre la suma de las ganancias y la suma de las pérdidas. Sobre 1 gana. No es un porcentaje."),
    ("Caída máxima", "La mayor baja de la curva acumulada desde su punto más alto hasta un punto posterior, en puntos."),
    ("Varianza (volumen / tasa)", "Cambio del resultado neto entre dos años: el efecto de operar más o menos (volumen) y el de ganar más "
                                  "o menos por operación (tasa). La tasa se abre en acierto, tamaño de ganancias y tamaño de pérdidas."),
    ("Materialidad", "Una variación es material si su valor absoluto llega al 20 % del resultado neto total absoluto."),
    ("Régimen de BTC", "ALCISTA si BTC subió más de 15 % en 90 días, BAJISTA si bajó más de 15 %, LATERAL en medio."),
    ("Sección", "COMPRAS (solo largos, BTC alcista), VENTAS (solo cortos, BTC bajista), RANGO (BTC lateral) o "
                "RECLAMO (solo largos de capitulación, BTC bajista)."),
    ("Nulo / p frente al azar", "Se repite miles de veces el mismo número de operaciones, en la misma moneda, lado y duración, "
                                "pero en barras al azar. El p es la fracción de esas repeticiones que iguala o supera la media real."),
    ("Intervalo agrupado por día", "Intervalo del 95 % de la expectativa que trata las operaciones de un mismo día como un bloque "
                                   "(remuestreo de días)."),
    ("Entrenamiento", "2020-01 a 2023-12. Es el único tramo que muestra este informe."),
    ("Funding", "Pago periódico entre largos y cortos del perpetuo; se descuenta o suma según el lado."),
    ("Ventana sin entradas", "Tramo de N días consecutivos de la historia donde la estrategia no abrió nada."),
    ("Tiempo en mercado", "Fracción del tiempo con al menos una operación abierta, uniendo las ocho monedas."),
]


GLOSARIO += descriptiva.GLOSARIO


GLOSARIO_EXT = [
    ("Tramo ciego y reserva", "Ene-2024 a jun-2025 (tramo ciego) y jul-2025 hasta la entrada al papel (reserva). Solo se simulan en "
                              "las estrategias en papel cuya reserva abrió el operador (29-nov-2026)."),
    ("Papel real", "Operaciones cerradas de la estrategia desde el día en que entró al papel. No se simulan."),
    ("Sesión del día", "Hora de entrada en UTC agrupada en Asia 00–07, Londres 07–12, Londres + Nueva York 12–16, Nueva York 16–21 y "
                       "Cierre 21–24. Hora de Chile = UTC−3."),
]


def b_glosario(ext: bool = False) -> str:
    g = GLOSARIO
    if ext:
        g = [(a, ("2020-01 a 2023-12. Las estrategias en papel con la reserva abierta muestran además el tramo ciego, la reserva "
                  "y el papel real; las demás, solo este tramo.") if a == "Entrenamiento" else b) for a, b in GLOSARIO] + GLOSARIO_EXT
    return sec("glosario", "Glosario", "Términos y unidades usados en este informe.",
               '<dl class="glosario">' + "".join(f"<dt>{e(a)}</dt><dd>{e(b)}</dd>" for a, b in g) + "</dl>")


CSS = """
:root{--bg:#f7f7f4;--surface:#fdfdfc;--ink:#14140f;--muted:#5a5954;--line:#e3e2da;--base:#bdbcb0;--accent:#2559a8;
--ok:#1a6b2a;--ok-bg:#e6f2e6;--bad:#b02a2a;--bad-bg:#f9e5e5;--warn:#85590a;--warn-bg:#fbf0d6;--cost:#b8863b;--cost2:#8b7aa8;--stripe:#f2f2ee}
@media (prefers-color-scheme:dark){:root{--bg:#0f0f0e;--surface:#1a1a18;--ink:#eeede8;--muted:#b4b3a9;
--line:#2d2d2a;--base:#43433e;--accent:#79adf0;--ok:#6fd47f;--ok-bg:#15301b;--bad:#ff8f8f;--bad-bg:#3a1b1b;--warn:#f0c46a;--warn-bg:#352b12;
--cost:#d9a85a;--cost2:#a898c6;--stripe:#1f1f1d;color-scheme:dark}}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:56px}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 "Segoe UI",system-ui,sans-serif;padding:20px 16px 56px}
.pagina{max-width:1260px;margin:0 auto;display:grid;grid-template-columns:minmax(0,1fr);gap:20px}
main{display:grid;grid-template-columns:minmax(0,1fr);gap:30px;min-width:0}
.nav-lat{display:none}.nav-mov{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:6px 0;margin:0 -16px;padding-inline:16px}
.nav-mov ol,.nav-lat ol{list-style:none;margin:6px 0 0;padding:0;display:grid;gap:2px}
.nav-mov a,.nav-lat a{display:block;padding:3px 8px;border-radius:5px;color:var(--ink);text-decoration:none;font-size:13.5px}
.nav-mov a:hover,.nav-lat a:hover{background:var(--stripe)}
a.volver{display:inline-block;font-size:13px;text-decoration:none;border:1px solid var(--line);border-radius:6px;padding:3px 10px;color:var(--accent);background:var(--surface);margin-bottom:10px}
@media (min-width:1000px){.pagina:not(.sola){grid-template-columns:210px minmax(0,1fr);gap:32px}.nav-mov{display:none}
.nav-lat{display:block;position:sticky;top:16px;align-self:start;max-height:calc(100vh - 32px);overflow:auto;font-size:13px}
.nav-lat .rotulo{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:14px 8px 2px}}
h1{font-size:clamp(26px,4.2vw,38px);margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:20px;margin:0 0 6px;padding-top:10px;border-top:2px solid var(--line)}h3{font-size:14.5px;margin:18px 0 2px}
p{margin:0}.lead,.sub,.vacio{color:var(--muted)}.sub{font-size:12.5px;margin-top:6px}
.tagline{font-size:17px;margin:10px 0 8px;max-width:70ch}
.chips{display:flex;flex-wrap:wrap;gap:6px}.chip{font-size:12.5px;border:1px solid var(--line);background:var(--surface);border-radius:99px;padding:2px 11px}
.chip-si{color:var(--ok);background:var(--ok-bg);border-color:transparent}.chip-no{color:var(--warn);background:var(--warn-bg);border-color:transparent}
.nota-sim{font-size:12px;color:var(--muted);margin-top:10px;border-left:3px solid var(--base);padding-left:8px}
.num{font-variant-numeric:tabular-nums}.pos{color:var(--ok)}.neg{color:var(--bad)}
.esencial{margin:8px 0 0;padding:14px 16px 14px 32px;background:var(--surface);border:1px solid var(--line);border-radius:10px;display:grid;gap:8px;font-size:15.5px}
.inds{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-top:8px}
.ind{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px 14px;display:grid;gap:2px;align-content:start}
.ind .et{font-size:11.5px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.ind b{font-size:24px;line-height:1.2;overflow-wrap:anywhere;font-weight:650}.ind b.pos{color:var(--ok)}.ind b.neg{color:var(--bad)}
.ind .sub{margin:0;font-size:12px}
.aviso{font-weight:600;padding:6px 10px;border-radius:6px;margin-top:8px}.aviso.si{color:var(--ok);background:var(--ok-bg)}
.aviso.no{color:var(--bad);background:var(--bad-bg)}.nota-unidad{color:var(--ink);background:var(--warn-bg);font-weight:400}
.scroll{overflow-x:auto;margin-top:6px;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;font-size:13.5px}
td.t.neg{color:inherit}th,td{padding:5px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--muted);font-weight:600;font-size:12.5px}th.t,td.t{text-align:left}th.n,td{text-align:right;font-variant-numeric:tabular-nums}
td.t{white-space:normal;min-width:12ch}
tbody tr:nth-child(even){background:var(--stripe)}
tr.subt td{border-top:1.5px solid var(--ink);font-weight:700}tr.tot td{border-top:1.5px solid var(--ink);border-bottom:3px double var(--ink);font-weight:700}
tr.razon td{color:var(--muted);font-size:12.5px}tr.razon td:first-child{padding-left:22px}
small.delta{display:block;font-size:11px;font-weight:600}.dok{color:var(--ok)}.dbad{color:var(--bad)}.d0{color:var(--muted)}
table.mapa td.mc{text-align:center;min-width:56px;border:1px solid var(--bg)}table.mapa td.vac{background:transparent}table.mapa tbody tr:nth-child(even){background:transparent}
.escala{display:flex;align-items:center;gap:8px;margin-top:8px;font-size:12px}.escala i{display:inline-block;width:160px;height:10px;border:1px solid var(--line);border-radius:3px}
.grafico svg{width:100%;height:auto;background:var(--surface);border:1px solid var(--line);border-radius:10px;margin-top:6px}
.rej{stroke:var(--line)}.base{stroke:var(--base);stroke-width:1.5}.eje{fill:var(--muted);font-size:11px}text.neg{fill:var(--bad)}
.leyenda{list-style:none;display:flex;flex-wrap:wrap;gap:6px 18px;padding:0;margin:8px 0;font-size:12.5px}
pre.doc{white-space:pre-wrap;background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:12px;font:13px/1.5 Consolas,monospace;overflow-wrap:anywhere;margin-top:8px}
details{margin-top:8px}summary{cursor:pointer;color:var(--accent)}
.varianzas{list-style:none;padding:0;margin:12px 0 0;display:grid;gap:8px}
.varianzas li{border-left:4px solid var(--base);background:var(--surface);padding:8px 12px;border-radius:0 8px 8px 0}
.varianzas li.fav{border-color:var(--ok)}.varianzas li.desfav{border-color:var(--bad)}
.etq{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;margin-right:6px}.fav .etq{color:var(--ok)}.desfav .etq{color:var(--bad)}
.cuadra{border:1px solid var(--line);border-radius:10px;padding:6px 12px 10px;background:var(--surface)}.cuadra.mal{border-color:var(--bad)}
.glosario dt{font-weight:700;margin-top:8px}.glosario dd{margin:0;color:var(--muted)}
footer{border-top:1px solid var(--line);padding-top:14px;font-weight:600;font-size:13.5px}
a{color:var(--accent)}
.tarjetas-est{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;margin-top:12px}
.tarjeta-est{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px;display:grid;gap:4px}
.tarjeta-est a.nom{font-size:19px;font-weight:700;text-decoration:none}
@media print{body{background:#fff;color:#000;padding:0;font-size:11.5pt}.nav-lat,.nav-mov,a.volver{display:none!important}
.pagina{display:block}main{gap:18px}section{break-inside:auto}h2,h3{break-after:avoid}
.grafico,.ind,table,.cuadra,.varianzas li,.esencial{break-inside:avoid}.scroll{overflow:visible}
section{page-break-before:auto}#estado,#curva,#firmeza{break-before:page}
tbody tr:nth-child(even){background:#f4f4f4}.grafico svg,.ind,.esencial{background:#fff}details>summary{display:none}
details>*:not(summary){display:block}}
"""


def resumen_linea(d) -> str:
    return (f"{d['nombre']} · {d['tf']} · {d['seccion'] or 'sin sección'} · n {d['n']} · "
            f"E {pct(d['res']['expectativa'], 3)} · acierto {pct(d['res']['aciertos'], 0, False)}")


def datos_indice(d) -> dict:
    est, inc = d["estado"], d["incert"]
    anios = [a for a in est["anios"] if est["por"][a]["n"]]
    mej = max(anios, key=lambda a: est["por"][a]["neto"])
    pe = min(anios, key=lambda a: est["por"][a]["neto"])
    out = {"nombre": d["nombre"], "tf": d["tf"], "seccion": d["seccion"] or "sin sección", "n": d["n"],
            "E": inc["E"], "lo": inc["lo_dia"], "hi": inc["hi_dia"], "cruza": inc["cruza"], "pf": d["res"]["pf"] if math.isfinite(d["res"]["pf"]) else None,
            "acierto": d["res"]["aciertos"], "mejor": [mej, est["por"][mej]["neto"]], "peor": [pe, est["por"][pe]["neto"]],
            "dd": float(d["dd"].max()), "puede": puede_txt(d["hoy"]), "neto": est["total"]["neto"],
            "papel": papel_txt(d)[0], "cuad": all(c[1] for c in d["cuadratura"]), "mes": descriptiva.meses(d)}
    if d["ext"]:                                       # las correlaciones entre estrategias siguen siendo solo de entrenamiento
        out["ext"] = True
        out["mes"] = {k: v for k, v in out["mes"].items() if k < "2024-01"}
    return out


def html(d) -> str:
    cuerpo = []
    for f in (b_esencial, b_tramos, b_que_hace, b_resumen, b_estado, b_varianza, b_indicadores, b_curva, b_mapa, b_firmeza, b_grupos,
              b_regimen, b_espera, b_hist, b_descriptiva, b_anatomia, b_cuadratura, b_ops):
        try:
            cuerpo.append(f(d))
        except Exception as ex:                                   # una sección rota no tumba el informe
            cuerpo.append(f'<section><p class="vacio">Sección no disponible ({e(type(ex).__name__)}: {e(str(ex)[:120])}).</p></section>')
    cuerpo.append(b_glosario())
    cuerpo = [c for c in cuerpo if c]
    cuerpo_h = "".join(cuerpo)
    ids = re.findall(r'<section id="([^"]+)"><h2>(.*?)</h2>', cuerpo_h)
    li = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t in ids)
    nav_lat = (f'<nav class="nav-lat" aria-label="Índice de secciones"><a class="volver" href="index.html">← Índice de informes</a>'
               f'<div class="rotulo">Secciones</div><ol>{li}</ol></nav>')
    nav_mov = (f'<nav class="nav-mov" aria-label="Índice de secciones"><details><summary>Secciones</summary><ol>'
               f'<li><a href="index.html">← Índice de informes</a></li>{li}</ol></details></nav>')
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    ji = e(json.dumps(datos_indice(d), ensure_ascii=False))
    return ('<!DOCTYPE html>\n<html lang="es"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<meta name="resumen" content="{e(resumen_linea(d))}"><meta name="indice" content="{ji}">'
            f'<title>Informe {e(d["nombre"])}</title><style>{CSS}</style></head><body><div class="pagina">{nav_lat}<div>{nav_mov}'
            f'<main>{b_cabecera(d)}' + cuerpo_h
            + f'<footer>Papel, sin dinero. Nada de esto es una orden ni una recomendación. Generado el {gen}. '
              f'<a href="index.html">Índice de informes</a></footer></main></div></div></body></html>\n')


# ------------------------------------------------------------------ índice y main
def indice(carpeta: Path) -> str:
    regs = []
    for p in sorted(carpeta.glob("*.html")):
        if p.name in ("index.html", "todo.html"):
            continue
        m = re.search(r'<meta name="indice" content="([^"]*)"', p.read_text(encoding="utf-8", errors="replace"))
        if m:
            try:
                r = json.loads(_h.unescape(m.group(1)))
                r["archivo"] = p.name
                regs.append(r)
            except Exception:
                pass
    filas, cls = [], []
    for r in regs:
        filas.append([f'<a href="{e(r["archivo"])}">{e(r["nombre"])}</a>', entero(r["n"]),
                      f'{pct(r["E"], 3)}<small class="delta d0">{pct(r["lo"], 2)} a {pct(r["hi"], 2)}{" · cruza cero" if r["cruza"] else ""}</small>',
                      num(r["pf"], 2) if r["pf"] is not None else "—", pct(r["acierto"], 1, False),
                      f'{r["mejor"][0]}: {pts(r["mejor"][1], 0, True)}', f'{r["peor"][0]}: {pts(r["peor"][1], 0, True)}',
                      pts(-r["dd"], 0), e(r["puede"])])
        cls.append(None)
    for f in filas:                                             # signo negativo coloreado también en celdas compuestas
        pass
    tb = tabla(["Estrategia", "Operaciones", "Neto por operación (IC 95 % por día)", "Factor de beneficio", "Acierto", "Mejor año (puntos)",
                "Peor año (puntos)", "Caída máx. (puntos)", "¿Puede abrir hoy?"], filas, cls, izq=[0, 8]) if filas else "<p>Ninguno todavía.</p>"
    corr = descriptiva.correlaciones(regs, sys.modules[__name__])
    cards = "".join(
        f'<div class="tarjeta-est"><a class="nom" href="{e(r["archivo"])}">{e(r["nombre"])}</a>'
        f'<span class="sub">{e(r["tf"])} · {e(r["seccion"])} · {e(r["papel"])}</span>'
        f'<b class="num {"pos" if r["neto"] > 0 else "neg"}" style="font-size:22px">{pts(r["neto"], 0, True)} puntos</b>'
        f'<span class="sub">{entero(r["n"])} operaciones · {pct(r["E"], 3)} por operación · puede abrir hoy: {e(r["puede"])}</span></div>'
        for r in regs)
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    nota_ext = ('<p class="nota-sim">Las estrategias en papel con la reserva abierta (29-nov-2026) muestran la historia completa '
                'simulada hasta su entrada al papel, con el papel real aparte; las correlaciones de abajo usan solo el '
                'entrenamiento.</p>') if any(r.get("ext") for r in regs) else ""
    return ('<!DOCTYPE html>\n<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>Informes de estrategias</title><style>{CSS}</style></head><body><div class="pagina sola"><main>'
            f'<header><h1>Informes de estrategias</h1><p class="nota-sim">{e(AVISO)}</p>{nota_ext}</header>'
            f'<section id="comparativa"><h2>Comparación</h2><p class="lead">Una fila por estrategia. Las sumas están en puntos de '
            f'nocional (no es la rentabilidad de una cuenta); el intervalo agrupa las operaciones por día de entrada.</p>{tb}</section>{corr}'
            f'<section id="tarjetas"><h2>Informes</h2><div class="tarjetas-est">{cards}</div></section>'
            f'<footer>Papel, sin dinero. Nada de esto es una orden ni una recomendación. Generado el {gen}.</footer></main></div></body></html>\n')

TODO = "todo.html"


def _cuerpo(texto: str) -> str:
    m = re.search(r"<body>(.*)</body>", texto, flags=re.S)
    return m.group(1) if m else ""


def _prefijar(cuerpo: str, pref: str) -> str:
    """Antepone `pref-` a cada id del cuerpo y a lo que lo referencia, para juntar varios informes en un archivo."""
    ids = set(re.findall(r'\bid="([^"]+)"', cuerpo))
    cuerpo = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{pref}-{m.group(1)}"', cuerpo)
    cuerpo = re.sub(r'href="#([^"]+)"', lambda m: f'href="#{pref}-{m.group(1)}"' if m.group(1) in ids else m.group(0), cuerpo)
    cuerpo = re.sub(r'url\(#([^)]+)\)', lambda m: f'url(#{pref}-{m.group(1)})' if m.group(1) in ids else m.group(0), cuerpo)
    return re.sub(r'\b(aria-labelledby|aria-describedby|for)="([^"]+)"',
                  lambda m: f'{m.group(1)}="{pref}-{m.group(2)}"' if m.group(2) in ids else m.group(0), cuerpo)


def _a_pestana(cuerpo: str, archivo: str, clave: str) -> str:
    """Cambia los enlaces a `archivo` por etiquetas que activan la pestaña `clave` (sin JS ni navegación)."""
    def rep(m):
        cls = re.search(r'class="([^"]*)"', m.group(1) + m.group(2))
        c = ("enlace " + cls.group(1)) if cls else "enlace"
        return f'<label class="{c}" for="tab-{clave}">{m.group(3)}</label>'
    return re.sub(r'<a\b([^>]*)\bhref="' + re.escape(archivo) + r'"([^>]*)>(.*?)</a>', rep, cuerpo, flags=re.S)


MAX_PUNTOS = 240                                      # todo.html: puntos por curva (tope de tamaño)


def _aligerar_svg(svg: str) -> str:
    """Para todo.html (tope de tamaño): sin globos del cursor ni los círculos invisibles que los activan, sin las franjas de
    régimen en los gráficos de mes y de caída, y los puntos de
    las curvas redondeados al píxel y sin repetidos."""
    svg = re.sub(r'<title>.*?</title>', '', svg, flags=re.S)
    if 'aria-label="Suma acumulada' not in svg[:200]:           # las franjas del régimen quedan solo en la curva de arriba
        svg = re.sub(r'<rect [^>]*opacity="0\.12"[^>]*></rect>', '', svg)
    svg = re.sub(r'<circle [^>]*fill-opacity="0"[^>]*/>', '', svg)
    svg = re.sub(r'<circle ([^>]*?)></circle>', lambda m: "" if 'fill-opacity="0"' in m.group(1) else m.group(0), svg)

    def pares(txt, sep):
        out, ant = [], None
        for t in txt.split(sep):
            xy = re.match(r"^([ML]?)(-?[\d.]+),(-?[\d.]+)$", t)
            if not xy:
                out.append(t)
                continue
            k = (xy.group(1), round(float(xy.group(2))), round(float(xy.group(3))))
            if k != ant:
                out.append(f"{k[0]}{k[1]},{k[2]}")
            ant = k
        if len(out) > MAX_PUNTOS:                               # 30-nov: curva con a lo más ~MAX_PUNTOS puntos,
            b = -(-len(out) // (MAX_PUNTOS // 2))               # conservando el mínimo y el máximo de cada tramo
            red = [out[0]]
            for i in range(1, len(out), b):
                g = [(j, t) for j, t in enumerate(out[i:i + b], i) if re.match(r"^L?-?[\d.]+,-?[\d.]+$", t)]
                if len(g) < len(out[i:i + b]):                  # un «M» (otro trazo) u otra cosa: el tramo queda entero
                    red += out[i:i + b]
                    continue
                y = lambda jt: float(jt[1].split(",")[1])
                for j, t in sorted({min(g, key=y), max(g, key=y)}):
                    red.append(t)
            if red[-1] != out[-1]:
                red.append(out[-1])
            out = red
        return sep.join(out)
    svg = re.sub(r'points="([^"]*)"', lambda m: f'points="{pares(m.group(1), " ")}"', svg)
    return re.sub(r' d="(M[^"]*)"', lambda m: f' d="{pares(m.group(1), " ")}"', svg)


TODO_OMITE = {"varianza": "Análisis de varianza año contra año", "espera": "Cuánto se espera entre operaciones",
              "cuadratura": "Cuadratura (control de calidad)", "indicadores": "Indicadores clave con variación",
              "anatomia": "Anatomía guardada por el laboratorio",
              "mapa": "Mapa año × mes (los mismos meses están en la gráfica de puntos por mes de la curva)"}


def todo_en_uno(carpeta: Path) -> str:
    """Un solo archivo con el índice y todos los informes en pestañas: sirve donde los enlaces entre archivos se bloquean."""
    arch = [p for p in sorted(carpeta.glob("*.html")) if p.name not in ("index.html", TODO)]
    claves = {p.name: p.stem for p in arch}
    ind = _cuerpo((carpeta / "index.html").read_text(encoding="utf-8"))
    for a, k in claves.items():
        ind = _a_pestana(ind, a, k)
    hay_ext = any('id="tramos"' in p.read_text(encoding="utf-8") for p in arch)
    glos = b_glosario(hay_ext)                                 # 17-nov: el glosario va una sola vez (tope de tamaño)
    ind = ind.replace("</main>", glos + "</main>", 1)
    paneles = [("indice", "Comparación", _prefijar(ind, "indice"))]
    for p in arch:
        c = _a_pestana(_cuerpo(p.read_text(encoding="utf-8")), "index.html", "indice")
        c = re.sub(r'<section id="glosario">.*?</section>', '<p class="sub">El glosario está en la pestaña «Comparación».</p>',
                   c, count=1, flags=re.S)
        c = c.replace('<li><a href="#glosario">Glosario</a></li>', '')
        c = re.sub(r'(<section id="ops".*?)<details.*?</details>', lambda m: m.group(1) + '<p class="sub">La lista completa '
                   f'de operaciones está en el archivo individual {e(p.name)}; aquí se omite para que este archivo sea liviano.</p>',
                   c, count=1, flags=re.S)
        # 30-nov: con 6 estrategias en papel el archivo pasaba de 620 KB (el panel de la app abre hasta ~450 KB):
        # curvas livianas en todas y seis secciones de detalle solo en el archivo individual
        for sec in TODO_OMITE:
            c = re.sub(rf'<section id="{sec}".*?</section>', f'<p class="sub">«{TODO_OMITE[sec]}» está en el archivo '
                       f'individual {e(p.name)}; aquí se omite para que este archivo sea liviano.</p>', c, count=1, flags=re.S)
            c = c.replace(f'<li><a href="#{sec}">', f'<li hidden><a href="#{sec}">')
        c = re.sub(r'<svg.*?</svg>', lambda m: _aligerar_svg(m.group(0)), c, flags=re.S)
        c = c.replace('<h2>Curva acumulada y caída</h2>', '<h2>Curva acumulada y caída</h2><p class="sub">En esta vista se omiten '
                          'los globos del cursor y las franjas de régimen de los dos gráficos de abajo; están en el informe individual.</p>', 1)
        paneles.append((p.stem, p.stem, _prefijar(c, p.stem)))
    radios = "".join(f'<input class="tabr" type="radio" name="tab" id="tab-{e(k)}"{" checked" if i == 0 else ""}>'
                     for i, (k, _, _) in enumerate(paneles))
    barra = '<div class="tabs">' + "".join(f'<label for="tab-{e(k)}">{e(t)}</label>' for k, t, _ in paneles) + "</div>"
    reglas = "".join(f'#tab-{k}:checked~#panel-{k}{{display:block}}#tab-{k}:checked~.tabs label[for="tab-{k}"]'
                     '{background:var(--accent);color:var(--bg);border-color:var(--accent)}' for k, _, _ in paneles)
    css = (".tabr{position:absolute;opacity:0;pointer-events:none}.panel{display:none}"
           ".tabs{display:flex;flex-wrap:wrap;gap:8px;max-width:1260px;margin:0 auto 18px;padding-bottom:12px;border-bottom:1px solid var(--line)}"
           ".tabs label{cursor:pointer;border:1px solid var(--line);border-radius:999px;padding:5px 14px;font-size:14px;background:var(--surface)}"
           "label.enlace{cursor:pointer;color:var(--accent);text-decoration:underline}label.enlace.volver,label.enlace.nom{text-decoration:none}"
           "label.volver{display:inline-block;font-size:13px;border:1px solid var(--line);border-radius:6px;padding:3px 10px;background:var(--surface);margin-bottom:10px}"
           "@media print{.tabs{display:none}.panel{display:block}}" + reglas)
    cuerpos = "".join(f'<div class="panel" id="panel-{e(k)}">{c}</div>' for k, _, c in paneles)
    return ('<!DOCTYPE html>\n<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>Informes de estrategias (todo en uno)</title><style>{CSS}{css}</style></head><body>{radios}{barra}{cuerpos}</body></html>\n')


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    salida = Path(criterio.VIVO) / "informes"
    if "--salida" in a:
        i = a.index("--salida")
        salida = Path(a[i + 1])
        del a[i:i + 2]
    abrir, usar_cat = "--abrir" in a, "--catalogo" in a
    nombres = [x for x in a if not x.startswith("--")]
    trabajos = [(n, None) for n in nombres]
    if usar_cat:
        trabajos += [(c["archivo"][:-3] if c.get("archivo") else c["nombre"], c) for c in banco.catalogo()]
    if not trabajos:
        print(__doc__)
        return 2
    salida.mkdir(parents=True, exist_ok=True)
    vistos, falla = set(), False
    for nom, cat in trabajos:
        if nom in vistos:
            continue
        vistos.add(nom)
        d = datos_de(nom, cat)
        fd = d["fidel"]
        dest = salida / f"{d['nombre']}.html"
        dest.write_text(html(d), encoding="utf-8")
        print(f"{d['nombre']}: informe n={fd['n']} E={num(fd['E'] * 100, 3, True)} % p_nulo={num(fd['p_nulo'], 3)} | "
              f"banco n={fd['n_banco']} E={num(fd['E_banco'] * 100, 3, True) if ok(fd['E_banco']) else '—'} % "
              f"p_nulo={num(fd['p_nulo_banco'], 3)} | fidelidad {'OK' if fd['ok'] else 'NO CALZA'} | "
              f"{d['segundos']:.0f} s -> {dest}", flush=True)
        cu = d["cuadratura"]
        if all(c[1] for c in cu):
            print(f"   cuadratura OK ({len(cu)}/{len(cu)})", flush=True)
        else:
            falla = True
            print(f"   CUADRATURA FALLA ({sum(1 for c in cu if c[1])}/{len(cu)}): "
                  + "; ".join(f"{c[0]} (dif {c[2]})" for c in cu if not c[1]), flush=True)
        for av in d["avisos"]:
            print(f"   AVISO: {av}", flush=True)
    (salida / "index.html").write_text(indice(salida), encoding="utf-8")
    print(f"índice: {salida / 'index.html'}")
    (salida / TODO).write_text(todo_en_uno(salida), encoding="utf-8")
    print(f"todo en uno: {salida / TODO}")
    if abrir:
        os.startfile(str(salida / TODO))
    return 1 if falla else 0


if __name__ == "__main__":
    sys.exit(main())
