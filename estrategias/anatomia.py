"""Anatomía de las casi-ganadoras y registro de aprendizaje del laboratorio (pedido del operador, 4-nov).

Una hipótesis que "sale un poco de la media" (le gana al azar en ENTRENAMIENTO aunque no pase el banco,
como F008) se desarma en sus partes y se guarda qué hizo bien y en qué se equivoca. Es para el
OPERADOR: no entra al contexto de la fábrica (decisión del operador, 4-nov: proponer mirando cubos del
entrenamiento la sesga hacia él). Tres miradas, todas sobre la variante principal, las 8 monedas y SOLO el
tramo de entrenamiento (2020-01 → 2023-12; el walk-forward sigue siendo una prueba que la fábrica no ve):

1. **Partes** (ablación): la misma hipótesis con una pieza cambiada, re-simulada.
   - `entrada sola`: mismas entradas, sin stop/objetivo/trailing, cierre por tiempo a la duración
     mediana de la completa. Si le gana al azar, la ventaja está en CUÁNDO entra; si no, en cómo sale.
   - `sin trailing`, `sin objetivo`, `sin vigencia`: cada salida que use, apagada de a una.
   - `invertida`: dirección contraria con los niveles espejados. Si gana, el mecanismo está al revés.
   - `solo largos` / `solo cortos`: las operaciones de la completa por lado.
2. **Constantes**: cada constante numérica del módulo (K_SL, MAX_BARRAS…) ×0,5 y ×1,5, de a una. Las
   `variantes` de la FICHA ya las mira el banco (C5); esto muestra qué número es frágil.
3. **Dónde acierta y dónde se equivoca**: cada operación etiquetada con lo que se sabía al entrar
   (tendencia de la moneda a 30 y 3 días a favor o en contra, volatilidad relativa, sesión, fin de
   semana, si paga o cobra funding, si el `oi` venía subiendo, régimen de BTC, moneda, lado) y su
   exceso sobre entradas al azar de igual moneda, dirección y duración. "Claro" = n ≥ 30 y el exceso
   a más de 2 errores típicos de cero; el resto es ruido aunque el número se vea grande.

Se guarda en `vivo/anatomia.jsonl` (una fila por hipótesis y versión del archivo; manda la última).
JSONL y no SQLite a propósito: es lo que usa todo `vivo/`, y una base SQLite sobre Drive ya se
corrompió una vez (`market_data.db`, incidente del 30-sep).

**Registro de aprendizaje** (`aprendizaje()`): por cada corrida de la fábrica, cuántas hipótesis
juzgó, cuántas le ganaron al azar en entrenamiento, cuántos criterios cumplieron y cuántas pasaron el
walk-forward. Dice si la fábrica mejora con el tiempo. Lleva el walk-forward: es para el operador y
NO entra al contexto de la fábrica.

Ojo: desarmar mirando el entrenamiento y después recortar los cubos que pierden es sobreajuste de
manual (F004 lo mostró). La anatomía orienta qué MECANISMO está trabajando; no es una lista de filtros.

    python -X utf8 -B -m estrategias.anatomia                 # disecar las candidatas pendientes
    python -X utf8 -B -m estrategias.anatomia ver [F008_x]    # lo guardado
    python -X utf8 -B -m estrategias.anatomia aprendizaje     # la curva de la fábrica
"""
from __future__ import annotations

import io
import math
import statistics
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from . import banco, criterio, datos, metricas
from .f1 import WF
from .motor import simular

VERSION = 1
P_CANDIDATA = 0.10          # p_nulo de entrenamiento: "sale de la media" sin haber pasado
MIN_CUBO = 30               # operaciones mínimas para que un cubo diga algo
Z_CONTRASTE = 2.5           # errores típicos para decir que un grupo gana más/menos que el resto
CONSTANTES_MAX = 8
BARRAS_DIA = {"1h": 24, "4h": 6, "1d": 1}
REPETICIONES = 500          # las del nulo del banco


# --------------------------------------------------------------------------- qué se diseca

def _exceso_entrenamiento(r: dict) -> float | None:
    mon = [m for m in r.get("por_moneda", []) if m["tramo"] == "entrenamiento" and "exceso" in m]
    n = sum(m["n"] for m in mon)
    return sum(m["n"] * m["exceso"] for m in mon) / n if n else None


def candidatas() -> list[dict]:
    """Juzgadas que le ganaron al azar en entrenamiento (p ≤ P_CANDIDATA, exceso > 0, muestra C1) y
    cuyo archivo sigue siendo el que se juzgó."""
    out = []
    for r in banco.evaluadas().values():
        e = r.get("tramos", {}).get("entrenamiento", {})
        exc = _exceso_entrenamiento(r)
        ruta = banco.HIPOTESIS / r.get("archivo", f"{r['nombre']}.py")
        if (exc is not None and exc > 0 and e.get("p_nulo", 1.0) <= P_CANDIDATA
                and e.get("resumen", {}).get("n", 0) >= banco.N_MIN.get(r.get("tf"), 10 ** 9)
                and ruta.is_file() and banco.sha256(ruta) == r.get("sha256")):
            out.append(r)
    return sorted(out, key=lambda r: r["t_ms"])


def guardadas() -> dict[str, dict]:
    return {a["nombre"]: a for a in criterio.leer("anatomia")}


def _al_dia(a: dict | None, r: dict) -> bool:
    return bool(a) and a.get("sha256") == r.get("sha256") and a.get("version") == VERSION


# --------------------------------------------------------------------------- datos de entrenamiento

def _monedas(tf: str, reg: str | None):
    """Por moneda: el tramo de entrenamiento (nada del walk-forward), su funding y el filtro de régimen."""
    d1 = banco._cargar("1d", "BTCUSDT")
    d1 = d1[pd.to_datetime(d1["t"], unit="ms", utc=True) < WF].reset_index(drop=True)
    hasta = int(WF.timestamp() * 1000)
    for sym in banco.MONEDAS:
        df = banco._cargar(tf, sym)
        base = df[pd.to_datetime(df["t"], unit="ms", utc=True) < WF].reset_index(drop=True)
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < hasta].reset_index(drop=True)
        ok = banco.en_regimen(base["t"], d1, reg)
        yield sym, base, fund, ok, d1


def _senales(mod, base, p, ok, reg, lado=0):
    sen = mod.senales(base, **p)
    sen = [s for s in sen if s.i + 1 < len(base) and ok[s.i + 1]] if reg else sen
    return [s for s in sen if s.dir == lado] if lado else sen      # sección (5-nov): igual que el banco


def _correr(base, fund, sen, ok, reg, rng) -> pd.DataFrame:
    """Operaciones simuladas con su exceso sobre el nulo del banco, operación por operación."""
    ops = simular(base, sen, fund, desliz=banco.DESLIZ)
    if ops.empty:
        return ops
    nl = banco._nulo(base, ops, 0, rng, ok if reg else None)        # REPETICIONES × n
    ops["nulo"] = nl.mean(axis=0)
    ops["exceso"] = ops["neto"] - ops["nulo"]
    return ops


def _medir(ops: pd.DataFrame) -> dict:
    if ops.empty:
        return {"n": 0}
    x, e = ops["neto"].to_numpy(float), ops["exceso"].to_numpy(float)
    se = float(e.std(ddof=1) / np.sqrt(len(e))) if len(e) > 1 else float("nan")
    return {"n": int(len(x)), "expectativa": float(x.mean()), "aciertos": float((x > 0).mean()),
            "exceso": float(e.mean()), "error_tipico": se,
            "claro": bool(len(e) >= MIN_CUBO and se == se and abs(e.mean()) > 2 * se)}


def rachas(ops: pd.DataFrame) -> dict:
    """Rachas ganadoras y perdedoras (pedido del operador 5-nov), en el orden en que se CONOCE cada resultado
    (hora de salida, las 8 monedas juntas). La esperada es la racha perdedora más larga que daría el azar con
    la misma tasa de aciertos y el mismo n: ln(n) / ln(1/q). Una racha real muy por encima es una alarma."""
    if ops.empty:
        return {}
    g = (ops.sort_values("t_salida")["neto"].to_numpy(float) > 0).astype(int)
    largos: dict[int, list[int]] = {0: [], 1: []}
    cur, k = g[0], 1
    for v in g[1:]:
        if v == cur:
            k += 1
        else:
            largos[cur].append(k)
            cur, k = v, 1
    largos[cur].append(k)
    n, q = len(g), 1 - g.mean()
    esperada = math.log(n) / math.log(1 / q) if 0 < q < 1 and n > 1 else float("nan")
    return {"max_ganadora": max(largos[1] or [0]), "max_perdedora": max(largos[0] or [0]),
            "mediana_ganadora": float(statistics.median(largos[1])) if largos[1] else 0.0,
            "mediana_perdedora": float(statistics.median(largos[0])) if largos[0] else 0.0,
            "perdedora_esperada_azar": round(esperada, 1)}


# --------------------------------------------------------------------------- etiquetas al entrar

def _etiquetas(base: pd.DataFrame, ops: pd.DataFrame, tf: str, d1: pd.DataFrame) -> pd.DataFrame:
    """Lo que se sabía al cierre de la barra de señal (i_senal): nada posterior a la decisión."""
    i = ops["i_senal"].to_numpy(int)
    d = ops["dir"].to_numpy(int)
    c = base["c"].to_numpy(float)
    bpd = BARRAS_DIA[tf]
    et = pd.DataFrame(index=ops.index)

    def tendencia(dias):
        k = dias * bpd
        r = np.full(len(i), np.nan)
        m = i >= k
        r[m] = c[i[m]] / c[i[m] - k] - 1
        return np.where(np.isnan(r), "sin dato", np.where(d * r > 0, "a favor", "en contra"))

    et["tendencia 30 d de la moneda"] = tendencia(30)
    if tf != "1d":
        et["tendencia 3 d de la moneda"] = tendencia(3)
    a = (_atr(base) / base["c"])
    rk = a.rolling(90 * bpd, min_periods=45 * bpd).rank(pct=True).to_numpy(float)[i]
    et["volatilidad (ATR vs 90 d)"] = np.where(np.isnan(rk), "sin dato",
                                               np.where(rk < 1 / 3, "baja", np.where(rk > 2 / 3, "alta", "media")))
    t = pd.to_datetime(ops["t_entrada"], unit="ms", utc=True)
    if tf != "1d":
        h = t.dt.hour.to_numpy()
        et["sesión (hora UTC de entrada)"] = np.where(h < 8, "Asia 0-8", np.where(h < 14, "Europa 8-14",
                                                      np.where(h < 21, "EE.UU. 14-21", "tarde 21-24")))
    et["día"] = np.where(t.dt.dayofweek.to_numpy() >= 5, "fin de semana", "lunes a viernes")
    if "funding" in base:
        f = base["funding"].to_numpy(float)[i] * d
        et["funding al entrar"] = np.where(np.isnan(f), "sin dato",
                                           np.where(f > 0, "paga", np.where(f < 0, "cobra", "cero")))
    if "oi" in base:
        oi = base["oi"].to_numpy(float)
        oi = np.where(oi > 0, oi, np.nan)               # el archivo trae algún 0: es hueco, no dato
        r = np.full(len(i), np.nan)
        m = i >= bpd
        r[m] = oi[i[m]] / oi[i[m] - bpd] - 1
        et["oi en el último día"] = np.where(np.isnan(r), "sin dato", np.where(r > 0, "subiendo", "bajando"))
    et["régimen BTC 90 d"] = metricas.tramo_90d(ops["t_entrada"], d1).to_numpy()
    et["lado"] = np.where(d > 0, "largo", "corto")
    return et


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["c"].shift(1)
    tr = pd.concat([df["h"] - df["l"], (df["h"] - pc).abs(), (df["l"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def _cubos(todas: pd.DataFrame) -> dict[str, list[dict]]:
    """Cada grupo contra EL RESTO de las operaciones de la misma hipótesis: si la hipótesis gana en
    promedio, casi todo grupo grande da exceso > 0; lo que enseña es dónde gana más o menos que en
    el resto. `contraste_claro`: |diferencia| > Z_CONTRASTE errores típicos (con ~25 grupos, a 2 errores
    típicos saldría ~1 "claro" por azar; a 2,5, ~0,3)."""
    out = {}
    for col in [c for c in todas.columns if c.startswith("@")]:
        filas = []
        for v, g in todas.groupby(col):
            if v == "sin dato" and len(g) < MIN_CUBO:
                continue
            f = {"valor": str(v), **_medir(g)}
            resto = todas.loc[todas[col] != v, "exceso"].to_numpy(float)
            if len(resto) >= MIN_CUBO and f["n"] > 1:
                dif = f["exceso"] - resto.mean()
                se = float(np.hypot(f["error_tipico"], resto.std(ddof=1) / np.sqrt(len(resto))))
                f.update(diferencia=float(dif),
                         contraste_claro=bool(f["n"] >= MIN_CUBO and se > 0 and abs(dif) > Z_CONTRASTE * se))
            filas.append(f)
        out[col[1:]] = sorted(filas, key=lambda f: -f["n"])
    return out


# --------------------------------------------------------------------------- disección

def _variaciones(sen, c_por_i, mediana: int) -> dict[str, list]:
    v = {}
    lejos = lambda s: c_por_i[s.i] * (0.05 if s.dir > 0 else 20.0)
    v["entrada sola (cierre por tiempo)"] = [replace(s, sl=lejos(s), tp=None, trail=None, max_barras=mediana)
                                             for s in sen]
    if any(s.trail is not None for s in sen):
        v["sin trailing"] = [replace(s, trail=None) for s in sen]
    if any(s.tp is not None for s in sen):
        v["sin objetivo"] = [replace(s, tp=None) for s in sen]
    if any(s.max_barras is not None for s in sen):
        v["sin vigencia"] = [replace(s, max_barras=None) for s in sen]
    v["invertida"] = [replace(s, dir=-s.dir, sl=2 * c_por_i[s.i] - s.sl,
                              tp=None if s.tp is None else 2 * c_por_i[s.i] - s.tp) for s in sen]
    return v


def _constantes(mod) -> list[tuple[str, float]]:
    return [(k, v) for k, v in vars(mod).items()
            if k.isupper() and not k.startswith("_") and type(v) in (int, float) and v != 0][:CONSTANTES_MAX]


def disecar(r: dict) -> dict:
    t0 = time.time()
    ruta = banco.HIPOTESIS / r.get("archivo", f"{r['nombre']}.py")
    mod = banco.cargar_modulo(ruta)
    f = banco._ficha(mod, ruta)
    tf, reg, p = f["tf"], f.get("regimen"), f["variantes"][0]
    rng = np.random.default_rng(17)
    monedas = list(_monedas(tf, reg))
    d1 = monedas[0][4]

    completas, sens = [], {}
    for sym, base, fund, ok, _ in monedas:
        sen = _senales(mod, base, p, ok, reg, banco.lado_de(f))
        sens[sym] = sen
        ops = _correr(base, fund, sen, ok, reg, rng)
        if len(ops):
            et = _etiquetas(base, ops, tf, d1).add_prefix("@")
            completas.append(pd.concat([ops, et], axis=1).assign(**{"@moneda": sym[:-4]}))
    todas = pd.concat(completas, ignore_index=True) if completas else pd.DataFrame()
    if todas.empty:
        return {"nombre": r["nombre"], "sha256": r["sha256"], "version": VERSION, "t_ms": criterio._ahora_ms(),
                "tf": tf, "n": 0}
    base_m = _medir(todas)
    mediana = max(1, int(statistics.median((todas["i_salida"] - todas["i_entrada"] + 1).tolist())))

    partes = [{"parte": "completa", **base_m}]
    acum: dict[str, list] = {}
    for sym, base, fund, ok, _ in monedas:
        c = base["c"].to_numpy(float)
        for nombre, sen in _variaciones(sens[sym], c, mediana).items():
            acum.setdefault(nombre, []).append(_correr(base, fund, sen, ok, reg, rng))
    for nombre, lst in acum.items():
        x = [o for o in lst if len(o)]
        partes.append({"parte": nombre, **_medir(pd.concat(x, ignore_index=True) if x else pd.DataFrame())})
    for nm, d in (("solo largos", 1), ("solo cortos", -1)):
        g = todas[todas["dir"] == d]
        if len(g) and len(g) < len(todas):
            partes.append({"parte": nm, **_medir(g)})
    for x in partes:
        if x.get("n"):
            x["delta_exceso"] = x["exceso"] - base_m["exceso"]

    consts = []
    for k, v in _constantes(mod):
        fila = {"nombre": k, "valor": v}
        for factor in (0.5, 1.5):
            nuevo = max(1, round(v * factor)) if isinstance(v, int) else v * factor
            setattr(mod, k, nuevo)
            try:
                x = [_correr(base, fund, _senales(mod, base, p, ok, reg), ok, reg, rng)
                     for _, base, fund, ok, _ in monedas]
                x = [o for o in x if len(o)]
                m = _medir(pd.concat(x, ignore_index=True) if x else pd.DataFrame())
            except Exception as e:                       # una constante que rompe la regla también enseña
                m = {"n": 0, "error": f"{type(e).__name__}: {str(e)[:120]}"}
            finally:
                setattr(mod, k, v)
            fila[f"x{factor:g}"] = {"valor": nuevo, **m}
        consts.append(fila)

    return {"nombre": r["nombre"], "sha256": r["sha256"], "version": VERSION, "t_ms": criterio._ahora_ms(),
            "tf": tf, "regimen": reg, "variante": p, "n": base_m["n"], "exceso": base_m["exceso"],
            "duracion_mediana_barras": mediana, "rachas": rachas(todas), "partes": partes, "constantes": consts,
            "cubos": _cubos(todas), "segundos": round(time.time() - t0, 1)}


def pendientes(tope: int = 2) -> list[dict]:
    """Diseca hasta `tope` candidatas sin anatomía al día (la fábrica la llama después del banco)."""
    hechas, nuevas = guardadas(), []
    for r in candidatas():
        if len(nuevas) >= tope:
            break
        if _al_dia(hechas.get(r["nombre"]), r):
            continue
        a = disecar(r)
        criterio.agregar("anatomia", a)
        nuevas.append(a)
    return nuevas


# --------------------------------------------------------------------------- texto

def _p(v) -> str:
    return f"{v:+.2%}" if isinstance(v, (int, float)) and v == v else "—"


def texto(a: dict, cubos_max: int = 4) -> str:
    if not a.get("n"):
        return f"- {a['nombre']}: sin operaciones en entrenamiento"
    lin = [f"- {a['nombre']} ({a['tf']}{', especialista ' + a['regimen'] if a.get('regimen') else ''}): "
           f"n={a['n']}, exceso sobre el azar {_p(a['exceso'])} por operación, dura ~{a['duracion_mediana_barras']} "
           f"barras"]
    if a.get("rachas"):
        r = a["rachas"]
        lin.append(f"  rachas: ganadora máx {r['max_ganadora']} (mediana {r['mediana_ganadora']:g}) · perdedora máx "
                   f"{r['max_perdedora']} (mediana {r['mediana_perdedora']:g}; el azar con estos aciertos daría "
                   f"~{r['perdedora_esperada_azar']:g})")
    partes = [x for x in a["partes"] if x["parte"] != "completa" and x.get("n")]
    lin.append("  partes: " + " · ".join(
        f"{x['parte']} exceso {_p(x['exceso'])} (n={x['n']}, Δ {_p(x['delta_exceso'])}{', claro' if x['claro'] else ''})"
        for x in partes))
    cs = []
    for c in a["constantes"]:
        m, M = c.get("x0.5", {}), c.get("x1.5", {})
        cs.append(f"{c['nombre']}={c['valor']:g}: ×0,5 {_p(m.get('exceso'))} · ×1,5 {_p(M.get('exceso'))}")
    if cs:
        lin.append("  constantes (exceso): " + "; ".join(cs))
    bien, mal = [], []
    for col, filas in a["cubos"].items():
        for f in filas:
            # "sin dato" no es una condición de mercado: es el período antes de que exista el dato
            if f.get("contraste_claro") and f["valor"] != "sin dato":
                (bien if f["diferencia"] > 0 else mal).append((abs(f["diferencia"]), (
                    f"{col} = {f['valor']} (n={f['n']}, exceso {_p(f['exceso'])}, {_p(f['diferencia'])} respecto del resto, "
                    f"aciertos {f['aciertos']:.0%})")))
    for nm, xs in (("gana más que en el resto", bien), ("gana menos o pierde", mal)):
        xs.sort(reverse=True)
        lin.append(f"  {nm}: " + ("; ".join(t for _, t in xs[:cubos_max]) if xs else "ningún grupo claro"))
    return "\n".join(lin)


# --------------------------------------------------------------------------- aprendizaje

def aprendizaje() -> list[dict]:
    """Una fila por corrida de la fábrica que juzgó algo. Incluye el walk-forward: solo para el operador."""
    ev = banco.evaluadas()
    filas = []
    for run in (x for x in criterio.leer("fabrica") if x.get("juzgadas")):
        rs = [ev[n] for n in run["juzgadas"] if n in ev]
        if not rs:
            continue
        exc, cumple, azar = [], [], 0
        for r in rs:
            e = r["tramos"].get("entrenamiento", {})
            x = _exceso_entrenamiento(r)
            exc.append(x if x is not None else float("nan"))
            c = {k2: v for k2, v in e.get("criterios", {}).items() if k2 != "sobrevive" and isinstance(v, bool)}
            cumple.append(sum(c.values()) / len(c) if c else 0.0)
            azar += bool(x is not None and x > 0 and e.get("p_nulo", 1) <= P_CANDIDATA)
        filas.append({"t_ms": run["t_ms"], "juzgadas": len(rs), "nombres": [r["nombre"] for r in rs],
                      "le_ganan_al_azar": azar, "mejor_exceso": max((v for v in exc if v == v), default=None),
                      "criterios_cumplidos": float(np.mean(cumple)),
                      "walkforward_pasan": sum(r["tramos"].get("walkforward", {}).get("criterios", {})
                                               .get("sobrevive") is True for r in rs),
                      "pasan": sum(r["veredicto"] == "PASA" for r in rs)})
    return filas


def texto_aprendizaje(corto: bool = False) -> str:
    f = aprendizaje()
    if not f:
        return "Aprendizaje: todavía ninguna corrida juzgada."
    mitad = len(f) // 2
    tasa = lambda xs: sum(x["le_ganan_al_azar"] for x in xs) / max(1, sum(x["juzgadas"] for x in xs))
    crit = lambda xs: float(np.mean([x["criterios_cumplidos"] for x in xs])) if xs else float("nan")
    tend = (f"primera mitad de las corridas: {tasa(f[:mitad]):.0%} le ganan al azar, {crit(f[:mitad]):.0%} de "
            f"criterios · segunda mitad: {tasa(f[mitad:]):.0%}, {crit(f[mitad:]):.0%}") if mitad else ""
    cab = (f"Aprendizaje de la fábrica: {len(f)} corridas, {sum(x['juzgadas'] for x in f)} juzgadas, "
           f"{sum(x['le_ganan_al_azar'] for x in f)} le ganaron al azar en entrenamiento, "
           f"{sum(x['walkforward_pasan'] for x in f)} pasaron el walk-forward, {sum(x['pasan'] for x in f)} pasan todo.")
    if corto:
        return cab + (f" {tend}." if tend else "")
    lin = [cab, tend, "", "corrida (UTC)     juzgadas  le ganan al azar  mejor exceso  criterios  WF pasa  nombres"]
    for x in f:
        t = pd.to_datetime(x["t_ms"], unit="ms", utc=True).strftime("%Y-%m-%d %H:%M")
        lin.append(f"{t}  {x['juzgadas']:>8}  {x['le_ganan_al_azar']:>16}  {_p(x['mejor_exceso']):>12}  "
                   f"{x['criterios_cumplidos']:>9.0%}  {x['walkforward_pasan']:>7}  {', '.join(x['nombres'])}")
    return "\n".join(l for l in lin if l is not None)


def main() -> int:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    cmd = a[0] if a else "pendientes"
    if cmd == "pendientes":
        nuevas = pendientes(tope=int(a[1]) if len(a) > 1 else 10)
        print("\n\n".join(texto(x) + f"\n  ({x.get('segundos')} s)" for x in nuevas) or "Nada pendiente.")
        return 0
    if cmd == "ver":
        g = guardadas()
        sel = [g[a[1]]] if len(a) > 1 and a[1] in g else list(g.values())
        print("\n\n".join(texto(x, cubos_max=8) for x in sel) or "Nada guardado.")
        return 0
    if cmd == "aprendizaje":
        print(texto_aprendizaje())
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
