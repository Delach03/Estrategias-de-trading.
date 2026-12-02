"""Estudio de condiciones de entrada — 17-nov-2026 (aprobado por el operador: «Sí, prepáralo»).

Pregunta: con todas las operaciones de ENTRENAMIENTO de las hipótesis ya juzgadas, ¿hay condiciones al
momento de entrar (régimen de BTC, funding, interés abierto, volatilidad, movimiento previo, hora…) que se
repitan junto a operaciones que le ganan al azar, sin importar de qué hipótesis vengan?

Reglas que respeta:
- SOLO ENTRENAMIENTO. Cada serie se corta en el inicio del walk-forward (2024-01-01) ANTES de pedir señales:
  el walk-forward ni se calcula. La reserva tampoco (banco._cargar ya la excluye).
- No registra intentos ni toca el banco: no llama a `registro` ni a `banco.juzgar`. Solo lee.
- Usa la variante que juzgó el banco (la primera de la FICHA) y el mismo filtro de régimen y de lado.
- Verifica que el .py sea el mismo que juzgó el banco (sha256); si cambió, la hipótesis se salta.

Exceso de cada operación = su neto (costos y funding incluidos) menos el promedio de 200 entradas al azar
en la MISMA moneda, misma dirección y misma duración, con inicio dentro de ±15 días de la entrada real
(azar local: descuenta lo que el mercado hacía esos días, que es lo que confunde a un estudio así).

Lo que sale de acá es una PISTA para el director, no evidencia: se miran muchas condiciones a la vez sobre
datos que ya se usaron para elegir las hipótesis. Para que una condición valga hay que congelarla por
escrito y probarla como cualquier hipótesis (banco + walk-forward ciego).

Uso (desde codex_v41/):  PYTHONPATH="D:/codex_v41_deps;." python -X utf8 -B -m estrategias.consultas.estudio_condiciones_2026-11-17
o bien:                  python -X utf8 -B estrategias/consultas/estudio_condiciones_2026-11-17.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve()
RAIZ = AQUI.parents[2]                       # codex_v41/
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from estrategias import banco, datos, metricas          # noqa: E402
from estrategias.f1 import WF                            # noqa: E402
from estrategias.motor import simular, DESLIZ           # noqa: E402

BASE = AQUI.with_suffix("")                  # .../estudio_condiciones_2026-11-17
VIVO = banco.HIPOTESIS.parent / "vivo"
WF_MS = int(WF.timestamp() * 1000)
CORTE_AB = int(pd.Timestamp("2022-01-01", tz="UTC").timestamp() * 1000)   # mitad A 2020–21, mitad B 2022–23
BARRAS_DIA = {"1h": 24, "4h": 6, "1d": 1}
K_NULO = 200
VENTANA_DIAS = 15
N_BOOT = 2000
SEMILLA = 20261117


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- datos (solo entrenamiento)
_DF: dict = {}
_FUND: dict = {}


def serie(tf: str, sym: str) -> pd.DataFrame:
    if (tf, sym) not in _DF:
        df = banco._cargar(tf, sym)
        wf_i = int((df["t"].to_numpy(np.int64) < WF_MS).sum())
        df = df.iloc[:wf_i].reset_index(drop=True)
        assert len(df) == 0 or int(df["t"].iloc[-1]) < WF_MS
        _DF[(tf, sym)] = df
    return _DF[(tf, sym)]


def funding(sym: str) -> pd.DataFrame:
    if sym not in _FUND:
        f = datos.cargar_funding(sym)
        _FUND[sym] = f[f["t"] < WF_MS].reset_index(drop=True)
    return _FUND[sym]


# ----------------------------------------------------------------------------- variables al entrar
_VAR: dict = {}


def variables(tf: str, sym: str) -> pd.DataFrame:
    """Por barra, calculado solo con barras cerradas hasta esa barra (la señal se genera al cierre de i)."""
    if (tf, sym) in _VAR:
        return _VAR[(tf, sym)]
    df = serie(tf, sym)
    bpd = BARRAS_DIA[tf]
    c, h, l = df["c"], df["h"], df["l"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    natr = tr.rolling(14).mean() / c
    L = max(1, 3 * bpd)                                       # movimiento de los 3 días previos
    v = pd.DataFrame(index=df.index)
    v["ret3d"] = c / c.shift(L) - 1
    v["ret3d_z"] = v["ret3d"] / (natr * math.sqrt(L))
    v["vol_pct"] = natr.rolling(500, min_periods=200).rank(pct=True)
    w30 = 30 * bpd
    hi, lo = h.rolling(w30, min_periods=w30 // 2).max(), l.rolling(w30, min_periods=w30 // 2).min()
    v["pos30"] = ((c - lo) / (hi - lo)).where(hi > lo)
    v["vol_rel"] = df["vol"] / df["vol"].rolling(50, min_periods=20).mean()
    tb = (df["tbuy"] / df["vol"]).where(df["vol"] > 0)
    v["agresion"] = tb - tb.rolling(200, min_periods=50).mean()
    w90 = 90 * bpd
    v["funding_pct"] = df["funding"].rolling(w90, min_periods=w90 // 3).rank(pct=True).where(df["funding"].notna())
    oi_ch = df["oi"] / df["oi"].shift(bpd) - 1
    v["oi_pct"] = oi_ch.rolling(w90, min_periods=w90 // 3).rank(pct=True).where(oi_ch.notna())
    v["largos_pct"] = df["largos_cuentas"].rolling(w90, min_periods=w90 // 3).rank(pct=True).where(df["largos_cuentas"].notna())
    v["btc_ret3d"] = df["btc_c"] / df["btc_c"].shift(L) - 1
    _VAR[(tf, sym)] = v
    return v


# ----------------------------------------------------------------------------- azar local
def nulo_local(df: pd.DataFrame, ops: pd.DataFrame, fund: pd.DataFrame, permitidas: np.ndarray | None,
               tf: str, rng, ventana: bool = True) -> np.ndarray:
    o, c = df["o"].to_numpy(float), df["c"].to_numpy(float)
    t = df["t"].to_numpy(np.int64)
    n = len(df)
    ft, fr = fund["t"].to_numpy(np.int64), fund["rate"].to_numpy(float)
    orden = np.argsort(ft, kind="stable")
    ft, fr = ft[orden], fr[orden]
    acum = np.concatenate([[0.0], np.cumsum(fr)])
    w = VENTANA_DIAS * BARRAS_DIA[tf]
    out = np.full(len(ops), np.nan)
    for j, (e0, s0, d) in enumerate(zip(ops["i_entrada"].to_numpy(int), ops["i_salida"].to_numpy(int),
                                        ops["dir"].to_numpy(int))):
        dur = max(0, s0 - e0)
        a, b = (max(0, e0 - w), min(n - 1 - dur, e0 + w)) if ventana else (0, n - 1 - dur)
        if b < a:
            continue
        cand = np.arange(a, b + 1)
        if permitidas is not None:
            cand = cand[permitidas[cand]]
        if len(cand) == 0:
            continue
        e = rng.choice(cand, size=K_NULO)
        s = e + dur
        r = d * (c[s] / o[e] - 1) - banco.COSTO
        hasta = lambda x: acum[np.searchsorted(ft, t[x], side="right")]
        r = r - d * (hasta(s) - hasta(e))
        out[j] = r.mean()
    return out


# ----------------------------------------------------------------------------- operaciones de cada hipótesis
def hipotesis_juzgadas() -> list[dict]:
    ultimo = {}
    for linea in (VIVO / "banco.jsonl").read_text(encoding="utf-8").splitlines():
        if linea.strip():
            r = json.loads(linea)
            ultimo[r["nombre"]] = r
    return [r for r in ultimo.values() if r.get("veredicto") in ("NO_PASA", "PASA")]


def operaciones(rec: dict, d1_btc: pd.DataFrame, rng) -> tuple[pd.DataFrame | None, str]:
    ruta = banco.HIPOTESIS / rec["archivo"]
    if not ruta.exists():
        return None, "archivo no está en hipotesis/"
    if banco.sha256(ruta) != rec["sha256"]:
        return None, "el .py cambió desde que se juzgó"
    mod = banco.cargar_modulo(ruta)
    f = banco._ficha(mod, ruta)
    tf, reg, p = f["tf"], f.get("regimen"), f["variantes"][0]
    lado = banco.lado_de(f)
    filas = []
    for sym in banco.MONEDAS:
        df = serie(tf, sym)
        if len(df) < 50:
            continue
        fund = funding(sym)
        ok = banco.en_regimen(df["t"], d1_btc, reg) if reg else None
        todas = mod.senales(df, **p)
        if reg:
            todas = [s for s in todas if s.i + 1 < len(df) and ok[s.i + 1]]
        if lado:
            todas = [s for s in todas if s.dir == lado]
        if not todas:
            continue
        ops = simular(df, todas, fund, desliz=DESLIZ)
        if not len(ops):
            continue
        ops["nulo"] = nulo_local(df, ops, fund, ok, tf, rng)
        ops["nulo_g"] = nulo_local(df, ops, fund, ok, tf, rng, ventana=False)   # como el banco: todo el tramo
        v = variables(tf, sym).iloc[ops["i_senal"].to_numpy(int)].reset_index(drop=True)
        ops = pd.concat([ops.reset_index(drop=True), v], axis=1)
        ops["moneda"] = sym[:-4]
        filas.append(ops)
    if not filas:
        return None, "sin operaciones en entrenamiento"
    ops = pd.concat(filas, ignore_index=True)
    ops["hipotesis"] = rec["nombre"]
    ops["tf"] = tf
    ops["seccion"] = f.get("seccion") or "—"
    return ops, "ok"


# ----------------------------------------------------------------------------- tabla de condiciones
def preparar(ops: pd.DataFrame, d1_btc: pd.DataFrame) -> pd.DataFrame:
    ops = ops[ops["t_entrada"] < WF_MS].copy()
    ops = ops[ops["nulo"].notna()].copy()
    ops["exceso_local"] = ops["neto"] - ops["nulo"]
    ops["exceso_global"] = ops["neto"] - ops["nulo_g"]
    ops["exceso"] = ops["exceso_local"]
    ops["dia"] = (ops["t_entrada"] // 86_400_000).astype(np.int64)
    ops["mitad"] = np.where(ops["t_entrada"] < CORTE_AB, "A", "B")
    ops["lado"] = np.where(ops["dir"] > 0, "largo", "corto")
    ops["regimen_btc"] = metricas.tramo_90d(ops["t_entrada"].reset_index(drop=True), d1_btc).to_numpy()
    d = ops["dir"].to_numpy(float)
    # versiones relativas al lado de la operación
    ops["mov_previo"] = d * ops["ret3d_z"]
    ops["pos_rango"] = np.where(d > 0, ops["pos30"], 1 - ops["pos30"])
    ops["agresion_lado"] = d * ops["agresion"]
    ops["funding_lado"] = np.where(d > 0, ops["funding_pct"], 1 - ops["funding_pct"])
    ops["largos_lado"] = np.where(d > 0, ops["largos_pct"], 1 - ops["largos_pct"])
    ops["btc_lado"] = d * ops["btc_ret3d"]
    hora = pd.to_datetime(ops["t_entrada"], unit="ms", utc=True)
    ops["franja"] = np.select([hora.dt.hour < 8, hora.dt.hour < 16], ["00–07 UTC (Asia)", "08–15 UTC (Europa)"],
                              "16–23 UTC (EE.UU.)")
    ops["franja"] = np.where(ops["tf"] == "1d", "diaria", ops["franja"])
    ops["semana"] = np.where(hora.dt.dayofweek >= 5, "fin de semana", "lunes a viernes")
    ops["reg_lado"] = ops["regimen_btc"] + " · " + ops["lado"]
    # duplicados: la misma entrada (moneda, tf, hora, lado) propuesta por varias hipótesis cuenta una vez
    clave = ops["moneda"] + "|" + ops["tf"] + "|" + ops["t_entrada"].astype(str) + "|" + ops["dir"].astype(str)
    ops["w_unica"] = 1.0 / clave.map(clave.value_counts())
    ops["w_hip"] = 1.0 / ops["hipotesis"].map(ops["hipotesis"].value_counts())
    return ops


CONTINUAS = {
    "mov_previo": ("Movimiento de los 3 días previos, a favor del lado (en ATR)",
                   ["en contra (reversión)", "neutro", "a favor (continuación)"]),
    "pos_rango": ("Posición en el rango de 30 días, vista desde el lado",
                  ["extremo barato para el lado", "medio", "extremo caro para el lado"]),
    "vol_pct": ("Volatilidad (ATR) frente a sus 500 barras previas", ["baja", "media", "alta"]),
    "vol_rel": ("Volumen de la barra frente a su media de 50", ["bajo", "normal", "alto"]),
    "agresion_lado": ("Agresión compradora/vendedora (tbuy) a favor del lado", ["en contra", "neutra", "a favor"]),
    "funding_lado": ("Funding frente a 90 días, visto desde el lado (alto = el lado está saturado y paga)",
                     ["el lado cobra / poco saturado", "medio", "el lado paga / saturado"]),
    "oi_pct": ("Cambio del interés abierto en 24 h frente a 90 días", ["cae", "normal", "sube"]),
    "largos_lado": ("Cuentas en largo frente a 90 días, vistas desde el lado", ["poco poblado", "medio", "muy poblado"]),
    "btc_lado": ("BTC en los 3 días previos, a favor del lado", ["en contra", "neutro", "a favor"]),
}
CATEGORICAS = {
    "lado": "Lado de la operación",
    "regimen_btc": "Régimen de BTC (90 días)",
    "reg_lado": "Régimen de BTC × lado",
    "tf": "Temporalidad",
    "franja": "Franja horaria de entrada",
    "semana": "Día de la semana",
    "seccion": "Sección de la hipótesis",
    "moneda": "Moneda",
}


def media_w(x, w):
    return float(np.sum(x * w) / np.sum(w)) if np.sum(w) > 0 else float("nan")


def boot_dias(sub: pd.DataFrame, peso: str, rng) -> tuple[float, float, float]:
    g = sub.groupby("dia").apply(lambda z: pd.Series({"S": float((z["exceso"] * z[peso]).sum()),
                                                      "W": float(z[peso].sum())}), include_groups=False)
    S, W = g["S"].to_numpy(), g["W"].to_numpy()
    if len(S) < 5:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(S), size=(N_BOOT, len(S)))
    m = S[idx].sum(axis=1) / W[idx].sum(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return float(lo), float(hi), float(min(1.0, p))


def tabla(ops: pd.DataFrame, rng) -> list[dict]:
    base_u = media_w(ops["exceso"], ops["w_unica"])
    filas = []

    def una(var, titulo, etiqueta, sub, borde=None):
        if len(sub) < 30:
            return
        lo, hi, p = boot_dias(sub, "w_unica", rng)
        a, b = sub[sub["mitad"] == "A"], sub[sub["mitad"] == "B"]
        filas.append({
            "variable": var, "titulo": titulo, "grupo": etiqueta, "borde": borde,
            "n_ops": int(len(sub)), "n_unicas": round(float(sub["w_unica"].sum()), 1),
            "n_hip": int(sub["hipotesis"].nunique()), "n_dias": int(sub["dia"].nunique()),
            "exceso": media_w(sub["exceso"], sub["w_unica"]) * 100,
            "ic_lo": lo * 100, "ic_hi": hi * 100, "p": p,
            "exceso_por_hip": media_w(sub["exceso"], sub["w_hip"]) * 100,
            "A": media_w(a["exceso"], a["w_unica"]) * 100 if len(a) >= 15 else None,
            "nA": int(len(a)),
            "B": media_w(b["exceso"], b["w_unica"]) * 100 if len(b) >= 15 else None,
            "nB": int(len(b)),
            "vs_base": (media_w(sub["exceso"], sub["w_unica"]) - base_u) * 100,
        })

    for var, (titulo, nombres) in CONTINUAS.items():
        x = ops[var].replace([np.inf, -np.inf], np.nan)
        val = ops[x.notna()]
        if len(val) < 90:
            continue
        q1, q2 = np.nanquantile(x, [1 / 3, 2 / 3])
        cortes = [(-np.inf, q1), (q1, q2), (q2, np.inf)]
        for (a, b), nom in zip(cortes, nombres):
            sub = val[(x[x.notna()] > a) & (x[x.notna()] <= b)] if a != -np.inf else val[x[x.notna()] <= b]
            una(var, titulo, nom, sub, [None if a == -np.inf else round(float(a), 4),
                                        None if b == np.inf else round(float(b), 4)])
        una(var, titulo, "sin dato", ops[x.isna()])
    for var, titulo in CATEGORICAS.items():
        for k, sub in ops.groupby(var):
            una(var, titulo, str(k), sub)

    # Holm sobre todos los grupos con p
    con_p = sorted([f for f in filas if f["p"] == f["p"]], key=lambda f: f["p"])
    m = len(con_p)
    acum = 0.0
    for r, f in enumerate(con_p):
        acum = max(acum, min(1.0, (m - r) * f["p"]))
        f["p_holm"] = acum
    for f in filas:
        f.setdefault("p_holm", None)
        f["consistente"] = (f["A"] is not None and f["B"] is not None and f["exceso"] > 0
                            and f["A"] > 0 and f["B"] > 0 and f["exceso_por_hip"] > 0)
        f["candidata"] = bool(f["consistente"] and f["p_holm"] is not None and f["p_holm"] < 0.05)
    return filas


def main() -> int:
    t0 = time.time()
    rng = np.random.default_rng(SEMILLA)
    d1_btc = serie("1d", "BTCUSDT")
    recs = hipotesis_juzgadas()
    log(f"{len(recs)} hipótesis juzgadas en banco.jsonl")
    partes, estado = [], {}
    for k, rec in enumerate(sorted(recs, key=lambda r: r["nombre"]), 1):
        t1 = time.time()
        try:
            ops, msg = operaciones(rec, d1_btc, rng)
        except Exception as e:                       # una hipótesis rota no corta el estudio
            ops, msg = None, f"error: {type(e).__name__}: {e}"[:200]
        estado[rec["nombre"]] = msg if ops is None else f"ok ({len(ops)} ops)"
        if ops is not None:
            partes.append(ops)
        log(f"[{k}/{len(recs)}] {rec['nombre']}: {estado[rec['nombre']]} · {time.time() - t1:.0f}s")
    todas = pd.concat(partes, ignore_index=True)
    ops = preparar(todas, d1_btc)
    log(f"operaciones de entrenamiento: {len(ops)} ({ops['w_unica'].sum():.0f} únicas) de {ops['hipotesis'].nunique()} hipótesis")
    ops["exceso"] = ops["exceso_global"]
    filas_g = {(f["variable"], f["grupo"]): f for f in tabla(ops, np.random.default_rng(SEMILLA + 2))}
    ops["exceso"] = ops["neto"]
    filas_n = {(f["variable"], f["grupo"]): f for f in tabla(ops, np.random.default_rng(SEMILLA + 3))}
    ops["exceso"] = ops["exceso_local"]
    filas = tabla(ops, np.random.default_rng(SEMILLA + 1))
    for f in filas:                                   # la condición tiene que sostenerse con los dos azares
        g, nn = filas_g.get((f["variable"], f["grupo"]), {}), filas_n.get((f["variable"], f["grupo"]), {})
        f["global"] = {k: g.get(k) for k in ("exceso", "ic_lo", "ic_hi", "p", "p_holm", "A", "B", "exceso_por_hip")}
        f["neto"] = {k: nn.get(k) for k in ("exceso", "A", "B")}
        f["candidata_local"] = f["candidata"]
        f["candidata"] = bool(f["candidata_local"] and g.get("candidata"))
    resumen = {
        "fecha": time.strftime("%Y-%m-%d %H:%M"),
        "tramo": "entrenamiento 2020-01 → 2023-12 (walk-forward no calculado)",
        "mitades": "A = 2020–2021, B = 2022–2023",
        "nulo": f"{K_NULO} entradas al azar por operación, misma moneda/dirección/duración, ±{VENTANA_DIAS} días, con costos y funding",
        "n_ops": int(len(ops)), "n_unicas": round(float(ops["w_unica"].sum()), 1),
        "n_hip": int(ops["hipotesis"].nunique()),
        "exceso_base": media_w(ops["exceso_local"], ops["w_unica"]) * 100,
        "exceso_base_global": media_w(ops["exceso_global"], ops["w_unica"]) * 100,
        "neto_base": media_w(ops["neto"], ops["w_unica"]) * 100,
        "exceso_base_por_hip": media_w(ops["exceso"], ops["w_hip"]) * 100,
        "grupos_probados": sum(1 for f in filas if f["p"] == f["p"]),
        "estado_hipotesis": estado,
        "segundos": round(time.time() - t0),
    }
    BASE.with_name(BASE.name + ".json").write_text(json.dumps({"resumen": resumen, "condiciones": filas},
                                                             ensure_ascii=False, indent=1), encoding="utf-8")
    cols = ["hipotesis", "seccion", "tf", "moneda", "dir", "t_entrada", "t_salida", "motivo", "bruto", "costos", "funding", "neto", "nulo", "nulo_g",
            "exceso_local", "exceso_global",
            "mitad", "regimen_btc", "mov_previo", "pos_rango", "vol_pct", "vol_rel", "agresion_lado", "funding_lado",
            "oi_pct", "largos_lado", "btc_lado", "franja", "semana", "w_unica"]
    ops[cols].to_csv(BASE.with_name(BASE.name + "_ops.csv"), index=False, float_format="%.6g")
    log(f"listo en {resumen['segundos']} s · base {resumen['exceso_base']:+.3f}% por operación única · "
        f"candidatas: {sum(f['candidata'] for f in filas)} de {resumen['grupos_probados']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
