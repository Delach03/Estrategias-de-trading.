"""Réplica pre-registrada del filtro «no entrar del lado que paga funding» en 25 monedas nuevas.

Pre-registro: `filtro_funding_PREREGISTRO_2026-11-17.md` (escrito antes de correr esto). Solo entrenamiento
(entradas antes de 2024-01-01). No toca el banco ni registra intentos. Reutiliza las funciones del estudio
`estudio_condiciones_2026-11-17.py` (variables, azares, ops) cambiando solo de dónde salen los datos.
Única red: API pública fapi.binance.com para las velas de 1h de las 25 monedas.

Uso (desde codex_v41/): PYTHONPATH="D:/codex_v41_deps;." python -X utf8 -B estrategias/consultas/filtro_funding_replica_2026-11-17.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve()
RAIZ = AQUI.parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
_spec = importlib.util.spec_from_file_location("estudio_cond", AQUI.parent / "estudio_condiciones_2026-11-17.py")
est = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(est)

from estrategias import banco, datos        # noqa: E402

NUEVAS = ["ALGOUSDT", "ATOMUSDT", "BANDUSDT", "BATUSDT", "COMPUSDT", "DASHUSDT", "DOGEUSDT", "ETCUSDT", "IOSTUSDT",
          "IOTAUSDT", "KAVAUSDT", "KNCUSDT", "NEOUSDT", "OMGUSDT", "ONTUSDT", "QTUMUSDT", "THETAUSDT", "TRXUSDT",
          "VETUSDT", "XLMUSDT", "XMRUSDT", "XTZUSDT", "ZECUSDT", "ZILUSDT", "ZRXUSDT"]
CORTE = 0.6613                                  # fijado con las 8 monedas (pre-registro)
CORTE_BAJO = 0.3187                             # solo para la tabla informativa por tercios
DIR4 = AQUI.parent / "datos_replica"
DIR1 = AQUI.parent / "datos_replica_1h"
BASE = AQUI.with_suffix("")
FAPI = "https://fapi.binance.com"
INICIO_MS = int(pd.Timestamp("2020-01-01", tz="UTC").timestamp() * 1000)
WF_MS = est.WF_MS
API = []


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(url, intentos=4):
    for i in range(intentos):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 418):
                espera = int(e.headers.get("Retry-After", "60") or 60)
                API.append(f"{e.code}; espera {espera}s")
                if i == intentos - 1:
                    raise
                time.sleep(min(espera, 300) + 1)
            elif e.code == 400:
                raise
            else:
                if i == intentos - 1:
                    raise
                time.sleep(2.0 * (i + 1))
        except Exception:
            if i == intentos - 1:
                raise
            time.sleep(2.0 * (i + 1))


def velas_1h(sym: str) -> pd.DataFrame:
    ruta = DIR1 / f"{sym}_1h.csv"
    if ruta.exists():
        return pd.read_csv(ruta)
    DIR1.mkdir(exist_ok=True)
    filas, inicio = [], INICIO_MS
    while inicio < WF_MS:
        lote = get(f"{FAPI}/fapi/v1/klines?symbol={sym}&interval=1h&startTime={inicio}&endTime={WF_MS - 1}&limit=1500")
        if not lote:
            break
        filas += [[k[0], float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[9])] for k in lote]
        inicio = int(lote[-1][0]) + 3_600_000
        time.sleep(0.3)
    df = pd.DataFrame(filas, columns=["t", "o", "h", "l", "c", "vol", "tbuy"]).drop_duplicates("t")
    df = df[df["t"] < WF_MS].sort_values("t").reset_index(drop=True)
    df.to_csv(ruta, index=False)
    return df


def velas(tf: str, sym: str) -> pd.DataFrame:
    if tf == "1h":
        return velas_1h(sym)
    d4 = pd.read_csv(DIR4 / f"{sym}_4h.csv")
    if tf == "4h":
        return d4
    d4["dia"] = d4["t"] // 86_400_000 * 86_400_000
    g = d4.groupby("dia")
    d1 = pd.DataFrame({"t": g["t"].min(), "o": g["o"].first(), "h": g["h"].max(), "l": g["l"].min(),
                       "c": g["c"].last(), "vol": g["vol"].sum(), "tbuy": g["tbuy"].sum(), "n": g.size()})
    d1 = d1[(d1["n"] == 6) & (d1["t"] == d1.index)].drop(columns="n").reset_index(drop=True)
    return d1


_orig_serie, _orig_funding = est.serie, est.funding


def serie(tf: str, sym: str) -> pd.DataFrame:
    if sym not in NUEVAS:
        return _orig_serie(tf, sym)
    if (tf, sym) not in est._DF:
        df = velas(tf, sym)
        df = df[df["t"] < WF_MS].astype({"t": "int64"}).reset_index(drop=True)
        fund = funding(sym)
        corte = df["t"].to_numpy(np.int64) + datos.MS[tf] - datos.DESFASE_MS
        izq = pd.DataFrame({"corte": corte, "_i": np.arange(len(df))}).sort_values("corte")
        rf = pd.merge_asof(izq, fund[["t", "rate"]].astype({"t": "int64"}).sort_values("t"), left_on="corte",
                           right_on="t", direction="backward", tolerance=datos.TOLERANCIA_FUNDING_MS).sort_values("_i")
        for c in datos.COLS_DERIV:
            df[c] = np.nan
        df["funding"] = rf["rate"].to_numpy(float)
        df = datos.agregar_btc(df, _orig_serie(tf, "BTCUSDT"))
        est._DF[(tf, sym)] = df.reset_index(drop=True)
    return est._DF[(tf, sym)]


def funding(sym: str) -> pd.DataFrame:
    if sym not in NUEVAS:
        return _orig_funding(sym)
    if sym not in est._FUND:
        f = pd.read_csv(DIR4 / f"{sym}_funding.csv")
        est._FUND[sym] = f[f["t"] < WF_MS].astype({"t": "int64"}).reset_index(drop=True)
    return est._FUND[sym]


est.serie, est.funding = serie, funding


def mw(s: pd.DataFrame, col: str) -> float:
    return float((s[col] * s["w_unica"]).sum() / s["w_unica"].sum()) if len(s) else float("nan")


def diferencia(ops: pd.DataFrame, col: str, rng) -> dict:
    q = ops[ops["funding_lado"].notna()]
    k, d = q[q["funding_lado"] <= CORTE], q[q["funding_lado"] > CORTE]
    D = mw(k, col) - mw(d, col)
    dias = np.sort(q["dia"].unique())
    pos = {x: i for i, x in enumerate(dias)}
    def agg(s):
        S, W = np.zeros(len(dias)), np.zeros(len(dias))
        np.add.at(S, s["dia"].map(pos).to_numpy(), (s[col] * s["w_unica"]).to_numpy())
        np.add.at(W, s["dia"].map(pos).to_numpy(), s["w_unica"].to_numpy())
        return S, W
    Sk, Wk = agg(k)
    Sd, Wd = agg(d)
    idx = rng.integers(0, len(dias), size=(est.N_BOOT, len(dias)))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = Sk[idx].sum(1) / Wk[idx].sum(1) - Sd[idx].sum(1) / Wd[idx].sum(1)
    m = m[np.isfinite(m)]
    lo, hi = np.percentile(m, [2.5, 97.5])
    p = float(min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean())))
    mit = {h: mw(k[k["mitad"] == h], col) - mw(d[d["mitad"] == h], col) for h in ("A", "B")}
    return {"D": D * 100, "ic": [lo * 100, hi * 100], "p": p, "A": mit["A"] * 100, "B": mit["B"] * 100,
            "quedan": int(len(k)), "descartadas": int(len(d)), "sin_dato": int(len(ops) - len(q)),
            "exceso_quedan": mw(k, col) * 100, "exceso_descartadas": mw(d, col) * 100}


def main() -> int:
    t0 = time.time()
    rng = np.random.default_rng(est.SEMILLA)
    d1_btc = _orig_serie("1d", "BTCUSDT")
    banco.MONEDAS = NUEVAS                              # solo en este proceso
    faltan = [s for s in NUEVAS if not (DIR4 / f"{s}_4h.csv").exists() or not (DIR4 / f"{s}_funding.csv").exists()]
    if faltan:
        log("monedas sin datos (se excluyen):", faltan)
        NUEVAS[:] = [s for s in NUEVAS if s not in faltan]
    for s in NUEVAS:
        n = len(velas_1h(s))
        log(f"1h {s}: {n} velas")
    recs = est.hipotesis_juzgadas()
    partes, estado = [], {}
    for i, rec in enumerate(sorted(recs, key=lambda r: r["nombre"]), 1):
        t1 = time.time()
        try:
            ops, msg = est.operaciones(rec, d1_btc, rng)
        except Exception as e:
            ops, msg = None, f"error: {type(e).__name__}: {e}"[:200]
        estado[rec["nombre"]] = msg if ops is None else f"ok ({len(ops)} ops)"
        if ops is not None:
            partes.append(ops)
        log(f"[{i}/{len(recs)}] {rec['nombre']}: {estado[rec['nombre']]} · {time.time() - t1:.0f}s")
    ops = est.preparar(pd.concat(partes, ignore_index=True), d1_btc)
    log(f"operaciones: {len(ops)} de {ops['hipotesis'].nunique()} hipótesis")

    r_rng = np.random.default_rng(est.SEMILLA + 7)
    principal = diferencia(ops, "exceso_global", r_rng)
    local = diferencia(ops, "exceso_local", r_rng)
    neto = diferencia(ops, "neto", r_rng)

    q = ops[ops["funding_lado"].notna()]
    g = q.assign(grupo=np.where(q["funding_lado"] <= CORTE, "quedan", "descartadas")) \
        .groupby(["hipotesis", "grupo"])["exceso_local"].agg(["mean", "size"]).unstack()
    g = g[(g["size"]["quedan"] >= 20) & (g["size"]["descartadas"] >= 20)]
    n_hip = int(len(g))
    a_favor = int((g["mean"]["quedan"] > g["mean"]["descartadas"]).sum())
    frac = a_favor / n_hip if n_hip else 0.0

    if principal["descartadas"] < 1000:
        veredicto = "NO CONCLUYENTE (menos de 1.000 operaciones descartadas)"
    elif principal["D"] <= 0:
        veredicto = "SE CAE"
    elif principal["p"] < 0.05 and principal["A"] > 0 and principal["B"] > 0 and frac >= 0.60:
        veredicto = "SE SOSTIENE"
    else:
        veredicto = "NO CONCLUYENTE"

    tercios = []
    for nom, a, b in (("el lado cobra", -1, CORTE_BAJO), ("medio", CORTE_BAJO, CORTE), ("el lado paga", CORTE, 2)):
        s = q[(q["funding_lado"] > a) & (q["funding_lado"] <= b)]
        tercios.append({"grupo": nom, "n": int(len(s)), "global": mw(s, "exceso_global") * 100,
                        "local": mw(s, "exceso_local") * 100, "neto": mw(s, "neto") * 100})
    mejoran = 0
    con_ops = 0
    for h, s in q.groupby("hipotesis"):
        if len(s) >= 30:
            con_ops += 1
            mejoran += int(s[s["funding_lado"] <= CORTE]["neto"].mean() > s["neto"].mean())
    res = {"veredicto": veredicto, "principal_azar_global": principal, "informativo_azar_local": local,
           "informativo_neto": neto, "hipotesis_quedan_mejor": {"n": n_hip, "a_favor": a_favor, "fraccion": frac},
           "tercios": tercios, "hipotesis_que_mejoran_neto_con_filtro": {"con_30_ops": con_ops, "mejoran": mejoran},
           "monedas": NUEVAS, "n_ops": int(len(ops)), "n_hip_aportan": int(ops["hipotesis"].nunique()),
           "por_tf": ops.groupby("tf").size().to_dict(), "estado_hipotesis": estado, "api": API,
           "segundos": round(time.time() - t0)}
    BASE.with_name(BASE.name + ".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    ops.to_csv(BASE.with_name(BASE.name + "_ops.csv"), index=False, float_format="%.6g",
               columns=["hipotesis", "tf", "moneda", "dir", "t_entrada", "neto", "funding", "exceso_local",
                        "exceso_global", "funding_lado", "mitad", "w_unica"])
    log(f"VEREDICTO: {veredicto} · D {principal['D']:+.3f} pp (IC {principal['ic'][0]:+.3f} a {principal['ic'][1]:+.3f}, "
        f"p {principal['p']:.3f}; A {principal['A']:+.3f}, B {principal['B']:+.3f}) · hipótesis {a_favor}/{n_hip}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
