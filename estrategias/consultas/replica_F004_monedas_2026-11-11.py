"""Réplica de F004 SIN CAMBIOS en perpetuos fuera de las 8 del laboratorio. SOLO ENTRENAMIENTO (t < WF).

Ceguera estricta: para las monedas nuevas se piden datos con endTime < WF y se descarta toda fila con t >= WF,
así que el tramo ciego de esas monedas no existe en disco. Solo API pública fapi.binance.com. No escribe en
estrategias/data/ (todo va a consultas/datos_replica/). No llama a juzgar/pendientes/validar ni registrar.
Uso (desde codex_v41/):  PYTHONPATH="D:/codex_v41_deps;." python -X utf8 -B estrategias/consultas/replica_F004_monedas_2026-11-11.py
"""
import json, math, statistics, sys, time, urllib.error, urllib.request
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
from estrategias import banco, datos, metricas
from estrategias.motor import simular

AQUI = Path(__file__).resolve().parent
OUT = AQUI / "datos_replica"
OUT.mkdir(exist_ok=True)
WF_MS = int(banco.WF.timestamp() * 1000)
FAPI = "https://fapi.binance.com"
MS4H = 14_400_000
DESDE_MS = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
COLS = ["t", "o", "h", "l", "c", "vol", "tbuy"]
OCHO = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "LTCUSDT", "BCHUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT"]
CENTRAL = {"n": 30, "m": 6, "q": 4}
N_NUEVAS = 25
SONDEO_DELISTADOS = ["EOSUSDT", "ICXUSDT", "ENJUSDT", "ANKRUSDT", "RENUSDT", "BLZUSDT", "ZENUSDT", "SXPUSDT",
                     "STORJUSDT", "RSRUSDT", "TOMOUSDT", "HNTUSDT", "FLMUSDT", "EGLDUSDT", "OCEANUSDT", "CTKUSDT",
                     "BTSUSDT", "CVCUSDT", "ALPHAUSDT", "AKROUSDT", "DGBUSDT", "SRMUSDT", "LENDUSDT", "MTLUSDT",
                     "OGNUSDT", "NKNUSDT", "SCUSDT", "BTTUSDT", "XEMUSDT", "REEFUSDT", "LRCUSDT", "FTTUSDT"]
BITACORA_API = []


def ts(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")


def get(url, intentos=4):
    """GET público con pausa y espera ante 429/418 (sin insistir en bucle)."""
    for i in range(intentos):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 418):
                espera = int(e.headers.get("Retry-After", "60") or 60)
                BITACORA_API.append(f"{e.code} en {url[:80]}; espera {espera}s")
                if i == intentos - 1:
                    raise
                time.sleep(min(espera, 300) + 1)
            elif e.code == 400:
                raise                                   # símbolo inexistente / rango inválido
            else:
                if i == intentos - 1:
                    raise
                time.sleep(2.0 * (i + 1))
        except Exception:
            if i == intentos - 1:
                raise
            time.sleep(2.0 * (i + 1))


def bajar_klines(sym):
    f = OUT / f"{sym}_4h.csv"
    if f.is_file():
        return pd.read_csv(f)
    inicio, filas = DESDE_MS, []
    while inicio < WF_MS:
        lote = get(f"{FAPI}/fapi/v1/klines?symbol={sym}&interval=4h&startTime={inicio}&endTime={WF_MS - 1}&limit=1500")
        if not lote:
            break
        filas += [[k[0], float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[9])]
                  for k in lote if k[0] < WF_MS]
        inicio = lote[-1][0] + MS4H
        if len(lote) < 1500:
            break
        time.sleep(0.4)
    df = pd.DataFrame(filas, columns=COLS).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    df = df[df["t"] < WF_MS].reset_index(drop=True)
    df.to_csv(f, index=False)
    return df


def bajar_funding(sym):
    f = OUT / f"{sym}_funding.csv"
    if f.is_file():
        return pd.read_csv(f)
    inicio, filas = DESDE_MS, []
    while inicio < WF_MS:
        lote = get(f"{FAPI}/fapi/v1/fundingRate?symbol={sym}&startTime={inicio}&endTime={WF_MS - 1}&limit=1000")
        if not lote:
            break
        filas += [[int(x["fundingTime"]), float(x["fundingRate"])] for x in lote if int(x["fundingTime"]) < WF_MS]
        inicio = int(lote[-1]["fundingTime"]) + 1
        if len(lote) < 1000:
            break
        time.sleep(0.4)
    df = pd.DataFrame(filas, columns=["t", "rate"]).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    df = df[df["t"] < WF_MS].reset_index(drop=True)
    df.to_csv(f, index=False)
    return df


# ---------------------------------------------------------------- cargadores
def cargador_replica(sym):
    return bajar_klines(sym), bajar_funding(sym)


_cache_lab = {}


def cargador_lab(sym):
    if sym not in _cache_lab:
        df = banco._cargar("4h", sym)
        df = df[df["t"] < WF_MS].reset_index(drop=True)             # CORTE ANTES DE senales
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < WF_MS].reset_index(drop=True)
        _cache_lab[sym] = (df, fund)
    return _cache_lab[sym]


# ---------------------------------------------------------------- celda
def celda(mod, syms, cargador, p=CENTRAL, consts=None):
    consts = consts or {}
    viejos = {k: getattr(mod, k) for k in consts}
    for k, v in consts.items():
        setattr(mod, k, v)
    try:
        rng = np.random.default_rng(17)
        por, ops_l = {}, []
        for sym in syms:
            df, fund = cargador(sym)
            sen = mod.senales(df, **p)
            ops = simular(df, sen, fund, desliz=banco.DESLIZ)
            ent = {"n": len(ops), "ops": ops, "E": float(ops["neto"].mean()) if len(ops) else None, "nl": None}
            if len(ops) >= 5:
                ent["nl"] = banco._nulo(df, ops, 0, rng, None, fund)       # 500 x n
            por[sym] = ent
            if len(ops):
                ops_l.append(ops)
        return por
    finally:
        for k, v in viejos.items():
            setattr(mod, k, v)


def agregar(por, excluir=()):
    """Métricas agregadas de un dict por-moneda."""
    ops_l = [e["ops"] for s, e in por.items() if s not in excluir and e["n"]]
    if not ops_l:
        return {"n": 0}
    ops = pd.concat(ops_l, ignore_index=True).sort_values("t_entrada").reset_index(drop=True)
    r = metricas.resumen(ops)
    con = [(s, e) for s, e in por.items() if s not in excluir and e["nl"] is not None]
    if con:
        real = np.concatenate([e["ops"]["neto"].to_numpy(float) for s, e in con])
        nl = np.concatenate([e["nl"] for s, e in con], axis=1)
        p_nulo = float((nl.mean(axis=1) >= real.mean()).mean())
    else:
        p_nulo = float("nan")
    ok = [(s, e) for s, e in por.items() if s not in excluir and e["n"] >= 5]
    return {"n": r["n"], "E": r["expectativa"] * 100, "PF": r["pf"], "acierto": r["aciertos"] * 100,
            "SR": r["sr"], "t": r["sr"] * math.sqrt(r["n"]), "p_nulo": p_nulo,
            "mon_pos": sum(1 for s, e in ok if e["E"] > 0), "mon_ok": len(ok)}


def por_anio(por):
    con = [(s, e) for s, e in por.items() if e["nl"] is not None]
    real = np.concatenate([e["ops"]["neto"].to_numpy(float) for s, e in con])
    anio = np.concatenate([pd.to_datetime(e["ops"]["t_entrada"], unit="ms", utc=True).dt.year.to_numpy() for s, e in con])
    nl = np.concatenate([e["nl"] for s, e in con], axis=1)
    out = {}
    tot_exc = (real.mean() - nl.mean()) * len(real)
    for a in sorted(set(anio)):
        m = anio == a
        e_, nu = real[m].mean() * 100, nl[:, m].mean() * 100
        out[int(a)] = {"n": int(m.sum()), "E": e_, "E_nulo": nu, "exceso": e_ - nu,
                       "exceso_x_n": (e_ - nu) / 100 * m.sum(), "parte_exceso": float(((e_ - nu) / 100 * m.sum()) / tot_exc) if tot_exc else None}
    return out


def tabla_moneda(por):
    out = {}
    for s, e in por.items():
        d = {"n": e["n"], "E": e["E"] * 100 if e["E"] is not None else None}
        if e["nl"] is not None:
            d["E_nulo"] = float(e["nl"].mean() * 100)
            d["exceso"] = d["E"] - d["E_nulo"]
        out[s] = d
    return out


def elegir_universo(info):
    cand = [x for x in info["symbols"] if x["contractType"] == "PERPETUAL" and x["quoteAsset"] == "USDT"
            and x["symbol"] not in OCHO and x.get("underlyingType") != "INDEX" and "DOM" not in x["symbol"]]
    cand.sort(key=lambda x: x["onboardDate"])
    return cand


def main():
    t0 = time.time()
    mod = banco.cargar_modulo(Path(AQUI.parent / "hipotesis" / "F004_reclamo.py"))
    f = banco._ficha(mod, AQUI.parent / "hipotesis" / "F004_reclamo.py")
    assert f["variantes"][0] == CENTRAL
    S = {"api": BITACORA_API}
    # ---- cordura: ADA y BNB con el cargador de réplica
    esperado = {"ADAUSDT": (16, 1.90), "BNBUSDT": (14, 7.70)}
    cor = {}
    for sym, (n0, e0) in esperado.items():
        por = celda(mod, [sym], cargador_replica)
        e = por[sym]
        cor[sym] = {"n": e["n"], "E": e["E"] * 100, "esperado": [n0, e0]}
        print(f"CORDURA {sym}: n={e['n']} E={e['E']*100:+.3f}% (mapa n={n0} E={e0:+.2f}%)", flush=True)
    S["cordura"] = cor
    if any(c["n"] != c["esperado"][0] or abs(c["E"] - c["esperado"][1]) > 0.006 for c in cor.values()):
        S["cordura_fallo"] = True
        (AQUI / "replica_F004_monedas_2026-11-11.json").write_text(json.dumps(S, indent=1, default=str), encoding="utf-8")
        print("DETENIDO: cordura no coincide", flush=True)
        return
    # ---- universo
    info = get(f"{FAPI}/fapi/v1/exchangeInfo")
    en_info = {x["symbol"] for x in info["symbols"]}
    cand = elegir_universo(info)
    elegidas, saltadas, ficha = [], [], {}
    for x in cand:
        if len(elegidas) >= N_NUEVAS:
            break
        sym = x["symbol"]
        try:
            df = bajar_klines(sym)
            fu = bajar_funding(sym)
        except Exception as e:                                        # noqa
            saltadas.append((sym, f"error API: {e}")); continue
        if len(df) < 200 or df["tbuy"].fillna(0).sum() <= 0:
            saltadas.append((sym, f"sin velas suficientes o sin taker buy (n={len(df)})")); continue
        gaps = int((df["t"].diff().dropna() != MS4H).sum())
        ficha[sym] = {"status": x["status"], "listado": ts(x["onboardDate"]), "primera_vela": ts(int(df["t"].iloc[0])),
                      "velas": len(df), "huecos": gaps, "funding_filas": len(fu),
                      "funding_desde": ts(int(fu["t"].iloc[0])) if len(fu) else None}
        elegidas.append(sym)
        print(f"  descargada {sym} {ficha[sym]}", flush=True)
    S["elegidas"], S["saltadas"], S["ficha"] = elegidas, saltadas, ficha
    # ---- sondeo de sesgo de supervivencia (símbolos antiguos ausentes de exchangeInfo)
    sond = {}
    for sym in SONDEO_DELISTADOS:
        if sym in en_info:
            sond[sym] = {"en_exchangeInfo": True}
            continue
        try:
            lote = get(f"{FAPI}/fapi/v1/klines?symbol={sym}&interval=4h&startTime={DESDE_MS}&endTime={WF_MS - 1}&limit=1")
            sond[sym] = {"en_exchangeInfo": False, "primera_vela": ts(lote[0][0]) if lote else None}
        except Exception as e:                                        # noqa
            sond[sym] = {"en_exchangeInfo": False, "primera_vela": None, "error": str(e)[:60]}
        time.sleep(0.4)
    S["sondeo_delistados"] = sond
    # ---- mediciones
    res = {}
    for nom, syms, carg in (("nuevas", elegidas, cargador_replica), ("originales", [s for s in OCHO], cargador_lab)):
        por = celda(mod, syms, carg)
        r = {"central": agregar(por), "monedas": tabla_moneda(por), "anios": por_anio(por)}
        con = sorted([(s, e["E"]) for s, e in por.items() if e["n"] >= 5], key=lambda x: -x[1])
        top3 = [s for s, _ in con[:3]]
        r["sin_top3"] = {"excluidas": top3, **agregar(por, excluir=top3)}
        pend = {}
        for tol in (-0.01, 0.0, 0.005, 0.01, 0.02, 9.0):
            pt = celda(mod, syms, carg, consts={"TOL_FLUJO": tol})
            pend[str(tol)] = agregar(pt)
            print(f"[{nom}] TOL_FLUJO={tol} -> {pend[str(tol)]['n']} {pend[str(tol)].get('E')}", flush=True)
        r["pendiente_flujo"] = pend
        res[nom] = r
        print(f"[{nom}] central: {r['central']}", flush=True)
    S["resultados"] = res
    # ---- veredicto
    rn = res["nuevas"]; c = rn["central"]; pf = rn["pendiente_flujo"]
    cond_central = c["E"] > 0 and c["p_nulo"] < 0.05
    cond_mon = c["mon_ok"] > 0 and c["mon_pos"] / c["mon_ok"] >= 0.60
    cond_pend = pf["0.0"]["E"] > pf["0.01"]["E"] > pf["9.0"]["E"]
    if cond_central and cond_mon and cond_pend:
        v = "REPLICA"
    elif cond_pend or (c["E"] > 0 and c["p_nulo"] < 0.20):
        v = "PARCIAL"
    else:
        v = "NO REPLICA"
    S["veredicto"] = {"valor": v, "central_E>0_y_p<0.05": cond_central, "60pct_monedas_E>0": cond_mon,
                      "pendiente_0>+0.01>9.0": cond_pend}
    S["segundos"] = time.time() - t0
    (AQUI / "replica_F004_monedas_2026-11-11.json").write_text(json.dumps(S, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("VEREDICTO", S["veredicto"], f"{S['segundos']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
