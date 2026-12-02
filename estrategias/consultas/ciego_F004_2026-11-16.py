"""Prueba ciega EN EL TIEMPO de F004 sobre las 25 monedas de la réplica (pre-registro: ciego_F004_PREREGISTRO_2026-11-16.md).

Sin firma, solo lectura sobre el laboratorio: no toca estrategias/data/, el banco, el catálogo ni el papel. Descarga
klines 4h y funding de las 25 monedas con endTime < 2025-07-01 a consultas/datos_ciego_F004/ y usa como calentamiento
las velas de entrenamiento de consultas/datos_replica/. Corre UNA vez; el veredicto sale del criterio pre-registrado.
Uso (desde codex_v41/):  PYTHONPATH="D:/codex_v41_deps;." python -X utf8 -B estrategias/consultas/ciego_F004_2026-11-16.py
"""
import hashlib, json, math, sys, time, urllib.error, urllib.request
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
from estrategias import banco
from estrategias.motor import simular

AQUI = Path(__file__).resolve().parent
HIPO = AQUI.parent / "hipotesis" / "F004_reclamo.py"
SHA = "d159a353b69053e41d18f419e2c1be093849013a72a119de7b71a50261e9b069"
REPLICA = AQUI / "datos_replica"
OUT = AQUI / "datos_ciego_F004"
SALIDA = AQUI / "ciego_F004_2026-11-16"
FAPI = "https://fapi.binance.com"
H4 = 14_400_000
T0 = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
T1 = int(datetime(2025, 7, 1, tzinfo=timezone.utc).timestamp() * 1000)
CENTRAL = {"n": 30, "m": 6, "q": 4}
COLS = ["t", "o", "h", "l", "c", "vol", "tbuy"]
COSTO = banco.COSTO
NUEVAS = ["TRXUSDT", "ETCUSDT", "XLMUSDT", "XMRUSDT", "DASHUSDT", "ZECUSDT", "XTZUSDT", "ATOMUSDT", "ONTUSDT",
          "IOTAUSDT", "BATUSDT", "VETUSDT", "NEOUSDT", "QTUMUSDT", "IOSTUSDT", "THETAUSDT", "ALGOUSDT", "ZILUSDT",
          "KNCUSDT", "ZRXUSDT", "COMPUSDT", "OMGUSDT", "DOGEUSDT", "KAVAUSDT", "BANDUSDT"]
OCHO = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "LTCUSDT", "BCHUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT"]
API = []


def fecha(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


def dia(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")


def get(url, intentos=4):
    for i in range(intentos):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 418):
                espera = int(e.headers.get("Retry-After", "60") or 60)
                API.append(f"{e.code} en {url[:80]}; espera {espera}s")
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


def bajar_klines(sym):
    f = OUT / f"{sym}_4h.csv"
    if f.is_file():
        return pd.read_csv(f)
    inicio, filas = T0, []
    while inicio < T1:
        lote = get(f"{FAPI}/fapi/v1/klines?symbol={sym}&interval=4h&startTime={inicio}&endTime={T1 - 1}&limit=1500")
        if not lote:
            break
        filas += [[k[0], float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[9])]
                  for k in lote if T0 <= k[0] < T1]
        inicio = lote[-1][0] + H4
        if len(lote) < 1500:
            break
        time.sleep(0.4)
    df = pd.DataFrame(filas, columns=COLS).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    df = df[(df["t"] >= T0) & (df["t"] < T1)].reset_index(drop=True)
    df.to_csv(f, index=False)
    return df


def bajar_funding(sym):
    f = OUT / f"{sym}_funding.csv"
    if f.is_file():
        return pd.read_csv(f)
    inicio, filas = T0, []
    while inicio < T1:
        lote = get(f"{FAPI}/fapi/v1/fundingRate?symbol={sym}&startTime={inicio}&endTime={T1 - 1}&limit=1000")
        if not lote:
            break
        filas += [[int(x["fundingTime"]), float(x["fundingRate"])] for x in lote if T0 <= int(x["fundingTime"]) < T1]
        inicio = int(lote[-1]["fundingTime"]) + 1
        if len(lote) < 1000:
            break
        time.sleep(0.4)
    df = pd.DataFrame(filas, columns=["t", "rate"]).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    df = df[(df["t"] >= T0) & (df["t"] < T1)].reset_index(drop=True)
    df.to_csv(f, index=False)
    return df


def serie(df, fu):
    t = df["t"].to_numpy(np.int64)
    if len(fu):
        ft, fr = fu["t"].to_numpy(np.int64), fu["rate"].to_numpy(float)
        o_ = np.argsort(ft, kind="stable")
        acum = np.concatenate([[0.0], np.cumsum(fr[o_])])
        F = acum[np.searchsorted(ft[o_], t, side="right")]
    else:
        F = np.zeros(len(t))
    return {"t": t, "o": df["o"].to_numpy(float), "c": df["c"].to_numpy(float), "F": F}


def ret(S, e, dur, d):
    return d * (S["c"][e + dur] / S["o"][e] - 1) - COSTO - d * (S["F"][e + dur] - S["F"][e])


def p_dias(ops, series, reps=1000, seed=29):
    """Una cola sobre la media por operación; las del mismo día UTC se reubican JUNTAS (como sombra_F004, modo dias)."""
    rng = np.random.default_rng(seed)
    ops = ops.reset_index(drop=True)
    rets = np.zeros((reps, len(ops)))
    for _, g in ops.groupby("dia"):
        tlo, thi = T0, np.inf
        for r in g.index:
            S = series[ops.at[r, "coin"]]
            tlo = max(tlo, int(S["t"][0]))
            ult = int(np.searchsorted(S["t"], T1, side="right")) - 1
            thi = min(thi, int(S["t"][ult]) - int(ops.at[r, "dur"]) * H4)
        tlo_g = -(-tlo // H4) * H4
        thi = max(thi, tlo_g)
        T = tlo_g + rng.integers(0, (int(thi) - tlo_g) // H4 + 1, size=reps) * H4
        for r in g.index:
            S = series[ops.at[r, "coin"]]
            dur = int(ops.at[r, "dur"])
            e = np.minimum(np.searchsorted(S["t"], T), len(S["t"]) - 1 - dur)
            rets[:, r] = ret(S, e, dur, int(ops.at[r, "dir"]))
    nl = rets.mean(axis=1)
    return float((nl >= ops["neto"].mean()).mean()), float(nl.mean())


def p_local(ops, series, reps=500, seed=23, ancho=90):
    rng = np.random.default_rng(seed)
    ops = ops.reset_index(drop=True)
    rets = np.zeros((reps, len(ops)))
    for r in range(len(ops)):
        S = series[ops.at[r, "coin"]]
        dur = int(ops.at[r, "dur"])
        e0 = int(np.searchsorted(S["t"], int(ops.at[r, "t_entrada"])))
        lo, hi = max(0, e0 - ancho), min(len(S["t"]) - 1 - dur, e0 + ancho)
        e = rng.integers(lo, max(hi, lo) + 1, size=reps)
        rets[:, r] = ret(S, e, dur, int(ops.at[r, "dir"]))
    nl = rets.mean(axis=1)
    return float((nl >= ops["neto"].mean()).mean()), float(nl.mean())


def correr(mod, cargas, desliz):
    partes = []
    for sym, (df, fu) in cargas.items():
        ops = simular(df, mod.senales(df, **CENTRAL), fu, desliz=desliz)
        if not len(ops):
            continue
        ops = ops[(ops["t_entrada"] >= T0) & (ops["t_entrada"] < T1)]
        if len(ops):
            partes.append(pd.DataFrame({"coin": sym, "t_entrada": ops["t_entrada"], "t_salida": ops["t_salida"],
                                        "dir": ops["dir"], "neto": ops["neto"], "motivo": ops["motivo"],
                                        "dur": ops["i_salida"] - ops["i_entrada"]}))
    if not partes:
        return pd.DataFrame(columns=["coin", "t_entrada", "t_salida", "dir", "neto", "motivo", "dur", "dia"])
    o = pd.concat(partes, ignore_index=True).sort_values("t_entrada", kind="stable").reset_index(drop=True)
    o["dia"] = o["t_entrada"].map(dia)
    return o


def resumen(o):
    x = o["neto"].to_numpy(float)
    if not len(x):
        return {"n": 0}
    gan, per = x[x > 0].sum(), -x[x < 0].sum()
    return {"n": len(x), "E_pct": 100 * x.mean(), "PF": gan / per if per else None, "aciertos_pct": 100 * (x > 0).mean(),
            "suma_pts": 100 * x.sum(), "dias_evento": int(o["dia"].nunique())}


def informativo(o, series):
    R = {}
    sem = pd.to_datetime(o["t_entrada"], unit="ms", utc=True)
    R["por_semestre"] = {k: resumen(g) for k, g in o.groupby(sem.dt.year.astype(str) + "-S" + ((sem.dt.month > 6) + 1).astype(str))}
    R["por_motivo"] = {k: resumen(g) for k, g in o.groupby("motivo")}
    s = o.groupby(sem.dt.strftime("%G-%V"))["neto"].mean()
    R["t_por_semana"] = float(s.mean() / s.std(ddof=1) * math.sqrt(len(s))) if len(s) > 2 else None
    R["semanas"] = int(len(s))
    d = o.groupby("dia")["neto"].sum().sort_values(ascending=False)
    top = list(d.index[:5])
    R["top5_dias"] = {k: {"pts": float(100 * d[k]), "ops": int((o["dia"] == k).sum())} for k in top}
    R["top5_parte_de_la_suma"] = float(d.iloc[:5].sum() / d.sum()) if d.sum() else None
    R["sin_top5"] = resumen(o[~o["dia"].isin(top)])
    pl, nl = p_local(o, series)
    R["azar_local"] = {"p": pl, "E_nulo_pct": 100 * nl, "exceso_pct": 100 * (o["neto"].mean() - nl)}
    return R


def main():
    t_ini = time.time()
    if (AQUI.parent / "vivo" / "fabrica_corrida.lock").exists():
        sys.exit("la fábrica está corriendo: consultas/ es parte de lo que vigila; reintentar después")
    assert hashlib.sha256(HIPO.read_bytes()).hexdigest() == SHA, "F004_reclamo.py cambió"
    assert not SALIDA.with_suffix(".json").exists(), "la prueba ya se corrió: es de un solo uso"
    OUT.mkdir(exist_ok=True)
    mod = banco.cargar_modulo(HIPO)
    f = banco._ficha(mod, HIPO)
    assert f["variantes"][0] == CENTRAL
    S = {"preregistro": "ciego_F004_PREREGISTRO_2026-11-16.md", "sha256": SHA, "tramo": [fecha(T0), fecha(T1)],
         "faltantes": {}, "ficha": {}}
    cargas, series = {}, {}
    for sym in NUEVAS:
        k_tr = pd.read_csv(REPLICA / f"{sym}_4h.csv")
        f_tr = pd.read_csv(REPLICA / f"{sym}_funding.csv")
        try:
            k_nu, f_nu = bajar_klines(sym), bajar_funding(sym)
        except Exception as e:                                         # noqa
            S["faltantes"][sym] = f"error API: {str(e)[:80]}"
            continue
        if len(k_nu) < 100:
            S["faltantes"][sym] = f"sin velas en el tramo (n={len(k_nu)})"
            continue
        assert int(k_tr["t"].max()) < T0 <= int(k_nu["t"].min())
        df = pd.concat([k_tr[COLS], k_nu[COLS]], ignore_index=True).drop_duplicates("t").sort_values("t").reset_index(drop=True)
        fu = pd.concat([f_tr, f_nu], ignore_index=True).drop_duplicates("t").sort_values("t").reset_index(drop=True)
        assert int(df["t"].max()) < T1 and (fu.empty or int(fu["t"].max()) < T1)
        tramo = df[df["t"] >= T0]
        S["ficha"][sym] = {"velas_tramo": len(tramo), "primera": fecha(int(tramo["t"].min())), "ultima": fecha(int(tramo["t"].max())),
                           "huecos_tramo": int((tramo["t"].diff().dropna() != H4).sum()),
                           "union": fecha(int(k_tr["t"].max())) + " -> " + fecha(int(k_nu["t"].min())), "funding_tramo": len(f_nu)}
        cargas[sym], series[sym] = (df, fu), serie(df, fu)
        print(f"  {sym}: {S['ficha'][sym]}", flush=True)
    S["api"] = API
    # ---------------- principal
    o = correr(mod, cargas, banco.DESLIZ)
    P = resumen(o)
    if P["n"]:
        P["p_dias"], nl = p_dias(o, series)
        P["E_nulo_dias_pct"] = 100 * nl
        mon = {s: resumen(g) for s, g in o.groupby("coin")}
        ok = {s: m for s, m in mon.items() if m["n"] >= 5}
        P["monedas_con_5"] = len(ok)
        P["monedas_E_pos"] = sum(1 for m in ok.values() if m["E_pct"] > 0)
        S["por_moneda"] = mon
        S["informativo"] = informativo(o, series)
        S["informativo"]["desliz_0.0003"] = resumen(correr(mod, cargas, 0.0003))
    S["principal"] = P
    # ---------------- veredicto pre-registrado
    if not P["n"] or P["n"] < 100 or P["dias_evento"] < 30:
        v = "NO CONCLUYENTE (muestra)"
    elif P["E_pct"] <= 0 or P["p_dias"] >= 0.20:
        v = "SE CAE"
    elif (P["PF"] or 0) >= 1.10 and P["p_dias"] < 0.05 and P["monedas_con_5"] and P["monedas_E_pos"] / P["monedas_con_5"] >= 0.60:
        v = "SE SOSTIENE"
    else:
        v = "NO CONCLUYENTE"
    S["veredicto"] = v
    # ---------------- referencia: las 8 del laboratorio en el mismo tramo (no decide)
    lab = {}
    for sym in OCHO:
        df = banco._cargar("4h", sym)
        df = df[df["t"] < T1].reset_index(drop=True)
        from estrategias import datos
        fu = datos.cargar_funding(sym)
        lab[sym] = (df, fu[fu["t"] < T1].reset_index(drop=True))
    S["referencia_8_lab"] = resumen(correr(mod, lab, banco.DESLIZ))
    S["segundos"] = time.time() - t_ini
    SALIDA.with_suffix(".json").write_text(json.dumps(S, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    o.to_csv(SALIDA.with_name(SALIDA.name + "_ops.csv"), index=False)
    print("PRINCIPAL", json.dumps(P, ensure_ascii=False), flush=True)
    print("VEREDICTO", v, f"{S['segundos']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
