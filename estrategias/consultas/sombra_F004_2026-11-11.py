"""Seguimiento EN SOMBRA de F004 (sin firma, solo lectura, nada se aplica). Reglas congeladas: hipotesis/F004_reclamo.py
con la variante central {"n":30,"m":6,"q":4}, el mismo motor (`motor.simular`).

Modos (desde codex_v41/, PYTHONPATH="D:/codex_v41_deps;."):
  --universo       elige entre las 25 monedas de la réplica las que cumplen status TRADING y quoteVolume 24h >= 5 M USDT
  --prueba         (solo entrenamiento) valida el camino «con calentamiento corto» contra la corrida con toda la historia
  --agrupamiento   (solo entrenamiento) operaciones por días independientes y lo que habría visto el árbitro
  (sin banderas)   modo «adelante»: velas cerradas recientes, SOLO operaciones con entrada >= INICIO_MS

Ceguera: en entrenamiento todo se corta a t < WF. En «adelante» las velas de calentamiento no se guardan, y se descartan las
señales cuya barra cierra antes de INICIO ANTES de simular (el seguimiento arranca en INICIO: lo anterior no existe).
"""
import argparse, hashlib, json, math, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
from estrategias import banco, criterio, datos, metricas
from estrategias.motor import simular

AQUI = Path(__file__).resolve().parent
HIPO = AQUI.parent / "hipotesis" / "F004_reclamo.py"
DATOS_REPLICA = AQUI / "datos_replica"
INICIO_MS = int(datetime(2026, 11, 11, 8, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
CAL = 400
H4 = 14_400_000
CENTRAL = {"n": 30, "m": 6, "q": 4}
WF_MS = int(banco.WF.timestamp() * 1000)
COSTO = banco.COSTO
OCHO = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "LTCUSDT", "BCHUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT"]
VOL_MIN = 5_000_000
SEMILLA = 11
REPS = 500
FAPI = datos.FAPI


def fecha(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


def dia(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")


def cargar_regla():
    sha = hashlib.sha256(HIPO.read_bytes()).hexdigest()
    ent = [c for c in banco.catalogo() if c["nombre"] == "F004_reclamo"]
    if not ent or ent[0]["sha256"] != sha:
        sys.exit(f"ABORTA: sha256 de F004_reclamo.py ({sha[:12]}) no coincide con el catálogo")
    mod = banco.cargar_modulo(HIPO)
    assert banco._ficha(mod, HIPO)["variantes"][0] == CENTRAL
    return mod, sha


# ------------------------------------------------------------------ datos de entrenamiento
_cache = {}


def entrenamiento(sym):
    """(df, fund) cortados a t < WF: CSV de la réplica para las nuevas, cargador del laboratorio para las 8."""
    if sym in _cache:
        return _cache[sym]
    if sym in OCHO:
        df = banco._cargar("4h", sym)
        df = df[df["t"] < WF_MS].reset_index(drop=True)
        fu = datos.cargar_funding(sym)
        fu = fu[fu["t"] < WF_MS].reset_index(drop=True)
    else:
        df = pd.read_csv(DATOS_REPLICA / f"{sym}_4h.csv")
        fu = pd.read_csv(DATOS_REPLICA / f"{sym}_funding.csv")
        assert df["t"].max() < WF_MS and fu["t"].max() < WF_MS
    _cache[sym] = (df, fu)
    return _cache[sym]


def nuevas_replica():
    j = json.loads((AQUI / "replica_F004_monedas_2026-11-11.json").read_text(encoding="utf-8"))
    return j["elegidas"]


def universo_guardado():
    f = AQUI / "sombra_F004_universo.json"
    return json.loads(f.read_text(encoding="utf-8"))["entran"] if f.is_file() else None


def filtrar_senales(df, sen, desde_ms):
    """Solo señales cuya barra CIERRA en o después de desde_ms (la entrada es la apertura siguiente)."""
    t = df["t"].to_numpy(np.int64)
    return [s for s in sen if t[s.i] + H4 >= desde_ms]


# ------------------------------------------------------------------ series para el azar
def serie(df, fu):
    t = df["t"].to_numpy(np.int64)
    if len(fu):
        ft, fr = fu["t"].to_numpy(np.int64), fu["rate"].to_numpy(float)
        o_ = np.argsort(ft, kind="stable")
        ft, fr = ft[o_], fr[o_]
        acum = np.concatenate([[0.0], np.cumsum(fr)])
        F = acum[np.searchsorted(ft, t, side="right")]
    else:
        F = np.zeros(len(t))
    return {"t": t, "o": df["o"].to_numpy(float), "c": df["c"].to_numpy(float), "F": F}


def p_nulo(ops, series, t_ini, t_fin, modo, reps=REPS, seed=SEMILLA):
    """p de una cola de la media por operación. ops: coin, t_entrada, dur, dir, neto, dia.
    modo 'indep': cada operación se reubica al azar por separado (misma moneda y duración) entre t_ini y t_fin.
    modo 'dias': las operaciones del mismo día UTC se reubican JUNTAS a un mismo instante al azar."""
    if len(ops) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    k = len(ops)
    rets = np.zeros((reps, k))

    def ret(coin, e, dur, d):
        S = series[coin]
        return d * (S["c"][e + dur] / S["o"][e] - 1) - COSTO - d * (S["F"][e + dur] - S["F"][e])

    ops = ops.reset_index(drop=True)
    if modo == "indep":
        for r in range(k):
            S = series[ops.at[r, "coin"]]
            lo = int(np.searchsorted(S["t"], t_ini))
            hi = int(np.searchsorted(S["t"], t_fin, side="right")) - 1 - int(ops.at[r, "dur"])
            hi = max(hi, lo)
            e = rng.integers(lo, hi + 1, size=reps)
            rets[:, r] = ret(ops.at[r, "coin"], e, int(ops.at[r, "dur"]), int(ops.at[r, "dir"]))
    else:
        for _, g in ops.groupby("dia"):
            tlo, thi = t_ini, np.inf
            for r in g.index:
                S = series[ops.at[r, "coin"]]
                tlo = max(tlo, int(S["t"][0]))
                ult = int(np.searchsorted(S["t"], t_fin, side="right")) - 1
                thi = min(thi, int(S["t"][ult]) - int(ops.at[r, "dur"]) * H4)
            tlo_g = -(-tlo // H4) * H4
            thi = max(thi, tlo_g)
            T = tlo_g + rng.integers(0, (int(thi) - tlo_g) // H4 + 1, size=reps) * H4
            for r in g.index:
                S = series[ops.at[r, "coin"]]
                e = np.searchsorted(S["t"], T)
                dur = int(ops.at[r, "dur"])
                e = np.minimum(e, len(S["t"]) - 1 - dur)
                rets[:, r] = ret(ops.at[r, "coin"], e, dur, int(ops.at[r, "dir"]))
    real = float(ops["neto"].mean())
    return float((rets.mean(axis=1) >= real).mean())


def a_ops(coin, grupo, ops):
    if not len(ops):
        return pd.DataFrame(columns=["coin", "grupo", "t_entrada", "t_salida", "dir", "neto", "motivo", "dur", "dia"])
    d = pd.DataFrame({"coin": coin, "grupo": grupo, "t_entrada": ops["t_entrada"], "t_salida": ops["t_salida"],
                      "dir": ops["dir"], "neto": ops["neto"], "motivo": ops["motivo"],
                      "dur": ops["i_salida"] - ops["i_entrada"]})
    d["dia"] = d["t_entrada"].map(dia)
    return d


def medias_diarias(ops):
    return ops.groupby("dia")["neto"].mean()


# ================================================================== MODO --universo
def modo_universo():
    nuevas = nuevas_replica()
    info = json.loads(json.dumps(datos._get(f"{FAPI}/fapi/v1/exchangeInfo")))
    status = {x["symbol"]: x["status"] for x in info["symbols"]}
    tk = {x["symbol"]: float(x["quoteVolume"]) for x in datos._get(f"{FAPI}/fapi/v1/ticker/24hr")}
    entran, fuera = [], []
    for s in nuevas:
        st, v = status.get(s, "AUSENTE"), tk.get(s, 0.0)
        if st == "TRADING" and v >= VOL_MIN:
            entran.append(s)
        else:
            fuera.append({"simbolo": s, "status": st, "quoteVolume24h": v,
                          "motivo": ("status " + st) if st != "TRADING" else f"volumen {v:,.0f} < {VOL_MIN:,}"})
    out = {"fecha_corrida": fecha(int(time.time() * 1000)), "regla": f"status == TRADING y quoteVolume 24h >= {VOL_MIN:,} USDT",
           "entran": entran, "volumen_entran": {s: tk.get(s) for s in entran}, "fuera": fuera,
           "originales": {s: {"status": status.get(s), "quoteVolume24h": tk.get(s)} for s in OCHO}}
    (AQUI / "sombra_F004_universo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"entran {len(entran)} de {len(nuevas)}; fuera: " + "; ".join(f"{x['simbolo']} ({x['motivo']})" for x in fuera))
    for s in entran:
        print(f"  {s:10} {tk[s]/1e6:10.1f} M")
    for s in OCHO:
        print(f"  [orig] {s:10} {status.get(s)} {tk.get(s, 0)/1e6:10.1f} M")


# ================================================================== MODO --prueba
def modo_prueba(inicio="2023-07-01"):
    mod, _ = cargar_regla()
    y_, m_, d_ = (int(x) for x in inicio.split("-"))
    ini = int(datetime(y_, m_, d_, tzinfo=timezone.utc).timestamp() * 1000)
    suf = "" if inicio == "2023-07-01" else "_" + inicio
    uni = universo_guardado() or nuevas_replica()
    res, txt = {}, []
    clave = lambda o: sorted(zip(o["t_entrada"], o["t_salida"], o["dir"], o["motivo"], np.round(o["neto"], 9)))
    for sym in uni + OCHO:
        df, fu = entrenamiento(sym)
        i0 = int(np.searchsorted(df["t"].to_numpy(), ini))
        ds = df.iloc[max(0, i0 - CAL):].reset_index(drop=True)
        sen_s = filtrar_senales(ds, mod.senales(ds, **CENTRAL), ini)
        sen_f = filtrar_senales(df, mod.senales(df, **CENTRAL), ini)
        sen_f_sin = mod.senales(df, **CENTRAL)
        o_s = simular(ds, sen_s, fu, desliz=banco.DESLIZ)
        o_f = simular(df, sen_f, fu, desliz=banco.DESLIZ)
        o_fs = simular(df, sen_f_sin, fu, desliz=banco.DESLIZ)
        o_s = o_s[o_s["t_entrada"] >= ini] if len(o_s) else o_s
        o_f = o_f[o_f["t_entrada"] >= ini] if len(o_f) else o_f
        o_fs = o_fs[o_fs["t_entrada"] >= ini] if len(o_fs) else o_fs
        ks, kf, kfs = clave(o_s) if len(o_s) else [], clave(o_f) if len(o_f) else [], clave(o_fs) if len(o_fs) else []
        solo_s = [x for x in ks if x not in kf]
        solo_f = [x for x in kf if x not in ks]
        solo_fs = [x for x in kfs if x not in kf]
        solo_f2 = [x for x in kf if x not in kfs]
        res[sym] = {"n_corto": len(ks), "n_completa_filtrada": len(kf), "n_completa_sin_filtro": len(kfs),
                    "barras_corto": len(ds), "coinciden": len(ks) - len(solo_s),
                    "solo_corto": solo_s, "solo_completa": solo_f,
                    "dif_cadena_solo_sin_filtro": solo_fs, "dif_cadena_solo_filtrada": solo_f2}
        txt.append(f"{sym:10} corto n={len(ks):3d} completa(filtrada) n={len(kf):3d} coinciden={len(ks)-len(solo_s):3d} "
                   f"| solo corto={len(solo_s)} solo completa={len(solo_f)} | completa sin filtro n={len(kfs)} (difiere de la filtrada en {len(solo_fs)+len(solo_f2)})")
        for x in solo_s + solo_f:
            txt.append(f"     DIF {x}")
    tot = {"corto": sum(r["n_corto"] for r in res.values()), "completa": sum(r["n_completa_filtrada"] for r in res.values()),
           "coinciden": sum(r["coinciden"] for r in res.values())}
    txt.append(f"TOTAL: corto={tot['corto']} completa={tot['completa']} coinciden={tot['coinciden']}")
    print("\n".join(txt))
    (AQUI / f"sombra_F004_prueba{suf}.json").write_text(json.dumps({"inicio_prueba": fecha(ini), "cal": CAL, "total": tot, "monedas": res},
                                                              indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (AQUI / f"sombra_F004_prueba{suf}.txt").write_text("PRUEBA (solo entrenamiento): ventana desde "+inicio+" con calentamiento CAL=400 barras contra historia completa\n"
                                                 "(ambas con las señales filtradas a la ventana; la última columna cuantifica el efecto de la cadena de posiciones sin filtro)\n"
                                                 + "\n".join(txt), encoding="utf-8")


# ================================================================== MODO adelante
def bajar_funding_vivo(sym, desde_ms):
    filas, ini = [], desde_ms
    while True:
        lote = datos._get(f"{FAPI}/fapi/v1/fundingRate?symbol={sym}&startTime={ini}&limit=1000")
        if not lote:
            break
        filas += [[int(x["fundingTime"]), float(x["fundingRate"])] for x in lote]
        ini = int(lote[-1]["fundingTime"]) + 1
        if len(lote) < 1000:
            break
        time.sleep(0.2)
    return pd.DataFrame(filas, columns=["t", "rate"])


def bajar_klines_vivo(sym, desde_ms):
    """Velas 4h CERRADAS desde desde_ms hasta ahora, paginando de a 1500 (criterio.klines devuelve solo las cerradas)."""
    partes, ini = [], desde_ms
    while True:
        lote = criterio.klines(sym, "4h", 1500, desde_ms=ini)
        if not len(lote):
            break
        partes.append(lote)
        ini = int(lote["t"].iloc[-1]) + H4
        if len(lote) < 1500:
            break
        time.sleep(0.25)
    if not partes:
        return pd.DataFrame(columns=["t", "o", "h", "l", "c", "vol", "tbuy"])
    return pd.concat(partes, ignore_index=True).drop_duplicates("t").sort_values("t").reset_index(drop=True)


def modo_adelante():
    t0 = time.time()
    mod, sha = cargar_regla()
    nuevas = universo_guardado()
    if nuevas is None:
        sys.exit("falta sombra_F004_universo.json: correr --universo primero")
    desde = INICIO_MS - CAL * H4
    filas, errores, abiertas, series = [], [], [], {}
    for grupo, lista in (("nueva", nuevas), ("original", OCHO)):
        for sym in lista:
            try:
                df = bajar_klines_vivo(sym, desde)
                fu = bajar_funding_vivo(sym, desde)
                if len(df) < 100:
                    errores.append((sym, f"solo {len(df)} velas")); continue
                sen = filtrar_senales(df, mod.senales(df, **CENTRAL), INICIO_MS)
                ops = simular(df, sen, fu, desliz=banco.DESLIZ)
                if len(ops):
                    ops = ops[ops["t_entrada"] >= INICIO_MS]
                series[sym] = serie(df, fu)
                for _, o in ops.iterrows():
                    if o["motivo"] == "FIN":
                        abiertas.append((sym, int(o["t_entrada"])))
                        continue
                    filas.append({"moneda": sym, "grupo": grupo, "t_entrada": int(o["t_entrada"]), "t_salida": int(o["t_salida"]),
                                  "dir": int(o["dir"]), "neto": float(o["neto"]), "motivo": o["motivo"],
                                  "dur": int(o["i_salida"] - o["i_entrada"])})
            except Exception as e:                                        # noqa
                errores.append((sym, f"{type(e).__name__}: {e}"))
            time.sleep(0.25)
    ops = pd.DataFrame(filas, columns=["moneda", "grupo", "t_entrada", "t_salida", "dir", "neto", "motivo", "dur"])
    ops.drop(columns="dur").to_csv(AQUI / "sombra_F004_ops.csv", index=False)
    ahora = int(time.time() * 1000)
    L = [f"SEGUIMIENTO EN SOMBRA F004 (sha256 regla {sha[:12]}) - corrida {fecha(ahora)} UTC",
         f"INICIO pre-registrado: {fecha(INICIO_MS)} UTC; calentamiento {CAL} barras (no guardado); variante {CENTRAL}",
         f"Universo: {len(nuevas)} nuevas ({', '.join(nuevas)}) + 8 originales", f"Errores: {errores or 'ninguno'}",
         f"Operaciones cerradas desde INICIO: {len(ops)}; abiertas al corte (excluidas): {abiertas or 'ninguna'}"]
    if ahora < INICIO_MS:
        L.append(f"AVISO: la corrida es ANTERIOR a INICIO ({(INICIO_MS - ahora)/3.6e6:.1f} h antes): 0 operaciones es lo esperado.")
    if len(ops):
        ops = ops.assign(dia=ops["t_entrada"].map(dia), coin=ops["moneda"])
        for g, d in [("TODAS", ops)] + [(k, ops[ops["grupo"] == k]) for k in ("nueva", "original")]:
            if not len(d):
                continue
            md = d.groupby("dia")["neto"].mean()
            L.append(f"[{g}] n={len(d)} dias_distintos={d['dia'].nunique()} E/op={d['neto'].mean()*100:+.3f}% media_de_medias_diarias={md.mean()*100:+.3f}%")
            if d["dia"].nunique() >= 5:
                pi = p_nulo(d.reset_index(drop=True), series, INICIO_MS, max(int(S['t'][-1]) for S in series.values()), "dias")
                L.append(f"   p_dias={pi:.3f}")
    else:
        L.append("Sin operaciones desde INICIO: nada que medir todavía.")
    L.append(f"Segundos: {time.time() - t0:.1f}")
    (AQUI / "sombra_F004_informe.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


# ================================================================== MODO --agrupamiento
def construir_entrenamiento(mod, monedas):
    partes, series = [], {}
    for sym in monedas:
        df, fu = entrenamiento(sym)
        ops = simular(df, mod.senales(df, **CENTRAL), fu, desliz=banco.DESLIZ)
        partes.append(a_ops(sym, "original" if sym in OCHO else "nueva", ops))
        series[sym] = serie(df, fu)
    ops = pd.concat([p for p in partes if len(p)], ignore_index=True)
    ops = ops.sort_values(["t_entrada", "coin"]).reset_index(drop=True)
    return ops, series


def analizar(ops, series, nombre, E_ref):
    R = {"nombre": nombre, "n_total": len(ops), "E_ref_pct": E_ref * 100}
    L = [f"=== CONJUNTO: {nombre} (monedas={ops['coin'].nunique()}, n={len(ops)}, E conjunta={ops['neto'].mean()*100:+.3f}%) ==="]
    ops = ops.copy()
    ops["anio"] = pd.to_datetime(ops["t_entrada"], unit="ms", utc=True).dt.year
    # (a)
    L.append("\n(a) POR ANIO")
    L.append("anio    n  dias_distintos  ops_por_dia_evento(mediana/p90/max)  ops_por_semana(prom. anual)  semanas_con_ops")
    ra = {}
    for a, g in ops.groupby("anio"):
        pd_ = g.groupby("dia").size()
        sem = pd.to_datetime(g["t_entrada"], unit="ms", utc=True).dt.strftime("%G-%V").nunique()
        ra[int(a)] = {"n": len(g), "dias": int(pd_.size), "mediana": float(pd_.median()), "p90": float(pd_.quantile(0.9)),
                      "max": int(pd_.max()), "ops_semana": len(g) / 52.18, "semanas_con_ops": sem}
        L.append(f"{a} {len(g):4d} {pd_.size:10d} {pd_.median():22.1f}/{pd_.quantile(0.9):.1f}/{pd_.max():<5d} {len(g)/52.18:18.2f} {sem:14d}")
    R["a"] = ra
    # (b)
    starts = [("2020-07-01", 2020, 7, 1), ("2021-01-01", 2021, 1, 1), ("2022-01-01", 2022, 1, 1), ("2023-01-01", 2023, 1, 1)]
    L.append("\n(b) LO QUE HABRIA VISTO EL ARBITRO (ops ordenadas por entrada; ventana del azar = [inicio, max t_salida de las k ops])")
    L.append("inicio       k  fecha_k          dias_en_k  E_media%   p_indep  p_dias")
    rb = []
    for nm, y, m, d in starts:
        ini = int(datetime(y, m, d, tzinfo=timezone.utc).timestamp() * 1000)
        o = ops[ops["t_entrada"] >= ini].reset_index(drop=True)
        for k in (30, 60, 120, 200):
            if len(o) < k:
                L.append(f"{nm}  {k:3d}  no se llega antes de WF (n={len(o)})")
                rb.append({"inicio": nm, "k": k, "llega": False}); continue
            s = o.iloc[:k].reset_index(drop=True)
            fin = int(s["t_salida"].max())
            pi = p_nulo(s, series, ini, fin, "indep")
            pdd = p_nulo(s, series, ini, fin, "dias")
            L.append(f"{nm}  {k:3d}  {fecha(int(s['t_entrada'].iloc[-1]))}  {s['dia'].nunique():6d}  {s['neto'].mean()*100:+8.3f}  {pi:8.3f} {pdd:7.3f}")
            rb.append({"inicio": nm, "k": k, "llega": True, "fecha": fecha(int(s['t_entrada'].iloc[-1])), "dias": int(s["dia"].nunique()),
                       "E": float(s["neto"].mean() * 100), "p_indep": pi, "p_dias": pdd})
    R["b"] = rb
    # (c) y (d)
    L.append("\n(c) POR DIAS-EVENTO (ops hasta el fin del dia k-esimo con operaciones) y (d) z por dias contra E_ref")
    L.append(f"E_ref (entrenamiento conjunto) = {E_ref*100:+.3f}%")
    L.append("inicio       dias  fecha_dia_k  n_ops  media_de_medias_diarias%  p_dias   z_vs_Eref   z_vs_0")
    rc = []
    for nm, y, m, d in starts:
        ini = int(datetime(y, m, d, tzinfo=timezone.utc).timestamp() * 1000)
        o = ops[ops["t_entrada"] >= ini].reset_index(drop=True)
        dias_ord = list(dict.fromkeys(o["dia"]))
        for kd in (20, 40, 60, 80):
            if len(dias_ord) < kd:
                L.append(f"{nm}  {kd:4d}  no se llega antes de WF (dias={len(dias_ord)})")
                rc.append({"inicio": nm, "dias": kd, "llega": False}); continue
            ult = dias_ord[kd - 1]
            s = o[o["dia"] <= ult].reset_index(drop=True)
            md = medias_diarias(s)
            fin = int(s["t_salida"].max())
            pdd = p_nulo(s, series, ini, fin, "dias")
            sd = md.std(ddof=1)
            z = (md.mean() - E_ref) / (sd / math.sqrt(len(md))) if sd > 0 else float("nan")
            z0 = md.mean() / (sd / math.sqrt(len(md))) if sd > 0 else float("nan")
            L.append(f"{nm}  {kd:4d}  {ult}  {len(s):5d}  {md.mean()*100:+14.3f}  {pdd:12.3f} {z:+10.2f} {z0:+8.2f}")
            rc.append({"inicio": nm, "dias": kd, "llega": True, "fecha": ult, "n_ops": len(s), "media_medias_pct": float(md.mean() * 100),
                       "p_dias": pdd, "z_vs_Eref": float(z), "z_vs_0": float(z0)})
    R["c"] = rc
    return R, L


def modo_agrupamiento():
    mod, _ = cargar_regla()
    uni = universo_guardado()
    n25 = nuevas_replica()
    conjuntos = [("33 monedas (25 nuevas de la réplica + 8)", n25 + OCHO)]
    if uni is not None and set(uni) != set(n25):
        conjuntos.append((f"universo ({len(uni)} nuevas con volumen) + 8", uni + OCHO))
    salida, txt = {}, []
    for nombre, mon in conjuntos:
        ops, series = construir_entrenamiento(mod, mon)
        E_ref = float(ops["neto"].mean())
        R, L = analizar(ops, series, nombre, E_ref)
        salida[nombre] = R
        txt += L + [""]
        print("\n".join(L), flush=True)
    (AQUI / "sombra_F004_agrupamiento.json").write_text(json.dumps(salida, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    cab = ("AGRUPAMIENTO DE F004 central (solo entrenamiento, t < 2024-01). Azar: 500 repeticiones, semilla 11, retorno = c[salida]/o[entrada]-1-COSTO-funding.\n"
           "p_indep: cada operacion se reubica por separado (misma moneda y duracion). p_dias: las del mismo dia UTC se reubican juntas.\n\n")
    (AQUI / "sombra_F004_agrupamiento.txt").write_text(cab + "\n".join(txt), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--universo", action="store_true")
    ap.add_argument("--prueba", action="store_true")
    ap.add_argument("--agrupamiento", action="store_true")
    ap.add_argument("--inicio-prueba", default="2023-07-01")
    a = ap.parse_args()
    if a.universo:
        modo_universo()
    elif a.prueba:
        modo_prueba(a.inicio_prueba)
    elif a.agrupamiento:
        modo_agrupamiento()
    else:
        modo_adelante()
