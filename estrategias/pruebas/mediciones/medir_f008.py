"""Medición descriptiva de la señal de F008 SOLO en entrenamiento (< 2024-01-01). No escribe en el proyecto."""
import json, sys
import numpy as np, pandas as pd
from estrategias import banco, metricas
from estrategias.f1 import WF
M = banco.cargar_modulo(banco.HIPOTESIS / 'F008_cohortes.py')

WF_MS = int(WF.timestamp() * 1000)
W, Q, VP = 120, 0.90, M.VENTANA_PCT
H = {"24h": 6, "5d": 30}

d1 = banco._cargar("1d", "BTCUSDT"); d1 = d1[d1["t"] < WF_MS].reset_index(drop=True)

def reg(x, y):
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
    if len(x) < 30: return None
    cov = (x * y).mean() - x.mean() * y.mean(); vx = x.var(); vy = y.var()
    r = cov / np.sqrt(vx * vy); return {"n": int(len(x)), "b1": cov / vx, "r": r, "r2": r * r}

def cruces(s):
    alto = s.rolling(VP, min_periods=VP // M.MIN_P).quantile(Q).shift(1)
    bajo = s.rolling(VP, min_periods=VP // M.MIN_P).quantile(1 - Q).shift(1)
    a, b = s >= alto, s <= bajo
    return (a & ~a.shift(1, fill_value=False)).to_numpy(), (b & ~b.shift(1, fill_value=False)).to_numpy()

cob, corr, filas_bar, filas_ev = [], [], [], []
for sym in banco.MONEDAS:
    df = banco._cargar("4h", sym); df = df[df["t"] < WF_MS].reset_index(drop=True)
    anio = pd.to_datetime(df["t"], unit="ms", utc=True).dt.year
    for a, g in df.groupby(anio):
        cob.append({"m": sym[:-4], "a": int(a), "plata": g["largos_top_posicion"].notna().mean(),
                    "cabezas": g["largos_cuentas"].notna().mean()})
    p, c_ = df["largos_top_posicion"], df["largos_cuentas"]
    zp, zc = M._tipificar(p, W), M._tipificar(c_, W)
    br = zp - zc
    ok = p.notna() & c_.notna()
    corr.append({"m": sym[:-4], "n": int(ok.sum()), "r_nivel": float(p[ok].corr(c_[ok])),
                 "r_z": float(zp.corr(zc)), "r_cambio": float(p.diff(6).corr(c_.diff(6)))})
    o, c = df["o"].to_numpy(float), df["c"].to_numpy(float)
    n = len(df)
    fw = {}
    for k, hh in H.items():
        y = np.full(n, np.nan); idx = np.arange(n - hh)
        y[idx] = c[idx + hh] / o[idx + 1] - 1; fw[k] = y
    oi = df["oi"].to_numpy(float)
    oi_sube = np.full(n, np.nan); oi_sube[6:] = (oi[6:] / oi[:-6] - 1) > 0
    oi_sube[6:][~np.isfinite(oi[6:] / oi[:-6])] = np.nan
    t1 = pd.Series(np.r_[df["t"].to_numpy()[1:], 0])
    tramo = metricas.tramo_90d(t1, d1).to_numpy()
    filas_bar.append(pd.DataFrame({"m": sym[:-4], "br": br, "zp": zp, "zc": zc, "y24": fw["24h"], "y5d": fw["5d"],
                                   "tramo": tramo, "anio": anio}))
    for nombre, s in (("brecha", br), ("solo_plata", zp), ("solo_cabezas_inv", -zc)):
        L, S = cruces(s)
        for i in np.flatnonzero(L | S):
            if i + 1 >= n: continue
            d = 1 if L[i] else -1
            filas_ev.append({"senal": nombre, "m": sym[:-4], "dir": d, "y24": d * fw["24h"][i], "y5d": d * fw["5d"][i],
                             "base24": d * np.nanmean(fw["24h"]), "base5d": d * np.nanmean(fw["5d"]),
                             "tramo": tramo[i], "oi_sube": oi_sube[i], "anio": int(anio[i])})

B = pd.concat(filas_bar, ignore_index=True); E = pd.DataFrame(filas_ev)
out = {}
cb = pd.DataFrame(cob)
out["cobertura"] = cb.groupby("a")[["plata", "cabezas"]].mean().round(3).to_dict("index")
out["correlacion"] = pd.DataFrame(corr).round(3).to_dict("records")
out["regresion"] = {f"{x}->{y}": reg(B[x].to_numpy(float), B[y].to_numpy(float)) for x in ("br", "zp", "zc") for y in ("y24", "y5d")}
out["regresion_por_tramo"] = {t: {y: reg(g["br"].to_numpy(float), g[y].to_numpy(float)) for y in ("y24", "y5d")}
                              for t, g in B.groupby("tramo")}
def ev(g):
    return {"n": int(len(g)), "y24": g["y24"].mean(), "med24": g["y24"].median(), "exc24": (g["y24"] - g["base24"]).mean(),
            "y5d": g["y5d"].mean(), "med5d": g["y5d"].median(), "exc5d": (g["y5d"] - g["base5d"]).mean(),
            "pos5d": (g["y5d"] > 0).mean()}
out["eventos"] = {s: ev(g) for s, g in E.groupby("senal")}
Eb = E[E["senal"] == "brecha"]
out["brecha_por_lado"] = {int(d): ev(g) for d, g in Eb.groupby("dir")}
out["brecha_por_tramo"] = {t: ev(g) for t, g in Eb.groupby("tramo")}
out["brecha_por_oi"] = {str(k): ev(g) for k, g in Eb.groupby(Eb["oi_sube"].map({1.0: "oi_sube", 0.0: "oi_baja"}))}
out["brecha_tramo_x_oi"] = {f"{t}|{k}": ev(g) for (t, k), g in Eb.groupby([Eb["tramo"], Eb["oi_sube"].map({1.0: "sube", 0.0: "baja"})])}
out["brecha_por_anio"] = {int(a): ev(g) for a, g in Eb.groupby("anio")}
out["brecha_por_moneda"] = {m: ev(g) for m, g in Eb.groupby("m")}
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print("ok", len(B), len(E))
