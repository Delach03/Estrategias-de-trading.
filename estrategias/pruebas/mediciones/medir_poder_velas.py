"""30-nov (operador): «sacar la proporción del movimiento en la vela… cuando una es más grande que la otra, uno de
ellos tiene el poderío». Mide quién domina en las velas de 4h previas a cada entrada de F008v1, y si eso anticipa
algo en todo el mercado. Tres medidas en una ventana de N velas (1 día = 6, 5 días = 30), todas con signo:
+ = dominan los compradores, − = los vendedores.

- cuerpos:    (suma de cuerpos alcistas − suma de cuerpos bajistas) / suma de todos los cuerpos, en % del precio.
- agresion:   (volumen comprador taker − vendedor taker) / volumen total.
- eficiencia: cuánto mueve el precio cada lado por unidad de su volumen (como la regla de TradingView: % del
              tramo y su volumen): log(mov. alcista por volumen comprador / mov. bajista por volumen vendedor).

En las entradas de F008v1 se pone a favor o en contra de la dirección de la operación. Entrenamiento (< 2024) y 2024.

    python -X utf8 -B estrategias/pruebas/mediciones/medir_poder_velas.py <salida.json>
"""
import json, sys
import numpy as np, pandas as pd
from estrategias import banco, datos, pruebas
from estrategias.motor import simular

VAR = banco.cargar_modulo(pruebas.CARPETA / "F008v1_cohortes_5d.py")
P = {"q": 0.90, "w": 120, "k_tr": 0.0}
MS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)
VENTANAS = {"entrenamiento": (0, MS("2024-01-01")), "2024": (MS("2024-01-01"), MS("2025-01-01"))}
N = {"1d": 6, "5d": 30}


def poder(df):
    o, c, v, tb = (df[k].to_numpy(float) for k in ("o", "c", "vol", "tbuy"))
    cuerpo = (c - o) / o
    sube, baja = np.clip(cuerpo, 0, None), np.clip(-cuerpo, 0, None)
    vs = np.clip(v - tb, 0, None)
    out = {}
    for k, n in N.items():
        r = lambda x: pd.Series(x).rolling(n).sum().to_numpy()
        S, B, TB, TS, V = r(sube), r(baja), r(tb), r(vs), r(v)
        out[f"cuerpos_{k}"] = np.where(S + B > 0, (S - B) / (S + B), np.nan)
        out[f"agresion_{k}"] = np.where(V > 0, (TB - TS) / V, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"eficiencia_{k}"] = np.log((S / TB) / (B / TS))
    return pd.DataFrame(out).replace([np.inf, -np.inf], np.nan)


def tercios(x, y, cortes):
    g = pd.cut(x, cortes, labels=["en contra", "parejo", "a favor"])
    return {str(k): {"n": int(len(z)), "r_medio": float(z.mean()) if len(z) else None} for k, z in y.groupby(g, observed=False)}


out = {"entradas": {}, "mercado": {}}
for nombre, (desde, hasta) in VENTANAS.items():
    filas, merc = [], []
    for sym in banco.MONEDAS:
        df = banco._cargar("4h", sym)
        df = df[df["t"] < hasta].reset_index(drop=True)
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < hasta].reset_index(drop=True)
        t = df["t"].to_numpy(np.int64)
        pw = poder(df)
        sen = [s for s in VAR.senales(df, **P) if s.i + 1 < len(df) and t[s.i + 1] >= desde]
        ops = simular(df, sen, fund, desliz=banco.DESLIZ)
        if len(ops):
            x = pw.iloc[ops["i_senal"].to_numpy(int)].reset_index(drop=True).mul(ops["dir"].to_numpy(), axis=0)
            filas.append(pd.concat([ops[["r"]].reset_index(drop=True), x], axis=1))
        o, c = df["o"].to_numpy(float), df["c"].to_numpy(float)
        y = np.full(len(df), np.nan)
        y[:-30] = c[30:] / o[1:len(df) - 29] - 1                        # entrar en la apertura siguiente, 5 días
        m = pd.concat([pw, pd.Series(y, name="y5d")], axis=1)[t >= desde]
        merc.append(m)
    E, M = pd.concat(filas, ignore_index=True), pd.concat(merc, ignore_index=True)
    if nombre == "entrenamiento":          # los cortes salen del entrenamiento y se aplican igual a 2024
        CORTES = {col: [float(q) for q in np.nanquantile(E[col], [1 / 3, 2 / 3])] for col in pw.columns}
    out["entradas"][nombre] = {col: tercios(E[col], E["r"], [-np.inf, *CORTES[col], np.inf]) for col in pw.columns}
    out["entradas"][nombre]["_cortes"] = CORTES
    out["mercado"][nombre] = {col: float(M[col].corr(M["y5d"])) for col in pw.columns}
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
for w in out["entradas"]:
    print("==", w)
    for col, v in out["entradas"][w].items():
        if col != "_cortes":
            print(f"{col:15s}", {k: (z["n"], round(z["r_medio"], 3)) for k, z in v.items()}, "| r mercado 5d", round(out["mercado"][w][col], 3))
