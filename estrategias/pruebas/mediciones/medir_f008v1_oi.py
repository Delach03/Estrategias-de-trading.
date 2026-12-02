"""30-nov (operador): «filtro de OI subiendo» para F008v1. Antes de armar la variante, mide en las entradas de
F008v1 cómo cambia el resultado según lo que hizo el interés abierto (oi) antes de la señal: cambio en 6 barras
(24 h) y en 12 (48 h), por signo y por tercios (cortes fijados en el entrenamiento y aplicados igual a 2024).
Además, por lado (largo/corto), porque «OI sube» con precio cayendo es otra cosa que con precio subiendo.

Primera versión (30-nov): entrenamiento (< 2024) y 2024. Segunda (30-nov, «que considere hasta fines de 2025»): año
por año 2023, 2024, 2025 y 2026 (hasta el 10-nov, entrada al papel de F008), con los cortes de tercios fijados en
2023–2025 (la ventana de la familia en `laboratorio_interno/familias.json`) y 2026 como validación.

    python -X utf8 -B estrategias/pruebas/mediciones/medir_f008v1_oi.py <salida.json>
"""
import json, sys
import numpy as np, pandas as pd
from estrategias import banco, datos, pruebas
from estrategias.motor import simular

VAR = banco.cargar_modulo(pruebas.CARPETA / "F008v1_cohortes_5d.py")
P = {"q": 0.90, "w": 120, "k_tr": 0.0}
MS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)
VENTANAS = {"2023": (MS("2023-01-01"), MS("2024-01-01")), "2024": (MS("2024-01-01"), MS("2025-01-01")),
            "2025": (MS("2025-01-01"), MS("2026-01-01")), "2026 (validación)": (MS("2026-01-01"), 1794313557665)}
CORTE_DE = ("2023", "2024", "2025")
H = (6, 12)
BTC: dict = {}


def grupo(x, r):
    return {"n": int(x.sum()), "r_medio": float(r.loc[x, "r"].mean()) if x.any() else None}


out, CORTES, TODAS = {}, {}, {}
for nombre, (desde, hasta) in VENTANAS.items():
    filas = []
    for sym in banco.MONEDAS:
        df = pruebas._carga("4h", sym, hasta, BTC.setdefault(hasta, {}))      # sin el corte de la reserva
        df = df[df["t"] < hasta].reset_index(drop=True)
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < hasta].reset_index(drop=True)
        t = df["t"].to_numpy(np.int64)
        sen = [s for s in VAR.senales(df, **P) if s.i + 1 < len(df) and t[s.i + 1] >= desde]
        ops = simular(df, sen, fund, desliz=banco.DESLIZ)
        if not len(ops):
            continue
        oi = df["oi"].to_numpy(float)
        i = ops["i_senal"].to_numpy(int)
        f = {"r": ops["r"].to_numpy(float), "dir": ops["dir"].to_numpy(int), "moneda": sym[:-4]}
        for h in H:
            prev = np.where(i - h >= 0, oi[np.clip(i - h, 0, None)], np.nan)
            f[f"oi_{h}"] = oi[i] / prev - 1
        filas.append(pd.DataFrame(f))
    TODAS[nombre] = pd.concat(filas, ignore_index=True)
POOL = pd.concat([TODAS[k] for k in CORTE_DE], ignore_index=True)
for h in H:                                    # los cortes salen de 2023–2025 y se aplican igual a cada año
    CORTES[h] = [float(q) for q in np.nanquantile(POOL[f"oi_{h}"], [1 / 3, 2 / 3])]
for nombre, E in [("2023-2025", POOL)] + list(TODAS.items()):
    res = {"n": int(len(E)), "r_medio": float(E["r"].mean()), "sin_dato_oi": int(E["oi_6"].isna().sum())}
    for h in H:
        x = E[f"oi_{h}"]
        g = pd.cut(x, [-np.inf, *CORTES[h], np.inf], labels=["baja", "medio", "sube fuerte"])
        res[f"oi_{h}"] = {
            "sube": grupo(x > 0, E), "baja": grupo(x <= 0, E),
            "tercios": {str(k): grupo(g == k, E) for k in g.cat.categories}, "cortes": CORTES[h],
            "por_lado": {lado: {"sube": grupo((x > 0) & (E["dir"] == d), E), "baja": grupo((x <= 0) & (E["dir"] == d), E)}
                         for lado, d in (("largo", 1), ("corto", -1))},
            "monedas_sube_mejor": int(sum(
                (E.loc[(E["moneda"] == m) & (x > 0), "r"].mean() > E.loc[(E["moneda"] == m) & (x <= 0), "r"].mean())
                for m in E["moneda"].unique())),
            "monedas": int(E["moneda"].nunique())}
    out[nombre] = res
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
for w, r in out.items():
    print("==", w, "n", r["n"], "R", round(r["r_medio"], 3), "sin oi", r["sin_dato_oi"])
    for h in H:
        z = r[f"oi_{h}"]
        print(f"  oi_{h}: sube {z['sube']} | baja {z['baja']} | monedas sube>baja {z['monedas_sube_mejor']}/{z['monedas']}")
        print("     tercios", {k: (v["n"], round(v["r_medio"], 3) if v["r_medio"] is not None else None) for k, v in z["tercios"].items()})
        print("     por lado", {l: {k: (v["n"], round(v["r_medio"], 3) if v["r_medio"] is not None else None) for k, v in q.items()} for l, q in z["por_lado"].items()})
