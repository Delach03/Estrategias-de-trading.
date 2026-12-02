import sys, math, difflib
from pathlib import Path
import numpy as np, pandas as pd
from estrategias import banco, datos, metricas
from estrategias.motor import simular
R = Path(r"G:\Mi unidad\Claude\Conexión Claude a Trading View\codex_v41\estrategias\consultas\borrador_F103\F103_reclamo_btc.py")
txt = R.read_text(encoding="utf-8")
print("revisar_codigo:", banco.revisar_codigo(txt))
# 2 parecido
mia = banco._estructura(txt); sims = []
for p in sorted(banco.HIPOTESIS.glob("F*.py")):
    s = difflib.SequenceMatcher(None, mia, banco._estructura(p.read_text(encoding="utf-8")), autojunk=False).ratio()
    sims.append((s, p.name))
sims.sort(reverse=True); print("n archivos", len(sims)); print("top3", sims[:3])
mod = banco.cargar_modulo(R); f = banco._ficha(mod, R); print("regimen", f["regimen"], "lado", banco.lado_de(f))
WF = banco.WF; wfms = int(WF.timestamp()*1000)
d1 = banco._cargar("1d", "BTCUSDT")
rng = np.random.default_rng(17)
pool = {k: [] for k in range(4)}; alto = []; nulos = []; porm = []
for sym in banco.MONEDAS:
    df = banco._cargar("4h", sym)
    df = df[df["t"] < wfms].reset_index(drop=True)
    fund = datos.cargar_funding(sym); fund = fund[fund["t"] < wfms].reset_index(drop=True)
    ok = banco.en_regimen(df["t"], d1, "ALCISTA")
    for k, p in enumerate(f["variantes"]):
        todas = [s for s in mod.senales(df, **p) if s.i + 1 < len(df) and ok[s.i + 1] and s.dir == 1]
        ops = simular(df, todas, fund, desliz=banco.DESLIZ)
        ops["moneda"] = sym[:-4]
        pool[k].append(ops)
        if k: continue
        alto.append(simular(df, todas, fund, desliz=banco.DESLIZ_ALTO))
        fila = {"moneda": sym[:-4], "n": len(ops)}
        if len(ops) >= 5:
            nl = banco._nulo(df, ops, 0, rng, ok[:len(df)], fund)
            nulos.append((ops["neto"].to_numpy(float), nl))
            fila.update(real=float(ops["neto"].mean()), nulo=float(nl.mean()), exceso=float(ops["neto"].mean()-nl.mean()))
        porm.append(fila)
print("\nVARIANTES")
for k, p in enumerate(f["variantes"]):
    ops = pd.concat([x for x in pool[k] if len(x)], ignore_index=True)
    r = metricas.resumen(ops)
    mon = ops.groupby("moneda")["neto"].mean()
    yr = ops.groupby(pd.to_datetime(ops["t_entrada"], unit="ms", utc=True).dt.year)["neto"].agg(["size", "mean"])
    print(k, p, f"n={r['n']} E={r['expectativa']*100:.3f}% PF={r['pf']:.3f} acierto={r['aciertos']*100:.1f}% SR/op={r['sr']:.4f} monedas E>0={(mon>0).sum()}/{len(mon)} (de {len(mon)} con ops)")
    print("   por año:", {int(y): (int(a), round(b*100, 3)) for y, (a, b) in yr.iterrows()})
    print("   por moneda n/E%:", {m: (int((ops.moneda==m).sum()), round(v*100,3)) for m, v in mon.items()})
    if k == 0:
        print("   salidas:", {m: (len(g), round(g['neto'].mean()*100,3)) for m, g in ops.groupby("motivo")})
real = np.concatenate([x for x, _ in nulos]); nl = np.concatenate([y for _, y in nulos], axis=1)
p = float((nl.mean(axis=1) >= real.mean()).mean())
print("\nPRINCIPAL p_nulo", p, "real medio %", real.mean()*100, "nulo medio %", nl.mean()*100)
for m in porm: print("  ", {k: (round(v*100,3) if isinstance(v, float) else v) for k, v in m.items()})
exc = [m for m in porm if "exceso" in m]; print("monedas con exceso>0:", sum(m["exceso"] > 0 for m in exc), "de", len(exc), "(banco pide >=6)")
a = pd.concat([x for x in alto if len(x)]); print("E desliz alto %", a["neto"].mean()*100, "PF", metricas.resumen(a)["pf"])
# 5 truncado
eth = banco._cargar("4h", "ETHUSDT"); eth = eth[eth["t"] < wfms].reset_index(drop=True)
p0 = f["variantes"][0]; full = mod.senales(eth, **p0); print("\nETH señales completas", len(full), "len", len(eth))
rr = np.random.default_rng(5); ok_all = True
for k in sorted(rr.integers(500, len(eth)-1, 5)):
    tr = mod.senales(eth.iloc[:k+1].reset_index(drop=True), **p0)
    a1 = [(s.i, s.dir, round(s.sl, 6), round(s.tp, 6)) for s in full if s.i < k]
    b1 = [(s.i, s.dir, round(s.sl, 6), round(s.tp, 6)) for s in tr if s.i < k]
    ok_all &= a1 == b1; print("corte", int(k), "antes:", len(a1), len(b1), a1 == b1)
print("TRUNCADO IDENTICO:", ok_all)
