# Diagnóstico 8-nov: PRO_TREND (Pine del operador) traducido a cripto 1h, SOLO ENTRENAMIENTO (< WF).
# No registra intentos (no llama a registro), no mira walk-forward ni reserva.
import sys, math
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from estrategias import banco, datos
from estrategias.f1 import WF
from estrategias.motor import Senal, simular
from estrategias.catalogo import atr

def ema(x, n): return x.ewm(span=n, adjust=False).mean()

def adx(df, n=14):
    h, l, c = df["h"], df["l"], df["c"]
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    a = tr.ewm(alpha=1/n, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1/n, adjust=False).mean() / a
    mdi = 100 * pd.Series(mdm, index=df.index).ewm(alpha=1/n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return dx.ewm(alpha=1/n, adjust=False).mean()

def tendencia(df):
    """+1/-1/0 por barra 1h: H1 (EMA50/200 en 1h) y H4 (EMA50/200 en 4h CERRADAS) alineados."""
    c = df["c"]
    upH1 = (c > ema(c, 50)) & (ema(c, 50) > ema(c, 200)); dnH1 = (c < ema(c, 50)) & (ema(c, 50) < ema(c, 200))
    t = pd.to_datetime(df["t"], unit="ms", utc=True)
    g = (t.dt.floor("4h"))
    c4 = c.groupby(g).last()                     # cierre de cada vela 4h
    f4, s4 = ema(c4, 50), ema(c4, 200)
    up4 = ((c4 > f4) & (f4 > s4)).shift(1)       # solo la vela 4h ya cerrada
    dn4 = ((c4 < f4) & (f4 < s4)).shift(1)
    upH4 = g.map(up4).fillna(False).astype(bool).to_numpy(); dnH4 = g.map(dn4).fillna(False).astype(bool).to_numpy()
    return np.where(upH1.to_numpy() & upH4, 1, np.where(dnH1.to_numpy() & dnH4, -1, 0))

def senales(df, tr, adx_min=22, vol_mult=1.5, tp_r=2.0, max_b=48, lado=0, permitido=None):
    o, h, l, c, v = (df[k] for k in ("o", "h", "l", "c", "vol"))
    a = atr(df, 14); ad = adx(df)
    volok = v > vol_mult * v.rolling(20).mean()
    bull = (c > o) & (c.shift() < o.shift()) & (c >= o.shift()) & (o <= c.shift())
    bear = (c < o) & (c.shift() > o.shift()) & (c <= o.shift()) & (o >= c.shift())
    down = (c < c.shift()).astype(int).rolling(6).sum().shift(); up = (c > c.shift()).astype(int).rolling(6).sum().shift()
    lo10, hi10 = l.rolling(10).min(), h.rolling(10).max()
    out = []
    for d, trig, pb in ((1, bull, down), (-1, bear, up)):
        if lado and d != lado: continue
        m = (tr == d) & trig.to_numpy() & volok.to_numpy() & (pb >= 2).to_numpy() & (ad >= adx_min).to_numpy()
        for i in np.flatnonzero(m):
            if i + 1 >= len(df) or (permitido is not None and not permitido[i + 1]): continue
            ci, ai = c.iat[i], a.iat[i]
            if not (np.isfinite(ai) and ai > 0): continue
            sl = lo10.iat[i] - ai if d == 1 else hi10.iat[i] + ai
            r = abs(ci - sl)
            if not (1.0 * ai <= r <= 4.0 * ai): continue      # análogo del rango 25–55 pips
            out.append(Senal(int(i), d, sl=float(sl), tp=float(ci + d * tp_r * r), max_barras=max_b, tag="PTB"))
    return sorted(out, key=lambda s: s.i)

def t_stat(x): x = np.asarray(x, float); return x.mean() / x.std(ddof=1) * math.sqrt(len(x)) if len(x) > 2 else float("nan")

d1 = banco._cargar("1d", "BTCUSDT")
for etiqueta, seccion in (("ambos lados, sin sección", None), ("con secciones del lab (largos ALCISTA / cortos BAJISTA)", True)):
    todas, nul_any, nul_tr = [], [], []
    rng = np.random.default_rng(17)
    for sym in banco.MONEDAS:
        df = banco._cargar("1h", sym)
        wf_i = int((pd.to_datetime(df["t"], unit="ms", utc=True) < WF).sum())
        base = df.iloc[:wf_i].reset_index(drop=True)
        fund = datos.cargar_funding(sym); fund = fund[fund["t"] < int(WF.timestamp() * 1000)].reset_index(drop=True)
        tr = tendencia(base)
        sen = []
        if seccion:
            for reg, ld in (("ALCISTA", 1), ("BAJISTA", -1)):
                ok = banco.en_regimen(base["t"], d1, reg)
                sen += senales(base, tr, lado=ld, permitido=ok)
            sen = sorted(sen, key=lambda s: s.i)
        else:
            sen = senales(base, tr)
        ops = simular(base, sen, fund, desliz=banco.DESLIZ)
        if len(ops) < 5: continue
        ops["sym"] = sym; todas.append(ops)
        nul_any.append((ops["neto"].to_numpy(), banco._nulo(base, ops, 0, rng, None, fund)))
        # nulo "misma tendencia": entradas al azar SOLO en barras donde la tendencia H4+H1 apunta igual
        for d in (1, -1):
            od = ops[ops["dir"] == d]
            if len(od) < 3: continue
            perm = np.r_[False, (tr == d)[:-1]]                 # la entrada (i+1) cae en tendencia d
            nul_tr.append((od["neto"].to_numpy(), banco._nulo(base, od, 0, rng, perm, fund)))
    ops = pd.concat(todas, ignore_index=True)
    x = ops["neto"].to_numpy()
    def p_de(lista):
        real = np.concatenate([a for a, _ in lista]).mean()
        nl = np.concatenate([b for _, b in lista], axis=1).mean(axis=1)
        return real, nl.mean(), float((nl >= real).mean())
    ra, na, pa = p_de(nul_any); rt, nt, pt = p_de(nul_tr)
    pf = x[x > 0].sum() / -x[x < 0].sum()
    print(f"\n=== PRO_TREND cripto 1h — {etiqueta} — ENTRENAMIENTO 2020–2023, 8 monedas ===")
    print(f"n={len(x)}  E neta={x.mean()*100:+.3f}%/op  PF={pf:.2f}  aciertos={(x>0).mean()*100:.0f}%  t={t_stat(x):.2f}")
    print("por moneda:", {s[:-4]: f"{g['neto'].mean()*100:+.2f}% ({len(g)})" for s, g in ops.groupby('sym')})
    print("por lado:", {int(d): f"{g['neto'].mean()*100:+.3f}% ({len(g)})" for d, g in ops.groupby('dir')})
    print(f"nulo del banco (azar, misma dirección y duración):   azar {na*100:+.3f}%  p={pa:.3f}")
    print(f"nulo 'misma tendencia' (azar SOLO cuando H4+H1 alineados): azar {nt*100:+.3f}%  p={pt:.3f}")
