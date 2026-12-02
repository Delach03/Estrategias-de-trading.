import sys; sys.path.insert(0, 'D:/codex_v41_deps')
import re, os, csv, json, time, collections, datetime as dt, urllib.request, urllib.error
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
ENTRADA = "G:/Mi unidad/IA ORIGINAL/Información de Trading adquirida/Oraculo telegram.txt"
CACHE = os.path.join(AQUI, "cache"); os.makedirs(CACHE, exist_ok=True)
SEED = 20261111
MIN = 60000; H24 = 24*3600*1000; D7 = 7*24*3600*1000
COSTO = 0.10
MAYORES = ["BTCUSDT","ETHUSDT","BNBUSDT","SOLUSDT","XRPUSDT","DOGEUSDT","ADAUSDT","AVAXUSDT"]
START = int(dt.datetime(2026,10,21,tzinfo=dt.timezone.utc).timestamp()*1000)

# ---------------- 1. parseo ----------------
txt = open(ENTRADA, encoding="utf-8").read().replace("\r", "")
cab = re.compile(r"^\[(\d\d)-(\d\d)-(\d{4}) (\d{1,2}):(\d\d)\] ([^:]+): ", re.M)
pos = list(cab.finditer(txt))
msgs = []; no_rec = 0
for i, m in enumerate(pos):
    cuerpo = txt[m.end(): pos[i+1].start() if i+1 < len(pos) else len(txt)]
    a = re.search(r"(LONG|SHORT): ?([A-Z0-9]+)", cuerpo)
    sh = re.search(r"SHOCK: \$?([\d.]+)", cuerpo); tg = re.search(r"TARGET: \$?([\d.]+)", cuerpo)
    if not (a and sh and tg): no_rec += 1; continue
    ds = re.search(r"SHOCK: \$?[\d.]+\s*\nDIST: ([\d.]+)%", cuerpo)
    l3 = re.search(r"(?:LG3|ST3): \$?([\d.]+)", cuerpo)
    d, mo, y, h, mi = (int(m.group(k)) for k in range(1, 6))
    loc = dt.datetime(y, mo, d, h, mi)
    msgs.append(dict(local=loc, localms=int(loc.replace(tzinfo=dt.timezone.utc).timestamp()*1000),
        sym=a.group(2), side=a.group(1), shock=float(sh.group(1)), target=float(tg.group(1)),
        dist=float(ds.group(1)) if ds else None, l3=float(l3.group(1)) if l3 else None,
        key_s=(a.group(2), a.group(1), sh.group(1), tg.group(1))))
print("mensajes:", len(pos), "reconocidos:", len(msgs), "no reconocidos:", no_rec)
niveles_sondeo = len(set(m["key_s"] for m in msgs))

# ---------------- 2. descarga ----------------
def get(url):
    for intento in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "estudio-lectura"}), timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "ignore")
            if e.code in (400, 404): return {"error": body}
            time.sleep(2 + intento*2)
        except Exception:
            time.sleep(2 + intento*2)
    return {"error": "fallo de red"}

def bajar(sym):
    f = os.path.join(CACHE, sym + ".csv")
    if os.path.exists(f): return True
    if os.path.exists(f + ".nodisp"): return False
    filas = []; cur = START; ahora = int(time.time()*1000)
    while cur < ahora:
        r = get(f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval=1m&startTime={cur}&limit=1500")
        time.sleep(0.25)
        if isinstance(r, dict):
            if not filas: open(f + ".nodisp", "w").write(str(r)); return False
            break
        if not r: break
        filas += r; cur = r[-1][0] + MIN
        if len(r) < 1500: break
    filas = [x for x in filas if x[0] + MIN <= ahora]
    with open(f, "w") as fh:
        for x in filas: fh.write(f"{x[0]},{x[1]},{x[2]},{x[3]},{x[4]}\n")
    return True

syms = sorted(set(m["sym"] for m in msgs))
DATA = {}; FALTAN = []
for s in syms:
    if bajar(s):
        a = np.loadtxt(os.path.join(CACHE, s + ".csv"), delimiter=",", ndmin=2)
        a = a[np.argsort(a[:, 0])]
        DATA[s] = dict(t=a[:,0].astype(np.int64), o=a[:,1], h=a[:,2], l=a[:,3], c=a[:,4])
    else: FALTAN.append(s)
print("símbolos con datos:", len(DATA), "faltan:", FALTAN)

# ---------------- 3. zona horaria ----------------
def cierre(sym, ms):
    d = DATA[sym]; i = np.searchsorted(d["t"], ms)
    if i < len(d["t"]) and d["t"][i] == ms: return d["c"][i]
    return None
calib = []
for k in range(-12, 13):
    errs = []
    for m in msgs:
        if m["sym"] not in DATA or m["dist"] is None: continue
        c = cierre(m["sym"], m["localms"] + k*3600000)
        if c is None: continue
        errs.append(abs(abs(c/m["shock"]-1)*100 - m["dist"]))
    calib.append((k, float(np.median(errs)) if errs else float("nan"), len(errs)))
kbest = min((x for x in calib if x[2] > 50), key=lambda x: x[1])
print("calibración:", calib); print("mejor:", kbest)
K = kbest[0]
tabla_tz = "| k (UTC = local + k h) | error mediano (pp) | n |\n|---|---|---|\n" + "\n".join(
    f"| {k:+d} | {e:.4f} | {n} |" for k, e, n in calib)
if kbest[1] > 0.15:
    open(os.path.join(AQUI, "resultado.md"), "w", encoding="utf-8").write(
        "# Estudio OraculoCrypto: DETENIDO\n\nSin hora fiable (mejor error mediano %.4f pp > 0.15).\n\n%s\n" % (kbest[1], tabla_tz))
    print("DETENIDO: sin hora fiable"); sys.exit(0)

# ---------------- 4. niveles ----------------
niv = collections.OrderedDict()
for m in msgs:
    key = (m["sym"], m["side"], m["shock"], m["target"])
    ms = m["localms"] + K*3600000
    n = niv.setdefault(key, dict(sym=m["sym"], side=m["side"], shock=m["shock"], target=m["target"], l3=set(), ts=[]))
    n["ts"].append(ms)
    if m["l3"] is not None: n["l3"].add(m["l3"])
NIV = []
for key, n in niv.items():
    n["t0"] = min(n["ts"]); n["nav"] = len(n["ts"]); n["l3v"] = sorted(n["l3"])[0] if n["l3"] else None
    n["l3multi"] = len(n["l3"]) > 1
    NIV.append(n)
NIV.sort(key=lambda n: n["t0"])
print("niveles:", len(NIV), "sondeo:", niveles_sondeo)

# ---------------- 5. simulador ----------------
def scan(d, i_from, side, entry, tgt, stp, tlim, fillc):
    t, h, l, c = d["t"], d["h"], d["l"], d["c"]; N = len(t)
    long = side == "LONG"
    iend = min(int(np.searchsorted(t, tlim, "left")), N)
    completo = t[-1] >= tlim - MIN
    mfe = 0.0; mae = 0.0
    if fillc:
        j = i_from
        adv = ((entry - l[j]) if long else (h[j] - entry)) / entry * 100
        mae = max(0.0, adv)
        if (l[j] <= stp) if long else (h[j] >= stp): return ("STOP", j, stp, 0.0, mae)
        i_from = j + 1
    if i_from >= iend:
        return ("TIME", iend-1, c[iend-1], mfe, mae) if completo else ("ABIERTA", None, None, mfe, mae)
    hi = h[i_from:iend]; lo = l[i_from:iend]
    hs = (lo <= stp) if long else (hi >= stp); ht = (hi >= tgt) if long else (lo <= tgt)
    anyh = hs | ht
    if anyh.any():
        k = int(np.argmax(anyh)); e = k + 1; res = "STOP" if hs[k] else "TARGET"; px = stp if res == "STOP" else tgt; idx = i_from + k
    elif completo:
        e = len(hi); res = "TIME"; idx = iend - 1; px = c[idx]
    else:
        e = len(hi); res = "ABIERTA"; idx = None; px = None
    fav = (hi[:e].max()/entry - 1)*100 if long else (1 - lo[:e].min()/entry)*100
    adv = (1 - lo[:e].min()/entry)*100 if long else (hi[:e].max()/entry - 1)*100
    return (res, idx, px, max(mfe, fav), max(mae, adv))

def scan_naive(d, i_from, side, entry, tgt, stp, tlim, fillc):
    t, h, l, c = d["t"], d["h"], d["l"], d["c"]; N = len(t); long = side == "LONG"
    j = i_from
    if fillc:
        if (l[j] <= stp) if long else (h[j] >= stp): return ("STOP", j, stp)
        j += 1
    last = None
    while j < N and t[j] < tlim:
        last = j
        hs = (l[j] <= stp) if long else (h[j] >= stp); ht = (h[j] >= tgt) if long else (l[j] <= tgt)
        if hs: return ("STOP", j, stp)
        if ht: return ("TARGET", j, tgt)
        j += 1
    if t[-1] >= tlim - MIN and last is not None: return ("TIME", last, c[last])
    return ("ABIERTA", None, None)

def pnl(side, entry, px):
    return ((px - entry) if side == "LONG" else (entry - px)) / entry * 100

ops = []  # filas por nivel y variante
for n in NIV:
    d = DATA.get(n["sym"])
    if d is None:
        for v in ("S_nivel3", "S_sim", "S_mitad"): ops.append(dict(n=n, var=v, estado="sin_datos"))
        continue
    t = d["t"]; i0 = int(np.searchsorted(t, n["t0"])); side = n["side"]; sh = n["shock"]
    n["i0"] = i0
    lim24 = n["t0"] + H24; i24 = int(np.searchsorted(t, lim24, "left"))
    entrada = None
    if (d["c"][i0] < sh) if side == "LONG" else (d["c"][i0] > sh):
        entrada = dict(tipo="cierre", idx=i0, px=float(d["c"][i0]), tms=int(t[i0]) + MIN, i_from=i0 + 1, fillc=False)
    else:
        w = (d["l"][i0:i24] <= sh) if side == "LONG" else (d["h"][i0:i24] >= sh)
        if w.any():
            j = i0 + int(np.argmax(w)); entrada = dict(tipo="limite", idx=j, px=sh, tms=int(t[j]), i_from=j, fillc=True)
    for v in ("S_nivel3", "S_sim", "S_mitad"):
        if entrada is None:
            est_ = "sin_entrada" if t[-1] >= lim24 - MIN else "pendiente"
            ops.append(dict(n=n, var=v, estado=est_)); continue
        e = entrada["px"]; T = abs(n["target"] - e); long = side == "LONG"
        sim_stop = e - T if long else e + T
        if v == "S_sim": stp = sim_stop; nota = ""
        elif v == "S_mitad": stp = e - T/2 if long else e + T/2; nota = ""
        else:
            l3 = n["l3v"]
            ok = l3 is not None and ((l3 < sh and l3 < e) if long else (l3 > sh and l3 > e))
            stp = l3 if ok else sim_stop; nota = "nivel3" if ok else "simetrico"
        tlim = entrada["tms"] + D7
        res, idx, px, mfe, mae = scan(d, entrada["i_from"], side, e, n["target"], stp, tlim, entrada["fillc"])
        nv = scan_naive(d, entrada["i_from"], side, e, n["target"], stp, tlim, entrada["fillc"])
        assert nv[0] == res and nv[1] == idx, (n["sym"], v, nv, res, idx)
        r = dict(n=n, var=v, estado="abierta" if res == "ABIERTA" else "cerrada", entrada=entrada, stop=stp, nota=nota, res=res)
        if res != "ABIERTA":
            g = pnl(side, e, px)
            fin = int(t[idx]) + (MIN if res == "TIME" else 0)
            r.update(exit_idx=idx, exit_px=float(px), exit_ms=int(t[idx]), fin_ms=fin,
                     gross=g, net=g - COSTO, mfe=mfe, mae=mae, mins=(fin - entrada["tms"]) / 60000,
                     dt=abs(n["target"]/e - 1)*100, ds=abs(stp/e - 1)*100)
        ops.append(r)
print("simulador validado contra implementación ingenua")

VARS = ("S_nivel3", "S_sim", "S_mitad")
def cerr(v): return [r for r in ops if r["var"] == v and r["estado"] == "cerrada"]

# secundaria: una posición por símbolo y lado
def secundaria(v):
    out = []; libre = {}
    for r in sorted(cerr(v), key=lambda r: r["entrada"]["tms"]):
        k = (r["n"]["sym"], r["n"]["side"])
        if r["entrada"]["tms"] < libre.get(k, 0): r["sec"] = False; continue
        r["sec"] = True; libre[k] = r["fin_ms"]; out.append(r)
    return out
SEC = {v: secundaria(v) for v in VARS}

# ---------------- 6. estadísticas ----------------
def dia(r): return r["entrada"]["tms"] // 86400000
def boot(rs, rep=2000, seed=SEED):
    if not rs: return (float("nan"),)*2
    dias = np.array([dia(r) for r in rs]); nets = np.array([r["net"] for r in rs])
    u, inv = np.unique(dias, return_inverse=True)
    sm = np.bincount(inv, nets); ct = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed); s = rng.integers(0, len(u), (rep, len(u)))
    m = sm[s].sum(1) / ct[s].sum(1)
    return (float(np.percentile(m, 5)), float(np.percentile(m, 95)))
def est(rs, ci=False):
    if not rs: return None
    net = np.array([r["net"] for r in rs]); gr = np.array([r["gross"] for r in rs])
    pos_ = net[net > 0].sum(); neg = -net[net < 0].sum()
    o = dict(n=len(rs), tgt=100*np.mean([r["res"] == "TARGET" for r in rs]), stp=100*np.mean([r["res"] == "STOP" for r in rs]),
             tim=100*np.mean([r["res"] == "TIME" for r in rs]), net=net.mean(), gross=gr.mean(), med=float(np.median(net)),
             pf=pos_/neg if neg > 0 else float("inf"), suma=net.sum(),
             ex5=np.sort(net)[:-5].mean() if len(net) > 5 else float("nan"))
    if ci: o["ci"] = boot(rs)
    return o
def f(x, p=3): return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.{p}f}" if np.isfinite(x) else "inf")

L = []
L.append("# Estudio de lectura: avisos de OraculoCrypto (22-oct a 11-nov-2026)\n")
L.append("Medición retrospectiva con velas de 1 minuto de Binance futuros USDT-M. Nada de órdenes. Reglas fijadas de antemano; ganancias en % sobre el precio de entrada; neto = bruto - 0,10 %.\n")
L.append("## 0. Datos y hora\n")
L.append(f"- Mensajes en el archivo: {len(pos)}; reconocidos: {len(msgs)}; no reconocidos: {no_rec}.")
L.append(f"- Niveles únicos (símbolo, lado, SHOCK, TARGET): **{len(NIV)}** (sondeo: 219; recalculado con la clave del sondeo: {niveles_sondeo}).")
L.append(f"- Símbolos en el archivo: {len(syms)}; con datos de futuros: {len(DATA)}; sin datos: {FALTAN if FALTAN else 'ninguno'}.")
L.append(f"- Niveles sin datos: {sum(1 for n in NIV if n['sym'] not in DATA)}.")
L.append(f"\n**Desfase horario hallado: UTC = hora local {K:+d} h** (error mediano {kbest[1]:.4f} pp, n={kbest[2]}).\n")
L.append(tabla_tz + "\n")
L.append("Convención: el «cierre en t» es el cierre de la vela de 1 min que ABRE en t (primera vela permitida, regla 6). Entrada con límite: la vela de llenado solo puede dar STOP (no se sabe el orden dentro de la vela); entrada a cierre: se escanea desde la vela siguiente. Límite de 7 días contado desde la entrada. Si el stop del nivel 3 no queda más allá de la entrada (p. ej. entrada a cierre peor que el SHOCK), se usa stop simétrico.\n")

def tabla_var():
    s = "| Variante | Niveles | Sin entrada | Pendientes | Abiertas | Cerradas | % objetivo | % stop | % tiempo | Neta media % | Bruta media % | Mediana neta % | Factor beneficio | Suma neta % | Media sin 5 mejores % | IC90 neta media % |\n|" + "---|"*16 + "\n"
    for v in VARS:
        rs = cerr(v); e = est(rs, True); a = [r for r in ops if r["var"] == v]
        c = collections.Counter(r["estado"] for r in a)
        s += f"| {v} | {len(a)} | {c['sin_entrada']} | {c['pendiente']} | {c['abierta']} | {len(rs)} | {f(e['tgt'],1)} | {f(e['stp'],1)} | {f(e['tim'],1)} | {f(e['net'])} | {f(e['gross'])} | {f(e['med'])} | {f(e['pf'],2)} | {f(e['suma'],1)} | {f(e['ex5'])} | [{f(e['ci'][0])}; {f(e['ci'][1])}] |\n"
    return s
L.append("## 1. Resultado principal (cada nivel = una operación)\n"); L.append(tabla_var())
L.append("Sin funding (límite). Niveles «sin_datos» están en el total pero no en ninguna otra columna.\n")
L.append("## 2. Cifra secundaria (una posición abierta por símbolo y lado)\n")
s = "| Variante | Operaciones | % objetivo | % stop | % tiempo | Neta media % | Bruta media % | Suma neta % | IC90 % |\n|---|---|---|---|---|---|---|---|---|\n"
for v in VARS:
    e = est(SEC[v], True)
    s += f"| {v} | {e['n']} | {f(e['tgt'],1)} | {f(e['stp'],1)} | {f(e['tim'],1)} | {f(e['net'])} | {f(e['gross'])} | {f(e['suma'],1)} | [{f(e['ci'][0])}; {f(e['ci'][1])}] |\n"
L.append(s)

def desglose(titulo, grupos):
    s = f"### {titulo}\n\n| Grupo | " + " | ".join(f"{v}: n / %obj / neta" for v in VARS) + " |\n|---|---|---|---|\n"
    for g, fn in grupos:
        cols = []
        for v in VARS:
            rs = [r for r in cerr(v) if fn(r)]; e = est(rs)
            cols.append("-" if not e else f"{e['n']} / {f(e['tgt'],0)}% / {f(e['net'])}")
        s += f"| {g} | " + " | ".join(cols) + " |\n"
    return s + "\n"
L.append("## 3. Desgloses (operaciones cerradas; n / % al objetivo / ganancia neta media %)\n")
L.append(desglose("Por lado", [("LONG", lambda r: r["n"]["side"] == "LONG"), ("SHORT", lambda r: r["n"]["side"] == "SHORT")]))
cnt = collections.Counter(n["sym"] for n in NIV)
L.append(desglose("Por símbolo (5 o más niveles)", [(sy, (lambda sy: lambda r: r["n"]["sym"] == sy)(sy)) for sy, c in cnt.most_common() if c >= 5]))
L.append(desglose("Mayores (BTC ETH BNB SOL XRP DOGE ADA AVAX) frente al resto", [("Mayores", lambda r: r["n"]["sym"] in MAYORES), ("Resto", lambda r: r["n"]["sym"] not in MAYORES)]))
def semana(r):
    d0 = dt.datetime.fromtimestamp(r["entrada"]["tms"]/1000, dt.timezone.utc).date()
    return d0 - dt.timedelta(days=d0.weekday())
sem = sorted(set(semana(r) for r in cerr("S_sim")))
L.append(desglose("Por semana de entrada (lunes UTC)", [(str(w), (lambda w: lambda r: semana(r) == w)(w)) for w in sem]))

L.append("## 4. Tiempos y recorridos (operaciones cerradas)\n")
s = "| Variante | Tiempo mediano hasta desenlace (min) | Recorrido a favor mediano % | Recorrido en contra mediano % |\n|---|---|---|---|\n"
for v in VARS:
    rs = cerr(v); s += f"| {v} | {np.median([r['mins'] for r in rs]):.0f} | {np.median([r['mfe'] for r in rs]):.2f} | {np.median([r['mae'] for r in rs]):.2f} |\n"
L.append(s)
dts = [abs(n["target"]/n["shock"]-1)*100 for n in NIV]
n3 = sum(1 for r in ops if r['var']=='S_nivel3' and r.get('nota')=='nivel3')
nent = sum(1 for r in ops if r['var']=='S_nivel3' and r['estado'] in ('cerrada','abierta'))
L.append(f"Distancia mediana SHOCK a objetivo: {np.median(dts):.2f} %. Distancia SHOCK a nivel 3 mediana: {np.median([abs(n['l3v']/n['shock']-1)*100 for n in NIV if n['l3v']]):.2f} %. S_nivel3 usó el nivel 3 real en {n3} de {nent} operaciones con entrada (el resto, stop simétrico).\n")

L.append("## 5. Repetición de niveles\n")
rep = collections.Counter(min(n["nav"], 8) for n in NIV)
L.append("Avisos por nivel (8 = 8 o más): " + ", ".join(f"{k}: {v}" for k, v in sorted(rep.items())) + f". Mediana {np.median([n['nav'] for n in NIV]):.0f}, máximo {max(n['nav'] for n in NIV)}.\n")
s = "| Avisos del nivel | " + " | ".join(f"{v}: n / %obj / neta" for v in VARS) + " |\n|---|---|---|---|\n"
for nm, fn in (("1", lambda x: x == 1), ("2-3", lambda x: 2 <= x <= 3), ("4-7", lambda x: 4 <= x <= 7), ("8 o más", lambda x: x >= 8)):
    cols = []
    for v in VARS:
        rs = [r for r in cerr(v) if fn(r["n"]["nav"])]; e = est(rs)
        cols.append("-" if not e else f"{e['n']} / {f(e['tgt'],0)}% / {f(e['net'])}")
    s += f"| {nm} | " + " | ".join(cols) + " |\n"
L.append(s)

# ---------------- 7. comparaciones ----------------
cs = cerr("S_sim"); real_mean = float(np.mean([r["net"] for r in cs]))
rev = []
for r in cs:
    n = r["n"]; d = DATA[n["sym"]]; e = r["entrada"]; side2 = "SHORT" if n["side"] == "LONG" else "LONG"
    tg2 = e["px"]*(1 - r["dt"]/100) if side2 == "SHORT" else e["px"]*(1 + r["dt"]/100)
    st2 = e["px"]*(1 + r["dt"]/100) if side2 == "SHORT" else e["px"]*(1 - r["dt"]/100)
    res, idx, px, mfe, mae = scan(d, e["i_from"], side2, e["px"], tg2, st2, e["tms"] + D7, e["fillc"])
    nv = scan_naive(d, e["i_from"], side2, e["px"], tg2, st2, e["tms"] + D7, e["fillc"]); assert nv[0] == res and nv[1] == idx
    if res != "ABIERTA": rev.append(dict(res=res, net=pnl(side2, e["px"], px) - COSTO, gross=pnl(side2, e["px"], px), n=n, entrada=e))
L.append("## 6. Comparaciones (variante S_sim)\n")
er = est(rev); cib = boot(rev)
L.append(f"**Al revés** (misma entrada y distancias, lado contrario): n={er['n']}, % objetivo {er['tgt']:.1f}, % stop {er['stp']:.1f}, % tiempo {er['tim']:.1f}, neta media {er['net']:.3f} %, bruta {er['gross']:.3f} %, IC90 [{cib[0]:.3f}; {cib[1]:.3f}]. Real: neta {real_mean:.3f} %, % objetivo {est(cs)['tgt']:.1f}.\n")
rng = np.random.default_rng(SEED); REPS = 300
ventas = []
for r in cs:
    d = DATA[r["n"]["sym"]]; N = len(d["t"]); kmax = N - 2 - int(D7/MIN)
    ventas.append((r, d, kmax))
medias = []
for rep_ in range(REPS):
    nets = []
    for r, d, kmax in ventas:
        k = int(rng.integers(0, kmax + 1)); e = float(d["c"][k]); side = r["n"]["side"]; long = side == "LONG"
        tg = e*(1 + r["dt"]/100) if long else e*(1 - r["dt"]/100); st = e*(1 - r["dt"]/100) if long else e*(1 + r["dt"]/100)
        res, idx, px, _, _ = scan(d, k + 1, side, e, tg, st, int(d["t"][k]) + MIN + D7, False)
        nets.append(pnl(side, e, px) - COSTO)
    medias.append(np.mean(nets))
medias = np.array(medias); pct = 100*np.mean(medias < real_mean)
L.append(f"**Hora al azar** ({REPS} repeticiones, semilla {SEED}, mismos niveles/símbolos/lados/distancias, entrada al cierre de una vela al azar con 7 días completos de datos por delante): ganancia neta media por operación: media {medias.mean():.3f} %, percentiles 5-95 [{np.percentile(medias,5):.3f}; {np.percentile(medias,95):.3f}]. Resultado real {real_mean:.3f} % cae en el percentil **{pct:.1f}** del azar.\n")
L.append("Nota: el azar usa los niveles con entrada cerrada de la cifra real, y el rango de velas aleatorias es todo el histórico bajado (21-oct a hoy menos 7 días), que difiere del rango de t0 reales.\n")

# ---------------- 8. rarezas ----------------
L.append("## 7. Rarezas de los datos\n")
dias_msg = collections.Counter(m["local"].date() for m in msgs)
d0, d1 = min(dias_msg), max(dias_msg); huecos = [str(d0 + dt.timedelta(days=i)) for i in range((d1-d0).days + 1) if (d0 + dt.timedelta(days=i)) not in dias_msg]
L.append(f"- Rango local de mensajes: {d0} a {d1}; días sin mensajes: {huecos if huecos else 'ninguno'}.")
L.append("- Mensajes por día: " + ", ".join(f"{k.strftime('%d-%m')}:{v}" for k, v in sorted(dias_msg.items())))
dup = collections.defaultdict(set)
for n in NIV: dup[(n["sym"], n["side"], n["shock"])].add(n["target"])
L.append(f"- (símbolo, lado, SHOCK) con más de un objetivo distinto: {sum(1 for v in dup.values() if len(v) > 1)}" + ("".join(f"\n  - {k}: {sorted(v)}" for k, v in dup.items() if len(v) > 1)))
L.append(f"- Niveles con más de un valor de nivel 3 entre avisos: {sum(1 for n in NIV if n['l3multi'])}; sin nivel 3 parseado: {sum(1 for n in NIV if n['l3v'] is None)}.")
L.append(f"- Objetivo del lado equivocado respecto al SHOCK: {sum(1 for n in NIV if (n['target'] > n['shock']) != (n['side']=='LONG'))}.")
L.append(f"- Entradas a cierre (precio ya del otro lado del nivel en t0): {sum(1 for r in ops if r['var']=='S_sim' and r.get('entrada') and r['entrada']['tipo']=='cierre')}; entradas por límite: {sum(1 for r in ops if r['var']=='S_sim' and r.get('entrada') and r['entrada']['tipo']=='limite')}.")
L.append(f"- Símbolos sin datos de futuros: {FALTAN if FALTAN else 'ninguno'} (si es de la familia 1000x, el símbolo es distinto en Binance y se saltó).")

# ---------------- 9. tres operaciones verificadas ----------------
L.append("\n## 8. Tres operaciones verificadas a mano\n")
def fmt(ms): return dt.datetime.fromtimestamp(ms/1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
elegidas = []
for want in ("TARGET", "STOP", "TIME"):
    for r in cs:
        if r["res"] == want and r["n"]["sym"] not in [x["n"]["sym"] for x in elegidas] and (want != "TARGET" or r["entrada"]["tipo"] == "limite"):
            elegidas.append(r); break
for r in elegidas:
    n = r["n"]; d = DATA[n["sym"]]; e = r["entrada"]; t0loc = dt.datetime.fromtimestamp((n["t0"] - K*3600000)/1000, dt.timezone.utc)
    L.append(f"**{n['sym']} {n['side']}** (S_sim): SHOCK {n['shock']}, TARGET {n['target']}, nivel 3 {n['l3v']}. t0 local {t0loc.strftime('%Y-%m-%d %H:%M')} = {fmt(n['t0'])} UTC; cierre de la vela t0 = {d['c'][n['i0']]}. "
             f"Entrada ({e['tipo']}) a {e['px']} en vela {fmt(int(d['t'][e['idx']]))} UTC (L={d['l'][e['idx']]}, H={d['h'][e['idx']]}). Stop {r['stop']:.6g}, objetivo {n['target']}. "
             f"Salida {r['res']} a {r['exit_px']:.6g} en vela {fmt(int(d['t'][r['exit_idx']]))} UTC (L={d['l'][r['exit_idx']]}, H={d['h'][r['exit_idx']]}, C={d['c'][r['exit_idx']]}). Bruto {r['gross']:.3f} %, neto {r['net']:.3f} %.\n")

open(os.path.join(AQUI, "resultado.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

# ---------------- 10. CSV ----------------
with open(os.path.join(AQUI, "operaciones.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["simbolo","lado","shock","target","nivel3","avisos","t0_local","t0_utc","variante","estado","tipo_entrada","entrada_utc","entrada_px","stop_px","stop_tipo","resultado","salida_utc","salida_px","bruto_pct","neto_pct","mfe_pct","mae_pct","minutos","en_secundaria"])
    for r in ops:
        n = r["n"]; e = r.get("entrada"); row = [n["sym"], n["side"], n["shock"], n["target"], n["l3v"], n["nav"],
            (dt.datetime.fromtimestamp((n["t0"] - K*3600000)/1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")), fmt(n["t0"]), r["var"], r["estado"]]
        if e: row += [e["tipo"], fmt(e["tms"]), e["px"], r["stop"], r["nota"], r["res"]]
        else: row += ["", "", "", "", "", ""]
        if r["estado"] == "cerrada": row += [fmt(r["exit_ms"]), r["exit_px"], round(r["gross"],4), round(r["net"],4), round(r["mfe"],4), round(r["mae"],4), r["mins"], r.get("sec", "")]
        else: row += [""]*8
        w.writerow(row)
print("listo")
