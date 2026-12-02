"""Lee afinar_F053_F004_2026-11-10.json y escribe el .txt con tablas y veredicto (criterios fijados de antemano)."""
import json, statistics
from pathlib import Path
AQUI = Path(__file__).resolve().parent
J = json.loads((AQUI / "afinar_F053_F004_2026-11-10.json").read_text(encoding="utf-8"))
for _n in ("F053","F004"):
    for _c in J[_n].get("celdas",[]):
        _c["etiquetas"]=[(g,tuple(v) if isinstance(v,list) else v) for g,v in _c["etiquetas"]]
out = []
P = out.append

def fila(c):
    m = c["m"]
    if "error" in m: return "ERROR " + m["error"]
    if m.get("n", 0) == 0: return "n=0"
    ea = " ".join(f"{a}:{e:+.2f}({n})" for a, (e, n) in sorted(m["E_anio"].items()))
    return (f"n={m['n']:4d} E={m['E']:+.3f}% PF={m['PF']:.3f} ac={m['acierto']*100:.1f}% SR={m['SR']:+.3f} "
            f"t={m['t']:+.2f} mon+={m['mon_pos']}/{m['mon_ok']} p_nulo={m['p_nulo']:.3f} | {ea}")

for nom in ("F053", "F004"):
    R = J[nom]
    P("=" * 100); P(f"{nom}  (solo entrenamiento t<2024-01; celdas distintas: {R['n_celdas_distintas']})"); P("=" * 100)
    cfg = R["cfg"]; cen = next(c for c in R["celdas"] if c["p"] == cfg["central"] and c["c"] == cfg["centro_const"])
    E0 = cen["m"]["E"]
    P(f"CENTRAL: {fila(cen)}")
    grupos = list(cfg["params"]) + list(cfg["consts"])
    veredb = {}
    for g in grupos:
        P(f"\n-- {g} --")
        celdas = [c for c in R["celdas"] if any(e[0] == g for e in c["etiquetas"])]
        vals = cfg["params"].get(g) or cfg["consts"].get(g)
        byv = {}
        for c in celdas:
            for gg, v in c["etiquetas"]:
                if gg == g: byv[v] = c
        for v in vals:
            c = byv[v]; P(f"{g}={v!s:6} {'*' if c is cen else ' '} {fila(c)}")
        cv = (cfg["central"].get(g) if g in cfg["params"] else cfg["centro_const"][g])
        i = vals.index(cv)
        vec = [vals[j] for j in (i - 1, i + 1) if 0 <= j < len(vals)]
        ok = all("E" in byv[v]["m"] and byv[v]["m"]["E"] > 0 and byv[v]["m"]["E"] >= 0.5 * E0 for v in vec)
        veredb[g] = (ok, vec)
        P(f"   vecinos {vec}: {'SI' if ok else 'NO'}")
    a, b = cfg["g2"]
    P(f"\n-- 2D {a} x {b}: E% (n) --")
    va, vb = cfg["params"][a], cfg["params"][b]
    g2 = {}
    for c in R["celdas"]:
        for gg, v in c["etiquetas"]:
            if gg.startswith("2D"): g2[v] = c
    P(f"{a}x{b} " + "".join(f"{x!s:>14}" for x in vb))
    for x in va:
        P(f"{x!s:>8} " + "".join((f"{g2[(x,y)]['m']['E']:+7.3f}({g2[(x,y)]['m']['n']:4d})" if 'E' in g2[(x,y)]['m'] else f"{'n/d':>7}({g2[(x,y)]['m'].get('n',0):4d})") for y in vb))
    P("PF:")
    for x in va:
        P(f"{x!s:>8} " + "".join((f"{g2[(x,y)]['m']['PF']:14.3f}" if 'PF' in g2[(x,y)]['m'] else f"{'n/d':>14}") for y in vb))
    Es = [c["m"]["E"] for c in R["celdas"] if "E" in c["m"]]
    pa = 100 * sum(e > 0 for e in Es) / len(Es)
    pb = 100 * sum(c["m"].get("PF", 0) > 1.1 for c in R["celdas"] if "E" in c["m"]) / len(Es)
    med = statistics.median(Es)
    P(f"\nVEREDICTO {nom}")
    P(f"(a) celdas con E>0: {pa:.1f}% ; con PF>1,1: {pb:.1f}%  (de {len(Es)} distintas)")
    P("(b) vecinos inmediatos: " + "; ".join(f"{g}={'SI' if ok else 'NO'}" for g, (ok, _) in veredb.items()))
    nb = sum(ok for ok, _ in veredb.values())
    P(f"    parametros que cumplen: {nb}/{len(veredb)}")
    P(f"(c) mediana E de todas las celdas {med:+.3f}% vs central {E0:+.3f}% -> {100*med/E0:.0f}% de la central")
    top = max(Es)
    es2 = [g2[k]["m"]["E"] for k in g2 if 'E' in g2[k]['m']]
    vec2 = [(x, y) for x in va for y in vb]
    cen2 = (cfg["central"][a], cfg["central"][b])
    i, j = va.index(cen2[0]), vb.index(cen2[1])
    veci = [(va[i+di], vb[j+dj]) for di in (-1,0,1) for dj in (-1,0,1) if (di or dj) and 0<=i+di<len(va) and 0<=j+dj<len(vb)]
    peor = min(g2[k]["m"].get("E",float('nan')) for k in veci)
    P(f"(d) maximo de la grilla 2D: {max(es2):+.3f}% en {max((k for k in g2 if 'E' in g2[k]['m']), key=lambda k: g2[k]['m']['E'])}; central {g2[cen2]['m']['E']:+.3f}% "
      f"(rango 2D {min(es2):+.3f}..{max(es2):+.3f}); peor vecino directo/diagonal {peor:+.3f}%")
    if nom == "F053":
        P(f"(e) q_f: " + ", ".join(f"{v}:{[c for c in R['celdas'] if ('q_f',v) in c['etiquetas']][0]['m']['E']:+.3f}%" for v in cfg['params']['q_f']))
    else:
        t9 = [c for c in R["celdas"] if ("TOL_FLUJO", 9.0) in c["etiquetas"]][0]["m"]; t0 = cen["m"]
        P(f"(e) TOL_FLUJO 9.0 (sin filtro): n={t9['n']} E={t9['E']:+.3f}% PF={t9['PF']:.3f} vs 0.0: n={t0['n']} E={t0['E']:+.3f}% PF={t0['PF']:.3f}")
    neg = {a_: v for a_, v in cen["m"]["E_anio"].items() if v[0] < 0}
    P(f"(f) anios con E negativa en la central: {neg or 'ninguno'} ; E por anio {cen['m']['E_anio']}")
    meseta = pa >= 70 and nb > len(veredb) / 2 and med >= 0.5 * E0
    P(f"==> {nom}: {'MESETA' if meseta else 'FRAGIL'}\n")
(AQUI / "afinar_F053_F004_2026-11-10.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
