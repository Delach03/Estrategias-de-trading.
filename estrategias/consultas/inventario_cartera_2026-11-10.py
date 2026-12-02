"""Inventario de la cartera: candidatas con NO_PASA pero p_nulo bajo. Solo ENTRENAMIENTO. Solo lectura."""
import math, sys
from pathlib import Path
sys.path.insert(0, ".")
from estrategias import criterio, fabrica, banco

BASE = Path(__file__).resolve().parent.parent
regs = criterio.leer("banco")
ultimo = {}
for r in regs:                      # el último; si hay válido, gana el último no INVALIDA
    n = r["nombre"]
    if r["veredicto"] == "INVALIDA" and n in ultimo and ultimo[n]["veredicto"] != "INVALIDA":
        continue
    ultimo[n] = r
cat = {c["nombre"]: c.get("via", "—") for c in banco.catalogo()}
faltas = {"x": 0, "p_nulo": 0, "regimen": 0, "lados": 0, "dur": 0, "tf": 0}
filas = []
for nom, r in ultimo.items():
    if r["veredicto"] != "NO_PASA":
        continue
    x = fabrica._diag_entrenamiento(r)
    s = x.get("resumen", {}) or {}
    n = s.get("n", 0) or 0
    E = s.get("expectativa")
    p = x.get("p_nulo")
    if p is None: faltas["p_nulo"] += 1
    if not x.get("por_regimen"): faltas["regimen"] += 1
    if not x.get("lados"): faltas["lados"] += 1
    if s.get("duracion_h") is None: faltas["dur"] += 1
    if r.get("tf") is None: faltas["tf"] += 1
    if n < 30 or E is None or E <= 0 or p is None:
        continue
    filas.append((nom, r, x, s, n, E, p))

def cadena(nom):
    vis = set()
    while nom and nom not in vis:
        vis.add(nom)
        if nom.startswith(("F034", "F017")): return True
        r = ultimo.get(nom) or next((q for q in regs if q["nombre"] == nom), None)
        nom = r.get("deriva_de") if r else None
    return False

def info(t):
    nom, r, x, s, n, E, p = t
    sr = s.get("sr", float("nan"))
    fall = [k for k, v in x.get("criterios", {}).items() if v is False and k != "sobrevive"]
    reg = x.get("por_regimen") or {}
    lad = x.get("lados") or {}
    return dict(nom=nom, tf=r.get("tf") or "—", sec=r.get("seccion") or "—", der=r.get("deriva_de") or "—",
        n=n, E=E, pf=s.get("pf"), sr=sr, t=sr * math.sqrt(n), p=p, mon=x.get("monedas_sobre_nulo", "—"),
        fall=fall, ops=n / 208, dur=s.get("duracion_h"),
        reg={k: (v["n"], v["expectativa"]) for k, v in reg.items()},
        lad={k: (v["n"], v["expectativa"]) for k, v in lad.items()},
        caida=cadena(nom), papel=nom in cat, hip=(BASE / "hipotesis" / f"{nom}.py").is_file())

def f(v, fmt):
    return fmt % v if isinstance(v, (int, float)) and v == v else "—"

def imprime(tit, L):
    print(f"\n=== {tit} ({len(L)}) ===")
    for i in sorted(L, key=lambda d: d["p"]):
        marc = (" ⚠ familia caída" if i["caida"] else "") + (f" · en papel({cat[i['nom']]})" if i["papel"] else "")
        rg = " ".join(f"{k}:n={a},E={b:+.2%}" for k, (a, b) in i["reg"].items()) or "—"
        ld = " ".join(f"{k}:n={a},E={b:+.2%}" for k, (a, b) in i["lad"].items()) or "—"
        print(f"{i['nom']}{marc}\n   tf={i['tf']} sec={i['sec']} deriva={i['der']} n={i['n']} E={f(i['E']*100,'%+.3f')}% "
              f"PF={f(i['pf'],'%.2f')} SR/op={f(i['sr'],'%+.3f')} t={f(i['t'],'%.2f')} p_nulo={i['p']:.3f} "
              f"monedas_nulo={i['mon']} falla={i['fall'] or 'nada'} ops/sem={i['ops']:.2f} dur_h={f(i['dur'],'%.1f')}\n"
              f"   regimen: {rg}\n   lados: {ld}")

A = [info(t) for t in filas if t[6] < 0.05]
B = [info(t) for t in filas if 0.05 <= t[6] < 0.20]
imprime("TABLA A: n>=30, E>0, p_nulo<0.05", A)
imprime("TABLA B: n>=30, E>0, 0.05<=p_nulo<0.20", B)
As = [i for i in A if not i["caida"]]
print("\n=== RESUMEN ===")
print(f"(1) A={len(A)}  B={len(B)}  A sin familia caída={len(As)}")
print(f"(2) A sin caída: ops/sem total={sum(i['ops'] for i in As):.2f}")
tot = {}
for i in As:
    for k, (a, b) in i["reg"].items(): tot[k] = tot.get(k, 0) + a
S = sum(tot.values()) or 1
for k, v in sorted(tot.items()): print(f"    régimen {k}: n={v} ({v/S:.0%})")
for k in tot: print(f"    ops/sem en {k}: {tot[k]/208:.2f}")
from collections import Counter
print("(3) sección (A):", dict(Counter(i["sec"] for i in A)), "| A sin caída:", dict(Counter(i["sec"] for i in As)))
print(f"(4) con archivo en hipotesis/: A={sum(i['hip'] for i in A)}/{len(A)}; sin caída={sum(i['hip'] for i in As)}/{len(As)}")
print("(5) tf (A):", dict(Counter(i["tf"] for i in A)), "| sin caída:", dict(Counter(i["tf"] for i in As)))
print("familias (deriva_de) en A:", dict(Counter(i["der"] for i in A if i["der"] != "—")))
print("en papel dentro de A:", [i["nom"] for i in A if i["papel"]])
print(f"NO_PASA totales={sum(1 for r in ultimo.values() if r['veredicto']=='NO_PASA')}; campos faltantes (sobre todos NO_PASA): {faltas}")
