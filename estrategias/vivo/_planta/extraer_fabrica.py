"""Junta datos del laboratorio para la vista animada. Solo lee. Solo entrenamiento (nada de walk-forward)."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

V = Path(sys.argv[1])
salida = Path(sys.argv[2])

def jl(p):
    out = []
    for l in open(p, encoding="utf-8"):
        l = l.strip()
        if l:
            try: out.append(json.loads(l))
            except Exception: pass
    return out

banco = jl(V / "banco.jsonl")
ultimo = {}
for r in banco:
    ultimo[r["nombre"]] = r
hips = []
for nom, r in ultimo.items():
    tr = (r.get("tramos") or {}).get("entrenamiento") or {}
    res = tr.get("resumen") or {}
    cri = tr.get("criterios") or {}
    falla = [k.split("_")[0] for k, v in cri.items() if v is False and k != "sobrevive"]
    hips.append({
        "n": nom, "s": r.get("seccion") or "—", "tf": r.get("tf"), "reg": r.get("regimen"),
        "v": r.get("veredicto"), "ops": res.get("n"),
        "e": round(res["expectativa"] * 100, 3) if res.get("expectativa") is not None else None,
        "pf": round(res["pf"], 2) if res.get("pf") is not None else None,
        "p": tr.get("p_nulo"), "f": falla, "d": r.get("deriva_de"),
        "t": r.get("t_ms"), "m": (r.get("mecanismo") or "")[:260],
    })
hips.sort(key=lambda h: h["t"] or 0)

fab = jl(V / "fabrica.jsonl")
corridas = []
for r in fab:
    p = r.get("propuesta") or {}
    corridas.append({"t": r.get("t_ms"), "costo": round(p.get("costo_usd") or 0, 2),
                     "ok": p.get("ok"), "err": (str(p.get("error"))[:80] if p.get("error") else None),
                     "tema": (r.get("tema") or "")[:90], "turnos": p.get("turnos"),
                     "c_const": round(p.get("costo_constructor") or 0, 2),
                     "res": (p.get("resumen") or "")[:900]})
for c in corridas[:-8]:
    c["res"] = ""                                      # solo los últimos resúmenes del constructor

cat = json.load(open(V / "catalogo.json", encoding="utf-8"))
lab = json.load(open(V / "laboratorio.json", encoding="utf-8"))
cierres = jl(V / "papel_cierres.jsonl")
abiertas = jl(V / "papel.jsonl")
cerrados_ids = {c["id"] for c in cierres}
porest = defaultdict(lambda: {"cerradas": 0, "r": 0.0, "abiertas": 0, "ult": []})
for c in cierres:
    e = porest[c["estrategia"]]; e["cerradas"] += 1; e["r"] += c.get("r") or 0
    e["ult"].append({"sym": c["simbolo"].replace("USDT", ""), "dir": c["dir"], "r": round(c.get("r") or 0, 2), "t": c["t_cierre"]})
for a in abiertas:
    if a["id"] not in cerrados_ids:
        porest[a["estrategia"]]["abiertas"] += 1
papel = []
for nom in [c["nombre"] for c in cat] + ["OP_COMBINADO"]:
    e = porest[nom]
    cc = next((c for c in cat if c["nombre"] == nom), {})
    l = lab.get(nom, {})
    papel.append({"n": nom, "s": cc.get("seccion", "prueba"), "tf": cc.get("tf", "—"), "reg": cc.get("regimen"),
                  "cerradas": e["cerradas"], "abiertas": e["abiertas"], "r": round(e["r"], 2),
                  "ult": sorted(e["ult"], key=lambda x: x["t"])[-6:], "estado": l.get("estado"), "motivo": l.get("motivo")})

ctrl = json.load(open(V / "fabrica_control.json", encoding="utf-8"))
out = {"hips": hips, "corridas": corridas, "papel": papel, "ctrl": ctrl,
       "conteo": dict(Counter(h["v"] for h in hips)),
       "costo_total": round(sum(c["costo"] for c in corridas), 2)}
salida.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(len(hips), out["conteo"], len(corridas), out["costo_total"])
for p in papel: print(p["n"], p["cerradas"], p["abiertas"], p["r"], p["estado"])
print(Counter(h["s"] for h in hips))
