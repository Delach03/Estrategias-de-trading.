"""Mapa de parámetros de F053 y F004: ¿meseta o pico? SOLO ENTRENAMIENTO (t < WF), solo lectura.

Corta cada DataFrame a t < WF ANTES de llamar a `senales`. No llama a juzgar/pendientes/validar ni a
registro.registrar. Copia la rama de entrenamiento de banco.juzgar.
Uso (desde codex_v41/):  PYTHONPATH="D:/codex_v41_deps;." python -X utf8 -B estrategias/consultas/afinar_F053_F004_2026-11-10.py
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
from estrategias import banco, datos, metricas
from estrategias.motor import simular

AQUI = Path(__file__).resolve().parent
WF_MS = int(banco.WF.timestamp() * 1000)
HIP = AQUI.parent / "hipotesis"

CFG = {
    "F053": dict(
        ruta=HIP / "F053_techo_rentado.py",
        central={"n_r": 36, "q_f": 0.60, "w_h": 60, "q_rec": 6, "max_b": 48, "k_tr": 0.0},
        centro_const={"TP_MAX": 3.0, "TP_MIN": 1.3, "TOL": 0.04},
        params={"n_r": [24, 30, 36, 42, 48, 60], "q_f": [0.0, 0.40, 0.50, 0.60, 0.70, 0.80],
                "w_h": [36, 48, 60, 72, 96], "q_rec": [2, 4, 6, 8], "max_b": [24, 36, 48, 72],
                "k_tr": [0.0, 1.0, 1.5]},
        consts={"TP_MAX": [2.0, 3.0, 4.0], "TP_MIN": [1.0, 1.3, 1.6], "TOL": [0.0, 0.04, 0.08]},
        g2=("n_r", "q_f"), esperado=(156, 1.418)),
    "F004": dict(
        ruta=HIP / "F004_reclamo.py",
        central={"n": 30, "m": 6, "q": 4},
        centro_const={"K_STOP": 0.5, "MAX_BARRAS": 18, "RANGO_MIN": 3.0, "RECORRIDO_MIN": 1.0, "TOL_FLUJO": 0.0},
        params={"n": [20, 25, 30, 35, 45, 60], "m": [3, 4, 6, 8, 12], "q": [2, 3, 4, 6, 8]},
        consts={"K_STOP": [0.25, 0.5, 0.75, 1.0], "MAX_BARRAS": [12, 18, 24, 36], "RANGO_MIN": [2.0, 3.0, 4.0],
                "RECORRIDO_MIN": [0.5, 1.0, 1.5], "TOL_FLUJO": [0.0, 0.05, 0.15, 9.0]},
        g2=("n", "q"), esperado=(108, 2.625)),
}

_cache = {}


def datos_moneda(tf, sym):
    k = (tf, sym)
    if k not in _cache:
        df = banco._cargar(tf, sym)
        df = df[df["t"] < WF_MS].reset_index(drop=True)          # CORTE ANTES DE senales
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < WF_MS].reset_index(drop=True)
        _cache[k] = (df, fund)
    return _cache[k]


_d1 = {}


def d1_btc():
    if "d" not in _d1:
        d = banco._cargar("1d", "BTCUSDT")
        _d1["d"] = d[d["t"] < WF_MS].reset_index(drop=True)
    return _d1["d"]


def celda(mod, f, p, consts):
    """Una celda: parámetros p + constantes del módulo. Devuelve métricas agregadas de las 8 monedas."""
    viejos = {k: getattr(mod, k) for k in consts}
    for k, v in consts.items():
        setattr(mod, k, v)
    try:
        reg, lado, tf = f.get("regimen"), banco.lado_de(f), f["tf"]
        rng = np.random.default_rng(17)
        todas_ops, nulos, por_moneda = [], [], {}
        for sym in banco.MONEDAS:
            df, fund = datos_moneda(tf, sym)
            ok = banco.en_regimen(df["t"], d1_btc(), reg)
            sen = mod.senales(df, **p)
            if reg:
                sen = [s for s in sen if s.i + 1 < len(df) and ok[s.i + 1]]
            if lado:
                sen = [s for s in sen if s.dir == lado]
            ops = simular(df, sen, fund, desliz=banco.DESLIZ)
            todas_ops.append(ops)
            por_moneda[sym[:-4]] = (len(ops), float(ops["neto"].mean()) if len(ops) else None)
            if len(ops) >= 5:
                nl = banco._nulo(df, ops, 0, rng, ok[:len(df)] if reg else None, fund)
                nulos.append((ops["neto"].to_numpy(float), nl))
        con = [o for o in todas_ops if len(o)]
        if not con:
            return {"n": 0}
        ops = pd.concat(con, ignore_index=True).sort_values("t_entrada").reset_index(drop=True)
        r = metricas.resumen(ops)
        n = r["n"]
        real = np.concatenate([x for x, _ in nulos])
        nl = np.concatenate([y for _, y in nulos], axis=1)
        p_nulo = float((nl.mean(axis=1) >= real.mean()).mean())
        anio = pd.to_datetime(ops["t_entrada"], unit="ms", utc=True).dt.year
        e_anio = {int(a): (float(ops.loc[anio == a, "neto"].mean() * 100), int((anio == a).sum()))
                  for a in sorted(anio.unique())}
        mon_pos = sum(1 for (k, e) in por_moneda.values() if k >= 5 and e is not None and e > 0)
        mon_ok = sum(1 for (k, e) in por_moneda.values() if k >= 5)
        return {"n": n, "E": r["expectativa"] * 100, "PF": r["pf"], "acierto": r["aciertos"],
                "SR": r["sr"], "t": r["sr"] * math.sqrt(n), "mon_pos": mon_pos, "mon_ok": mon_ok,
                "E_anio": e_anio, "p_nulo": p_nulo,
                "por_moneda": {k: [a, (b * 100 if b is not None else None)] for k, (a, b) in por_moneda.items()}}
    finally:
        for k, v in viejos.items():
            setattr(mod, k, v)


def clave(p, c):
    return json.dumps([sorted(p.items()), sorted(c.items())])


def correr(nom):
    cfg = CFG[nom]
    mod = banco.cargar_modulo(cfg["ruta"])
    f = banco._ficha(mod, cfg["ruta"])
    assert f["variantes"][0] == cfg["central"], "la variante principal de la ficha no es la central pedida"
    res = {}          # clave -> dict(p, c, m)
    etiqueta = {}     # clave -> lista de (grupo, valor)

    def pedir(grupo, valor, p, c):
        k = clave(p, c)
        etiqueta.setdefault(k, []).append((grupo, valor))
        if k in res:
            return
        t0 = time.time()
        try:
            m = celda(mod, f, p, c)
        except Exception as e:                                  # noqa
            m = {"error": f"{type(e).__name__}: {e}"}
        res[k] = {"p": p, "c": c, "m": m}
        txt = (f"n={m.get('n')} E={m.get('E', float('nan')):+.3f}% PF={m.get('PF', float('nan')):.3f}"
               if "error" not in m else m["error"])
        print(f"[{nom}] {grupo}={valor} -> {txt} ({time.time()-t0:.0f}s)", flush=True)

    cen_p, cen_c = cfg["central"], cfg["centro_const"]
    pedir("central", "-", cen_p, cen_c)
    c0 = res[clave(cen_p, cen_c)]["m"]
    n0, pf0 = cfg["esperado"]
    print(f"[{nom}] CORDURA: n={c0.get('n')} (banco {n0}), PF={c0.get('PF')} (banco {pf0})", flush=True)
    if c0.get("n") != n0 or abs(c0.get("PF", 0) - pf0) > 0.0015:
        return {"cordura_fallo": True, "central": c0, "esperado": cfg["esperado"]}
    for par, vals in cfg["params"].items():
        for v in vals:
            pedir(par, v, {**cen_p, par: v}, cen_c)
    for par, vals in cfg["consts"].items():
        for v in vals:
            pedir(par, v, cen_p, {**cen_c, par: v})
    a, b = cfg["g2"]
    for va in cfg["params"][a]:
        for vb in cfg["params"][b]:
            pedir(f"2D {a}x{b}", (va, vb), {**cen_p, a: va, b: vb}, cen_c)
    return {"cordura_fallo": False, "cfg": {k: cfg[k] for k in ("central", "centro_const", "params", "consts", "g2", "esperado")},
            "celdas": [{"p": v["p"], "c": v["c"], "m": v["m"], "etiquetas": etiqueta[k]} for k, v in res.items()],
            "n_celdas_distintas": len(res)}


def main():
    t0 = time.time()
    salida = {}
    for nom in ("F053", "F004"):
        salida[nom] = correr(nom)
        if salida[nom]["cordura_fallo"]:
            print(f"DETENIDO: la cordura de {nom} no coincide", flush=True)
            break
    salida["segundos"] = time.time() - t0
    (AQUI / "afinar_F053_F004_2026-11-10.json").write_text(
        json.dumps(salida, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"listo en {salida['segundos']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
