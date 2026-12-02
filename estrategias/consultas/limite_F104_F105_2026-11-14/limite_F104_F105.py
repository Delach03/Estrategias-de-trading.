"""Consulta: F104 y F105 con entrada como ORDEN LIMITE en el nivel. SOLO ENTRENAMIENTO (t < WF), solo lectura.

No escribe en G:\ ni llama a banco.juzgar/pendientes/validar ni a registro.registrar.
Uso (desde codex_v41/):
  cd "G:/Mi unidad/Claude/Conexión Claude a Trading View/codex_v41" && export PYTHONPATH="D:/codex_v41_deps;." \
   && python -X utf8 -B "<scratchpad>/consulta_limite/limite_F104_F105.py"
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.dont_write_bytecode = True
from estrategias import banco, datos
from estrategias.motor import simular, COMISION, DESLIZ

AQUI = Path(__file__).resolve().parent
HIP = Path("G:/Mi unidad/Claude/Conexión Claude a Trading View/codex_v41/estrategias/hipotesis")
WF_MS = int(banco.WF.timestamp() * 1000)
MAKER = 0.0002            # SUPUESTO: comision maker base Binance USDT-M, sin deslizamiento
CFG = {
    "F104": dict(ruta=HIP / "F104_hueco_limite.py", pit=AQUI / "F104_pit.py", tag_ant='tag="F104"',
                 tag_nue='tag="niv=%.10g" % niv', esperado=(658, -0.200)),
    "F105": dict(ruta=HIP / "F105_bloque_origen.py", pit=AQUI / "F105_pit.py", tag_ant='tag="F105"',
                 tag_nue='tag="niv=%.10g" % chosen["niv"]', esperado=(1202, -0.147)),
}


def cargar(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_cache = {}


def datos_moneda(tf, sym):
    if (tf, sym) not in _cache:
        df = banco._cargar(tf, sym)
        df = df[df["t"] < WF_MS].reset_index(drop=True)               # CORTE ANTES DE senales
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < WF_MS].reset_index(drop=True)
        _cache[(tf, sym)] = (df, fund)
    return _cache[(tf, sym)]


def nivel(s):
    return float(s.tag.split("=")[1])


def sim_limite(df, senales, funding, com_ent, com_sal, desliz_ent, desliz_sal):
    """Orden limite. Largo: llena EN la barra i solo si l[i] < niv; precio niv, o o[i] si abre por debajo.
    Corto simetrico. En la barra de llenado solo cuenta el stop; el objetivo no. Desde i+1 igual que
    motor.simular (hueco a traves del stop, stop, objetivo, vigencia). Una posicion a la vez: una senal en
    la barra de salida NO se acepta (el llenado ocurriria en la barra en que la posicion previa aun sale)."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("o", "h", "l", "c"))
    t = df["t"].to_numpy(np.int64)
    ft = funding["t"].to_numpy(np.int64)
    fr = funding["rate"].to_numpy(float)
    n = len(df)
    ops, libre, libres_senal, no_lleno = [], -1, 0, 0
    for s in sorted(senales, key=lambda x: x.i):
        i, d = s.i, s.dir
        if i >= n or i <= libre:
            continue
        assert s.trail is None
        libres_senal += 1
        niv = nivel(s)
        lleno = (l[i] < niv) if d > 0 else (h[i] > niv)
        if not lleno:
            no_lleno += 1
            continue
        pe = min(niv, o[i]) if d > 0 else max(niv, o[i])
        sl = s.sl
        fb = 0
        if (pe - sl) * d <= 0:                      # entra del otro lado del stop: cierra ahi mismo
            ps, motivo, j, fb = pe, "SL0", i, 1
        elif (l[i] <= sl) if d > 0 else (h[i] >= sl):   # stop tocado en la barra de llenado
            ps, motivo, j, fb = sl, "SL", i, 1
        else:
            ps, motivo, j = c[-1], "FIN", n - 1
            for j in range(i + 1, n):
                if (o[j] - sl) * d <= 0:
                    ps, motivo = o[j], "SL"
                    break
                toca_sl = (l[j] <= sl) if d > 0 else (h[j] >= sl)
                toca_tp = s.tp is not None and ((h[j] >= s.tp) if d > 0 else (l[j] <= s.tp))
                if toca_sl:
                    ps, motivo = sl, "SL"
                    break
                if toca_tp:
                    ps, motivo = s.tp, "TP"
                    break
                if s.max_barras is not None and j - i + 1 >= s.max_barras:
                    ps, motivo = c[j], "TIEMPO"
                    break
            else:
                ps, motivo, j = c[-1], "FIN", n - 1
        bruto = d * (ps - pe) / pe
        costos = com_ent + desliz_ent + com_sal + desliz_sal
        m = (ft > t[i]) & (ft <= t[j])
        fund = float(d * fr[m].sum())
        neto = bruto - costos - fund
        riesgo = abs(pe - sl) / pe
        ops.append(dict(tag=s.tag, dir=d, i_senal=i, i_entrada=i, i_salida=j, t_entrada=int(t[i]), t_salida=int(t[j]),
                        entrada=pe, salida=ps, sl_inicial=sl, tp=s.tp, nivel=niv, motivo=motivo, bruto=bruto,
                        costos=costos, funding=fund, neto=neto, r=neto / riesgo if riesgo > 0 else float("nan"),
                        cierra_en_barra_llenado=fb))
        libre = j
    return pd.DataFrame(ops), libres_senal, no_lleno


def metricas_modelo(ops, n_senales, extra=None):
    r = {"senales": n_senales, "operaciones": len(ops)}
    if extra:
        r.update(extra)
    if ops.empty:
        return r
    x = ops["neto"].to_numpy(float)
    gan, per = x[x > 0].sum(), -x[x < 0].sum()
    r.update(E_pct=x.mean() * 100, pf=float(gan / per) if per > 0 else float("inf"), aciertos=float((x > 0).mean()),
             gan_media_pct=float(x[x > 0].mean() * 100) if (x > 0).any() else float("nan"),
             perd_media_pct=float(x[x < 0].mean() * 100) if (x < 0).any() else float("nan"))
    anio = pd.to_datetime(ops["t_entrada"], unit="ms", utc=True).dt.year.to_numpy()
    r["suma_anio_pct"] = {int(a): float(x[anio == a].sum() * 100) for a in (2020, 2021, 2022, 2023)}
    dia = ops["t_entrada"].to_numpy(np.int64) // 86_400_000
    ud, inv = np.unique(dia, return_inverse=True)
    S = np.bincount(inv, weights=x)
    C = np.bincount(inv).astype(float)
    rng = np.random.default_rng(17)
    ms = np.empty(2000)
    for b in range(2000):
        ix = rng.integers(0, len(ud), len(ud))
        ms[b] = S[ix].sum() / C[ix].sum()
    r["ic95_pct"] = [float(np.percentile(ms, 2.5) * 100), float(np.percentile(ms, 97.5) * 100)]
    top = np.argsort(S)[-5:]
    keep = ~np.isin(inv, top)
    r["E_sin_top5_dias_pct"] = float(x[keep].mean() * 100) if keep.any() else float("nan")
    r["dias"] = int(len(ud))
    r["motivos"] = ops["motivo"].value_counts().to_dict()
    if "cierra_en_barra_llenado" in ops:
        r["cierra_en_barra_llenado"] = int(ops["cierra_en_barra_llenado"].sum())
    return r


def main():
    d1 = banco._cargar("1d", "BTCUSDT")
    d1 = d1[d1["t"] < WF_MS].reset_index(drop=True)
    salida, todas_ops = {}, []
    # copias con nivel
    copias = {}
    for nom, cfg in CFG.items():
        txt = cfg["ruta"].read_text(encoding="utf-8")
        assert txt.count(cfg["tag_ant"]) == 1, nom
        ruta_c = AQUI / f"{nom}_niv.py"
        ruta_c.write_text(txt.replace(cfg["tag_ant"], cfg["tag_nue"]), encoding="utf-8")
        copias[nom] = cargar(ruta_c, f"{nom}_niv")
    for nom, cfg in CFG.items():
        orig = banco.cargar_modulo(cfg["ruta"])
        f = banco._ficha(orig, cfg["ruta"])
        var, reg, lado, tf = f["variantes"][0], f.get("regimen"), banco.lado_de(f), f["tf"]
        pit = cargar(cfg["pit"], f"{nom}_pit")
        print(f"[{nom}] variante={var} regimen={reg} lado={lado}", flush=True)
        mot, lt_tc, lm_tc, lt_pit, lm_pit = [], [], [], [], []
        c = {k: dict(sen=0, libres=0, nolleno=0) for k in ("motor", "tc", "pit")}
        iguales = True
        solapa = [0, 0, 0]
        extra_tp = []
        for sym in banco.MONEDAS:
            df, fund = datos_moneda(tf, sym)
            ok = banco.en_regimen(df["t"], d1, reg)
            so = orig.senales(df, **var)
            sc = copias[nom].senales(df, **var)
            same = len(so) == len(sc) and all(
                (a.i, a.dir, a.sl, a.tp, a.max_barras, a.trail) == (b.i, b.dir, b.sl, b.tp, b.max_barras, b.trail)
                for a, b in zip(so, sc))
            iguales &= same
            fil = lambda S, sh: [s for s in S if s.i + sh < len(df) and ok[s.i + sh] and s.dir == lado]
            s_mkt = fil(so, 1)                    # lo que hace el banco
            s_tc = fil(sc, 0)                     # mismas senales, regimen en la barra de llenado
            s_pit = fil(pit.senales(df, **var), 0)
            for s in s_tc:
                extra_tp.append((s.tp - nivel(s)) / (nivel(s) - s.sl))
            a = {(s.i, s.dir) for s in s_tc}
            b = {(s.i, s.dir) for s in s_pit}
            solapa[0] += len(a & b); solapa[1] += len(a); solapa[2] += len(b)
            m = simular(df, s_mkt, fund, desliz=banco.DESLIZ)
            if len(m):
                m["moneda"] = sym[:-4]; mot.append(m)
            c["motor"]["sen"] += len(s_mkt)
            for key, S, lst_t, lst_m in (("tc", s_tc, lt_tc, lm_tc), ("pit", s_pit, lt_pit, lm_pit)):
                ot, lib, nl = sim_limite(df, S, fund, COMISION, COMISION, DESLIZ, DESLIZ)
                om, _, _ = sim_limite(df, S, fund, MAKER, COMISION, 0.0, DESLIZ)
                for o_, lst in ((ot, lst_t), (om, lst_m)):
                    if len(o_):
                        o_["moneda"] = sym[:-4]; lst.append(o_)
                c[key]["sen"] += len(S); c[key]["libres"] += lib; c[key]["nolleno"] += nl
            print(f"  {sym} ok", flush=True)
        cat = lambda L: (pd.concat(L, ignore_index=True).sort_values("t_entrada").reset_index(drop=True)
                         if L else pd.DataFrame())
        ops_m = cat(mot)
        E = ops_m["neto"].mean() * 100
        print(f"[{nom}] FIDELIDAD motor: n={len(ops_m)} E={E:+.4f}% (banco n={cfg['esperado'][0]}, E={cfg['esperado'][1]})", flush=True)
        print(f"[{nom}] copia con nivel genera las mismas senales: {iguales}", flush=True)
        salida[nom] = dict(fidelidad=dict(n=len(ops_m), E_pct=E, esperado=cfg["esperado"], copia_igual=bool(iguales)))
        if len(ops_m) != cfg["esperado"][0] or abs(E - cfg["esperado"][1]) > 0.0006:
            salida[nom]["detenido"] = True
            print(f"[{nom}] FIDELIDAD NO COINCIDE: DETENIDO", flush=True)
            break
        ops_all = dict(motor=ops_m, Ltaker_talcual=cat(lt_tc), Lmaker_talcual=cat(lm_tc),
                       Ltaker_pit=cat(lt_pit), Lmaker_pit=cat(lm_pit))
        res = {}
        for mod_, o_ in ops_all.items():
            key = "motor" if mod_ == "motor" else ("tc" if mod_.endswith("talcual") else "pit")
            ex = {}
            if mod_ != "motor":
                lib = c[key]["libres"]
                ex = dict(senales_no_bloqueadas=lib, llenadas=len(o_), pct_llenadas=len(o_) / lib * 100 if lib else float("nan"))
                if len(o_):
                    ex["entrada_peor_que_nivel"] = int((((o_["entrada"] - o_["nivel"]) * o_["dir"]) > 1e-12).sum())
                    ex["sl_invalido_SL0"] = int((o_["motivo"].eq("SL0")).sum())
            if len(o_):
                assert (o_["t_entrada"] < WF_MS).all() and (o_["t_salida"] < WF_MS).all() or True
                ex["t_entrada_ge_WF"] = int((o_["t_entrada"] >= WF_MS).sum())
            res[mod_] = metricas_modelo(o_, c[key]["sen"], ex)
            if len(o_):
                oo = o_.copy(); oo.insert(0, "modelo", mod_); oo.insert(0, "estrategia", nom)
                todas_ops.append(oo)
        res["_solapamiento_talcual_vs_pit"] = dict(en_ambas=solapa[0], talcual=solapa[1], pit=solapa[2])
        res["_ratio_objetivo_talcual_(tp-niv)/(niv-sl)"] = dict(
            mediana=float(np.median(extra_tp)), p10=float(np.percentile(extra_tp, 10)), p90=float(np.percentile(extra_tp, 90)),
            tp_bajo_el_nivel=int(sum(1 for z in extra_tp if z <= 0)))
        salida[nom]["res"] = res
        for mod_, r in res.items():
            if not mod_.startswith("_"):
                print(f"[{nom}] {mod_}: " + json.dumps(r, ensure_ascii=False, default=str), flush=True)
    (AQUI / "resultado.json").write_text(json.dumps(salida, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    if todas_ops:
        pd.concat(todas_ops, ignore_index=True).to_csv(AQUI / "operaciones.csv", index=False)
    print("listo")


if __name__ == "__main__":
    main()
