"""30-nov (operador): F008v1 con stop a breakeven tras N días, y lectura de volumen y vela en sus entradas.

Mide con una COPIA de `motor.simular` (motor.py está firmado y no se toca) que agrega un solo cambio: tras `be`
barras desde la entrada, el stop pasa al precio de entrada más los costos (la operación queda en ~0 neto). Dos
modos: «si_gana» (solo si la barra anterior cerró a favor más allá de ese nivel) y «siempre» (si va perdiendo, el
hueco a través del stop la cierra en la apertura: equivale a cortar las perdedoras a los N días).
Control: con be=None la copia tiene que dar exactamente lo mismo que motor.simular.

Ventanas: entrenamiento (< 2024) y 2024 aparte (F008 ya abrió su tramo ciego, ciego.json wf_visto).

    python -X utf8 -B estrategias/pruebas/mediciones/medir_f008v1_be_volumen.py <salida.json>
"""
import json, sys
from dataclasses import asdict
import numpy as np, pandas as pd
from estrategias import banco, datos, pruebas
from estrategias.motor import simular, Operacion, COMISION

VAR = banco.cargar_modulo(pruebas.CARPETA / "F008v1_cohortes_5d.py")
P = {"q": 0.90, "w": 120, "k_tr": 0.0}
MS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)
VENTANAS = {"entrenamiento": (0, MS("2024-01-01")), "2024": (MS("2024-01-01"), MS("2025-01-01"))}


def simular_be(df, senales, funding, be=None, modo="si_gana", comision=COMISION, desliz=banco.DESLIZ):
    o, h, l, c = (df[k].to_numpy(float) for k in ("o", "h", "l", "c"))
    t = df["t"].to_numpy(np.int64)
    ft, fr = funding["t"].to_numpy(np.int64), funding["rate"].to_numpy(float)
    n, ops, libre_desde = len(df), [], 0
    costos = 2 * (comision + desliz)
    for s in sorted(senales, key=lambda x: x.i):
        e = s.i + 1
        if e >= n or s.i < libre_desde:
            continue
        pe = o[e]
        if (pe - s.sl) * s.dir <= 0:
            continue
        nivel_be = pe * (1 + s.dir * costos)
        sl, extremo, motivo, j, ps, movido = s.sl, pe, "FIN", e, c[-1], False
        for j in range(e, n):
            if j > e:
                if s.trail is not None:
                    extremo = max(extremo, h[j - 1]) if s.dir > 0 else min(extremo, l[j - 1])
                    cand = extremo - s.dir * s.trail
                    sl = max(sl, cand) if s.dir > 0 else min(sl, cand)
                if be is not None and not movido and j - e >= be:
                    if modo == "siempre" or (c[j - 1] - nivel_be) * s.dir > 0:
                        sl = max(sl, nivel_be) if s.dir > 0 else min(sl, nivel_be)
                        movido = True
                if (o[j] - sl) * s.dir <= 0:
                    ps, motivo = o[j], ("BE" if movido else "TRAIL" if sl != s.sl else "SL")
                    break
            toca_sl = (l[j] <= sl) if s.dir > 0 else (h[j] >= sl)
            if toca_sl:
                ps, motivo = sl, ("BE" if movido else "TRAIL" if sl != s.sl else "SL")
                break
            if s.max_barras is not None and j - e + 1 >= s.max_barras:
                ps, motivo = c[j], "TIEMPO"
                break
        else:
            ps, motivo, j = c[-1], "FIN", n - 1
        bruto = s.dir * (ps - pe) / pe
        m = (ft > t[e]) & (ft <= t[j])
        fund = float(s.dir * fr[m].sum())
        neto = bruto - costos - fund
        riesgo = abs(pe - s.sl) / pe
        ops.append(Operacion(s.tag, s.dir, s.i, e, j, int(t[e]), int(t[j]), pe, ps, s.sl, motivo,
                             bruto, costos, fund, neto, neto / riesgo if riesgo > 0 else float("nan")))
        libre_desde = j
    return pd.DataFrame([asdict(x) for x in ops])


def datos_ventana(desde, hasta):
    for sym in banco.MONEDAS:
        df = banco._cargar("4h", sym)
        df = df[df["t"] < hasta].reset_index(drop=True)
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < hasta].reset_index(drop=True)
        t = df["t"].to_numpy(np.int64)
        sen = [s for s in VAR.senales(df, **P) if s.i + 1 < len(df) and t[s.i + 1] >= desde]
        yield sym, df, fund, sen


def resumen(ops):
    r = ops["r"].to_numpy(float)
    g, p = r[r > 0], r[r <= 0]
    return {"n": int(len(r)), "r_medio": float(r.mean()), "r_total": float(r.sum()), "e_pct": float(ops["neto"].mean() * 100),
            "aciertos": float((r > 0).mean()), "gana_media_R": float(g.mean()) if len(g) else None,
            "pierde_media_R": float(p.mean()) if len(p) else None,
            "proporcion": float(g.mean() / -p.mean()) if len(g) and len(p) and p.mean() < 0 else None,
            "pf": float(g.sum() / -p.sum()) if len(p) and p.sum() < 0 else None,
            "racha": int(max((len(x) for x in "".join("p" if v <= 0 else "g" for v in r).split("g")), default=0)),
            "motivos": ops["motivo"].value_counts().to_dict()}


def rasgos(df, ops):
    """Volumen y vela de la barra de la señal (la última cerrada antes de entrar)."""
    v, tb, o, c, h, l = (df[k].to_numpy(float) for k in ("vol", "tbuy", "o", "c", "h", "l"))
    media = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    i, d = ops["i_senal"].to_numpy(int), ops["dir"].to_numpy(int)
    rango = np.where(h[i] - l[i] > 0, h[i] - l[i], np.nan)
    return pd.DataFrame({"vol_rel": v[i] / media[i],
                         "taker_a_favor": d * (tb[i] / v[i] - 0.5),
                         "vela_a_favor": d * np.sign(c[i] - o[i]),
                         "cuerpo": np.abs(c[i] - o[i]) / rango})


out = {"control": {}, "be": {}, "volumen": {}}
for nombre, (desde, hasta) in VENTANAS.items():
    base, pools = [], {}
    for sym, df, fund, sen in datos_ventana(desde, hasta):
        a, b = simular(df, sen, fund, desliz=banco.DESLIZ), simular_be(df, sen, fund)
        out["control"].setdefault(nombre, []).append(bool(len(a) == len(b) and np.allclose(a["neto"], b["neto"])))
        base.append(pd.concat([a.reset_index(drop=True), rasgos(df, a)], axis=1))
        for modo in ("si_gana", "siempre"):
            for dias in (1, 2, 3):
                pools.setdefault(f"{modo}_{dias}d", []).append(simular_be(df, sen, fund, be=6 * dias, modo=modo))
    B = pd.concat(base, ignore_index=True)
    out["be"][nombre] = {"sin_be": resumen(B), **{k: resumen(pd.concat(v, ignore_index=True)) for k, v in pools.items()}}
    vol = {}
    for col, cortes, etiquetas in (("vol_rel", [0, 0.8, 1.5, np.inf], ["bajo (<0,8x)", "normal", "alto (>1,5x)"]),
                                   ("taker_a_favor", [-1, -0.02, 0.02, 1], ["en contra", "neutro", "a favor"]),
                                   ("vela_a_favor", [-2, -0.5, 0.5, 2], ["en contra", "doji", "a favor"])):
        g = pd.cut(B[col], cortes, labels=etiquetas)
        vol[col] = {str(k): {"n": int(len(x)), "r_medio": float(x["r"].mean()) if len(x) else None}
                    for k, x in B.groupby(g, observed=False)}
    out["volumen"][nombre] = vol
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out["control"]))
