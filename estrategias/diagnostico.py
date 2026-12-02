"""Diagnóstico de pérdidas de una estrategia: la primera parte del protocolo del laboratorio interno (30-nov-2026).

    python -X utf8 -B -m estrategias.diagnostico F008v1_cohortes_5d [salida.json]

Lo pidió el operador: «si acierta tan poco, ¿a qué se debe? Si tuvo 15 pérdidas consecutivas es porque repite un
patrón que no corresponde… quiero saberlo para ajustar o prevenir». Sirve para cualquier estrategia de `pruebas/` o
`hipotesis/`. Usa la ventana de su familia (`laboratorio_interno/familias.json`; sin ella, el entrenamiento de
siempre) y, si la hay, la validación aparte. Solo describe: un filtro que salga de acá es una idea nueva que hay que
medir y validar como cualquier otra.

Qué mira, en cada ventana:
1. **Cómo pierde**: por motivo de salida (stop, tiempo, fin), cuánto tarda el stop y la excursión a favor antes de
   perder (MFE, en R). Si las perdedoras nunca fueron a favor, falla la ENTRADA (el momento). Si fueron a favor y
   devolvieron, falla la SALIDA.
2. **Rachas**: las operaciones de todas las monedas en orden de entrada. Por cada racha de 8 o más pérdidas: fechas,
   cuántas monedas y cuántos días distintos, lado, régimen y qué hizo BTC. Muchas monedas el mismo día no son 15
   errores: es UNA apuesta repetida en monedas que se mueven juntas.
3. **Simultaneidad**: cuántas operaciones entran el mismo día y del mismo lado que otras, y cuánto rinden.
4. **Contexto en la señal** (tercios con cortes de la ventana, aplicados igual a la validación): BTC en los 5 días
   previos a favor o en contra de la operación, la propia moneda en 5 días, volatilidad (ATR/precio) y funding a favor
   o en contra.
5. **Lados contra el azar**: largo y corto, cada uno contra entradas al azar del mismo lado y duración
   (`banco._nulo`). Dice si ganar en un lado es ventaja o solo la dirección del mercado.
6. **Inconcordancias**: lo que cambia de signo entre la ventana y la validación. Ahí la estrategia deja de
   corresponder a su mercado.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from . import banco, datos, metricas, pruebas
from .catalogo import atr
from .motor import simular

RACHA_MIN = 8
DIA = 86_400_000
CONTEXTO = ("btc_5d", "moneda_5d", "vol", "funding")
ETIQ = ["en contra / bajo", "medio", "a favor / alto"]


def _modulo(nombre: str):
    ruta = pruebas.CARPETA / f"{nombre}.py"
    ruta = ruta if ruta.is_file() else banco.HIPOTESIS / f"{nombre}.py"
    if not ruta.is_file():
        raise SystemExit(f"no existe {nombre} en pruebas/ ni en hipotesis/")
    mod = banco.cargar_modulo(ruta)
    return mod, banco._ficha(mod, ruta)


def _operaciones(mod, f: dict, desde: int, hasta: int):
    p = f["variantes"][0]
    btc: dict = {}
    d1 = pruebas._carga("1d", "BTCUSDT", hasta, btc)
    d1 = d1[d1["t"] < hasta].reset_index(drop=True)
    rng = np.random.default_rng(17)
    reg, lado = f.get("regimen"), banco.lado_de(f)
    filas, lados = [], {1: [], -1: []}
    for sym in banco.MONEDAS:
        df = pruebas._carga(f["tf"], sym, hasta, btc)
        df = df[df["t"] < hasta].reset_index(drop=True)
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < hasta].reset_index(drop=True)
        t = df["t"].to_numpy(np.int64)
        ok = banco.en_regimen(df["t"], d1, reg)
        sen = [s for s in mod.senales(df, **p) if s.i + 1 < len(df) and t[s.i + 1] >= desde
               and (ok[s.i + 1] if reg else True) and (not lado or s.dir == lado)]
        ops = simular(df, sen, fund, desliz=banco.DESLIZ)
        if not len(ops):
            continue
        h, l, c = (df[k].to_numpy(float) for k in ("h", "l", "c"))
        bc = df["btc_c"].to_numpy(float) if "btc_c" in df else c
        a = atr(df).to_numpy(float)
        fr = df["funding"].to_numpy(float) if "funding" in df else np.full(len(df), np.nan)
        desde_i = int(np.searchsorted(t, desde))
        for d in (1, -1):
            x = ops[ops["dir"] == d]
            if len(x) >= 5:
                lados[d].append((x["neto"].to_numpy(float), banco._nulo(df, x, desde_i, rng, ok if reg else None, fund)))
        for _, op in ops.iterrows():
            i, e, j, d = int(op["i_senal"]), int(op["i_entrada"]), int(op["i_salida"]), int(op["dir"])
            pe = float(op["entrada"])
            riesgo = abs(pe - float(op["sl_inicial"])) / pe
            hi, lo = (h[e:j + 1].max(), l[e:j + 1].min()) if j >= e else (pe, pe)
            mfe = ((hi - pe) if d > 0 else (pe - lo)) / pe / riesgo if riesgo > 0 else np.nan
            filas.append({"moneda": sym[:-4], "dir": d, "t": int(op["t_entrada"]), "r": float(op["r"]),
                          "motivo": op["motivo"], "barras": j - e + 1, "mfe_R": float(mfe),
                          "btc_5d": d * (bc[i] / bc[i - 30] - 1) if i >= 30 else np.nan,
                          "moneda_5d": d * (c[i] / c[i - 30] - 1) if i >= 30 else np.nan,
                          "vol": a[i] / c[i], "funding": -d * fr[i] if np.isfinite(fr[i]) else np.nan})
    E = pd.DataFrame(filas)
    if len(E):
        E = E.sort_values("t").reset_index(drop=True)
        E["regimen"] = metricas.tramo_90d(E["t"], d1).to_numpy()
    return E, lados


def _g(x) -> dict:
    return {"n": int(len(x)), "r_medio": float(x["r"].mean()) if len(x) else None,
            "aciertos": float((x["r"] > 0).mean()) if len(x) else None}


def _rachas(E) -> list[dict]:
    out, k0 = [], None
    perd = (E["r"] <= 0).to_numpy()
    for k in range(len(E) + 1):
        if k < len(E) and perd[k]:
            k0 = k if k0 is None else k0
            continue
        if k0 is not None and k - k0 >= RACHA_MIN:
            x = E.iloc[k0:k]
            out.append({"largo": int(k - k0), "desde": str(pd.Timestamp(x["t"].iloc[0], unit="ms"))[:16],
                        "hasta": str(pd.Timestamp(x["t"].iloc[-1], unit="ms"))[:16],
                        "monedas": int(x["moneda"].nunique()), "dias": int((x["t"] // DIA).nunique()),
                        "largos": int((x["dir"] > 0).sum()), "cortos": int((x["dir"] < 0).sum()),
                        "regimen": x["regimen"].value_counts().to_dict(),
                        "btc_5d_a_favor_medio": float(x["btc_5d"].mean()), "r_total": float(x["r"].sum()),
                        "motivos": x["motivo"].value_counts().to_dict()})
        k0 = None
    return out


def _resumen(E, lados, cortes) -> dict:
    res = {"total": _g(E)}
    res["por_motivo"] = {m: {**_g(x), "mfe_R_medio": float(x["mfe_R"].mean())} for m, x in E.groupby("motivo")}
    P, G = E[E["r"] <= 0], E[E["r"] > 0]
    res["perdedoras"] = {"n": int(len(P)), "stop_en_1_dia": float((P["barras"] <= 6).mean()) if len(P) else None,
                         "nunca_a_favor_0_5R": float((P["mfe_R"] < 0.5).mean()) if len(P) else None,
                         "fueron_a_favor_1R": float((P["mfe_R"] >= 1).mean()) if len(P) else None,
                         "mfe_R_mediana": float(P["mfe_R"].median()) if len(P) else None}
    res["ganadoras"] = {"n": int(len(G)), "r_medio": float(G["r"].mean()) if len(G) else None,
                        "barras_medias": float(G["barras"].mean()) if len(G) else None}
    res["rachas"] = _rachas(E)
    dl = E.groupby([E["t"] // DIA, "dir"])["moneda"].transform("count")
    res["simultaneidad"] = {"con_otra_mismo_dia_y_lado": float((dl > 1).mean()), "con_3_o_mas": float((dl >= 3).mean()),
                            "r_si_sola": _g(E[dl == 1]), "r_si_3_o_mas": _g(E[dl >= 3])}
    res["por_lado_y_regimen"] = {f"{'largo' if d > 0 else 'corto'}|{rg}": _g(x) for (d, rg), x in E.groupby(["dir", "regimen"])}
    res["contexto"] = {c: {str(k): _g(x) for k, x in E.groupby(pd.cut(E[c], [-np.inf, *cortes[c], np.inf], labels=ETIQ),
                                                                  observed=False)} for c in cortes}
    res["contexto_cortes"] = cortes
    res["lados_contra_azar"] = {}
    for d, xs in lados.items():
        if xs:
            real = np.concatenate([a for a, _ in xs])
            nl = np.concatenate([b for _, b in xs], axis=1)
            res["lados_contra_azar"]["largo" if d > 0 else "corto"] = {
                "n": int(len(real)), "real_pct": float(real.mean() * 100), "azar_pct": float(nl.mean() * 100),
                "exceso_pct": float((real.mean() - nl.mean()) * 100), "p": float((nl.mean(axis=1) >= real.mean()).mean())}
    return res


def inconcordancias(d: dict) -> list[str]:
    """Lo que cambia de signo (o de orden) entre la ventana y la validación."""
    a, b = d.get("ventana") or {}, d.get("validacion") or {}
    if not a or not b:
        return []
    out = []
    for c in CONTEXTO:
        x, y = (a.get("contexto") or {}).get(c) or {}, (b.get("contexto") or {}).get(c) or {}
        ra = [x.get(k, {}).get("r_medio") for k in (ETIQ[0], ETIQ[2])]
        rb = [y.get(k, {}).get("r_medio") for k in (ETIQ[0], ETIQ[2])]
        if None not in ra + rb and (ra[0] - ra[1]) * (rb[0] - rb[1]) < 0:
            out.append(f"{c}: en la ventana rinde más «{ETIQ[0] if ra[0] > ra[1] else ETIQ[2]}» "
                       f"({ra[0]:+.3f} contra {ra[1]:+.3f} R) y en la validación al revés ({rb[0]:+.3f} contra {rb[1]:+.3f})")
    for k, x in (a.get("por_lado_y_regimen") or {}).items():
        y = (b.get("por_lado_y_regimen") or {}).get(k)
        if y and x["n"] >= 20 and y["n"] >= 20 and x["r_medio"] * y["r_medio"] < 0:
            out.append(f"{k.replace('|', ' con BTC ').lower()}: {x['r_medio']:+.3f} R en la ventana y {y['r_medio']:+.3f} en la validación")
    for k, x in (a.get("lados_contra_azar") or {}).items():
        y = (b.get("lados_contra_azar") or {}).get(k)
        if y and x["exceso_pct"] * y["exceso_pct"] < 0:
            out.append(f"lado {k} contra el azar: {x['exceso_pct']:+.2f} % en la ventana y {y['exceso_pct']:+.2f} % en la validación")
    sa, sb = a.get("simultaneidad") or {}, b.get("simultaneidad") or {}
    if sa and sb:
        da = (sa["r_si_3_o_mas"]["r_medio"] or 0) - (sa["r_si_sola"]["r_medio"] or 0)
        db = (sb["r_si_3_o_mas"]["r_medio"] or 0) - (sb["r_si_sola"]["r_medio"] or 0)
        if da * db < 0:
            out.append(f"simultaneidad: con 3 o más monedas a la vez rinde {'más' if da > 0 else 'menos'} en la ventana y al revés en la validación")
    return out


def diagnosticar(nombre: str) -> dict:
    mod, f = _modulo(nombre)
    lin = pruebas._linaje(f)
    v = pruebas.ventana_de(lin)
    ventanas = {"ventana": (0, v["hasta_ms"])}
    if v.get("validacion_hasta_ms"):
        ventanas["validacion"] = (v["hasta_ms"], v["validacion_hasta_ms"])
    for _, h in ventanas.values():
        pruebas.permitido(lin, h)
    out = {"estrategia": nombre, "params": f["variantes"][0], "familia": v["familia"],
           "ventanas": {k: list(x) for k, x in ventanas.items()}}
    cortes = None
    for nom, (desde, hasta) in ventanas.items():
        E, lados = _operaciones(mod, f, desde, hasta)
        if not len(E):
            out[nom] = {"total": {"n": 0}}
            continue
        if cortes is None:
            cortes = {c: [float(q) for q in np.nanquantile(E[c], [1 / 3, 2 / 3])] for c in CONTEXTO}
        out[nom] = _resumen(E, lados, cortes)
    out["inconcordancias"] = inconcordancias(out)
    return out


def guardar(d: dict) -> "object":
    """Guarda el diagnóstico en la carpeta de la familia (`laboratorio_interno/familias/<familia>/diagnosticos/`)."""
    from . import expedientes
    from datetime import datetime, timezone
    dest = expedientes.carpeta_familia(d["familia"]) / "diagnosticos"
    dest.mkdir(parents=True, exist_ok=True)
    f = dest / f"{d['estrategia']}_{datetime.now(timezone.utc):%Y-%m-%d}.json"
    f.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return f


def ultimo(nombre: str) -> dict | None:
    from . import expedientes
    fam = expedientes.familia_de(nombre)
    fs = sorted((expedientes.carpeta_familia(fam) / "diagnosticos").glob(f"{nombre}_*.json"))
    return json.loads(fs[-1].read_text(encoding="utf-8")) if fs else None


def texto(d: dict) -> str:
    lin = [f"Diagnóstico de {d['estrategia']} ({d['familia']})"]
    for w in ("ventana", "validacion"):
        r = d.get(w)
        if not r or not r["total"].get("n"):
            continue
        p, s, lz = r["perdedoras"], r["simultaneidad"], r["lados_contra_azar"]
        lin += [f"== {w}: n {r['total']['n']} · R {r['total']['r_medio']:+.3f} · aciertos {r['total']['aciertos'] * 100:.0f} %",
                "  salidas: " + ", ".join(f"{k} {v['n']} ({v['r_medio']:+.2f} R)" for k, v in r["por_motivo"].items()),
                f"  perdedoras: {p['nunca_a_favor_0_5R'] * 100:.0f} % nunca fue +0,5 R a favor · {p['stop_en_1_dia'] * 100:.0f} % stop en 1 día"
                f" · {p['fueron_a_favor_1R'] * 100:.0f} % fue 1 R a favor y devolvió",
                f"  rachas de {RACHA_MIN}+: {len(r['rachas'])}"
                + (f" (la mayor {max(x['largo'] for x in r['rachas'])}, en {max(r['rachas'], key=lambda x: x['largo'])['monedas']} monedas)" if r["rachas"] else ""),
                f"  simultaneidad: {s['con_otra_mismo_dia_y_lado'] * 100:.0f} % entra con otra moneda · 3 o más {s['r_si_3_o_mas']['r_medio'] or 0:+.3f} R"
                f" contra sola {s['r_si_sola']['r_medio'] or 0:+.3f}",
                "  lados contra el azar: " + ", ".join(f"{k} {v['exceso_pct']:+.2f} % (p {v['p']:.2f})" for k, v in lz.items())]
    if d.get("inconcordancias"):
        lin += ["Inconcordancias (cambian de signo entre ventana y validación):"] + [f"  - {x}" for x in d["inconcordancias"]]
    return "\n".join(lin)


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not argv:
        print(__doc__)
        return 2
    d = diagnosticar(argv[0])
    f = guardar(d)
    if len(argv) > 1:
        from pathlib import Path
        Path(argv[1]).write_text(json.dumps(d, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(texto(d))
    print(f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
