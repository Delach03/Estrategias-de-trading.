"""30-nov (operador, sobre F008v4): «¿por qué tanta diferencia en el acierto de 2023?», «la estrategia pierde cuando el
mercado se pone en rojo… justo cuando el precio cae después de una lateralización», «2023 no es el mejor punto para ver
la estrategia: los datos más creíbles son los posteriores», y «sigamos con Bollinger».

1. Aciertos por año (toda la historia hasta el 10-nov-2026): n, % de aciertos, ganancia y pérdida medias, salidas,
   lados y cuánto aportan los 5 mejores episodios. Más el retorno de las 8 monedas en el año, para separar «la moneda
   se valorizó» de «la estrategia ganó» (los cortos no ganan con la moneda subiendo).
2. Caídas de la curva (operación a operación, al cierre estimado): las 5 mayores, con el contexto de BTC al empezar
   (régimen de 90 días, retorno de 20 días previos, si venía lateral) y lo que hizo BTC durante la caída. Y el R por
   estado de BTC al entrar: «cae después de lateral» (régimen LATERAL y BTC −5 % o peor en 5 días) contra el resto.
   Esto es DIAGNÓSTICO: incluye 2026 (ya mirado) y no se usa para elegir parámetros.
3. Bollinger de BTC (20, 2) en DIARIO, SOLO EN LA VENTANA (hasta dic-2025): estado al entrar (último día cerrado):
   ancho de banda en percentil de 180 días (compresión < 20 %), %B (debajo de la banda inferior, dentro, encima de la
   superior) y «ruptura de compresión» (compresión en los 10 días previos y hoy fuera de la banda). R por estado, por
   lado y por año 2023/2024/2025. 2026 NO se mira acá: queda para la validación del plan.

    PYTHONPATH="D:/codex_v41_deps;." python -X utf8 -B estrategias/pruebas/mediciones/medir_f008v4_aciertos_caidas_bollinger.py <salida.json>
"""
import json
import sys

import numpy as np
import pandas as pd

from estrategias import banco, diagnostico, metricas, pruebas

DIA = 86_400_000
BARRA = 4 * 3_600_000


def g(x):
    r = x["r"]
    return {"n": int(len(x)), "r_medio": float(r.mean()) if len(x) else None,
            "aciertos": float((r > 0).mean()) if len(x) else None}


def episodios(E):
    ep, n, ult, cur = np.zeros(len(E), int), 0, {}, {}
    for i, (t, d) in enumerate(zip(E["t"].to_numpy(), E["dir"].to_numpy())):
        if d not in ult or t - ult[d] >= DIA:
            n += 1
            cur[d] = n
        ep[i] = cur[d]
        ult[d] = t
    return ep


def btc_diario(hasta):
    b = pruebas._carga("1d", "BTCUSDT", hasta, {})
    b = b[b["t"] < hasta].reset_index(drop=True)
    c = b["c"]
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    up, lo = mid + 2 * sd, mid - 2 * sd
    b["bw"] = (up - lo) / mid
    b["bw_pct"] = b["bw"].rolling(180, min_periods=60).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    b["pctb"] = (c - lo) / (up - lo)
    b["compresion"] = b["bw_pct"] < 0.20
    b["comp_10d"] = b["compresion"].rolling(10, min_periods=1).max().astype(bool)
    b["ret20"] = c / c.shift(20) - 1
    b["ret5"] = c / c.shift(5) - 1
    b["cierre"] = b["t"] + DIA
    return b


def al_entrar(b, te):
    k = np.searchsorted(b["cierre"].to_numpy(np.int64), te, side="right") - 1
    assert (k >= 0).all(), "entrada antes del primer día de BTC"
    return b.iloc[k].reset_index(drop=True)


def anios(E, monedas_ret):
    out = {}
    anio = pd.to_datetime(E["t"], unit="ms").dt.year
    ep = episodios(E)
    for a, x in E.groupby(anio):
        G, P = x[x["r"] > 0], x[x["r"] <= 0]
        s = pd.Series(x["r"].to_numpy()).groupby(ep[x.index]).sum().sort_values(ascending=False)
        out[str(a)] = {**g(x), "ganancia_media": float(G["r"].mean()) if len(G) else None,
                       "perdida_media": float(P["r"].mean()) if len(P) else None,
                       "salidas": {m: int(v) for m, v in x["motivo"].value_counts().items()},
                       "largo": g(x[x["dir"] > 0]), "corto": g(x[x["dir"] < 0]),
                       "r_total": float(x["r"].sum()), "r_top5_episodios": float(s.head(5).sum()),
                       "ganadoras_3R_o_mas": int((x["r"] >= 3).sum()), "monedas_retorno_medio": monedas_ret.get(int(a))}
    return out


def retorno_monedas(hasta):
    out = {}
    for sym in banco.MONEDAS:
        d = pruebas._carga("1d", sym, hasta, {})
        d = d[d["t"] < hasta]
        y = pd.to_datetime(d["t"], unit="ms").dt.year
        for a, x in d.groupby(y):
            out.setdefault(int(a), []).append(float(x["c"].iat[-1] / x["o"].iat[0] - 1))
    return {a: float(np.mean(v)) for a, v in out.items()}


def caidas(E, b, k=5):
    t_sal = (E["t"] + E["barras"] * BARRA).to_numpy(np.int64)
    o = np.argsort(t_sal, kind="stable")
    eq = np.concatenate([[0.0], np.cumsum(E["r"].to_numpy()[o])])
    ts = np.concatenate([[t_sal[o][0]], t_sal[o]])
    out, usados = [], np.zeros(len(eq), bool)
    pico = np.maximum.accumulate(eq)
    dd = pico - eq
    for _ in range(k):
        dd2 = np.where(usados, 0, dd)
        j = int(np.argmax(dd2))
        if dd2[j] <= 0:
            break
        i = int(np.flatnonzero(eq[:j + 1] == pico[j])[-1])
        usados[i:j + 1] = True
        ops = E.iloc[o[max(i - 0, 0):j]] if j > i else E.iloc[[]]
        t0, t1 = int(ts[i]), int(ts[j])
        bi = b[(b["cierre"] <= t0)].iloc[-1] if (b["cierre"] <= t0).any() else None
        bt = b[(b["cierre"] > t0) & (b["cierre"] <= t1)]
        reg0 = metricas.tramo_90d(pd.Series([t0]), b[["t", "o", "h", "l", "c"]]).iat[0]
        out.append({"desde": str(pd.Timestamp(t0, unit="ms"))[:10], "hasta": str(pd.Timestamp(t1, unit="ms"))[:10],
                    "caida_R": float(dd[j]), "operaciones": int(len(ops)),
                    "largos": g(ops[ops["dir"] > 0]), "cortos": g(ops[ops["dir"] < 0]),
                    "btc_regimen_al_empezar": reg0,
                    "btc_ret20_previo": float(bi["ret20"]) if bi is not None else None,
                    "btc_durante": float(bt["c"].iat[-1] / bt["o"].iat[0] - 1) if len(bt) else None})
    return out


def main(salida):
    mod, f = diagnostico._modulo("F008v4_cohortes_adx")
    lin = pruebas._linaje(f)
    v = pruebas.ventana_de(lin)
    hv, hval = v["hasta_ms"], v["validacion_hasta_ms"]
    pruebas.permitido(lin, hval)
    E, _ = diagnostico._operaciones(mod, f, 0, hval)
    b = btc_diario(hval)
    out = {"fecha": "2026-11-30", "control": g(E)}
    out["anios"] = anios(E, retorno_monedas(hval))
    out["caidas"] = caidas(E, b)
    s = al_entrar(b, E["t"].to_numpy(np.int64))
    btc5 = s["ret5"].to_numpy()
    cae_lat = (E["regimen"].to_numpy() == "LATERAL") & (btc5 <= -0.05)
    tramo = np.where(E["t"].to_numpy() < hv, "ventana", "2026")
    out["cae_despues_de_lateral"] = {tr: {"si": {**g(E[(tramo == tr) & cae_lat]),
                                                 "largo": g(E[(tramo == tr) & cae_lat & (E["dir"] > 0)]),
                                                 "corto": g(E[(tramo == tr) & cae_lat & (E["dir"] < 0)])},
                                          "no": g(E[(tramo == tr) & ~cae_lat])} for tr in ("ventana", "2026")}
    out["por_regimen"] = {tr: {rg: {**g(x), "largo": g(x[x["dir"] > 0]), "corto": g(x[x["dir"] < 0])}
                               for rg, x in E[tramo == tr].groupby("regimen")} for tr in ("ventana", "2026")}
    # Bollinger: SOLO ventana
    W = E[tramo == "ventana"].reset_index(drop=True)
    sw = s[tramo == "ventana"].reset_index(drop=True)
    est = np.select([sw["pctb"] < 0, sw["pctb"] > 1], ["debajo", "encima"], "dentro")
    rup = sw["comp_10d"].fillna(False).to_numpy() & (est != "dentro")
    comp = sw["compresion"].fillna(False).to_numpy()
    favor = (W["dir"].to_numpy() * np.sign(sw["pctb"].to_numpy() - 0.5)) > 0
    anio = pd.to_datetime(W["t"], unit="ms").dt.year.to_numpy()
    def tabla(m):
        return {**g(W[m]), "largo": g(W[m & (W["dir"] > 0).to_numpy()]), "corto": g(W[m & (W["dir"] < 0).to_numpy()]),
                "por_anio": {str(a): g(W[m & (anio == a)]) for a in (2023, 2024, 2025)}}
    out["bollinger_ventana"] = {
        "pctb": {e: tabla(est == e) for e in ("debajo", "dentro", "encima")},
        "compresion_hoy": {"si": tabla(comp), "no": tabla(~comp)},
        "ruptura_de_compresion": {"si": tabla(rup), "no": tabla(~rup),
                                  "si_a_favor_de_la_ruptura": tabla(rup & favor), "si_en_contra": tabla(rup & ~favor)},
        "ancho_tercios": {}}
    q = np.nanquantile(sw["bw_pct"], [1 / 3, 2 / 3])
    for nom, m in (("bajo", sw["bw_pct"] < q[0]), ("medio", (sw["bw_pct"] >= q[0]) & (sw["bw_pct"] < q[1])), ("alto", sw["bw_pct"] >= q[1])):
        out["bollinger_ventana"]["ancho_tercios"][nom] = tabla(m.fillna(False).to_numpy())
    with open(salida, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "f008v4_aciertos_caidas_bollinger.json"))
