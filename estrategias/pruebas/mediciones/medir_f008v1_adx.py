"""30-nov (operador, por la sesión lateral: «procederemos con ADX»). Antes de armar F008v4, mide en las operaciones
ya simuladas de F008v1 cómo cambia el resultado según la FUERZA de la tendencia de BTC (ADX 14 de Wilder) en la
señal, en 4 h y en diario. SOLO la ventana de la familia (2020 → dic-2025): 2026 no se mira acá.

Causal: el ADX es el de la última vela de BTC CERRADA antes de la entrada (4 h: la vela de la señal; diario: el último
día UTC completo, armado con sus 6 velas de 4 h).

Puerta (escrita en el plan antes de medir): si en el marco elegido las operaciones con ADX >= 25 rinden igual o más
que las de ADX < 25 en 2 de los 3 años 2023–2025, la hipótesis queda refutada y no se arma la variante.
Marco: el que tenga más años con «R con ADX alto < R con ADX bajo»; empate → la mayor diferencia media.

    PYTHONPATH="D:/codex_v41_deps;." python -X utf8 -B estrategias/pruebas/mediciones/medir_f008v1_adx.py <salida.json>
"""
import json
import sys

import numpy as np
import pandas as pd

from estrategias import diagnostico, pruebas

DIA = 86_400_000
BARRA = 4 * 3_600_000
TRAMOS = [0, 20, 25, 30, 40, 101]
ETQ = ["<20", "20-25", "25-30", "30-40", ">=40"]
UMBRAL = 25
ANIOS = (2023, 2024, 2025)


def adx_dmi(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14):
    """ADX de Wilder y +DI/−DI (medias RMA, alpha 1/n). Recursivo: cada valor usa solo barras <= i."""
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    rma = lambda s: s.ewm(alpha=1 / n, adjust=False).mean()
    atr_ = rma(tr)
    pdi, mdi = 100 * rma(pdm) / atr_, 100 * rma(mdm) / atr_
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return rma(dx.fillna(0)), pdi, mdi


def series_btc(hasta: int) -> dict:
    b = pruebas._carga("4h", "BTCUSDT", hasta, {})
    b = b[b["t"] < hasta].reset_index(drop=True)
    h, l, c = (b[k] for k in ("h", "l", "c"))
    a4, p4, m4 = adx_dmi(h, l, c)
    dia = b["t"] // DIA
    g = pd.DataFrame({"d": dia, "h": h, "l": l, "c": c}).groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"),
                                                                         n=("c", "size"))
    g = g[g["n"] == 6]
    ad, pd_, md = adx_dmi(g["h"], g["l"], g["c"])
    return {"4h": (b["t"].to_numpy(np.int64) + BARRA, a4.to_numpy(), p4.to_numpy(), m4.to_numpy()),
            "1d": ((g.index.to_numpy(np.int64) + 1) * DIA, ad.to_numpy(), pd_.to_numpy(), md.to_numpy())}


def en_entrada(serie, te: np.ndarray):
    cierre, a, p, m = serie
    k = np.searchsorted(cierre, te, side="right") - 1
    ok = k >= 0
    k = np.where(ok, k, 0)
    return np.where(ok, a[k], np.nan), np.where(ok, np.sign(p[k] - m[k]), 0)


def g(r):
    return {"n": int(len(r)), "r_medio": float(np.mean(r)) if len(r) else None}


def tabla(E, adx, di):
    r, anio = E["r"].to_numpy(float), pd.to_datetime(E["t"], unit="ms").dt.year.to_numpy()
    tramo = pd.cut(adx, TRAMOS, labels=ETQ, right=False)
    alto = adx >= UMBRAL
    favor = (E["dir"].to_numpy() * di) > 0
    out = {"total": g(r), "por_tramo": {e: g(r[np.asarray(tramo == e)]) for e in ETQ},
           "alto_vs_bajo": {"alto": g(r[alto]), "bajo": g(r[~alto])},
           "cruce_di": {f"{'alto' if a else 'bajo'}|{'a_favor' if f else 'en_contra'}": g(r[(alto == a) & (favor == f)])
                        for a in (True, False) for f in (True, False)},
           "por_lado": {("largo" if d > 0 else "corto"): {"alto": g(r[alto & (E["dir"].to_numpy() == d)]),
                                                         "bajo": g(r[~alto & (E["dir"].to_numpy() == d)])} for d in (1, -1)},
           "por_anio": {}}
    for a in sorted(set(anio)):
        s = anio == a
        out["por_anio"][str(a)] = {"alto": g(r[s & alto]), "bajo": g(r[s & ~alto]),
                                   "por_tramo": {e: g(r[s & np.asarray(tramo == e)]) for e in ETQ}}
    return out


def prueba_causal(hasta) -> bool:
    b = pruebas._carga("4h", "BTCUSDT", hasta, {})
    b = b[b["t"] < hasta].reset_index(drop=True)
    a, _, _ = adx_dmi(b["h"], b["l"], b["c"])
    for corte in np.random.default_rng(5).integers(500, len(b) - 10, 5):
        x = b.iloc[:corte]
        a2, _, _ = adx_dmi(x["h"], x["l"], x["c"])
        if not np.allclose(a2.to_numpy(), a.to_numpy()[:corte], equal_nan=True):
            return False
    return True


def main(salida: str) -> int:
    mod, f = diagnostico._modulo("F008v1_cohortes_5d")
    lin = pruebas._linaje(f)
    v = pruebas.ventana_de(lin)
    hasta = v["hasta_ms"]
    pruebas.permitido(lin, hasta)
    E, _ = diagnostico._operaciones(mod, f, 0, hasta)
    te = E["t"].to_numpy(np.int64)
    S = series_btc(hasta)
    out = {"fecha": "2026-11-30", "ventana_hasta_ms": hasta, "umbral_puerta": UMBRAL,
           "control": {"n": int(len(E)), "r_medio": float(E["r"].mean())}, "causal": prueba_causal(hasta)}
    chequeo = {}
    for fecha in ("2023-08-20", "2024-03-10", "2024-08-05", "2025-04-08"):
        t0 = np.array([pruebas._ms(fecha)])
        chequeo[fecha] = {m: round(float(en_entrada(S[m], t0)[0][0]), 1) for m in S}
    out["chequeo_adx"] = chequeo
    puntaje = {}
    for marco in ("4h", "1d"):
        adx, di = en_entrada(S[marco], te)
        tb = tabla(E, adx, di)
        tb["reparto_alto"] = float(np.mean(adx >= UMBRAL))
        out[marco] = tb
        pa = [tb["por_anio"].get(str(a)) for a in ANIOS]
        dif = [(x["alto"]["r_medio"] - x["bajo"]["r_medio"]) for x in pa if x and x["alto"]["n"] and x["bajo"]["n"]]
        puntaje[marco] = (sum(d < 0 for d in dif), -float(np.mean(dif)) if dif else 0.0, dif)
    marco = max(puntaje, key=lambda m: puntaje[m][:2])
    _, _, dif = puntaje[marco]
    out["marco_elegido"] = marco
    out["diferencias_alto_menos_bajo"] = {m: puntaje[m][2] for m in puntaje}
    out["puerta"] = {"anios_con_alto_igual_o_mejor": int(sum(d >= 0 for d in dif)),
                     "pasa": int(sum(d >= 0 for d in dif)) < 2}
    with open(salida, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    res = {k: out[k] for k in ("control", "causal", "chequeo_adx", "marco_elegido", "diferencias_alto_menos_bajo", "puerta")}
    for m in ("4h", "1d"):
        res[m] = {k: out[m][k] for k in ("alto_vs_bajo", "por_tramo", "cruce_di", "por_lado", "reparto_alto")}
        res[m]["por_anio"] = {a: {"alto": x["alto"], "bajo": x["bajo"]} for a, x in out[m]["por_anio"].items()}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "f008v1_adx.json"))
