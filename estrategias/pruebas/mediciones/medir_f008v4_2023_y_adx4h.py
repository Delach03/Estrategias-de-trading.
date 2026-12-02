"""30-nov (operador, sobre F008v4): «2023 aporta mucho… debe existir por alguna razón» y «el ADX de 4 h, ¿lo probaste
dentro de la estrategia?». SOLO la ventana de la familia (2020 → dic-2025): 2026 no se mira acá.

1. Por qué 2023: por año, para F008v1 y F008v4: n, R medio, cobertura del dato de cohortes, % de días de BTC con ADX
   diario < 25, retorno y volatilidad de BTC, régimen de 90 días (R por régimen), lados, y cuánto del R viene de los
   5 mejores episodios. En 2023, además, mes a mes y por moneda.
2. ADX de 4 h DENTRO de la estrategia: se simula de verdad (motor.simular vía diagnostico._operaciones), filtrando las
   señales de F008v1 y de F008v4 por el ADX 14 de BTC en 4 h de la vela de la señal:
   - F008v1 sin entradas con ADX 4 h >= 25 (lo que preguntó el operador);
   - F008v1 solo con ADX 4 h >= 25 (lo que sugería la medición: con ADX 4 h alto rendía mejor);
   - F008v4 (diario < 25) más ADX 4 h >= 25, y F008v4 más ADX 4 h < 25.
   Es medición, no variante: si algo sirve, se planea aparte con el protocolo.

    PYTHONPATH="D:/codex_v41_deps;." python -X utf8 -B estrategias/pruebas/mediciones/medir_f008v4_2023_y_adx4h.py <salida.json>
"""
import json
import sys
import types

import numpy as np
import pandas as pd

from estrategias import banco, diagnostico, metricas, pruebas

DIA = 86_400_000
BARRA = 4 * 3_600_000


def adx4h(df):
    m = banco.cargar_modulo(pruebas.CARPETA / "F008v4_cohortes_adx.py")
    a, _, _ = m._adx_dmi(df["btc_h"], df["btc_l"], df["btc_c"])
    return a.to_numpy()


def envoltorio(base, cond):
    """Módulo falso: las señales de `base` filtradas por cond(adx4h de la vela de la señal)."""
    def senales(df, **p):
        a = adx4h(df)
        return [s for s in base.senales(df, **p) if np.isfinite(a[s.i]) and cond(a[s.i])]
    return types.SimpleNamespace(senales=senales)


def episodios_top(E, k=5):
    ep, n, ult = np.zeros(len(E), int), 0, {}
    for i, (t, d) in enumerate(zip(E["t"], E["dir"])):
        if d not in ult or t - ult[d] >= DIA:
            n += 1
            ult[(d, "id")] = n
        ep[i] = ult[(d, "id")]
        ult[d] = t
    s = pd.Series(E["r"].to_numpy()).groupby(ep).sum().sort_values(ascending=False)
    return {"episodios": int(len(s)), "r_top5": float(s.head(k).sum()), "r_total": float(s.sum())}


def por_anio(E):
    out = {}
    anio = pd.to_datetime(E["t"], unit="ms").dt.year
    for a, x in E.groupby(anio):
        out[str(a)] = {"n": int(len(x)), "r_medio": float(x["r"].mean()), "r_total": float(x["r"].sum()),
                       "aciertos": float((x["r"] > 0).mean()),
                       "largo": float(x.loc[x["dir"] > 0, "r"].mean()) if (x["dir"] > 0).any() else None,
                       "corto": float(x.loc[x["dir"] < 0, "r"].mean()) if (x["dir"] < 0).any() else None,
                       "regimen": {rg: {"n": int(len(y)), "r_medio": float(y["r"].mean())} for rg, y in x.groupby("regimen")},
                       **episodios_top(x.reset_index(drop=True))}
    return out


def btc_por_anio(hasta):
    b = pruebas._carga("1d", "BTCUSDT", hasta, {})
    b = b[b["t"] < hasta].reset_index(drop=True)
    m = banco.cargar_modulo(pruebas.CARPETA / "F008v4_cohortes_adx.py")
    a, _, _ = m._adx_dmi(b["h"], b["l"], b["c"])
    b["adx"] = a.to_numpy()
    b["anio"] = pd.to_datetime(b["t"], unit="ms").dt.year
    r = np.log(b["c"]).diff()
    out = {}
    for y, x in b.groupby("anio"):
        out[str(y)] = {"retorno": float(x["c"].iat[-1] / x["o"].iat[0] - 1), "vol_anual": float(r[x.index].std() * np.sqrt(365)),
                       "dias_adx_bajo_25": float((x["adx"] < 25).mean()), "adx_medio": float(x["adx"].mean())}
    return out


def cobertura(hasta):
    """Fracción de barras de 4 h con dato de las dos cohortes (plata y cabezas), por año, promedio de las monedas."""
    filas = []
    for sym in banco.MONEDAS:
        df = pruebas._carga("4h", sym, hasta, {})
        df = df[df["t"] < hasta]
        ok = df["largos_top_posicion"].notna() & df["largos_cuentas"].notna()
        filas.append(ok.groupby(pd.to_datetime(df["t"], unit="ms").dt.year).mean())
    return {str(k): float(v) for k, v in pd.concat(filas, axis=1).mean(axis=1).items()}


def detalle_2023(E):
    x = E[pd.to_datetime(E["t"], unit="ms").dt.year == 2023]
    mes = pd.to_datetime(x["t"], unit="ms").dt.month
    return {"por_mes": {int(k): {"n": int(len(y)), "r_total": float(y["r"].sum())} for k, y in x.groupby(mes)},
            "por_moneda": {k: {"n": int(len(y)), "r_medio": float(y["r"].mean())} for k, y in x.groupby("moneda")},
            "btc_5d_contra": float(x.loc[x["btc_5d"] < 0, "r"].mean()), "btc_5d_favor": float(x.loc[x["btc_5d"] >= 0, "r"].mean())}


def resumen(E):
    return {"n": int(len(E)), "r_medio": float(E["r"].mean()) if len(E) else None,
            "por_anio": {k: {"n": v["n"], "r_medio": v["r_medio"]} for k, v in por_anio(E).items()}}


def main(salida):
    mod1, f1 = diagnostico._modulo("F008v1_cohortes_5d")
    mod4, f4 = diagnostico._modulo("F008v4_cohortes_adx")
    lin = pruebas._linaje(f4)
    hasta = pruebas.ventana_de(lin)["hasta_ms"]
    pruebas.permitido(lin, hasta)
    out = {"fecha": "2026-11-30", "ventana_hasta_ms": hasta}
    E1, _ = diagnostico._operaciones(mod1, f1, 0, hasta)
    E4, _ = diagnostico._operaciones(mod4, f4, 0, hasta)
    out["control"] = {"F008v1": [int(len(E1)), float(E1["r"].mean())], "F008v4": [int(len(E4)), float(E4["r"].mean())]}
    out["por_anio"] = {"F008v1": por_anio(E1), "F008v4": por_anio(E4)}
    out["btc"] = btc_por_anio(hasta)
    out["cobertura_cohortes"] = cobertura(hasta)
    out["detalle_2023"] = {"F008v1": detalle_2023(E1), "F008v4": detalle_2023(E4)}
    casos = {"F008v1 sin ADX4h>=25": (mod1, f1, lambda a: a < 25), "F008v1 solo ADX4h>=25": (mod1, f1, lambda a: a >= 25),
             "F008v4 + ADX4h>=25": (mod4, f4, lambda a: a >= 25), "F008v4 + ADX4h<25": (mod4, f4, lambda a: a < 25)}
    out["adx4h_dentro"] = {}
    for nom, (m, f, c) in casos.items():
        E, _ = diagnostico._operaciones(envoltorio(m, c), f, 0, hasta)
        out["adx4h_dentro"][nom] = resumen(E)
    with open(salida, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("control", "btc", "cobertura_cohortes", "adx4h_dentro")}, ensure_ascii=False, indent=1))
    for n in ("F008v1", "F008v4"):
        for a, v in out["por_anio"][n].items():
            print(n, a, v["n"], round(v["r_medio"], 3), "largo", v["largo"] and round(v["largo"], 3), "corto", v["corto"] and round(v["corto"], 3),
                  "top5", round(v["r_top5"], 1), "/", round(v["r_total"], 1), {k: (x["n"], round(x["r_medio"], 3)) for k, x in v["regimen"].items()})
    print(json.dumps(out["detalle_2023"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "f008v4_2023_adx4h.json"))
