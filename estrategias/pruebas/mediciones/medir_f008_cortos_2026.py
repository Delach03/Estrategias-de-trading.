"""1-dic (operador: «sí, investigar»): ¿por qué el lado CORTO entero de la familia F008 dejó de funcionar en 2026?

Es DIAGNÓSTICO (no elige parámetros ni arma variantes). Mira 2023 → 10-nov-2026 (todo ya visto para la familia).

A. Calidad del dato de cohortes por semestre y moneda: cobertura de plata (`largos_top_posicion`) y cabezas
   (`largos_cuentas`), barras con el valor congelado (igual a la barra anterior), nivel y dispersión de cada cohorte, y
   correlación entre las dos. Si el dato de 2026 cambió (huecos, congelado, otra escala), la señal cambia sin que el
   mercado cambie.
B. La relación de fondo, sin stops ni simulación: en TODAS las barras de 4 h, correlación (Spearman) de la brecha
   (plata − cabezas, tipificadas como en F008) y de «contra la multitud» (−z cabezas) con el retorno de la moneda a
   1 y 5 días, por año. Y el retorno bruto a 1 y 5 días después de cada señal larga y corta, menos la deriva del año.
C. Los cortos de F008v1 por año (más casos que F008v4): retorno bruto de la moneda a 5 días a favor del corto (sin
   stop), cuántos se cerraron por stop y después la moneda sí bajó (stop barrido), excursión a favor, nivel de la
   multitud al entrar (fracción de cuentas en largo), funding, y retorno de BTC en los 5 días previos.

    PYTHONPATH="D:/codex_v41_deps;." python -X utf8 -B estrategias/pruebas/mediciones/medir_f008_cortos_2026.py <salida.json>
"""
import json
import sys

import numpy as np
import pandas as pd

from estrategias import banco, diagnostico, pruebas

DIA = 86_400_000
BARRA = 4 * 3_600_000
H1, H5 = 6, 30


def semestre(t):
    d = pd.to_datetime(t, unit="ms")
    return d.dt.year.astype(str) + np.where(d.dt.month <= 6, "-S1", "-S2")


def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return None
    return float(pd.Series(a[m]).rank().corr(pd.Series(b[m]).rank()))


def main(salida):
    m1 = banco.cargar_modulo(pruebas.CARPETA / "F008v1_cohortes_5d.py")
    mod, f = diagnostico._modulo("F008v1_cohortes_5d")
    lin = pruebas._linaje(f)
    v = pruebas.ventana_de(lin)
    hval = v["validacion_hasta_ms"]
    pruebas.permitido(lin, hval)
    desde = pruebas._ms("2023-01-01")
    A, B, sen = [], [], []
    for sym in banco.MONEDAS:
        df = pruebas._carga("4h", sym, hval, {})
        df = df[df["t"] < hval].reset_index(drop=True)
        plata, cab = df["largos_top_posicion"], df["largos_cuentas"]
        zp, zc = m1._tipificar(plata, 120), m1._tipificar(cab, 120)
        brecha = zp - zc
        c = df["c"].to_numpy(float)
        f1 = pd.Series(c).shift(-H1).to_numpy() / c - 1
        f5 = pd.Series(c).shift(-H5).to_numpy() / c - 1
        sm = semestre(df["t"])
        anio = pd.to_datetime(df["t"], unit="ms").dt.year.to_numpy()
        for s_ in sorted(set(sm[df["t"] >= desde])):
            k = (sm == s_) & (df["t"] >= desde).to_numpy()
            A.append({"moneda": sym[:-4], "semestre": s_, "barras": int(k.sum()),
                      "cobertura_plata": float(plata[k].notna().mean()), "cobertura_cabezas": float(cab[k].notna().mean()),
                      "congelado_plata": float((plata[k].diff() == 0).mean()), "congelado_cabezas": float((cab[k].diff() == 0).mean()),
                      "plata_media": float(plata[k].mean()), "plata_desvio": float(plata[k].std()),
                      "cabezas_media": float(cab[k].mean()), "cabezas_desvio": float(cab[k].std()),
                      "corr_plata_cabezas": float(plata[k].corr(cab[k])) if k.sum() > 30 else None})
        for a in (2023, 2024, 2025, 2026):
            k = anio == a
            B.append({"moneda": sym[:-4], "anio": a,
                      "brecha_f1": spearman(brecha.to_numpy()[k], f1[k]), "brecha_f5": spearman(brecha.to_numpy()[k], f5[k]),
                      "contra_multitud_f5": spearman(-zc.to_numpy()[k], f5[k]), "plata_f5": spearman(zp.to_numpy()[k], f5[k]),
                      "deriva_f5": float(np.nanmean(f5[k]))})
        for s in m1.senales(df, 0.9, 120):
            if df["t"].iat[s.i] < desde or s.i + 1 >= len(df):
                continue
            sen.append({"moneda": sym[:-4], "anio": int(anio[s.i]), "dir": s.dir,
                        "f1": s.dir * f1[s.i], "f5": s.dir * f5[s.i],
                        "deriva_f5": s.dir * float(np.nanmean(f5[anio == anio[s.i]])),
                        "cabezas": float(cab.iat[s.i]), "plata": float(plata.iat[s.i])})
    A, B, S = pd.DataFrame(A), pd.DataFrame(B), pd.DataFrame(sen)
    out = {"fecha": "2026-12-01"}
    out["A_calidad_por_semestre"] = A.groupby("semestre").agg(
        {c: "mean" for c in A.columns if c not in ("moneda", "semestre")}).round(4).to_dict(orient="index")
    out["A_congelado_2026_por_moneda"] = A[A["semestre"].str.startswith("2026")].set_index(["moneda", "semestre"])[
        ["cobertura_plata", "cobertura_cabezas", "congelado_plata", "congelado_cabezas"]].round(3).reset_index().to_dict(orient="records")
    out["B_correlaciones_por_anio"] = B.groupby("anio").mean(numeric_only=True).round(4).to_dict(orient="index")
    S["exceso_f5"] = S["f5"] - S["deriva_f5"]
    out["B_senales"] = {f"{a}|{'largo' if d > 0 else 'corto'}": {"n": int(len(x)), "f1": float(x["f1"].mean()), "f5": float(x["f5"].mean()),
                                                               "exceso_f5": float(x["exceso_f5"].mean()), "acierto_f5": float((x["f5"] > 0).mean()),
                                                               "cabezas_media": float(x["cabezas"].mean()), "plata_media": float(x["plata"].mean())}
                        for (a, d), x in S.groupby(["anio", "dir"])}
    # C: operaciones de F008v1
    E, _ = diagnostico._operaciones(mod, f, desde, hval)
    filas = []
    for sym in banco.MONEDAS:
        df = pruebas._carga("4h", sym, hval, {})
        df = df[df["t"] < hval].reset_index(drop=True)
        t = df["t"].to_numpy(np.int64)
        c = df["c"].to_numpy(float)
        x = E[E["moneda"] == sym[:-4]]
        for _, op in x.iterrows():
            e = int(np.searchsorted(t, op["t"]))
            if e + H5 >= len(df):
                continue
            filas.append({"t": op["t"], "dir": op["dir"], "r": op["r"], "motivo": op["motivo"], "mfe_R": op["mfe_R"],
                          "f5_bruto": op["dir"] * (c[e + H5] / df["o"].iat[e] - 1), "btc_5d": op["btc_5d"] * op["dir"],
                          "funding": op["funding"], "cabezas": float(df["largos_cuentas"].iat[max(e - 1, 0)])})
    C = pd.DataFrame(filas)
    C["anio"] = pd.to_datetime(C["t"], unit="ms").dt.year
    out["C_operaciones_v1"] = {}
    for (a, d), x in C.groupby(["anio", "dir"]):
        sl = x[x["motivo"] == "SL"]
        out["C_operaciones_v1"][f"{a}|{'largo' if d > 0 else 'corto'}"] = {
            "n": int(len(x)), "r_medio": float(x["r"].mean()), "aciertos": float((x["r"] > 0).mean()),
            "f5_bruto_medio": float(x["f5_bruto"].mean()), "f5_bruto_a_favor": float((x["f5_bruto"] > 0).mean()),
            "por_stop": float((x["motivo"] == "SL").mean()),
            "stop_y_despues_a_favor": float((sl["f5_bruto"] > 0).mean()) if len(sl) else None,
            "mfe_R_mediana": float(x["mfe_R"].median()), "cabezas_media": float(x["cabezas"].mean()),
            "btc_5d_previo_medio": float(x["btc_5d"].mean()), "funding_medio": float(x["funding"].mean())}
    with open(salida, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "f008_cortos_2026.json"))
