"""30-nov (operador eligió «riesgo repartido»): medición de CARTERA sobre las operaciones ya simuladas de F008v1.
No toca la entrada ni la salida: solo pondera el R de cada operación según cuántas monedas entraron del mismo lado
en las 24 h anteriores (conteo causal: solo entradas ya ocurridas, incluida la misma barra de 4 h, que cierra a la
vez en todas las monedas).

Formas (una sola idea, escritas en el plan aprobado antes de medir):
  A  peso 1/k              B  peso 1/√k              C  peso min(1, 3/k) (tope de ~3 R abiertos por lado)
Regla de elección: mejor «R total / caída máxima» en la ventana; empate de 5 % o menos → la más simple (A, B, C).
La validación 2026 se mide una vez y solo para la elegida (y el tamaño fijo). F008 madre va como control.

Caída máxima: curva ordenada por la SALIDA estimada (entrada + barras × 4 h). Peor racha: seguidilla perdedora en
orden de entrada (la misma definición que `diagnostico`), medida en R ponderado.

    PYTHONPATH="D:/codex_v41_deps;." python -X utf8 -B -m estrategias.pruebas.mediciones.medir_f008v1_riesgo_repartido <salida.json>
"""
import json
import sys

import numpy as np
import pandas as pd

from estrategias import diagnostico, pruebas

DIA = 86_400_000
BARRA = 4 * 3_600_000
FORMAS = {"A_1/k": lambda k: 1 / k, "B_1/raiz(k)": lambda k: 1 / np.sqrt(k), "C_tope3": lambda k: np.minimum(1, 3 / k)}
ORDEN = list(FORMAS)


def k_causal(E: pd.DataFrame) -> np.ndarray:
    """k = 1 + monedas DISTINTAS que entraron del mismo lado en (t − 24 h, t], sin contar la propia."""
    t, d, m = E["t"].to_numpy(np.int64), E["dir"].to_numpy(int), E["moneda"].to_numpy()
    k = np.ones(len(E), dtype=int)
    for i in range(len(E)):
        sel = (t > t[i] - DIA) & (t <= t[i]) & (d == d[i]) & (m != m[i])
        k[i] = 1 + len(set(m[sel]))
    return k


def episodios(E: pd.DataFrame) -> np.ndarray:
    """Encadena entradas del mismo lado separadas por menos de 24 h."""
    ep = np.zeros(len(E), dtype=int)
    n = 0
    for d in (1, -1):
        idx = np.flatnonzero(E["dir"].to_numpy() == d)
        ult = None
        for i in idx:
            ti = int(E["t"].iat[i])
            if ult is None or ti - ult >= DIA:
                n += 1
            ep[i] = n
            ult = ti
    return ep


def _caida(E, w) -> float:
    o = np.argsort((E["t"] + E["barras"] * BARRA).to_numpy(np.int64), kind="stable")
    eq = np.cumsum((E["r"].to_numpy(float) * w)[o])
    return float(np.max(np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:] - eq)) if len(eq) else 0.0


def _peor_racha(E, w) -> dict:
    r = E["r"].to_numpy(float)
    peor, largo, acc, n = 0.0, 0, 0.0, 0
    for x, wi in zip(r, w):
        if x <= 0:
            acc += -x * wi
            n += 1
            if acc > peor:
                peor, largo = acc, n
        else:
            acc, n = 0.0, 0
    return {"r": float(peor), "operaciones": int(largo)}


def medir(E: pd.DataFrame, w: np.ndarray) -> dict:
    r = E["r"].to_numpy(float)
    tot, dd = float((r * w).sum()), _caida(E, w)
    out = {"n": int(len(E)), "riesgo_total": float(w.sum()), "r_total": tot,
           "r_por_unidad": float(tot / w.sum()) if w.sum() else None, "caida_max": dd,
           "r_total_sobre_caida": float(tot / dd) if dd > 0 else None, "peor_racha": _peor_racha(E, w)}
    anio = pd.to_datetime(E["t"], unit="ms").dt.year.to_numpy()
    out["por_anio"] = {}
    for a in sorted(set(anio)):
        s = anio == a
        Ea = E[s].reset_index(drop=True)
        out["por_anio"][str(a)] = {"n": int(s.sum()), "r_por_unidad": float((r[s] * w[s]).sum() / w[s].sum()),
                                   "r_total": float((r[s] * w[s]).sum()), "caida_max": _caida(Ea, w[s])}
    return out


def simultaneidad(E, k) -> dict:
    r = E["r"].to_numpy(float)
    g = lambda s: {"n": int(s.sum()), "r_medio": float(r[s].mean()) if s.any() else None}
    return {"k=1": g(k == 1), "k=2": g(k == 2), "k>=3": g(k >= 3)}


def resumen_episodios(E) -> dict:
    ep = episodios(E)
    tam = pd.Series(ep).map(pd.Series(ep).value_counts()).to_numpy()
    r = E["r"].to_numpy(float)
    por = pd.DataFrame({"ep": ep, "r": r}).groupby("ep")["r"].agg(["sum", "count"])
    return {"episodios": int(len(por)), "monedas_medias": float(por["count"].mean()),
            "r_por_episodio": float(por["sum"].mean()),
            "parte_del_r_en_episodios_de_3_o_mas": float(r[tam >= 3].sum() / r.sum()) if r.sum() else None,
            "peor_episodio_r": float(por["sum"].min()), "mejor_episodio_r": float(por["sum"].max())}


def prueba_causal(E, k) -> bool:
    rng = np.random.default_rng(3)
    for T in rng.choice(E["t"].to_numpy(np.int64), 10, replace=False):
        s = E["t"].to_numpy(np.int64) <= T
        if not np.array_equal(k_causal(E[s].reset_index(drop=True)), k[s]):
            return False
    return True


def tramos(nombre):
    mod, f = diagnostico._modulo(nombre)
    lin = pruebas._linaje(f)
    v = pruebas.ventana_de(lin)
    for h in (v["hasta_ms"], v["validacion_hasta_ms"]):
        pruebas.permitido(lin, h)
    return mod, f, {"ventana": (0, v["hasta_ms"]), "validacion": (v["hasta_ms"], v["validacion_hasta_ms"])}


def bloque(E, formas):
    k = k_causal(E)
    out = {"k_medio": float(k.mean()), "k_reparto": {str(x): int((k == x).sum()) for x in range(1, int(k.max()) + 1)},
           "simultaneidad_causal": simultaneidad(E, k), "episodios": resumen_episodios(E),
           "fijo": medir(E, np.ones(len(E)))}
    for nom in formas:
        out[nom] = medir(E, FORMAS[nom](k).astype(float))
    return out, k


def criterio(fijo, el, fijo_v, el_v) -> dict:
    c = {
        "1_caida_baja_30": el["caida_max"] <= 0.7 * fijo["caida_max"],
        "2_peor_racha_baja_30": el["peor_racha"]["r"] <= 0.7 * fijo["peor_racha"]["r"],
        "3_r_por_unidad_no_cae_10": el["r_por_unidad"] >= fijo["r_por_unidad"] - 0.10 * abs(fijo["r_por_unidad"]),
        "4_r_sobre_caida_mejora": (el["r_total_sobre_caida"] or -9) > (fijo["r_total_sobre_caida"] or -9),
        "5_validacion_r_por_unidad_no_peor": el_v["r_por_unidad"] >= fijo_v["r_por_unidad"],
        "6_validacion_caida_baja": el_v["caida_max"] < fijo_v["caida_max"],
    }
    c["cumple"] = all(c.values())
    c["cumplidos"] = f"{sum(v for k, v in c.items() if k[0].isdigit())} de 6"
    return c


def main(salida: str) -> int:
    out = {"fecha": "2026-11-30", "regla": "k = 1 + monedas distintas que entraron del mismo lado en (t-24h, t]",
           "formas": ORDEN}
    mod, f, tr = tramos("F008v1_cohortes_5d")
    E, _ = diagnostico._operaciones(mod, f, *tr["ventana"])
    vent, k = bloque(E, ORDEN)
    vent["control_pesos_1"] = {"n": vent["fijo"]["n"], "r_medio": vent["fijo"]["r_por_unidad"]}
    vent["prueba_causal"] = prueba_causal(E, k)
    out["ventana"] = vent
    mejor = max(vent[n]["r_total_sobre_caida"] or -9 for n in ORDEN)
    elegida = next(n for n in ORDEN if (vent[n]["r_total_sobre_caida"] or -9) >= mejor - 0.05 * abs(mejor))
    out["elegida"] = elegida
    Ev, _ = diagnostico._operaciones(mod, f, *tr["validacion"])
    val, _ = bloque(Ev, [elegida])
    out["validacion"] = val
    out["criterio"] = criterio(vent["fijo"], vent[elegida], val["fijo"], val[elegida])
    # control cruzado (no elige): la misma forma sobre F008, la madre
    mod0, f0, tr0 = tramos("F008_cohortes")
    out["control_F008"] = {}
    for nom, (a, b) in tr0.items():
        E0, _ = diagnostico._operaciones(mod0, f0, a, b)
        blk, _ = bloque(E0, [elegida])
        out["control_F008"][nom] = {x: blk[x] for x in ("fijo", elegida, "simultaneidad_causal", "k_medio")}
    with open(salida, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"elegida": elegida, "criterio": out["criterio"],
                      "ventana": {n: {x: vent[n][x] for x in ("r_por_unidad", "r_total", "caida_max", "r_total_sobre_caida", "peor_racha")} for n in ["fijo", *ORDEN]},
                      "validacion": {n: {x: val[n][x] for x in ("r_por_unidad", "r_total", "caida_max", "peor_racha")} for n in ["fijo", elegida]},
                      "simult_ventana": vent["simultaneidad_causal"], "simult_val": val["simultaneidad_causal"],
                      "episodios": vent["episodios"], "control": vent["control_pesos_1"], "causal": vent["prueba_causal"]},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "f008v1_riesgo_repartido.json"))
