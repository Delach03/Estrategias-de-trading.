"""1-dic (operador: «sí, planearla»): antes de armar F008v6, simula F008v4 con el stop inicial de los CORTOS en k ATR
(k = 2, que es F008v4, y 3, 4, 6, 10), con los largos intactos. SOLO la ventana de la familia (hasta dic-2025).

Se simula de verdad (`motor.simular`, sin tocarlo): las señales de F008v4 con el `sl` de los cortos recalculado.
Por año y por lado: n, R medio, % neto por operación, aciertos, salidas por motivo, racha perdedora.

Puerta (escrita en el plan antes de medir): si ningún k mejora los cortos en R Y en % tanto en 2024 como en 2025,
la idea queda refutada con la ventana y no se mira 2026.

    PYTHONPATH="D:/codex_v41_deps;." python -X utf8 -B estrategias/pruebas/mediciones/medir_f008v4_stop_cortos.py <salida.json>
"""
import dataclasses
import json
import sys

import numpy as np
import pandas as pd

from estrategias import banco, datos, pruebas
from estrategias.catalogo import atr
from estrategias.motor import simular

KS = (2.0, 3.0, 4.0, 6.0, 10.0)
ANIOS = (2023, 2024, 2025)


def operaciones(m, p, k, hasta):
    filas = []
    for sym in banco.MONEDAS:
        df = pruebas._carga("4h", sym, hasta, {})
        df = df[df["t"] < hasta].reset_index(drop=True)
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < hasta].reset_index(drop=True)
        c, a = df["c"].to_numpy(float), atr(df).to_numpy(float)
        sen = [s if s.dir > 0 else dataclasses.replace(s, sl=float(c[s.i] + k * a[s.i]))
               for s in m.senales(df, **p) if s.i + 1 < len(df)]
        ops = simular(df, sen, fund, desliz=banco.DESLIZ)
        if len(ops):
            ops = ops.assign(moneda=sym[:-4])
            filas.append(ops)
    E = pd.concat(filas, ignore_index=True).sort_values("t_entrada").reset_index(drop=True)
    E["anio"] = pd.to_datetime(E["t_entrada"], unit="ms").dt.year
    return E


def racha(x):
    m, n = 0, 0
    for v in (x["r"] <= 0):
        n = n + 1 if v else 0
        m = max(m, n)
    return m


def g(x):
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "r_medio": float(x["r"].mean()), "pct_medio": float(x["neto"].mean() * 100),
            "aciertos": float((x["r"] > 0).mean()), "salidas": {k: int(v) for k, v in x["motivo"].value_counts().items()},
            "racha_perdedora": racha(x)}


def main(salida):
    m = banco.cargar_modulo(pruebas.CARPETA / "F008v4_cohortes_adx.py")
    f = m.FICHA
    lin = pruebas._linaje(f)
    hasta = pruebas.ventana_de(lin)["hasta_ms"]
    pruebas.permitido(lin, hasta)
    p = f["variantes"][0]
    out = {"fecha": "2026-12-01", "params": p, "ventana_hasta_ms": hasta, "k": {}}
    for k in KS:
        E = operaciones(m, p, k, hasta)
        bloque = {"total": g(E), "corto": g(E[E["dir"] < 0]), "largo": g(E[E["dir"] > 0]), "por_anio": {}}
        for a in ANIOS:
            x = E[E["anio"] == a]
            bloque["por_anio"][str(a)] = {"total": g(x), "corto": g(x[x["dir"] < 0]), "largo": g(x[x["dir"] > 0])}
        out["k"][str(k)] = bloque
        print(k, bloque["total"]["n"], round(bloque["total"]["r_medio"], 3), round(bloque["total"]["pct_medio"], 3),
              "cortos", bloque["corto"]["n"], round(bloque["corto"]["r_medio"], 3), round(bloque["corto"]["pct_medio"], 3),
              {a: (y["corto"]["n"], round(y["corto"]["r_medio"], 3), round(y["corto"]["pct_medio"], 3)) for a, y in bloque["por_anio"].items()},
              flush=True)
    base = out["k"]["2.0"]
    puerta = {}
    for k in KS[1:]:
        b = out["k"][str(k)]
        ok = all(b["por_anio"][a]["corto"]["r_medio"] > base["por_anio"][a]["corto"]["r_medio"] and
                 b["por_anio"][a]["corto"]["pct_medio"] > base["por_anio"][a]["corto"]["pct_medio"] for a in ("2024", "2025"))
        puerta[str(k)] = ok
    out["puerta"] = {"por_k": puerta, "pasa": any(puerta.values())}
    out["control_k2"] = {"n": base["total"]["n"], "r_medio": base["total"]["r_medio"]}
    with open(salida, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"puerta": out["puerta"], "control_k2": out["control_k2"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "f008v4_stop_cortos.json"))
