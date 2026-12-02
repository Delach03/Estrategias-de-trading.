"""Arma hipotesis/_asesor/CONDICIONES.json (el mapa de condiciones del Asesor del director) a partir del estudio
de condiciones y, si existe, de la réplica pre-registrada del filtro de funding. Solo entrenamiento. 17-nov-2026.

Uso (desde codex_v41/): python -X utf8 -B estrategias/consultas/asesor_condiciones.py
Volver a correrlo cuando haya un estudio o una réplica nueva.
"""
import json
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
ESTUDIO = AQUI / "estudio_condiciones_2026-11-17.json"
REPLICA = AQUI / "filtro_funding_replica_2026-11-17.json"
SALIDA = AQUI.parent / "hipotesis" / "_asesor" / "CONDICIONES.json"

NOTAS = {
    "pos_rango": "Parecía favorable con el azar local y NO lo es con el azar global: el azar local favorece a "
                 "cualquier entrada en un extremo. No usar como argumento.",
    "funding_lado": "En las 8 monedas fue la condición más estable (66 de 77 hipótesis rinden mejor cuando su lado "
                    "cobra). PERO en la réplica pre-registrada en 25 monedas nuevas el efecto aparece solo con el "
                    "azar local (que favorece entradas en extremos) y desaparece con el azar global: el filtro «no "
                    "entrar del lado que paga» NO está validado. Úsalo como dato de contexto, no como regla ni como "
                    "argumento de calidad.",
    "seccion": "Describe lo ya probado, no una condición de entrada.",
    "tf": "1h es la regla del operador; el dato es contexto, no una invitación a cambiar de temporalidad.",
}


def r(x, d=3):
    return None if x is None else round(x, d)


def lectura(f):
    g = f.get("global") or {}
    vals = [f.get("exceso"), g.get("exceso"), g.get("A"), g.get("B")]
    if any(v is None for v in vals):
        return "sin datos suficientes"
    if all(v > 0 for v in vals):
        return "favorable"
    if all(v < 0 for v in vals):
        return "desfavorable"
    return "mixta"


def main():
    e = json.loads(ESTUDIO.read_text(encoding="utf-8"))
    rep = json.loads(REPLICA.read_text(encoding="utf-8")) if REPLICA.exists() else None
    por_var = {}
    for f in e["condiciones"]:
        if f["grupo"] == "sin dato" or f["variable"] == "moneda":
            continue
        v = por_var.setdefault(f["variable"], {"variable": f["variable"], "que_mide": f["titulo"], "grupos": []})
        v["grupos"].append({
            "grupo": f["grupo"], "operaciones": f["n_ops"], "hipotesis": f["n_hip"],
            "exceso_azar_local_pct": r(f["exceso"]), "exceso_azar_global_pct": r((f.get("global") or {}).get("exceso")),
            "neto_pct": r((f.get("neto") or {}).get("exceso")),
            "global_2020_21_pct": r((f.get("global") or {}).get("A")), "global_2022_23_pct": r((f.get("global") or {}).get("B")),
            "lectura": lectura(f),
        })
    for k, v in por_var.items():
        if k in NOTAS:
            v["nota"] = NOTAS[k]
        v["estado"] = "medida solo en las 8 monedas del laboratorio (sin validar)"
    if "funding_lado" in por_var:
        if rep:
            p = rep["principal_azar_global"]
            por_var["funding_lado"]["estado"] = (
                f"réplica pre-registrada en 25 monedas nuevas: {rep['veredicto']} "
                f"(filtro «no entrar del lado que paga»: diferencia {p['D']:+.3f} puntos con azar global, "
                f"p {p['p']:.3f}; 2020–21 {p['A']:+.3f}, 2022–23 {p['B']:+.3f}; "
                f"{rep['hipotesis_quedan_mejor']['a_favor']} de {rep['hipotesis_quedan_mejor']['n']} hipótesis a favor con azar local)")
        else:
            por_var["funding_lado"]["estado"] = "réplica en 25 monedas nuevas en curso (pre-registrada el 17-nov)"
    orden = ["funding_lado", "largos_lado", "reg_lado", "regimen_btc", "lado", "seccion", "tf", "mov_previo",
             "pos_rango", "btc_lado", "vol_pct", "vol_rel", "agresion_lado", "oi_pct", "franja", "semana"]
    salida = {
        "actualizado": time.strftime("%Y-%m-%d %H:%M"),
        "fuente": "estrategias/consultas/estudio_condiciones_2026-11-17 (+ réplica del filtro de funding si figura)",
        "tramo": "solo entrenamiento 2020-01 → 2023-12; nada del walk-forward ni de la reserva",
        "como_leer": ("Cada condición se midió al momento de entrar, sobre todas las operaciones de entrenamiento de las "
                      "hipótesis juzgadas (56.801). exceso = cuánto le ganó cada operación a entradas al azar en la misma "
                      "moneda, dirección y duración, con costos y funding; local = azar a ±15 días, global = azar en todo el "
                      "entrenamiento (como el banco). Lectura «favorable» = positiva en local, global y en las dos mitades; "
                      "«desfavorable» = negativa en todo; «mixta» = no se sostiene. Los grupos son tercios del total."),
        "advertencia": ("Orientación, no evidencia: se miraron 68 grupos a la vez sobre datos ya usados. No copies los "
                        "cortes al decimal; usá percentiles móviles de la propia moneda con un umbral razonado por el "
                        "mecanismo. El banco juzga cada hipótesis entera."),
        "base": {"operaciones": e["resumen"]["n_ops"], "hipotesis": e["resumen"]["n_hip"],
                 "exceso_local_pct": r(e["resumen"]["exceso_base"]),
                 "exceso_global_pct": r(e["resumen"].get("exceso_base_global")),
                 "neto_pct": r(e["resumen"].get("neto_base"))},
        "condiciones": [por_var[k] for k in orden if k in por_var],
    }
    SALIDA.write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ok", SALIDA, SALIDA.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
