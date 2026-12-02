"""Árbitro del laboratorio (`LABORATORIO_SPEC.md` §4): decide con reglas FIJAS, sin modelo.

Estados de una estrategia del libro en papel:

    CUARENTENA ──(§4: ≥8 semanas, R>0, ningún mes < −6 R y p<0,0182 vs nulo en una REVISIÓN)──▶ LISTA_PARA_RESERVA
        │                                                                              (avisa; la reserva
        ├──(el papel contradice al entrenamiento: z < −2,33)──▶ MUERTA                  la abre el operador)
        └──(200 operaciones sin cumplir)──▶ MUERTA

Revisiones (10-nov, aprobado por el operador): el p contra el nulo se mira SOLO al llegar a 30, 60, 120 y
200 operaciones, sobre las primeras k, y queda guardado. Cuatro miradas a p<0,0182 (Pocock) dan un error
global ≈ 0,05: antes se miraba cada semana a p<0,05 (más falsos positivos) y se mataba a las 60 operaciones
(una ventaja chica pero real casi nunca llegaba). La vara para pasar NO baja: solo hay más tiempo.

Día-evento (15-nov, aprobado por el operador, «opción B»): varias monedas suelen abrir juntas en el mismo
movimiento del mercado y no son operaciones independientes. Por eso (1) el azar se sortea por BLOQUES de día
de entrada: todas las operaciones que entraron el mismo día UTC se mueven juntas a otra fecha al azar, y se
compara la media de las medias por día; (2) una revisión solo se evalúa si sus k operaciones abarcan al
menos 15 días de entrada distintos; si no, queda anotada como omitida y no puede promover a nadie.
    ALERTA ──(caída desde el máximo ≤ −8 R)──▶ CUARENTENA   (dos degradaciones ──▶ MUERTA)

Las estrategias `prueba_tuberia` nunca pasan de CUARENTENA.

Integridad: guarda el sha256 de los archivos que deciden (motor, métricas, registro, papel, árbitro).
Si alguno cambia sin una firma nueva (`arbitro firmar "<motivo>"`), `integridad_ok()` da False, el
libro deja de abrir operaciones y el informe lo dice. Firmar es un acto del operador (o de Claude a su
pedido explícito): queda en `vivo/firmas.jsonl` con fecha y motivo.

    python -X utf8 -B -m estrategias.arbitro verificar
    python -X utf8 -B -m estrategias.arbitro firmar "motivo"
    python -X utf8 -B -m estrategias.arbitro evaluar            # aplica las reglas y guarda estados
    python -X utf8 -B -m estrategias.arbitro informe [--enviar] # resumen semanal
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime, timezone

from . import criterio

PROTEGIDOS = ("motor.py", "metricas.py", "registro.py", "banco.py", "papel.py", "arbitro.py")
SEMANA_MS = 7 * 24 * criterio.H
COSTO = 0.0012                    # ida y vuelta, igual que `metricas.nulo_partido`

N_MIN, SEMANAS_MIN, MES_MIN = 30, 8, -6.0
REVISIONES = (30, 60, 120, 200)   # el p contra el nulo se mira solo acá, sobre las primeras k operaciones
P_REVISION = 0.0182               # Pocock, 4 miradas: error global ≈ 0,05
P_MAX = P_REVISION
DIAS_MIN_REVISION = 15            # 15-nov (M4): días de entrada distintos que deben abarcar las k operaciones
DIA_MS = 24 * criterio.H
N_MUERTE = REVISIONES[-1]
Z_CONTRA = -2.326                 # papel vs expectativa de entrenamiento, una cola al 1%
VENCE_MS = 7 * 24 * criterio.H + 6 * criterio.H   # `al-dia`: la evaluación semanal se da por perdida
CAIDA_MAX, DEGRADACIONES_MAX = -8.0, 2


# --------------------------------------------------------------------------- integridad

def _hashes() -> dict[str, str]:
    return {f: hashlib.sha256((criterio.RAIZ / f).read_bytes()).hexdigest() for f in PROTEGIDOS}


def firmar(motivo: str) -> dict:
    f = {"t_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "motivo": motivo, "hashes": _hashes()}
    criterio.agregar("firmas", f)
    return f


def integridad() -> list[str]:
    """Archivos protegidos que difieren de la última firma. Sin firma, todos."""
    firmas = criterio.leer("firmas")
    if not firmas:
        return list(PROTEGIDOS)
    ult = firmas[-1]["hashes"]
    return [f for f, h in _hashes().items() if ult.get(f) != h]


def integridad_ok() -> bool:
    return not integridad()


# --------------------------------------------------------------------------- estado

def _leer_estados() -> dict:
    f = criterio.VIVO / "laboratorio.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}


def _guardar_estados(est: dict) -> None:
    criterio.VIVO.mkdir(parents=True, exist_ok=True)
    f = criterio.VIVO / "laboratorio.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(est, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(f)


def estado(nombre: str) -> str:
    return _leer_estados().get(nombre, {}).get("estado", "CUARENTENA")


# --------------------------------------------------------------------------- métricas

def _h1_desde(simbolo: str, desde_ms: int, fuente) -> "object":
    import pandas as pd
    partes, t = [], desde_ms
    while True:
        d = fuente(simbolo, "1h", 1500, desde_ms=t)
        if d.empty:
            break
        partes.append(d)
        if len(d) < 1500:
            break
        t = int(d["t"].iat[-1]) + criterio.H
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()


def nulo(cierres: list[dict], desde_ms: int, fuente, repeticiones: int = 500, semilla: int = 13) -> float:
    """p de una cola: entradas al azar en la misma moneda y ventana, misma dirección y duraciones
    de cada mitad (el mismo nulo que `metricas.nulo_partido`, sobre las barras vividas en papel).
    Desde el 6-nov, a los cierres `con_funding` (papel simple, que ya paga funding) el azar también les
    cobra el funding liquidado entre su entrada y su salida, como `banco._nulo`. Los demás, como antes.
    Desde el 15-nov (M4) el sorteo es por BLOQUES de día de entrada: las operaciones que entraron el mismo día
    UTC reciben el mismo desplazamiento al azar y conservan la separación en horas que tenían entre sí, de modo
    que el azar también opera varias monedas a la vez. Se compara la media de las medias por día. Un cierre
    sin `t_entrada` forma su propio bloque (igual que antes)."""
    import bisect
    rnd = random.Random(semilla)
    series, fondos, tiempos = {}, {}, {}
    for c in cierres:
        if c["simbolo"] not in series:
            d = _h1_desde(c["simbolo"], desde_ms, fuente)
            series[c["simbolo"]] = (d["o"].tolist(), d["c"].tolist())
            tiempos[c["simbolo"]] = d["t"].astype("int64").tolist() if len(d) else []
            if any(x.get("con_funding") and x["simbolo"] == c["simbolo"] for x in cierres):
                from . import papel                     # el mismo funding vivo que usó el papel
                f = papel.DERIVADOS(c["simbolo"])[1]
                par = sorted(zip(f["t"].astype("int64").tolist(), f["rate"].astype(float).tolist()))
                ft, acum = [x for x, _ in par], [0.0]
                for _, r in par:
                    acum.append(acum[-1] + r)
                fondos[c["simbolo"]] = [acum[bisect.bisect_right(ft, int(t))] for t in d["t"].tolist()]
    grupos: dict = {}                                   # bloques: día UTC de entrada (o el cierre solo)
    for j, c in enumerate(cierres):
        t = c.get("t_entrada")
        grupos.setdefault(("s", j) if t is None else ("d", int(t) // DIA_MS), []).append(c)
    bloques = []
    for g in grupos.values():
        if len(g) == 1:
            offs = [0]
        else:                                           # separación en barras entre las entradas del mismo día
            idx = [bisect.bisect_left(tiempos[c["simbolo"]], int(c["t_entrada"])) for c in g]
            offs = [i - min(idx) for i in idx]
        hasta = min(len(series[c["simbolo"]][0]) - 1 - c["dur_b"] - off for c, off in zip(g, offs))
        if hasta < 1:
            return float("nan")
        bloques.append((g, offs, hasta))
    real = sum(sum(c["neto"] for c in g) / len(g) for g, _, _ in bloques) / len(bloques)
    mayores = 0
    for _ in range(repeticiones):
        tot = 0.0
        for g, offs, hasta in bloques:
            e0 = rnd.randrange(0, hasta)                # un solo sorteo por bloque
            s = 0.0
            for c, off in zip(g, offs):
                o, cl = series[c["simbolo"]]
                e = e0 + off
                s += c["dir"] * 0.5 * ((cl[e + c["dur_a"]] / o[e] - 1) + (cl[e + c["dur_b"]] / o[e] - 1)) - COSTO
                if c.get("con_funding") and c["simbolo"] in fondos:
                    F = fondos[c["simbolo"]]            # acumulado ≤ t de cada barra: t_entrada < t ≤ t_salida
                    s -= c["dir"] * 0.5 * ((F[e + c["dur_a"]] - F[e]) + (F[e + c["dur_b"]] - F[e]))
            tot += s / len(g)
        mayores += tot / len(bloques) >= real
    return mayores / repeticiones


def _e_entrenamiento(nombre: str) -> float | None:
    """Expectativa neta por operación que el banco midió en ENTRENAMIENTO (None si no la juzgó el banco)."""
    try:
        from . import banco
        r = banco.evaluadas().get(nombre) or {}
        return float(r["tramos"]["entrenamiento"]["resumen"]["expectativa"])
    except Exception:
        return None


def metricas(nombre: str, desde_ms: int, fuente=criterio.klines, con_nulo: bool = True,
             hechas: dict | None = None) -> dict:
    """`hechas`: revisiones ya guardadas ({"30": {"p", "r_medio"}}); no se recalculan."""
    cs = sorted((c for c in criterio.leer("papel_cierres")
                 if c["estrategia"] == nombre and c["estado"] == "ok" and c["t_entrada"] >= desde_ms),
                key=lambda c: c["t_cierre"])
    rs = [c["r"] for c in cs]
    revisiones = dict(hechas or {})
    if con_nulo:
        for k in REVISIONES:
            if k <= len(cs) and str(k) not in revisiones:
                dias = len({int(c["t_entrada"]) // DIA_MS for c in cs[:k]})
                if dias < DIAS_MIN_REVISION:            # 15-nov (M4): pocas fechas distintas, no se mira el p
                    revisiones[str(k)] = {"p": None, "r_medio": sum(rs[:k]) / k, "dias": dias,
                                          "omitida": f"{dias} días de entrada distintos (mínimo {DIAS_MIN_REVISION})"}
                else:
                    revisiones[str(k)] = {"p": nulo(cs[:k], desde_ms, fuente), "r_medio": sum(rs[:k]) / k,
                                          "dias": dias}
    z_contra, e_tr = None, _e_entrenamiento(nombre)
    if e_tr is not None and len(cs) >= N_MIN:
        x = [c["neto"] for c in cs]
        med = sum(x) / len(x)
        var = sum((v - med) ** 2 for v in x) / (len(x) - 1)
        if var > 0:
            z_contra = (med - e_tr) / (var / len(x)) ** 0.5
    acum, pico, caida = 0.0, 0.0, 0.0
    for r in rs:
        acum += r
        pico = max(pico, acum)
        caida = min(caida, acum - pico)
    meses: dict[str, float] = {}
    for c in cs:
        m = datetime.fromtimestamp(c["t_cierre"] / 1000, timezone.utc).strftime("%Y-%m")
        meses[m] = meses.get(m, 0.0) + c["r"]
    ahora = criterio._ahora_ms()
    return {"n": len(rs), "semanas": (ahora - desde_ms) / SEMANA_MS, "r_medio": sum(rs) / len(rs) if rs else None,
            "r_total": acum, "caida": caida, "peor_mes": min(meses.values()) if meses else 0.0,
            "p": revisiones[max(revisiones, key=int)]["p"] if revisiones else None,   # la última revisión
            "revisiones": revisiones, "z_contra": z_contra}


# --------------------------------------------------------------------------- reglas

def decidir(e: dict, m: dict, prueba_tuberia: bool) -> tuple[str, str]:
    """(estado nuevo, motivo). Pura: no lee ni escribe nada."""
    est = e.get("estado", "CUARENTENA")
    if est == "ALERTA" and m["caida"] <= CAIDA_MAX:
        if e.get("degradaciones", 0) + 1 >= DEGRADACIONES_MAX:
            return "MUERTA", f"segunda degradación (caída {m['caida']:.1f} R)"
        return "CUARENTENA", f"degradada: caída {m['caida']:.1f} R desde el máximo"
    if est != "CUARENTENA":
        return est, "sin cambios"
    rev = m.get("revisiones") or {}
    cruce = sorted(int(k) for k, v in rev.items()
                   if v.get("p") is not None and v["p"] < P_REVISION and v.get("r_medio", 0) > 0)
    listo = m["n"] >= N_MIN and m["semanas"] >= SEMANAS_MIN
    cumple = (listo and m["r_medio"] is not None and m["r_medio"] > 0 and bool(cruce)
              and m["peor_mes"] > MES_MIN)
    if cumple and not prueba_tuberia:
        return "LISTA_PARA_RESERVA", (f"cumple §4: n={m['n']}, R={m['r_medio']:+.3f}, "
                                      f"p={rev[str(cruce[0])]['p']:.3f} en la revisión de {cruce[0]}")
    z = m.get("z_contra")
    if z is not None and z < Z_CONTRA and not prueba_tuberia:
        return "MUERTA", f"el papel contradice al entrenamiento (z={z:.2f}, n={m['n']})"
    if m["n"] >= N_MUERTE and not cumple and (not cruce or m["semanas"] >= SEMANAS_MIN):
        return "MUERTA", f"n={m['n']} sin cumplir §4"
    if cumple:
        return "CUARENTENA", "cumple, pero es prueba de tubería"
    falta = [] if listo else [f"n {m['n']}/{N_MIN}", f"semanas {m['semanas']:.1f}/{SEMANAS_MIN}"]
    sig = next((k for k in REVISIONES if k > m["n"]), None)
    if cruce:
        falta.append(f"ya cruzó en la revisión de {cruce[0]}")
    elif sig and m["n"] >= N_MIN:
        falta.append(f"próxima revisión a las {sig} operaciones")
    omit = sorted((int(k) for k, v in rev.items() if v.get("omitida")), reverse=True)
    if omit and not cruce:
        falta.append(f"revisión de {omit[0]} omitida: {rev[str(omit[0])]['omitida']}")
    return "CUARENTENA", ("acumulando: " + ", ".join(falta)) if falta else "no cumple §4"


def evaluar(fuente=criterio.klines) -> dict:
    from .papel import estrategias
    est = _leer_estados()
    ahora = criterio._ahora_ms()
    for nombre, cfg in estrategias().items():
        # las del catálogo cuentan desde que el banco las aprobó, no desde la primera evaluación
        e = est.setdefault(nombre, {"estado": "CUARENTENA", "desde_ms": cfg.get("desde_ms", ahora), "degradaciones": 0})
        m = metricas(nombre, e["desde_ms"], fuente, hechas=e.get("revisiones"))
        e["revisiones"] = m["revisiones"]
        nuevo, motivo = decidir(e, m, cfg.get("prueba_tuberia", False))
        if nuevo != e["estado"]:
            e.setdefault("historial", []).append({"t_ms": ahora, "de": e["estado"], "a": nuevo, "motivo": motivo})
            if e["estado"] == "ALERTA" and nuevo == "CUARENTENA":
                e["degradaciones"] = e.get("degradaciones", 0) + 1
        e.update({"estado": nuevo, "motivo": motivo, "metricas": m, "evaluado_ms": ahora})
    _guardar_estados(est)
    return est


def informe(est: dict | None = None) -> str:
    est = est if est is not None else _leer_estados()
    rotos = integridad()
    lin = ["🧫 Laboratorio · informe del árbitro", ""]
    if rotos:
        lin += [f"⛔ Integridad rota, el libro no abre operaciones: {', '.join(rotos)}", ""]
    if not est:
        lin.append("Sin estrategias evaluadas todavía.")
    from . import banco
    obs = {c["nombre"] for c in banco.catalogo() if c.get("via") == "observacion"}
    for nombre, e in est.items():
        m = e.get("metricas", {})
        r = f"{m['r_medio']:+.3f}" if m.get("r_medio") is not None else "—"
        p = f"{m['p']:.3f}" if m.get("p") is not None else "—"
        lin.append(f"• {nombre}{' (observación)' if nombre in obs else ''}: {e['estado']} · n={m.get('n', 0)} · R medio {r} · p {p} · "
                   f"caída {m.get('caida', 0):.1f} R · {e.get('motivo', '')}")
    lin += ["", "Papel, sin dinero. Nada de esto es una orden ni una recomendación."]
    return "\n".join(lin)


def main() -> int:
    a = sys.argv[1:]
    cmd = a[0] if a else "informe"
    if cmd == "verificar":
        rotos = integridad()
        print("✅ integridad OK" if not rotos else f"⛔ difieren de la última firma: {', '.join(rotos)}")
        return 0 if not rotos else 1
    if cmd == "firmar":
        if len(a) < 2:
            print('Uso: arbitro firmar "motivo"')
            return 2
        f = firmar(" ".join(a[1:]))
        print(f"firmado {f['t_utc']}: {f['motivo']}")
        return 0
    if cmd == "evaluar":
        print(informe(evaluar()))
        return 0
    if cmd == "al-dia":                                 # lo llama la tarea horaria (10-nov): si la evaluación
        est = _leer_estados()                           # semanal se perdió, la hace y manda el informe
        ult = max((e.get("evaluado_ms", 0) for e in est.values()), default=0)
        if criterio._ahora_ms() - ult <= VENCE_MS:
            return 0
        txt = informe(evaluar())
        print(f"===== recuperada {datetime.now():%Y-%m-%d %H:%M} (la semanal no corrió) =====")
        print(txt)
        if "--enviar" in a:
            cfg = json.loads(criterio.CONFIG_MONITOR.read_text(encoding="utf-8"))
            print("enviado" if criterio._enviar(cfg, txt) else "error al enviar")
        return 0
    txt = informe()
    print(txt)
    if "--enviar" in a:
        cfg = json.loads(criterio.CONFIG_MONITOR.read_text(encoding="utf-8"))
        print("enviado" if criterio._enviar(cfg, txt) else "error al enviar")
    return 0


if __name__ == "__main__":
    sys.exit(main())
