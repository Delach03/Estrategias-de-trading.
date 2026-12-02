"""Registro de criterio del operador: ¿su ojo mejora las señales de su propia regla? (pedido del 2-nov)

La ronda 4 mostró que la versión MECÁNICA de sus cuatro setups no tiene ventaja. Lo que no midió es
si él, eligiendo entre esas señales, elige mejor que el azar. Esto lo mide, sin dinero:

1. `generar` (cada hora, tarea programada): revisa la última H1 cerrada de 8 monedas con
   `operador.py`. Si un setup dispara, registra la señal y la manda por Telegram.
2. El operador contesta `/tomo S12` o `/paso S12`. El monitor (único lector de Telegram) llama a
   `registrar_respuesta`. Vale la **primera** respuesta y cuenta como "a tiempo" si llegó dentro de
   los 60 minutos del envío: después ya vio qué hizo el precio.
3. `evaluar`: pasadas 49 h, simula cada señal con la gestión partida (mitad a 1R, mitad al nivel)
   sobre las barras reales que siguieron. Se evalúan TODAS, contestadas o no.
4. `informe`: TOMO contra PASO (solo respuestas a tiempo), con prueba de permutación.

    python -X utf8 -B -m estrategias.criterio ciclo          # evaluar + generar (lo que corre la tarea)
    python -X utf8 -B -m estrategias.criterio generar --seco # detecta e imprime, sin enviar ni escribir
    python -X utf8 -B -m estrategias.criterio informe

Las señales solo se ENVÍAN en la ventana de trabajo del monitor (lunes a viernes, `active_hours`):
fuera de ella el monitor no lee Telegram y Telegram descarta lo no leído a las 24 h. Las de fuera se
registran igual como `fuera_de_horario`.

Este módulo se importa desde el monitor: arriba solo biblioteca estándar. pandas, el motor y
`operador.py` se importan dentro de las funciones que los usan.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
VIVO = RAIZ / "vivo"
CONFIG_MONITOR = RAIZ.parent / "monitor" / "config.json"
MONEDAS = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "LTCUSDT", "BCHUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT"]
VENTANA_S = 3600
H = 3_600_000
VIGENCIA = 48


# --------------------------------------------------------------------------- almacenamiento

def _ruta(nombre: str) -> Path:
    return VIVO / f"{nombre}.jsonl"


def leer(nombre: str) -> list[dict]:
    f = _ruta(nombre)
    if not f.is_file():
        return []
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]


def agregar(nombre: str, obj: dict) -> None:
    VIVO.mkdir(parents=True, exist_ok=True)
    with _ruta(nombre).open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _ahora_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


# --------------------------------------------------------------------------- horario y Telegram

def _config() -> dict:
    return json.loads(CONFIG_MONITOR.read_text(encoding="utf-8"))


def en_horario(cfg: dict, local: datetime | None = None) -> bool:
    """La misma ventana que `monitor.in_active_hours`: lunes a viernes, dentro de active_hours_local."""
    local = local or datetime.now()
    if local.weekday() >= 5:
        return False
    p = cfg["polling"]["active_hours_local"]
    ini = local.replace(hour=int(p["start"][:2]), minute=int(p["start"][3:]), second=0, microsecond=0)
    fin = local.replace(hour=int(p["end"][:2]), minute=int(p["end"][3:]), second=0, microsecond=0)
    return ini <= local <= fin


def _enviar(cfg: dict, texto: str) -> bool:
    sys.path.insert(0, str(RAIZ.parent / "monitor"))
    from telegram_bot import send_message
    return send_message(cfg["telegram"]["bot_token"], int(cfg["telegram"]["chat_id"]), texto, parse_mode=None)


def _p(x: float) -> str:
    return f"{x:.6g}"


def texto_senal(s: dict) -> str:
    lado = "LARGO" if s["dir"] > 0 else "CORTO"
    return (f"🧪 Señal {s['id']} · {s['moneda']} {s['setup']} {lado}\n"
            f"Entrada ~{_p(s['entrada_ref'])} · SL {_p(s['sl'])}\n"
            f"TP1 {_p(s['tp1'])} (mitad a 1R) · TP2 {_p(s['tp2'])}\n\n"
            f"¿La tomarías? Responde /tomo {s['id']} o /paso {s['id']}\n"
            f"Cuenta si respondes antes de 60 min. Es solo registro: no se opera nada.")


# --------------------------------------------------------------------------- datos en vivo

def klines(simbolo: str, tf: str, limite: int, desde_ms: int | None = None):
    """Barras CERRADAS de Binance USDT-M como DataFrame (columnas de `datos.py`)."""
    import pandas as pd
    from .datos import FAPI, _get
    u = f"{FAPI}/fapi/v1/klines?symbol={simbolo}&interval={tf}&limit={limite}"
    if desde_ms is not None:
        u += f"&startTime={desde_ms}"
    ahora = _ahora_ms()
    filas = [[k[0], float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[9])]
             for k in _get(u) if k[6] < ahora]
    return pd.DataFrame(filas, columns=["t", "o", "h", "l", "c", "vol", "tbuy"])


def detectar(h1, d1) -> list[dict]:
    """Setups que disparan en la ÚLTIMA barra cerrada. Una entrada por setup (las dos mitades juntas)."""
    from . import operador
    ult = len(h1) - 1
    sen = operador.spring_upthrust(h1) + operador.ruptura(h1) + operador.techo_mayor(h1, d1)
    por_setup: dict[str, dict] = {}
    for s in sen:
        if s.i != ult:
            continue
        setup, mitad = s.tag.split("|")
        d = por_setup.setdefault(setup, {"setup": setup, "dir": s.dir, "sl": s.sl})
        d["tp1" if mitad == "A" else "tp2"] = s.tp
    for d in por_setup.values():
        d["entrada_ref"] = float(h1["c"].iat[ult])
        d["t_barra"] = int(h1["t"].iat[ult])
    return list(por_setup.values())


# --------------------------------------------------------------------------- 1. generar

def generar(enviar: bool = True, seco: bool = False, fuente=klines) -> list[dict]:
    cfg = _config()
    horario = en_horario(cfg)
    previas = leer("senales")
    claves = {s["clave"] for s in previas}
    n = len(previas)
    nuevas = []
    for sym in MONEDAS:
        try:
            h1, d1 = fuente(sym, "1h", 300), fuente(sym, "1d", 60)
        except Exception as e:                      # una moneda caída no tumba a las demás
            print(f"⚠️ {sym}: sin datos ({e})", file=sys.stderr)
            continue
        for d in detectar(h1, d1):
            clave = f"{sym}|{d['setup']}|{d['t_barra']}"
            if clave in claves:
                continue
            n += 1
            s = {"id": f"S{n}", "clave": clave, "moneda": sym[:-4], "simbolo": sym, **d,
                 "t_senal": d["t_barra"] + H, "estado_envio": "fuera_de_horario" if not horario else "pendiente"}
            if seco:
                print(texto_senal(s) + "\n")
                continue
            if horario and enviar:
                ok = _enviar(cfg, texto_senal(s))
                s["estado_envio"] = "enviada" if ok else "error_envio"
                s["t_envio"] = _ahora_ms()
            agregar("senales", s)
            claves.add(clave)
            nuevas.append(s)
    return nuevas


# --------------------------------------------------------------------------- 2. respuesta (desde el monitor)

def registrar_respuesta(cmd: str, args: str, fecha_msg_unix: int) -> str:
    """Devuelve el texto que el monitor contesta por Telegram. Nunca levanta."""
    decision = {"tomo": "TOMO", "paso": "PASO"}.get(cmd.lower())
    ident = (args or "").strip().split()[0].upper() if (args or "").strip() else ""
    if not decision or not ident:
        return "Uso: /tomo S12 o /paso S12 (el número viene en el aviso de la señal)."
    if not ident.startswith("S"):
        ident = "S" + ident
    senal = next((s for s in leer("senales") if s["id"] == ident), None)
    if senal is None:
        return f"❓ No encuentro la señal {ident}."
    previa = next((r for r in leer("respuestas") if r["id"] == ident), None)
    if previa is not None:
        return (f"Ya estaba registrada {ident}: {previa['decision']}. Vale la primera respuesta "
                f"(cambiarla después de ver el precio contaminaría la medición).")
    envio = senal.get("t_envio")
    demora = (fecha_msg_unix * 1000 - envio) / 1000 if envio else None
    a_tiempo = demora is not None and 0 <= demora <= VENTANA_S
    agregar("respuestas", {"id": ident, "decision": decision, "t_respuesta": fecha_msg_unix * 1000,
                           "demora_s": demora, "a_tiempo": a_tiempo})
    cuando = f"{int(demora // 60)} min" if demora is not None else "sin hora de envío"
    return (f"✅ {ident} registrada: {decision} ({'a tiempo' if a_tiempo else 'fuera de plazo, no cuenta'}, {cuando}). "
            f"{senal['moneda']} {senal['setup']}.")


# --------------------------------------------------------------------------- 3. evaluar

def evaluar(fuente=klines) -> list[dict]:
    from .motor import Senal
    from .operador import simular_partida
    hechas = {r["id"] for r in leer("resultados")}
    ahora = _ahora_ms()
    nuevos = []
    for s in leer("senales"):
        if s["id"] in hechas or ahora < s["t_senal"] + (VIGENCIA + 1) * H:
            continue
        df = fuente(s["simbolo"], "1h", VIGENCIA + 2, desde_ms=s["t_barra"])
        if df.empty or int(df["t"].iat[0]) != s["t_barra"]:
            r = {"id": s["id"], "estado": "sin_datos"}
        else:
            par = [Senal(0, s["dir"], sl=s["sl"], tp=s["tp1"], max_barras=VIGENCIA, tag=f"{s['setup']}|A"),
                   Senal(0, s["dir"], sl=s["sl"], tp=s["tp2"], max_barras=VIGENCIA, tag=f"{s['setup']}|B")]
            ops = simular_partida(df, par)
            if ops.empty:
                r = {"id": s["id"], "estado": "sin_operacion"}   # abrió del otro lado del stop
            else:
                o = ops.iloc[0]
                riesgo = abs(o["entrada"] - s["sl"]) / o["entrada"]
                r = {"id": s["id"], "estado": "ok", "neto": float(o["neto"]), "r": float(o["neto"] / riesgo),
                     "motivo_a": o["motivo_a"], "motivo_b": o["motivo"], "entrada": float(o["entrada"])}
        agregar("resultados", r)
        nuevos.append(r)
    return nuevos


# --------------------------------------------------------------------------- 4. informe

def _permutacion(a: list[float], b: list[float], veces: int = 10000, semilla: int = 5) -> float:
    """p de una cola: ¿la media de `a` supera a la de `b` más de lo que daría repartir al azar?"""
    obs = sum(a) / len(a) - sum(b) / len(b)
    todo, na = a + b, len(a)
    rnd = random.Random(semilla)
    mayores = 0
    for _ in range(veces):
        rnd.shuffle(todo)
        if sum(todo[:na]) / na - sum(todo[na:]) / (len(todo) - na) >= obs:
            mayores += 1
    return mayores / veces


def informe() -> dict:
    sen = {s["id"]: s for s in leer("senales")}
    resp = {r["id"]: r for r in leer("respuestas")}
    res = {r["id"]: r for r in leer("resultados") if r.get("estado") == "ok"}
    grupos: dict[str, list[float]] = {"TOMO": [], "PASO": [], "sin_respuesta": [], "fuera_de_plazo": [],
                                      "fuera_de_horario": []}
    for i, s in sen.items():
        if i not in res:
            continue
        r = resp.get(i)
        if s["estado_envio"] != "enviada":
            g = "fuera_de_horario"
        elif r is None:
            g = "sin_respuesta"
        elif not r["a_tiempo"]:
            g = "fuera_de_plazo"
        else:
            g = r["decision"]
        grupos[g].append(res[i]["r"])
    out = {"senales": len(sen), "respondidas": len(resp), "evaluadas": len(res),
           "grupos": {g: {"n": len(v), "r_medio": (sum(v) / len(v)) if v else None,
                          "aciertos": (sum(x > 0 for x in v) / len(v)) if v else None} for g, v in grupos.items()}}
    t, p = grupos["TOMO"], grupos["PASO"]
    if len(t) >= 5 and len(p) >= 5:
        out["tomo_menos_paso_r"] = sum(t) / len(t) - sum(p) / len(p)
        out["p_permutacion"] = _permutacion(t, p)
    else:
        out["veredicto"] = f"muestra insuficiente: hacen falta >= 5 TOMO y >= 5 PASO a tiempo (hay {len(t)} y {len(p)})"
    return out


def main() -> int:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("accion", choices=("ciclo", "generar", "evaluar", "informe"))
    ap.add_argument("--seco", action="store_true", help="generar: detecta e imprime, sin enviar ni escribir")
    a = ap.parse_args()
    if a.accion in ("ciclo", "evaluar"):
        for r in evaluar():
            print(f"evaluada {r['id']}: {r.get('estado')} {r.get('r', '')}")
    if a.accion in ("ciclo", "generar"):
        for s in generar(seco=a.seco):
            print(f"{s['id']} {s['moneda']} {s['setup']} dir={s['dir']} {s['estado_envio']}")
    if a.accion == "informe":
        print(json.dumps(informe(), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
