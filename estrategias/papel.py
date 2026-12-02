"""Libro en papel del laboratorio (`LABORATORIO_SPEC.md` §1, pieza 3): el sistema toma sus propias
operaciones, sin dinero, con barras reales CERRADAS y los mismos costos que el banco.

Cada corrida (pensada para ir cada hora, después de `criterio ciclo`):
1. **Gestiona** las abiertas: re-simula cada una desde su barra de señal con `operador.simular_partida`
   (mitad A a TP1, mitad B a TP2, mismo stop, tope de 48 H1). Si las dos mitades ya salieron, la cierra.
2. **Abre** nuevas: para cada estrategia viva y cada moneda, si NO hay una abierta en esa moneda, mira
   si la última H1 cerrada disparó. Una posición a la vez por estrategia y moneda, como en el banco.

El resultado de una operación en papel es idéntico al que daría el backtest sobre esas mismas barras:
es la misma función. Lo único nuevo es que las barras todavía no existían cuando se abrió.

No manda nada por Telegram (eso es del árbitro) y no abre nada si el árbitro detecta que alguien
cambió el banco o las reglas sin firmar (`arbitro.integridad_ok`).

    python -X utf8 -B -m estrategias.papel ciclo
    python -X utf8 -B -m estrategias.papel estado
"""
from __future__ import annotations

import sys

from . import criterio

H = criterio.H
VIGENCIA = criterio.VIGENCIA

# Estrategias fijas del libro. Cada una: función (h1, d1) → lista de dicts como
# `criterio.detectar` (setup, dir, sl, tp1, tp2, entrada_ref, t_barra) y su universo.
# `prueba_tuberia`: está para probar la cañería, no la estrategia; el árbitro nunca la promueve.
# A estas se suman las que el banco aprobó (`vivo/catalogo.json`, ver `estrategias()`).
ESTRATEGIAS = {
    "OP_COMBINADO": {"detectar": criterio.detectar, "monedas": criterio.MONEDAS, "prueba_tuberia": True},
}


def estrategias() -> dict:
    """Las fijas más las del catálogo del banco (tipo "simple": una salida, `motor.simular`)."""
    from . import banco
    return {**ESTRATEGIAS, **{c["nombre"]: {**c, "tipo": "simple", "prueba_tuberia": False}
                              for c in banco.catalogo()}}


_derivados_cache: dict = {}


def _derivados_vivos(sym: str):
    """Interés abierto, % de largos y funding para las columnas que vio el banco. Uno por moneda y corrida."""
    from . import datos
    if sym not in _derivados_cache:
        _derivados_cache[sym] = datos.derivados_vivos(sym)
    return _derivados_cache[sym]


DERIVADOS = _derivados_vivos            # los tests lo reemplazan para no salir a la red

_btc_cache: dict = {}


def _btc(fuente, tf: str, cal: int, t_ultima: int):
    """BTCUSDT perpetuo con sus derivados, para las columnas `btc_*` (las mismas que vio el banco).
    Una vez por fuente, temporalidad y barra: dos estrategias en la misma hora comparten la descarga."""
    from . import datos
    clave = (id(fuente), tf, cal, t_ultima)
    if clave not in _btc_cache:
        b = fuente("BTCUSDT", tf, cal + 1).tail(cal + 1).reset_index(drop=True)
        _btc_cache.clear()
        _btc_cache[clave] = datos.agregar_derivados(b, tf, *DERIVADOS("BTCUSDT"))
    return _btc_cache[clave]


def abiertas() -> list[dict]:
    cerradas = {c["id"] for c in criterio.leer("papel_cierres")}
    return [p for p in criterio.leer("papel") if p["id"] not in cerradas]


def _detectar(e: dict, sym: str, fuente) -> list[dict]:
    if e.get("tipo") != "simple":
        return e["detectar"](fuente(sym, "1h", 300), fuente(sym, "1d", 60))
    # Estrategia del catálogo: el archivo tiene que ser el mismo que juzgó el banco, y ve las mismas
    # `calentamiento` barras con las que el banco comprobó que decide igual que el backtest.
    from . import banco
    ruta = banco.HIPOTESIS / e["archivo"]
    if not ruta.is_file() or banco.sha256(ruta) != e["sha256"]:
        raise RuntimeError(f"{e['archivo']} no es el que juzgó el banco: no se opera")
    from . import datos
    df = fuente(sym, e["tf"], e["calentamiento"] + 1).tail(e["calentamiento"]).reset_index(drop=True)
    df = datos.agregar_derivados(df, e["tf"], *DERIVADOS(sym))
    df = datos.agregar_btc(df, df if sym == "BTCUSDT" else
                           _btc(fuente, e["tf"], e["calentamiento"], int(df["t"].iat[-1])))
    df = datos.agregar_macro(df, e["tf"])                  # 17-nov: las mismas columnas `macro_*` que el banco
    k = len(df) - 1
    out = [{"setup": e["nombre"], "tipo": "simple", "tf": e["tf"], "dir": s.dir, "sl": s.sl, "tp": s.tp,
            "trail": s.trail, "max_barras": s.max_barras, "entrada_ref": float(df["c"].iat[k]),
            "t_barra": int(df["t"].iat[k])}
           for s in banco.cargar_modulo(ruta).senales(df, **e["params"]) if s.i == k]
    lado = banco.lado_de(e)                              # sección: el mismo filtro de lado que el banco
    out = [o for o in out if not lado or o["dir"] == lado]
    if out and e.get("regimen"):
        # especialista: el mismo filtro que el banco, con la entrada en la apertura de la barra siguiente
        import pandas as pd
        t_ent = pd.Series([int(df["t"].iat[k]) + datos.MS[e["tf"]]])
        if not banco.en_regimen(t_ent, fuente("BTCUSDT", "1d", 120), e["regimen"])[0]:
            return []
    return out


def _gestionar_simple(p: dict, fuente) -> dict | None:
    """Re-simula con `motor.simular` desde la barra de señal. None = sigue abierta (o sin datos).
    Desde el 6-nov con el funding liquidado de verdad (el mismo que cobra el banco): el cierre queda
    marcado `con_funding` para que el nulo del árbitro lo cobre también."""
    from .motor import Senal, simular
    df = fuente(p["simbolo"], p["tf"], 1500, desde_ms=p["t_barra"])
    if df.empty or int(df["t"].iat[0]) != p["t_barra"] or len(df) < 2:
        return None
    fund = DERIVADOS(p["simbolo"])[1]
    ops = simular(df, [Senal(0, p["dir"], sl=p["sl"], tp=p.get("tp"), trail=p.get("trail"),
                             max_barras=p.get("max_barras"), tag=p["setup"])], fund)
    base = {"id": p["id"], "estrategia": p["estrategia"], "simbolo": p["simbolo"]}
    if ops.empty:
        return {**base, "estado": "sin_operacion", "t_cierre": int(df["t"].iat[1])}
    o = ops.iloc[0]
    if o["motivo"] == "FIN":
        return None
    dur = int(round((o["t_salida"] - o["t_entrada"]) / H))        # en H1: la unidad del nulo del árbitro
    return {**base, "estado": "ok", "dir": p["dir"], "entrada": float(o["entrada"]),
            "t_entrada": int(o["t_entrada"]), "t_cierre": int(o["t_salida"]), "dur_a": dur, "dur_b": dur,
            "neto": float(o["neto"]), "r": float(o["r"]), "motivo_a": o["motivo"], "motivo_b": o["motivo"],
            "funding": float(o["funding"]), "con_funding": True}


def _par(p: dict):
    from .motor import Senal
    return [Senal(0, p["dir"], sl=p["sl"], tp=p["tp1"], max_barras=VIGENCIA, tag=f"{p['setup']}|A"),
            Senal(0, p["dir"], sl=p["sl"], tp=p["tp2"], max_barras=VIGENCIA, tag=f"{p['setup']}|B")]


def gestionar(fuente=criterio.klines) -> list[dict]:
    """Cierra las abiertas cuyas dos mitades ya salieron. Devuelve los cierres nuevos."""
    from .operador import simular_partida
    cierres = []
    for p in abiertas():
        if p.get("tipo") == "simple":
            c = _gestionar_simple(p, fuente)
            if c is not None:
                criterio.agregar("papel_cierres", c)
                cierres.append(c)
            continue
        df = fuente(p["simbolo"], "1h", VIGENCIA + 2, desde_ms=p["t_barra"])
        if df.empty or int(df["t"].iat[0]) != p["t_barra"]:
            continue                                   # Binance no devolvió la barra: se reintenta
        if len(df) < 2:
            continue                                   # la barra de entrada todavía no cerró
        ops = simular_partida(df, _par(p))
        if ops.empty:                                  # abrió del otro lado del stop: no hubo operación
            c = {"id": p["id"], "estrategia": p["estrategia"], "simbolo": p["simbolo"], "estado": "sin_operacion",
                 "t_cierre": int(df["t"].iat[1])}
        else:
            o = ops.iloc[0]
            if o["motivo"] == "FIN" or o["motivo_a"] == "FIN":
                continue                               # sigue abierta
            riesgo = abs(o["entrada"] - p["sl"]) / o["entrada"]
            c = {"id": p["id"], "estrategia": p["estrategia"], "simbolo": p["simbolo"], "estado": "ok",
                 "dir": p["dir"], "entrada": float(o["entrada"]), "t_entrada": int(o["t_entrada"]),
                 "t_cierre": int(max(o["t_salida"], df["t"].iat[int(o["i_salida_a"])])),
                 "dur_a": int(o["i_salida_a"] - o["i_entrada"]), "dur_b": int(o["i_salida"] - o["i_entrada"]),
                 "neto": float(o["neto"]), "r": float(o["neto"] / riesgo),
                 "motivo_a": o["motivo_a"], "motivo_b": o["motivo"]}
        criterio.agregar("papel_cierres", c)
        cierres.append(c)
    return cierres


def abrir(vivas: list[str], fuente=criterio.klines) -> list[dict]:
    """Abre las señales de la última H1 cerrada, una por estrategia y moneda."""
    previas = criterio.leer("papel")
    claves = {p["clave"] for p in previas}
    ocupadas = {(p["estrategia"], p["simbolo"]) for p in abiertas()}
    n = len(previas)
    nuevas = []
    todas = estrategias()
    for nombre in vivas:
        e = todas[nombre]
        for sym in e["monedas"]:
            if (nombre, sym) in ocupadas:
                continue
            try:
                dets = _detectar(e, sym, fuente)
            except Exception as ex:
                print(f"⚠️ {nombre} {sym}: {ex}", file=sys.stderr)
                continue
            if not dets:
                continue
            d = dets[0]                                # varias a la vez: la primera, como COMBINADO
            clave = f"{nombre}|{sym}|{d['t_barra']}"
            if clave in claves:
                continue
            n += 1
            p = {"id": f"P{n}", "clave": clave, "estrategia": nombre, "simbolo": sym, **d,
                 "t_apertura": criterio._ahora_ms()}
            criterio.agregar("papel", p)
            claves.add(clave)
            ocupadas.add((nombre, sym))
            nuevas.append(p)
    return nuevas


def ciclo(fuente=criterio.klines) -> dict:
    from . import arbitro
    cierres = gestionar(fuente)                        # gestionar siempre: lo abierto debe cerrarse igual
    if not arbitro.integridad_ok():
        return {"cierres": cierres, "aperturas": [], "detenido": True}
    vivas = [k for k in estrategias() if arbitro.estado(k) in ("CUARENTENA", "ALERTA")]
    return {"cierres": cierres, "aperturas": abrir(vivas, fuente), "detenido": False}


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "estado"
    if cmd == "ciclo":
        r = ciclo()
        if r["detenido"]:
            print("⛔ Integridad del banco rota: no se abre nada (ver `arbitro verificar`).")
        for c in r["cierres"]:
            print(f"cierre {c['id']} {c['simbolo']} {c['estado']} R={c.get('r', float('nan')):+.2f}")
        for p in r["aperturas"]:
            print(f"apertura {p['id']} {p['estrategia']} {p['simbolo']} {p['setup']} dir={p['dir']:+d}")
        return 0
    ab = abiertas()
    ci = [c for c in criterio.leer("papel_cierres") if c["estado"] == "ok"]
    print(f"Abiertas: {len(ab)} · cerradas con operación: {len(ci)}")
    for p in ab:
        print(f"  {p['id']} {p['estrategia']} {p['simbolo']} {p['setup']} dir={p['dir']:+d} SL {p['sl']:.6g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
