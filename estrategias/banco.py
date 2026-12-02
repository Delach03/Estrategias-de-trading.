"""Banco automático del laboratorio (`LABORATORIO_SPEC.md` §1 pieza 1 y §3): juzga hipótesis escritas
por la fábrica (o por quien sea) con reglas FIJAS, sin modelo y sin que quien propone vea nada antes.

Una hipótesis es un archivo `hipotesis/F<NNN>_<corto>.py` con:

    FICHA = {"nombre": "F001_corto",          # = nombre del archivo
             "mecanismo": "...", "regla": "...", "prediccion": "...", "refuta_si": "...",
             "tf": "1h" | "4h" | "1d",
             "calentamiento": 300,              # barras que necesita para decidir (≤ 1000)
             "variantes": [{...}, {...}],       # 2–4; LA PRIMERA es la que se juzga, el resto es C5
             "regimen": "ALCISTA"}              # opcional: especialista (solo opera con BTC en ese régimen)
    def senales(df, **params) -> list[Senal]    # df con columnas t,o,h,l,c,vol,tbuy y las de derivados

Columnas de derivados (3-nov, `datos.agregar_derivados`): `oi`, `largos_top_cuentas`, `largos_top_posicion`,
`largos_cuentas`, `funding`, cada una con lo que se sabía 10 min antes del cierre de la barra. NaN antes
de que exista el dato (BTC 2020-09, el resto 2021-12) y en huecos del archivo.

Qué hace `pendientes()` con cada archivo nuevo, a lo sumo `TOPE` por corrida y `TOPE_DIA` en 24 h
móviles (era 3 por semana hasta el 3-nov; el ritmo no ablanda nada: el DSR cuenta cada intento del
registro, así que cada idea nueva sube el listón de todas):
1. **Validar** (no cuenta para el tope): imports permitidos, sin acceso a archivos ni red, FICHA bien
   formada, sin lookahead (`motor.verificar_sin_lookahead`) y misma decisión con la ventana corta
   que va a tener el libro en papel que con la historia completa.
2. **Juzgar** en las 8 monedas de la ronda 3, entrenamiento (2020-01 → 2023-12) y walk-forward
   (2024-01 → 2025-06). La reserva se recorta al cargar. Cada corrida se registra en
   `registro_intentos.csv` (tramo `fabrica_*`), gane o pierda.
3. **Pasa** si en AMBOS tramos la variante principal, sumando las 8 monedas, cumple:
   C1 n mínimo · C2 expectativa > 0 y PF ≥ 1,15 · C3 Deflated Sharpe ≥ 0,95 contando todo el
   registro · C4 ≥ 2 regímenes positivos · C5 la mitad de las otras variantes positivas · C6 sigue
   positiva con deslizamiento triple · C8 le gana al nulo (misma dirección y duración, p < 0,05) ·
   C9 exceso sobre el nulo en ≥ 6 de 8 monedas. C7 (sin las 5 mejores) es informativo.
   **Especialista** (`regimen` en la FICHA): el banco descarta las señales cuya entrada cae fuera de su
   régimen de BTC; C4 = expectativa positiva en SU régimen; C8/C9 contra entradas al azar dentro de él.
4. Si pasa, entra a `vivo/catalogo.json` con el sha256 del archivo: el libro en papel la opera desde
   ahí y deja de hacerlo si el archivo cambia. Un nombre juzgado no se vuelve a juzgar nunca.

    python -X utf8 -B -m estrategias.banco validar hipotesis/F001_x.py
    python -X utf8 -B -m estrategias.banco pendientes
    python -X utf8 -B -m estrategias.banco estado
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import importlib.util
import io
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import criterio, datos, metricas, registro
from .f1 import RESERVA, WF
from .motor import Senal, simular, verificar_sin_lookahead

HIPOTESIS = criterio.RAIZ / "hipotesis"
MONEDAS = criterio.MONEDAS
TFS = ("1h", "4h", "1d")
N_MIN = {"1h": 100, "4h": 60, "1d": 40}        # operaciones sumando 8 monedas, por tramo
TOPE = 3                                        # juicios por corrida (por llamada a `pendientes`)
TOPE_DIA = 50                                   # techo de juicios en 24 h móviles (24 hasta el 5-nov; el operador lo subió a 50)
VENTANA_CUPO_MS = 24 * criterio.H
VARIANTES = (2, 4)
CALENTAMIENTO_MAX = 1000                        # Binance devuelve hasta 1500 barras por pedido
P_NULO, MONEDAS_REPLICA = 0.05, 6
DESLIZ, DESLIZ_ALTO = 0.0001, 0.0003
COSTO = 0.0012                                  # ida y vuelta, el mismo del nulo de `metricas`
N_SR_REGISTRO = 30                              # filas del registro que cuentan para el DSR
# Originalidad (AlphaAgent, arXiv 2502.16789): misma estructura de código con otros nombres o números =
# clon. Calibrado el 3-nov con F001–F006: ideas distintas 0,37–0,64; F003 con todos los números cambiados 1,00.
SIMILITUD_MAX = 0.90
# Especialistas (3-nov, aprobado por el operador): una hipótesis puede declarar `"regimen"` y solo opera
# cuando BTC está en ese régimen a 90 días (`metricas.tramo_90d`, con velas D1 ya cerradas). El filtro lo
# aplica el banco, no la hipótesis; C4 pasa a "gana en SU régimen" y el nulo sortea entradas solo dentro
# de ese régimen (si no, un especialista alcista le gana al azar por la subida y no por la regla).
REGIMENES = ("ALCISTA", "BAJISTA", "LATERAL")
# Secciones (5-nov, pedido del operador): no cruzar el mercado. Cada sección fija el régimen de BTC 90 d Y el
# lado: COMPRAS solo largos con BTC ALCISTA, VENTAS solo cortos con BTC BAJISTA, RANGO ambos lados con BTC
# LATERAL (acumulación o distribución: cuál de las dos era se sabe recién después, así que el lado lo decide
# la regla). El banco descarta lo que cae fuera; el nulo sortea dentro del mismo régimen y con el mismo lado.
# Obligatoria desde F046: las juzgadas antes quedan como están (un nombre juzgado no se vuelve a juzgar).
# RECLAMO (15-nov, decisión del operador): solo largos con BTC BAJISTA. Es la única excepción a «no cruzar el
# mercado»: la compra de una capitulación (barrido de un mínimo que se recupera). Nace de F004_reclamo, que en
# entrenamiento ganó sobre todo en bajista (47 operaciones, +6,83 %), y no había sección donde proponerla.
SECCIONES = {"COMPRAS": ("ALCISTA", 1), "VENTAS": ("BAJISTA", -1), "RANGO": ("LATERAL", 0),
             "RECLAMO": ("BAJISTA", 1)}
SECCION_DESDE = 46
# Papel en observación (5-nov, decisión del operador: «se irá validando a medida que avance»). Una hipótesis CON
# sección que en ENTRENAMIENTO cumple todo salvo el DSR (C3) entra al catálogo con via="observacion" y el árbitro
# la valida hacia adelante con sus reglas de siempre. La puerta mira SOLO el entrenamiento: la fábrica ve el
# catálogo y no puede enterarse del walk-forward por ahí. Tope de observación simultánea para no fabricar
# falsos positivos por cantidad.
OBS_MAX = 5
OBS_PERDONA = ("C3_deflated_sharpe",)

IMPORTS_OK = {"numpy": None, "pandas": None, "math": None,
              "estrategias.motor": {"Senal"}, "estrategias.catalogo": {"atr", "efficiency_ratio"}}
NOMBRES_PROHIBIDOS = {"open", "eval", "exec", "compile", "__import__", "globals", "locals", "vars",
                      "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit"}
ATRIBUTOS_PROHIBIDOS = {"to_csv", "to_pickle", "to_parquet", "to_json", "to_excel", "to_sql", "to_hdf",
                        "to_feather", "load", "save", "savez", "loadtxt", "savetxt", "fromfile", "tofile",
                        "genfromtxt", "system", "popen"}


# --------------------------------------------------------------------------- validación

class Invalida(Exception):
    pass


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def revisar_codigo(fuente: str) -> list[str]:
    """Problemas del código sin ejecutarlo: solo cálculo sobre el df que recibe."""
    prob = []
    try:
        arbol = ast.parse(fuente)
    except SyntaxError as e:
        return [f"sintaxis: {e}"]
    for n in ast.walk(arbol):
        if isinstance(n, ast.Import):
            prob += [f"import no permitido: {a.name}" for a in n.names if a.name not in IMPORTS_OK]
        elif isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            if n.level or mod not in IMPORTS_OK:
                prob.append(f"import no permitido: from {'.' * n.level}{mod}")
            elif IMPORTS_OK[mod] is not None:
                prob += [f"de {mod} solo {sorted(IMPORTS_OK[mod])}: {a.name}"
                         for a in n.names if a.name not in IMPORTS_OK[mod]]
        elif isinstance(n, ast.Name) and n.id in NOMBRES_PROHIBIDOS:
            prob.append(f"nombre prohibido: {n.id}")
        elif isinstance(n, ast.Attribute) and (n.attr in ATRIBUTOS_PROHIBIDOS or n.attr.startswith("read_")
                                               or n.attr.startswith("__")):
            prob.append(f"atributo prohibido: .{n.attr}")
    return sorted(set(prob))


def _estructura(fuente: str) -> list[str]:
    """Los nodos de las funciones sin nombres de variables, números ni textos: lo que hace, no cómo se llama."""
    out = []
    for f in (n for n in ast.parse(fuente).body if isinstance(n, ast.FunctionDef)):
        for n in ast.walk(f):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                continue
            t = type(n).__name__
            if isinstance(n, ast.Attribute):
                t += "." + n.attr
            elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str):
                t += f"[{n.slice.value}]"
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("atr", "efficiency_ratio", "Senal"):
                t += ":" + n.func.id
            out.append(t)
    return out


def parecido(ruta: Path, hechas: dict | None = None) -> tuple[str | None, float]:
    """La hipótesis ya juzgada más parecida en estructura y cuánto (0–1). Solo compara contra archivos
    que siguen siendo los que se juzgaron."""
    hechas = evaluadas() if hechas is None else hechas
    mia, mejor = _estructura(ruta.read_text(encoding="utf-8")), (None, 0.0)
    for nombre, r in hechas.items():
        otra = ruta.parent / r.get("archivo", f"{nombre}.py")
        if otra.resolve() == ruta.resolve() or not otra.is_file() or sha256(otra) != r.get("sha256"):
            continue
        s = difflib.SequenceMatcher(None, mia, _estructura(otra.read_text(encoding="utf-8")), autojunk=False).ratio()
        if s > mejor[1]:
            mejor = (nombre, s)
    return mejor


def cargar_modulo(ruta: Path):
    spec = importlib.util.spec_from_file_location(f"hipotesis_{ruta.stem}", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ficha(mod, ruta: Path) -> dict:
    f = getattr(mod, "FICHA", None)
    if not isinstance(f, dict):
        raise Invalida("falta FICHA (dict)")
    faltan = [k for k in ("nombre", "mecanismo", "regla", "prediccion", "refuta_si", "tf", "calentamiento",
                          "variantes") if k not in f]
    if faltan:
        raise Invalida(f"FICHA sin {faltan}")
    if f["nombre"] != ruta.stem or not ruta.stem.startswith("F"):
        raise Invalida(f"FICHA['nombre'] tiene que ser {ruta.stem!r} y empezar con F")
    if f["tf"] not in TFS:
        raise Invalida(f"tf {f['tf']!r} no está en {TFS}")
    if not (isinstance(f["calentamiento"], int) and 1 <= f["calentamiento"] <= CALENTAMIENTO_MAX):
        raise Invalida(f"calentamiento entero entre 1 y {CALENTAMIENTO_MAX}")
    v = f["variantes"]
    if not (isinstance(v, list) and VARIANTES[0] <= len(v) <= VARIANTES[1] and all(isinstance(x, dict) for x in v)):
        raise Invalida(f"variantes: lista de {VARIANTES[0]} a {VARIANTES[1]} dicts")
    if not callable(getattr(mod, "senales", None)):
        raise Invalida("falta senales(df, **params)")
    if f.get("regimen") is not None and f["regimen"] not in REGIMENES:
        raise Invalida(f"regimen {f['regimen']!r}: tiene que ser uno de {REGIMENES} (o no ponerlo)")
    sec = f.get("seccion")
    if sec is None:
        num = ruta.stem[1:].split("_")[0]
        if num.isdigit() and int(num) >= SECCION_DESDE:
            raise Invalida(f"falta 'seccion': una de {tuple(SECCIONES)} (obligatoria desde F{SECCION_DESDE:03d})")
    else:
        if sec not in SECCIONES:
            raise Invalida(f"seccion {sec!r}: tiene que ser una de {tuple(SECCIONES)}")
        if f.get("regimen") not in (None, SECCIONES[sec][0]):
            raise Invalida(f"seccion {sec} va con regimen {SECCIONES[sec][0]}, no {f['regimen']!r}")
        f["regimen"] = SECCIONES[sec][0]
    return f


def lado_de(f: dict) -> int:
    """+1 solo largos, -1 solo cortos, 0 ambos (sin sección o sección RANGO)."""
    return SECCIONES[f["seccion"]][1] if f.get("seccion") in SECCIONES else 0


def en_regimen(t_barras: pd.Series, d1_btc: pd.DataFrame, regimen: str | None) -> np.ndarray:
    """True en las barras cuya APERTURA cae con BTC en `regimen` (todas si no hay régimen). La entrada
    de una señal en la barra i es la apertura de i+1: se filtra con `en_regimen(...)[i + 1]`."""
    if regimen is None:
        return np.ones(len(t_barras), dtype=bool)
    return (metricas.tramo_90d(t_barras.reset_index(drop=True), d1_btc) == regimen).to_numpy()


def _base(tf: str, sym: str) -> pd.DataFrame:
    df = datos.cargar(tf, sym)
    df = df[df.index < RESERVA].reset_index(drop=True)
    met, fund = datos.cargar_derivados(sym)
    hasta = int(RESERVA.timestamp() * 1000)
    return datos.agregar_derivados(df, tf, met[met["t"] < hasta], fund[fund["t"] < hasta])


_BTC: dict = {}


def _cargar(tf: str, sym: str) -> pd.DataFrame:
    """La moneda con sus derivados y, desde el 6-nov, las columnas `btc_*` del perpetuo BTCUSDT en la misma
    barra (`datos.agregar_btc`): el factor común explica ~74% del movimiento de las 8 y antes ninguna
    estrategia de altcoin podía verlo. BTCUSDT se carga una vez por temporalidad."""
    df = _base(tf, sym)
    if sym == "BTCUSDT":
        return datos.agregar_macro(datos.agregar_btc(df, df), tf)
    if tf not in _BTC:
        _BTC[tf] = _base(tf, "BTCUSDT")
    # 17-nov (operador, idea B2): columnas `macro_*` del calendario de FOMC, IPC y empleo (`datos.agregar_macro`)
    return datos.agregar_macro(datos.agregar_btc(df, _BTC[tf]), tf)


def _ultima(fn, df: pd.DataFrame) -> list[Senal]:
    k = len(df) - 1
    return [s for s in fn(df) if s.i == k]


def _parecidas(a: list[Senal], b: list[Senal], tol: float = 1e-3) -> bool:
    """Misma decisión en la última barra; niveles iguales salvo redondeo de indicadores exponenciales."""
    def cerca(x, y):
        return (x is None and y is None) or (x is not None and y is not None and abs(x - y) <= tol * max(1.0, abs(x)))
    if sorted((s.dir, s.tag) for s in a) != sorted((s.dir, s.tag) for s in b):
        return False
    a, b = sorted(a, key=lambda s: (s.dir, s.tag)), sorted(b, key=lambda s: (s.dir, s.tag))
    return all(x.max_barras == y.max_barras and cerca(x.sl, y.sl) and cerca(x.tp, y.tp) and cerca(x.trail, y.trail)
               for x, y in zip(a, b))


def validar(ruta: Path) -> dict:
    """Devuelve la FICHA si la hipótesis se puede juzgar; si no, levanta `Invalida` con el motivo."""
    prob = revisar_codigo(ruta.read_text(encoding="utf-8"))
    if prob:
        raise Invalida("; ".join(prob))
    quien, s = parecido(ruta)
    if s >= SIMILITUD_MAX:
        raise Invalida(f"misma lógica que {quien} (parecido {s:.2f}): otros parámetros van como variantes de "
                       f"una hipótesis, no como una hipótesis nueva")
    try:
        mod = cargar_modulo(ruta)
    except Exception as e:
        raise Invalida(f"no importa: {type(e).__name__}: {e}")
    f = _ficha(mod, ruta)
    # 10-nov: una regla que mide la moneda CONTRA BTC (`btc_*`) no puede dar señales en BTCUSDT, donde la
    # moneda es BTC. Si usa `btc_*` y en BTC ninguna variante dispara, se valida sobre ETHUSDT.
    sym_val = "BTCUSDT"
    if "btc_" in ruta.read_text(encoding="utf-8"):
        ent0 = _cargar(f["tf"], "BTCUSDT")
        ent0 = ent0[pd.to_datetime(ent0["t"], unit="ms", utc=True) < WF].reset_index(drop=True)
        try:
            if not any(mod.senales(ent0, **p) for p in f["variantes"]):
                sym_val = "ETHUSDT"
        except Exception:
            pass                                        # el error lo informa el lazo de abajo, sobre BTC
    df = _cargar(f["tf"], sym_val)
    t = pd.to_datetime(df["t"], unit="ms", utc=True)
    ent = df[t < WF].reset_index(drop=True)
    cal = f["calentamiento"]
    rnd = random.Random(3)
    for p in f["variantes"]:
        fn = lambda x, p=p: mod.senales(x, **p)
        try:
            sen = fn(ent)
        except Exception as e:
            raise Invalida(f"senales({p}) falla: {type(e).__name__}: {e}")
        if not isinstance(sen, list) or not all(isinstance(s, Senal) for s in sen):
            raise Invalida("senales tiene que devolver list[Senal]")
        if not sen:
            raise Invalida(f"senales({p}) no genera ninguna señal en entrenamiento de {sym_val[:-4]}")
        prob = verificar_sin_lookahead(fn, ent.iloc[: len(ent) // 2], cortes_al_azar=10)
        if prob:
            raise Invalida(f"lookahead en {p}: {prob[:2]}")
        # el libro en papel solo ve `calentamiento` barras: tiene que decidir lo mismo que el backtest
        idx = sorted({s.i for s in sen if s.i >= cal + 1})
        cortes = rnd.sample(idx, min(15, len(idx))) + rnd.sample(range(cal + 1, len(ent)), 15)
        for k in cortes:
            larga, corta = _ultima(fn, ent.iloc[:k + 1].reset_index(drop=True)), \
                _ultima(fn, ent.iloc[k + 1 - cal:k + 1].reset_index(drop=True))
            if not _parecidas(larga, corta):
                raise Invalida(f"con {cal} barras de calentamiento la barra {k} decide distinto que con toda "
                               f"la historia ({p}); subir 'calentamiento'")
    return f


# --------------------------------------------------------------------------- juicio

def _nulo(base: pd.DataFrame, ops: pd.DataFrame, desde_i: int, rng, permitidas: np.ndarray | None = None,
          fund: pd.DataFrame | None = None) -> np.ndarray:
    """Un retorno medio al azar por repetición: misma moneda y tramo, misma dirección y duración.
    `permitidas`: barras donde puede caer la entrada al azar (las del régimen de un especialista).
    `fund` (t, rate): desde el 6-nov el azar paga y cobra funding igual que `motor.simular` (liquidaciones
    con t_entrada < t ≤ t_salida). Antes no lo pagaba y el nulo de largos en ALCISTA salía ~5–11 bps más
    favorable que la estrategia real (auditoría de Gemini, verificada por Claude)."""
    o, c = base["o"].to_numpy(float), base["c"].to_numpy(float)
    d = ops["dir"].to_numpy(int)
    dur = (ops["i_salida"] - ops["i_entrada"]).to_numpy(int)
    if permitidas is None:
        e = rng.integers(desde_i, np.maximum(desde_i + 1, len(base) - 1 - dur), size=(500, len(dur)))
    else:
        cand = np.flatnonzero(permitidas[desde_i:len(base) - 1]) + desde_i
        e = rng.choice(cand, size=(500, len(dur))) if len(cand) else np.full((500, len(dur)), desde_i)
    s = np.minimum(e + dur, len(base) - 1)
    r = d * (c[s] / o[e] - 1) - COSTO                                 # 500 × n
    if fund is not None and len(fund) and "t" in base:
        t = base["t"].to_numpy(np.int64)
        ft, fr = fund["t"].to_numpy(np.int64), fund["rate"].to_numpy(float)
        orden = np.argsort(ft, kind="stable")
        ft, fr = ft[orden], fr[orden]
        acum = np.concatenate([[0.0], np.cumsum(fr)])
        hasta = lambda x: acum[np.searchsorted(ft, t[x], side="right")]   # suma de las liquidaciones ≤ t[x]
        r = r - d * (hasta(s) - hasta(e))
    return r


N_SR_FILA = 10   # una fila por moneda con menos operaciones no aporta un Sharpe con sentido (n=2 → 256)


def _sin_moneda(p) -> str:
    try:
        d = json.loads(p)
    except (TypeError, ValueError):
        return str(p)
    if isinstance(d, dict):
        d.pop("moneda", None)
    return json.dumps(d, sort_keys=True)


def _intentos(tramo: str) -> int:
    """Cuántos intentos DISTINTOS hubo en ese tramo, en TODO el registro (no solo esta familia: las
    ideas nuevas nacen de haber visto las anteriores, así que esas también cuentan).

    Un intento = estrategia × variante × deslizamiento, con sus 8 monedas juntas: el banco anota una
    fila por moneda, pero juzga el pool. Fuera quedan las corridas de estrés C6 (el mismo intento con
    más costo, no una idea nueva) y las filas `r5_*` (guardan el IC diario, no un Sharpe por operación)."""
    reg = pd.read_csv(registro.REGISTRO)
    tr = reg["tramo"].astype(str)
    n = pd.to_numeric(reg["n"], errors="coerce")
    reg = reg[tr.str.endswith(tramo) & ~tr.str.startswith("r5_")
              & ~reg["nota"].astype(str).str.contains("C6") & (n >= N_SR_FILA)]
    if reg.empty:
        return 1
    g = reg.assign(p=reg["params"].map(_sin_moneda), n=pd.to_numeric(reg["n"], errors="coerce")) \
           .groupby(["estrategia", "p", "tramo", "desliz", "nota"])["n"].sum()
    return max(1, int((g >= N_SR_REGISTRO).sum()))


def _dsr(r: dict, tramo: str) -> float:
    """Deflated Sharpe: ¿el Sharpe del pool supera al que el MEJOR de N intentos alcanzaría por suerte?

    Var[SR] es la del Sharpe por operación bajo la hipótesis nula, 1/(n−1), con el n de ESTA
    estrategia (Bailey y López de Prado, False Strategy Theorem). Hasta el 4-nov se usaba la dispersión
    de `sr` entre filas POR MONEDA del registro (n≈75–109) contra el pool de 8 monedas (n≈500–1000):
    el umbral salía en 0,46 por operación, t ≥ 12, y C3 no lo pasaba nada (DSR = 0 en las 26). Además
    esa dispersión la inflan las ideas de 1h aplastadas por costos, que no son ruido sino malas.
    Con ~170 intentos el listón queda en t ≈ 4,4: exigente, pero alcanzable."""
    if not math.isfinite(r.get("sr", float("nan"))) or r.get("n", 0) < 3:
        return float("nan")
    n = int(r["n"])
    return metricas.dsr(r["sr"], n, r["asimetria"], r["curtosis"], _intentos(tramo), 1.0 / (n - 1))


def juzgar(ruta: Path, f: dict, mod=None, monedas=MONEDAS) -> dict:
    mod = mod or cargar_modulo(ruta)
    nombre, tf, reg = f["nombre"], f["tf"], f.get("regimen")
    d1_btc = _cargar("1d", "BTCUSDT")
    rng = np.random.default_rng(17)
    pool = {tr: {k: [] for k in range(len(f["variantes"]))} for tr in ("entrenamiento", "walkforward")}
    alto = {"entrenamiento": [], "walkforward": []}
    nulos = {"entrenamiento": [], "walkforward": []}
    por_moneda = []
    for sym in monedas:
        df = _cargar(tf, sym)
        fund = datos.cargar_funding(sym)
        fund = fund[fund["t"] < int(RESERVA.timestamp() * 1000)].reset_index(drop=True)
        wf_i = int((pd.to_datetime(df["t"], unit="ms", utc=True) < WF).sum())
        ok = en_regimen(df["t"], d1_btc, reg)
        lado = lado_de(f)
        etiqueta = {"moneda": sym[:-4], **({"regimen": reg} if reg else {}),
                    **({"seccion": f["seccion"]} if f.get("seccion") else {})}
        for k, p in enumerate(f["variantes"]):
            todas = [s for s in mod.senales(df, **p) if s.i + 1 < len(df) and ok[s.i + 1]] if reg \
                else mod.senales(df, **p)
            if lado:                                        # sección COMPRAS/VENTAS: no cruzar el mercado
                todas = [s for s in todas if s.dir == lado]
            for tramo, base, desde_i, sen in (
                    ("entrenamiento", df.iloc[:wf_i].reset_index(drop=True), 0, [s for s in todas if s.i < wf_i]),
                    ("walkforward", df, wf_i, [s for s in todas if s.i >= wf_i])):
                ops = simular(base, sen, fund, desliz=DESLIZ)
                r = metricas.resumen(ops)
                desde, hasta = ("2020-01", "2023-12") if tramo == "entrenamiento" else ("2024-01", "2025-06")
                registro.registrar(nombre, {**p, **etiqueta}, f"fabrica_{tramo}", desde, hasta, DESLIZ, r, "banco")
                pool[tramo][k].append(ops)
                if k:
                    continue
                ops_a = simular(base, sen, fund, desliz=DESLIZ_ALTO)
                registro.registrar(nombre, {**p, **etiqueta}, f"fabrica_{tramo}", desde, hasta, DESLIZ_ALTO,
                                   metricas.resumen(ops_a), "banco C6")
                alto[tramo].append(ops_a)
                fila = {"moneda": sym[:-4], "tramo": tramo, "n": len(ops)}
                if len(ops) >= 5:
                    nl = _nulo(base, ops, desde_i, rng, ok[:len(base)] if reg else None, fund)
                    nulos[tramo].append((ops["neto"].to_numpy(float), nl))
                    fila.update(real=float(ops["neto"].mean()), nulo=float(nl.mean()),
                                exceso=float(ops["neto"].mean() - nl.mean()))
                por_moneda.append(fila)

    tramos = {}
    for tramo in ("entrenamiento", "walkforward"):
        ops = pd.concat([x for x in pool[tramo][0] if len(x)], ignore_index=True) if any(len(x) for x in pool[tramo][0]) \
            else pd.DataFrame()
        ops = ops.sort_values("t_entrada").reset_index(drop=True) if len(ops) else ops
        r = metricas.resumen(ops, d1_btc)
        if r["n"] < 3:
            tramos[tramo] = {"resumen": r, "criterios": {"C1_muestra": False, "sobrevive": False}}
            continue
        otras = []
        for k in range(1, len(f["variantes"])):
            x = [o for o in pool[tramo][k] if len(o)]
            otras.append(float(pd.concat(x)["neto"].mean()) if x else -1.0)
        a = [o for o in alto[tramo] if len(o)]
        e_alto = float(pd.concat(a)["neto"].mean()) if a else None
        dsr = _dsr(r, tramo)
        c = metricas.criterios(r, n_min=N_MIN[tf], dsr_valor=dsr,
                               vecinos_ok=sum(x > 0 for x in otras) >= math.ceil(len(otras) / 2),
                               expectativa_desliz_alto=e_alto, c7_obligatorio=False)
        real = np.concatenate([x for x, _ in nulos[tramo]]) if nulos[tramo] else np.empty(0)
        nl = np.concatenate([y for _, y in nulos[tramo]], axis=1) if nulos[tramo] else np.empty((500, 0))
        p = float((nl.mean(axis=1) >= real.mean()).mean()) if len(real) else 1.0
        exc = [m for m in por_moneda if m["tramo"] == tramo and "exceso" in m]
        gan = sum(m["exceso"] > 0 for m in exc)
        if reg:                                         # especialista: C4 = gana en SU régimen
            c["C4_regimen"] = (r.get("por_tramo") or {}).get(reg, {}).get("expectativa", -1.0) > 0
        c["C8_nulo"] = p < P_NULO
        c["C9_replica"] = gan >= MONEDAS_REPLICA
        c["sobrevive"] = all(v is True for k, v in c.items() if k != "sobrevive" and v != "informativo")
        # diagnóstico para la fábrica: no decide nada, explica dónde se gana y dónde se pierde
        lados = {nm: {"n": int((ops["dir"] == d).sum()), "expectativa": float(ops.loc[ops["dir"] == d, "neto"].mean())}
                 for nm, d in (("largo", 1), ("corto", -1)) if (ops["dir"] == d).any()}
        salidas = {m: {"n": int(len(g)), "expectativa": float(g["neto"].mean())} for m, g in ops.groupby("motivo")}
        x = ops["neto"]
        forma = {"ganancia_media": float(x[x > 0].mean()) if (x > 0).any() else None,
                 "perdida_media": float(x[x <= 0].mean()) if (x <= 0).any() else None,
                 "duracion_h": float((ops["i_salida"] - ops["i_entrada"] + 1).mean() * {"1h": 1, "4h": 4, "1d": 24}[tf])}
        tramos[tramo] = {"resumen": {k: r[k] for k in ("n", "expectativa", "pf", "aciertos", "sr", "max_dd",
                                                       "pf_sin_top5")} | forma,
                         "por_regimen": r.get("por_tramo"), "lados": lados, "salidas": salidas,
                         "costos_sobre_bruto": r.get("costos_sobre_bruto"), "dsr": dsr, "p_nulo": p,
                         "monedas_sobre_nulo": f"{gan}/{len(exc)}", "otras_variantes": otras,
                         "expectativa_desliz_alto": e_alto, "criterios": c,
                         # suma mensual de la variante principal: insumo del PBO del laboratorio (fabrica.pbo)
                         "mensual": {k: float(v) for k, v in ops.groupby(
                             pd.to_datetime(ops["t_entrada"], unit="ms", utc=True).dt.strftime("%Y-%m"))["neto"].sum().items()}}
    pasa = all(tramos[t]["criterios"].get("sobrevive") is True for t in tramos)
    return {"veredicto": "PASA" if pasa else "NO_PASA", "tramos": tramos, "por_moneda": por_moneda,
            "nulo": "con_funding"}                               # 6-nov: antes del cambio no había campo


# --------------------------------------------------------------------------- estado y catálogo

def evaluadas() -> dict[str, dict]:
    return {r["nombre"]: r for r in criterio.leer("banco") if r["veredicto"] in ("PASA", "NO_PASA")}


def catalogo() -> list[dict]:
    f = criterio.VIVO / "catalogo.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else []


def _agregar_catalogo(e: dict) -> None:
    cat = [x for x in catalogo() if x["nombre"] != e["nombre"]] + [e]
    f = criterio.VIVO / "catalogo.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(cat, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(f)


def observable(rec: dict) -> str | None:
    """Por qué NO entra a papel en observación; None si entra. Solo mira el ENTRENAMIENTO."""
    if rec.get("veredicto") != "NO_PASA":
        return "no es NO_PASA"
    if not rec.get("seccion"):
        return "sin sección"
    c = ((rec.get("tramos") or {}).get("entrenamiento") or {}).get("criterios") or {}
    if not c:
        return "sin criterios de entrenamiento"
    falla = [k for k, v in c.items() if k != "sobrevive" and v is not True and v != "informativo"
             and k not in OBS_PERDONA]
    if falla:
        return "en entrenamiento falla " + ", ".join(falla)
    if any(x["nombre"] == rec["nombre"] for x in catalogo()):
        return "ya está en el catálogo"
    if sum(x.get("via") == "observacion" for x in catalogo()) >= OBS_MAX:
        return f"observación llena ({OBS_MAX})"
    return None


def _observar(rec: dict) -> None:
    v = rec["variante"]
    _agregar_catalogo({"nombre": rec["nombre"], "archivo": rec.get("archivo", f"{rec['nombre']}.py"),
                       "sha256": rec["sha256"], "tf": rec["tf"], "params": v, "calentamiento": rec["calentamiento"],
                       "monedas": MONEDAS, "desde_ms": criterio._ahora_ms(), "regimen": rec.get("regimen"),
                       "seccion": rec.get("seccion"), "via": "observacion"})
    print(f"👁 {rec['nombre']}: entra a papel en OBSERVACIÓN (entrenamiento ok salvo DSR; se valida hacia adelante)")


def cupo() -> int:
    ahora = criterio._ahora_ms()
    usadas = sum(1 for r in evaluadas().values() if ahora - r["t_ms"] < VENTANA_CUPO_MS)
    return max(0, min(TOPE, TOPE_DIA - usadas))


def pendientes(carpeta: Path | None = None) -> list[dict]:
    """Valida y juzga los archivos nuevos, hasta agotar el cupo semanal. Devuelve los registros nuevos."""
    carpeta = carpeta or HIPOTESIS
    hechas = evaluadas()
    out = []
    restan = cupo()
    for ruta in sorted(carpeta.glob("F*.py")):
        nombre = ruta.stem
        if nombre in hechas:
            if hechas[nombre]["sha256"] != sha256(ruta):
                print(f"⚠️ {nombre} cambió después de juzgada: se ignora (los nombres no se re-prueban)")
            continue
        if restan <= 0:
            print(f"cupo agotado ({TOPE} por corrida, {TOPE_DIA} por 24 h); {nombre} espera a la próxima corrida")
            break
        rec = {"nombre": nombre, "archivo": ruta.name, "sha256": sha256(ruta), "t_ms": criterio._ahora_ms()}
        try:
            f = validar(ruta)
        except Invalida as e:
            rec.update(veredicto="INVALIDA", motivo=str(e))
            criterio.agregar("banco", rec)
            out.append(rec)
            print(f"✗ {nombre} inválida: {e}")
            continue
        try:
            res = juzgar(ruta, f)
        except Exception as e:                              # un error al juzgar no consume el nombre
            rec.update(veredicto="INVALIDA", motivo=f"error al juzgar: {type(e).__name__}: {e}")
            criterio.agregar("banco", rec)
            out.append(rec)
            print(f"✗ {nombre}: {rec['motivo']}")
            continue
        quien, s = parecido(ruta, hechas)
        rec.update(tf=f["tf"], mecanismo=f["mecanismo"], prediccion=f["prediccion"], refuta_si=f["refuta_si"],
                   deriva_de=f.get("deriva_de"), regimen=f.get("regimen"), seccion=f.get("seccion"), parecido={"a": quien, "valor": round(s, 3)},
                   variante=f["variantes"][0], calentamiento=f["calentamiento"], **res)
        criterio.agregar("banco", rec)
        restan -= 1                                         # solo los juicios gastan cupo, no las inválidas
        if res["veredicto"] == "PASA":
            _agregar_catalogo({"nombre": nombre, "archivo": ruta.name, "sha256": rec["sha256"], "tf": f["tf"],
                               "params": f["variantes"][0], "calentamiento": f["calentamiento"],
                               "monedas": MONEDAS, "desde_ms": rec["t_ms"], "regimen": f.get("regimen"),
                               "seccion": f.get("seccion")})
        elif observable(rec) is None:
            _observar(rec)
        out.append(rec)
        print(texto(rec))
    return out


def texto(rec: dict) -> str:
    if rec["veredicto"] == "INVALIDA":
        return f"✗ {rec['nombre']}: inválida ({rec.get('motivo', '')[:200]})"
    lin = [f"{'✅' if rec['veredicto'] == 'PASA' else '✗'} {rec['nombre']} ({rec['tf']}): {rec['veredicto']}"]
    for tr, x in rec["tramos"].items():
        r, c = x["resumen"], x["criterios"]
        if tr == "walkforward" and rec["veredicto"] != "PASA":     # WF ciego (5-nov): solo el bit, sin números
            lin.append(f"   walkforward: {'pasa' if c.get('sobrevive') is True else 'no pasa'} "
                       f"(números ocultos: walk-forward ciego)")
            continue
        fallan = [k for k, v in c.items() if v is False and k != "sobrevive"]
        if r.get("n", 0) < 3:
            lin.append(f"   {tr}: n={r.get('n', 0)}, sin muestra")
            continue
        ac = f" aciertos={r['aciertos']:.0%}" if "aciertos" in r else ""
        if r.get("ganancia_media") is not None and r.get("perdida_media") is not None:
            ac += f" (gana {r['ganancia_media']:+.2%} / pierde {r['perdida_media']:+.2%}, {r['duracion_h']:.0f} h)"
        lin.append(f"   {tr}: n={r['n']} E={r['expectativa']:+.3%} PF={r['pf']:.2f}{ac} DSR={x['dsr']:.2f} "
                   f"p_nulo={x['p_nulo']:.2f} monedas={x['monedas_sobre_nulo']} · falla {', '.join(fallan) or 'nada'}")
    return "\n".join(lin)


def main() -> int:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    cmd = a[0] if a else "estado"
    if cmd == "validar" and len(a) > 1:
        try:
            f = validar(Path(a[1]).resolve())
            print(f"✓ válida: {f['nombre']} ({f['tf']}, {len(f['variantes'])} variantes)")
            return 0
        except Invalida as e:
            print(f"✗ inválida: {e}")
            return 1
    if cmd == "pendientes":
        pendientes()
        return 0
    if cmd == "observar":                               # aplica la puerta a las ya juzgadas, en orden de juicio
        for r in sorted(evaluadas().values(), key=lambda r: r["t_ms"]):
            if observable(r) is None:
                _observar(r)
        print(f"en observación: {[c['nombre'] for c in catalogo() if c.get('via') == 'observacion']}")
        return 0
    ev = criterio.leer("banco")
    print(f"Cupo ahora: {cupo()}/{TOPE} · catálogo: {[c['nombre'] for c in catalogo()]}")
    for r in ev[-10:]:
        print(texto(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
