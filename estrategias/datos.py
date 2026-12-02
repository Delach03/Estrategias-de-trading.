"""Colector de datos de Binance USDT-M para el backtest (spec §6.1).

Mismo contrato que el ciclo (`rules/BTC_ANALISIS.md`): BTCUSDT perpetuo de Binance, nada de spot
ni de otro exchange. Solo REST público, sin credenciales.

    python -X utf8 -m estrategias.datos actualizar              # todas las temporalidades + funding
    python -X utf8 -m estrategias.datos actualizar --tf 1h 4h
    python -X utf8 -m estrategias.datos verificar               # huecos y rangos por archivo
    python -X utf8 -m estrategias.datos derivados               # interés abierto y % de largos, 8 monedas

Los archivos van a `estrategias/data/` (decisión del operador, 2-nov: en Drive, junto al sistema).
Una actualización retoma desde la última barra guardada; no vuelve a bajar lo que ya está.

**Derivados** (3-nov): el archivo diario público de Binance (`data.binance.vision`, carpeta `metrics`)
trae cada 5 minutos el interés abierto y las proporciones largos/cortos; BTC desde 2020-09-01, las
otras 7 monedas desde 2021-12-01. Medido contra la API en vivo (`/futures/data/*`, solo 30 días):
- la fila con `create_time` T es la que la API publica con timestamp **T + 5 min** (100% de
  coincidencia en 4 monedas y 4 días). Tomar `create_time` como hora en que se sabía el dato es
  lookahead de 5 minutos; acá se le suma el desfase y se guarda en hora de la API.
- la API publica la FRACCIÓN de largos con 4 decimales y el archivo el cociente con 8:
  `round(r / (1 + r), 4)` del archivo == `longAccount` de la API en el 100% de las filas. Por eso
  las columnas son fracciones (0–1): así el libro en papel ve exactamente lo que vio el backtest.
- la API publica cada dato unos 2 minutos después de su timestamp. Cada barra recibe lo último que
  se sabía 10 minutos antes de su cierre (`DESFASE_MS`), igual en backtest y en vivo.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

FAPI = "https://fapi.binance.com"
SIMBOLO = "BTCUSDT"
DATA = Path(__file__).resolve().parent / "data"
DESDE = "2020-01-01"
TFS = ("15m", "1h", "4h", "1d")
MS = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
COLS = ["t", "o", "h", "l", "c", "vol", "tbuy"]

PUBLICO = "https://data.binance.vision/data/futures/um/daily/metrics"
LISTADO = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
MONEDAS_DERIV = ("BTCUSDT", "ETHUSDT", "XRPUSDT", "LTCUSDT", "BCHUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT")
PASO_MS = 300_000                     # una fila cada 5 minutos
DESFASE_MS = 600_000                  # cada barra ve lo publicado hasta 10 min antes de su cierre
MINUTO_CORTE_MS = 3_000_000           # todas las barras cierran en hora exacta: el corte cae en HH:50
TOLERANCIA_MS = 3 * 3_600_000         # dato más viejo que esto = NaN (hueco del archivo)
TOLERANCIA_FUNDING_MS = 12 * 3_600_000
COLS_DERIV = ["oi", "largos_top_cuentas", "largos_top_posicion", "largos_cuentas"]
# columna de la API → (endpoint, campo); la fracción de largos de la API ya viene a 4 decimales
API_DERIV = {"oi": ("openInterestHist", "sumOpenInterest"),
             "largos_top_cuentas": ("topLongShortAccountRatio", "longAccount"),
             "largos_top_posicion": ("topLongShortPositionRatio", "longAccount"),
             "largos_cuentas": ("globalLongShortAccountRatio", "longAccount")}


def _get(url: str, intentos: int = 5):
    for i in range(intentos):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except Exception:
            if i == intentos - 1:
                raise
            time.sleep(2.0 * (i + 1))


def _ms(fecha: str) -> int:
    return int(datetime.fromisoformat(fecha).replace(tzinfo=timezone.utc).timestamp() * 1000)


def _ruta(nombre: str, simbolo: str = SIMBOLO) -> Path:
    return DATA / f"{simbolo}_{nombre}.csv.gz"


def _leer(nombre: str, simbolo: str = SIMBOLO) -> pd.DataFrame | None:
    f = _ruta(nombre, simbolo)
    return pd.read_csv(f) if f.is_file() else None


def _escribir(nombre: str, df: pd.DataFrame, simbolo: str = SIMBOLO) -> None:
    """Escribe a un temporal y renombra: un corte a mitad no deja un .gz truncado en Drive."""
    DATA.mkdir(parents=True, exist_ok=True)
    f = _ruta(nombre, simbolo)
    tmp = f.with_suffix(".tmp")
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(df.to_csv(index=False).encode("utf-8"))
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, f)


def actualizar_klines(tf: str, desde: str = DESDE, simbolo: str = SIMBOLO) -> pd.DataFrame:
    """Pagina hacia adelante desde la última barra guardada. Solo barras CERRADAS.

    La vela en formación se descarta: meterla en un indicador lo sesga en el borde de la muestra,
    y en un backtest es directamente información que en vivo todavía no existía.
    """
    viejo = _leer(tf, simbolo)
    inicio = int(viejo["t"].iloc[-1]) + MS[tf] if viejo is not None and len(viejo) else _ms(desde)
    ahora = int(time.time() * 1000)
    filas = []
    while inicio < ahora:
        lote = _get(f"{FAPI}/fapi/v1/klines?symbol={simbolo}&interval={tf}"
                    f"&startTime={inicio}&limit=1500")
        if not lote:
            break
        filas += [[k[0], float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]),
                   float(k[9])] for k in lote if k[6] < ahora]
        inicio = lote[-1][0] + MS[tf]
        if len(lote) < 1500:
            break
        time.sleep(0.3)
    nuevo = pd.DataFrame(filas, columns=COLS)
    df = nuevo if viejo is None else pd.concat([viejo, nuevo], ignore_index=True)
    df = df.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    _escribir(tf, df, simbolo)
    return df


def actualizar_funding(desde: str = DESDE, simbolo: str = SIMBOLO) -> pd.DataFrame:
    viejo = _leer("funding", simbolo)
    inicio = int(viejo["t"].iloc[-1]) + 1 if viejo is not None and len(viejo) else _ms(desde)
    filas = []
    while True:
        lote = _get(f"{FAPI}/fapi/v1/fundingRate?symbol={simbolo}&startTime={inicio}&limit=1000")
        if not lote:
            break
        filas += [[int(x["fundingTime"]), float(x["fundingRate"])] for x in lote]
        inicio = int(lote[-1]["fundingTime"]) + 1
        if len(lote) < 1000:
            break
        time.sleep(0.3)
    nuevo = pd.DataFrame(filas, columns=["t", "rate"])
    df = nuevo if viejo is None else pd.concat([viejo, nuevo], ignore_index=True)
    df = df.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    _escribir("funding", df, simbolo)
    return df


def cargar(tf: str, simbolo: str = SIMBOLO) -> pd.DataFrame:
    """Klines con índice de tiempo UTC (apertura de la barra). Falla si no se bajaron."""
    df = _leer(tf, simbolo)
    if df is None:
        raise FileNotFoundError(f"falta {_ruta(tf, simbolo)}: correr `python -m estrategias.datos actualizar`")
    df.index = pd.to_datetime(df["t"], unit="ms", utc=True)
    return df


def cargar_funding(simbolo: str = SIMBOLO) -> pd.DataFrame:
    df = _leer("funding", simbolo)
    if df is None:
        raise FileNotFoundError(f"falta {_ruta('funding', simbolo)}")
    return df


# --------------------------------------------------------------------------- derivados

def _fraccion(r: pd.Series) -> pd.Series:
    return np.round(r / (1 + r), 4)


def _adelgazar(met: pd.DataFrame) -> pd.DataFrame:
    """Deja la última fila de cada ventana (HH-1:50, HH:50]. Para cortes en HH:50, un `merge_asof`
    sobre esto da lo mismo que sobre las 288 filas del día, con 1/12 del tamaño."""
    met = met.sort_values("t").drop_duplicates("t", keep="last")
    ventana = -((MINUTO_CORTE_MS - met["t"]) // 3_600_000)
    return met.groupby(ventana.to_numpy(), sort=True).tail(1).reset_index(drop=True)


def _normalizar_metrics(x: pd.DataFrame) -> pd.DataFrame:
    """Fila del archivo diario → la misma fila que publica la API en vivo (ver docstring)."""
    ct = x["create_time"]
    if pd.api.types.is_numeric_dtype(ct):
        ms = ct.astype("int64")
    else:
        ms = (pd.to_datetime(ct, utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)
    num = lambda c: pd.to_numeric(x[c], errors="coerce")
    return pd.DataFrame({"t": ms.astype("int64") + PASO_MS, "oi": num("sum_open_interest"),
                         "largos_top_cuentas": _fraccion(num("count_toptrader_long_short_ratio")),
                         "largos_top_posicion": _fraccion(num("sum_toptrader_long_short_ratio")),
                         "largos_cuentas": _fraccion(num("count_long_short_ratio"))})


def _dias_publicados(simbolo: str) -> list[str]:
    dias, marca = [], ""
    while True:
        u = (f"{LISTADO}?prefix=data/futures/um/daily/metrics/{simbolo}/"
             f"&marker={urllib.parse.quote(marca, safe='')}")
        for i in range(5):
            try:
                with urllib.request.urlopen(u, timeout=60) as r:
                    xml = r.read().decode()
                break
            except Exception:
                if i == 4:
                    raise
                time.sleep(2.0 * (i + 1))
        claves = re.findall(r"<Key>([^<]+)</Key>", xml)
        dias += [m.group(1) for k in claves if (m := re.search(r"(\d{4}-\d{2}-\d{2})\.zip$", k))]
        if "<IsTruncated>true</IsTruncated>" not in xml or not claves:
            return sorted(set(dias))
        marca = claves[-1]


def _metrics_dia(simbolo: str, dia: str) -> pd.DataFrame:
    url = f"{PUBLICO}/{simbolo}/{simbolo}-metrics-{dia}.zip"
    for i in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            return _normalizar_metrics(pd.read_csv(z.open(z.namelist()[0])))
        except Exception:
            if i == 4:
                raise
            time.sleep(2.0 * (i + 1))


def actualizar_derivados(simbolo: str, hilos: int = 8) -> pd.DataFrame:
    """Baja los días del archivo público posteriores al último guardado. Si un día falla, guarda
    solo hasta el anterior: la próxima corrida lo reintenta en vez de dejar un hueco para siempre."""
    viejo = _leer("deriv", simbolo)
    hecho = (pd.to_datetime(int(viejo["t"].max()) - PASO_MS, unit="ms", utc=True).strftime("%Y-%m-%d")
             if viejo is not None and len(viejo) else "")
    dias = [d for d in _dias_publicados(simbolo) if d > hecho]

    def bajar(d):
        try:
            return d, _metrics_dia(simbolo, d)
        except Exception as e:
            return d, e

    with ThreadPoolExecutor(hilos) as ex:
        res = sorted(ex.map(bajar, dias), key=lambda x: x[0])
    partes = []
    for d, r in res:
        if isinstance(r, Exception):
            print(f"  {simbolo} {d}: falló ({type(r).__name__}: {r}); se reintenta la próxima vez", flush=True)
            break
        partes.append(r)
    if not partes:
        return viejo if viejo is not None else pd.DataFrame(columns=["t", *COLS_DERIV])
    df = _adelgazar(pd.concat(([viejo] if viejo is not None else []) + partes, ignore_index=True))
    _escribir("deriv", df, simbolo)
    return df


def cargar_derivados(simbolo: str = SIMBOLO) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(interés abierto y % de largos, funding) guardados. Falla si no se bajaron."""
    met = _leer("deriv", simbolo)
    if met is None:
        raise FileNotFoundError(f"falta {_ruta('deriv', simbolo)}: correr `python -m estrategias.datos derivados`")
    return met, cargar_funding(simbolo)


def _api_metrics(simbolo: str, desde_ms: int, hasta_ms: int) -> pd.DataFrame:
    """Las mismas columnas desde la API en vivo, que solo guarda los últimos 30 días."""
    desde_ms = max(desde_ms, hasta_ms - 29 * MS["1d"])
    cols = {}
    for col, (ep, campo) in API_DERIV.items():
        filas, ini = {}, desde_ms
        while ini <= hasta_ms:
            fin = min(hasta_ms, ini + 499 * PASO_MS)
            for x in _get(f"{FAPI}/futures/data/{ep}?symbol={simbolo}&period=5m&limit=500"
                          f"&startTime={ini}&endTime={fin}"):
                filas[int(x["timestamp"])] = float(x[campo])
            ini = fin + 1
            time.sleep(0.2)
        cols[col] = pd.Series(filas, dtype=float)
    df = pd.DataFrame(cols).rename_axis("t").reset_index()
    return df.astype({"t": "int64"}) if len(df) else pd.DataFrame(columns=["t", *COLS_DERIV])


def derivados_vivos(simbolo: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Para el libro en papel: archivo guardado + la cola desde donde termina, por la API."""
    ahora = int(time.time() * 1000)
    viejo = _leer("deriv", simbolo)
    desde = int(viejo["t"].max()) + 1 if viejo is not None and len(viejo) else ahora - 29 * MS["1d"]
    met = _adelgazar(pd.concat([x for x in (viejo, _api_metrics(simbolo, desde, ahora)) if x is not None and len(x)],
                               ignore_index=True))
    fund = pd.DataFrame([[int(x["fundingTime"]), float(x["fundingRate"])]
                         for x in _get(f"{FAPI}/fapi/v1/fundingRate?symbol={simbolo}&limit=1000")],
                        columns=["t", "rate"])
    return met, fund


def agregar_derivados(df: pd.DataFrame, tf: str, met: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    """Agrega a cada barra lo que se sabía `DESFASE_MS` antes de su cierre: `oi` (interés abierto en
    monedas), `largos_top_cuentas`, `largos_top_posicion`, `largos_cuentas` (fracción 0–1 de largos)
    y `funding` (última tasa liquidada). Sin dato a menos de `TOLERANCIA_MS`: NaN."""
    out = df.copy()
    corte = out["t"].to_numpy(np.int64) + MS[tf] - DESFASE_MS
    izq = pd.DataFrame({"corte": corte, "_i": np.arange(len(out))}).sort_values("corte")
    m = met[["t", *COLS_DERIV]].astype({"t": "int64"}).sort_values("t")
    r = pd.merge_asof(izq, m, left_on="corte", right_on="t", direction="backward",
                      tolerance=TOLERANCIA_MS).sort_values("_i")
    f = fund[["t", "rate"]].astype({"t": "int64"}).sort_values("t")
    rf = pd.merge_asof(izq, f, left_on="corte", right_on="t", direction="backward",
                       tolerance=TOLERANCIA_FUNDING_MS).sort_values("_i")
    for c in COLS_DERIV:
        out[c] = r[c].to_numpy(float)
    out["funding"] = rf["rate"].to_numpy(float)
    return out


COLS_BTC = ["btc_o", "btc_h", "btc_l", "btc_c", "btc_vol", "btc_tbuy", "btc_funding"]


def agregar_btc(df: pd.DataFrame, btc: pd.DataFrame) -> pd.DataFrame:
    """Pega a cada barra la MISMA barra (mismo `t`) del futuro perpetuo BTCUSDT USDT-M de Binance (6-nov,
    pedido del operador: BTC siempre del perpetuo, nunca spot ni índices): `btc_o`, `btc_h`, `btc_l`,
    `btc_c`, `btc_vol`, `btc_tbuy` y `btc_funding`. Une por `t` exacto, así que no adelanta nada: la barra
    de BTC cierra a la vez que la de la moneda. Sin barra de BTC en ese `t`: NaN. `btc` es el df de
    BTCUSDT ya con `agregar_derivados` (para BTCUSDT se pasa el mismo df)."""
    b = btc.reindex(columns=["t", "o", "h", "l", "c", "vol", "tbuy", "funding"]).astype({"t": "int64"})
    b = b.drop_duplicates("t", keep="last").rename(columns={k: f"btc_{k}" for k in
                                                            ("o", "h", "l", "c", "vol", "tbuy", "funding")})
    out = df.drop(columns=[c for c in COLS_BTC if c in df.columns])
    out = out.astype({"t": "int64"}).merge(b, on="t", how="left", validate="many_to_one")
    out.index = df.index
    return out


MACRO_CSV = DATA / "calendario_macro.csv"
COLS_MACRO = ["macro_hasta_h", "macro_desde_h", "macro_prox", "macro_ult"]
CODIGO_MACRO = {"FOMC": 1, "IPC": 2, "EMPLEO": 3}
_MACRO: list = []


def cargar_macro() -> pd.DataFrame | None:
    """Calendario de eventos macro programados de EE.UU. (17-nov, idea B2 del operador): comunicado del FOMC
    (14:00 de Nueva York), IPC y empleo (08:30), de dic-2019 a 2027. Fuentes oficiales y cómo se armó en
    `data/calendario_macro.md`. Sin el archivo: None (las columnas quedan en NaN)."""
    if not _MACRO:
        if not MACRO_CSV.is_file():
            return None
        ev = pd.read_csv(MACRO_CSV, usecols=["t_utc_ms", "evento", "aviso"])
        ev = ev.rename(columns={"t_utc_ms": "t"}).astype({"t": "int64"}).sort_values("t").reset_index(drop=True)
        ev["cod"] = ev["evento"].map(CODIGO_MACRO).astype(float)
        _MACRO.append(ev)
    return _MACRO[0]


def agregar_macro(df: pd.DataFrame, tf: str, ev: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pega a cada barra, medido desde su CIERRE (`t` + una barra): `macro_hasta_h`, horas hasta el próximo
    evento programado; `macro_desde_h`, horas desde el último ya ocurrido; `macro_prox` y `macro_ult`, su tipo
    (1 FOMC, 2 IPC, 3 EMPLEO). Las fechas se publican con meses de anticipación, así que «hasta» no adelanta
    nada; los no programados (FOMC de marzo de 2020) solo cuentan en «desde». Un evento justo al cierre todavía
    es «hasta» (0 h): su reacción cae en la barra siguiente. Fuera del calendario o sin archivo: NaN."""
    ev = cargar_macro() if ev is None else ev
    out = df.drop(columns=[c for c in COLS_MACRO if c in df.columns]).copy()
    if ev is None or ev.empty:
        for c in COLS_MACRO:
            out[c] = np.nan
        return out
    cierre = df["t"].astype("int64").to_numpy() + MS[tf]
    t_all, c_all = ev["t"].to_numpy(), ev["cod"].to_numpy()
    i = np.searchsorted(t_all, cierre, side="left") - 1          # el último con t < cierre
    ok, ii = i >= 0, np.maximum(i, 0)
    out["macro_desde_h"] = np.where(ok, (cierre - t_all[ii]) / 3_600_000, np.nan)
    out["macro_ult"] = np.where(ok, c_all[ii], np.nan)
    pr = ev[ev["aviso"] != "no_programado"]
    t_p, c_p = pr["t"].to_numpy(), pr["cod"].to_numpy()
    j = np.searchsorted(t_p, cierre, side="left")                # el primero con t >= cierre
    ok, jj = j < len(t_p), np.minimum(j, len(t_p) - 1)
    out["macro_hasta_h"] = np.where(ok, (t_p[jj] - cierre) / 3_600_000, np.nan)
    out["macro_prox"] = np.where(ok, c_p[jj], np.nan)
    return out


def huecos(df: pd.DataFrame, tf: str) -> list[tuple[str, int]]:
    """Saltos de tiempo mayores a una barra. No se rellenan: un hueco es un dato, no un error."""
    d = df["t"].diff().iloc[1:]
    out = []
    for i in d[d > MS[tf]].index:
        falta = int(d.loc[i] // MS[tf]) - 1
        out.append((pd.to_datetime(df["t"].iloc[i - 1], unit="ms", utc=True).isoformat(), falta))
    return out


def verificar() -> int:
    malo = 0
    for tf in TFS:
        df = _leer(tf)
        if df is None:
            print(f"{tf:>4}: FALTA")
            malo = 1
            continue
        h = huecos(df, tf)
        ini = pd.to_datetime(df["t"].iloc[0], unit="ms", utc=True)
        fin = pd.to_datetime(df["t"].iloc[-1], unit="ms", utc=True)
        inval = int(((df["h"] < df[["o", "c"]].max(axis=1)) | (df["l"] > df[["o", "c"]].min(axis=1))).sum())
        print(f"{tf:>4}: {len(df):>7} barras  {ini:%Y-%m-%d %H:%M} → {fin:%Y-%m-%d %H:%M} UTC  "
              f"huecos={len(h)} (barras faltantes={sum(x[1] for x in h)})  OHLC incoherentes={inval}")
        for t, n in h[:5]:
            print(f"        hueco tras {t}: {n} barras")
        malo |= inval > 0
    f = _leer("funding")
    print(f"fund: {0 if f is None else len(f)} registros" if f is not None else "fund: FALTA")
    if _leer("15m") is not None:
        malo |= consistencia()
    return malo


def consistencia() -> int:
    """El M15 reagrupado tiene que dar las mismas velas que el H1/H4/D1 bajado por separado.

    Atrapa errores de paginación (barras repetidas o salteadas) y velas a medio cerrar, que de otro
    modo solo aparecen como un backtest raro semanas después.
    """
    base = cargar("15m")
    malo = 0
    for tf, regla in (("1h", "1h"), ("4h", "4h"), ("1d", "1D")):
        if _leer(tf) is None:
            continue
        ref = cargar(tf)
        g = base.resample(regla)
        agg = pd.DataFrame({"o": g["o"].first(), "h": g["h"].max(), "l": g["l"].min(),
                            "c": g["c"].last(), "n": g["o"].count()})
        agg = agg[agg["n"] == MS[tf] // MS["15m"]]          # solo grupos completos
        comun = agg.index.intersection(ref.index)
        dif = (agg.loc[comun, ["o", "h", "l", "c"]] - ref.loc[comun, ["o", "h", "l", "c"]]).abs()
        rel = (dif.max(axis=1) / ref.loc[comun, "c"])
        malas = int((rel > 1e-6).sum())
        print(f"  consistencia 15m→{tf}: {len(comun)} velas comparadas, {malas} distintas")
        # Binance mismo publica mechas distintas según el endpoint en unas pocas velas (medido 2-nov:
        # 5 de 75.000, a pocos dólares). Eso es del exchange; un error de paginación da cientos.
        malo |= malas > max(10, len(comun) // 1000)
    return malo


def main() -> int:
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("accion", choices=("actualizar", "verificar", "derivados"))
    ap.add_argument("--tf", nargs="+", default=list(TFS), choices=TFS)
    ap.add_argument("--desde", default=DESDE)
    ap.add_argument("--simbolos", nargs="+", default=list(MONEDAS_DERIV))
    a = ap.parse_args()
    if a.accion == "verificar":
        return verificar()
    if a.accion == "derivados":
        for s in a.simbolos:
            t0 = time.time()
            df = actualizar_derivados(s)
            if not len(df):
                print(f"{s}: sin datos", flush=True)
                continue
            d = df["t"].diff()
            print(f"{s}: {len(df)} horas  {pd.to_datetime(df['t'].iat[0], unit='ms', utc=True):%Y-%m-%d} → "
                  f"{pd.to_datetime(df['t'].iat[-1], unit='ms', utc=True):%Y-%m-%d %H:%M} UTC  "
                  f"huecos > 3 h: {int((d > TOLERANCIA_MS).sum())}  ({time.time() - t0:.0f} s)", flush=True)
        return 0
    for tf in a.tf:
        t0 = time.time()
        df = actualizar_klines(tf, a.desde)
        print(f"{tf}: {len(df)} barras ({time.time() - t0:.0f} s)", flush=True)
    print(f"funding: {len(actualizar_funding(a.desde))} registros", flush=True)
    return verificar()


if __name__ == "__main__":
    sys.exit(main())
