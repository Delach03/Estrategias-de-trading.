# --- texto a agregar en estrategias/datos.py (después de agregar_btc) ---
BLOQUE_DATOS = '''

MACRO_CSV = DATA / "calendario_macro.csv"
COLS_MACRO = ["macro_hasta_h", "macro_desde_h", "macro_prox", "macro_ult"]
CODIGO_MACRO = {"FOMC": 1, "IPC": 2, "EMPLEO": 3}
_MACRO: list = []


def cargar_macro() -> pd.DataFrame:
    """Calendario de eventos macro programados de EE.UU. (17-nov, idea B2 del operador): comunicado del FOMC
    (14:00 Nueva York), IPC y empleo (08:30). Fuentes oficiales y armado en `data/calendario_macro.md`."""
    if not _MACRO:
        ev = pd.read_csv(MACRO_CSV, usecols=["t_utc_ms", "evento", "aviso"])
        ev = ev.rename(columns={"t_utc_ms": "t"}).astype({"t": "int64"}).sort_values("t").reset_index(drop=True)
        ev["cod"] = ev["evento"].map(CODIGO_MACRO).astype(float)
        _MACRO.append(ev)
    return _MACRO[0]


def agregar_macro(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Pega a cada barra, medido desde su CIERRE (`t` + la barra): `macro_hasta_h`, horas hasta el próximo
    evento programado; `macro_desde_h`, horas desde el último ya ocurrido; `macro_prox` y `macro_ult`, su tipo
    (1 FOMC, 2 IPC, 3 EMPLEO). Las fechas se publican con meses de anticipación, así que «hasta» no adelanta
    nada; los eventos no programados (marzo de 2020) solo cuentan en «desde». Un evento justo al cierre todavía
    es «hasta» (0 h): su reacción cae en la barra siguiente. Fuera del calendario: NaN."""
    ev = cargar_macro()
    cierre = df["t"].astype("int64").to_numpy() + MS[tf]
    out = df.drop(columns=[c for c in COLS_MACRO if c in df.columns]).copy()
    t_all, c_all = ev["t"].to_numpy(), ev["cod"].to_numpy()
    i = np.searchsorted(t_all, cierre, side="left") - 1          # último con t < cierre
    ok = i >= 0
    out["macro_desde_h"] = np.where(ok, (cierre - t_all[np.maximum(i, 0)]) / 3_600_000, np.nan)
    out["macro_ult"] = np.where(ok, c_all[np.maximum(i, 0)], np.nan)
    pr = ev[ev["aviso"] != "no_programado"]
    t_p, c_p = pr["t"].to_numpy(), pr["cod"].to_numpy()
    j = np.searchsorted(t_p, cierre, side="left")                # primero con t >= cierre
    ok = j < len(t_p)
    jj = np.minimum(j, len(t_p) - 1)
    out["macro_hasta_h"] = np.where(ok, (t_p[jj] - cierre) / 3_600_000, np.nan)
    out["macro_prox"] = np.where(ok, c_p[jj], np.nan)
    return out
'''
