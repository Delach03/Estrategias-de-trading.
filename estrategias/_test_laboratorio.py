"""Laboratorio: libro en papel (abrir, gestionar, cerrar, una a la vez) y árbitro (reglas, integridad, nulo).

Sin red: la fuente de datos y el reloj se reemplazan, y todo escribe en una carpeta temporal.
"""
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from estrategias import arbitro, criterio, datos, papel

H = 3_600_000
T0 = 1_700_000_000_000 - 1_700_000_000_000 % H


class Mercado:
    """H1 sintético; `visible` es la última barra cerrada que "ya existe"."""

    def __init__(self, filas):
        self.df = pd.DataFrame(filas, columns=["o", "h", "l", "c"])
        self.df["t"] = T0 + self.df.index * H
        self.df["vol"], self.df["tbuy"] = 1.0, 0.5
        self.visible = len(self.df) - 1

    def fuente(self, sym, tf, limite, desde_ms=None):
        v = self.df.iloc[:self.visible + 1]
        if tf == "1d":
            return v.tail(2).reset_index(drop=True)
        if desde_ms is not None:
            return v[v["t"] >= desde_ms].head(limite).reset_index(drop=True)
        return v.tail(limite).reset_index(drop=True)


def _preparar():
    criterio.VIVO = Path(tempfile.mkdtemp())
    criterio._ahora_ms = lambda: T0 + 400 * H
    papel.DERIVADOS = lambda sym: (pd.DataFrame(columns=["t", *datos.COLS_DERIV]), pd.DataFrame(columns=["t", "rate"]))
    arbitro.firmar("test")


def _fake_detectar(h1, d1):
    t = int(h1["t"].iat[-1])
    if t not in (T0 + 299 * H, T0 + 305 * H):
        return []
    return [{"setup": "FAKE", "dir": 1, "sl": 95.0, "tp1": 105.0, "tp2": 110.0, "entrada_ref": 100.0, "t_barra": t}]


def _mercado_largo():
    filas = [(100, 100, 100, 100)] * 300
    filas += [(100, 101, 99.5, 100.5), (100.5, 106, 100, 105.5), (105.5, 111, 105, 110.5)]
    filas += [(110.5, 110.6, 110.4, 110.5)] * 10
    return Mercado(filas)


def test_papel_abre_gestiona_y_cierra():
    _preparar()
    papel.ESTRATEGIAS = {"FAKE": {"detectar": _fake_detectar, "monedas": ["XUSDT"], "prueba_tuberia": True}}
    m = _mercado_largo()
    m.visible = 299
    r = papel.ciclo(m.fuente)
    assert [p["id"] for p in r["aperturas"]] == ["P1"] and not r["cierres"]
    r = papel.ciclo(m.fuente)
    assert r["aperturas"] == [] and r["cierres"] == []                  # misma barra: no duplica ni la anula
    assert len(papel.abiertas()) == 1                                    # sin barra de entrada sigue abierta
    m.visible = 301                                                      # mitad A en TP1, B sigue
    assert papel.gestionar(m.fuente) == [] and len(papel.abiertas()) == 1
    m.visible = 302                                                      # B en TP2: se cierra
    c = papel.gestionar(m.fuente)
    assert len(c) == 1 and c[0]["estado"] == "ok", c
    assert c[0]["motivo_a"] == "TP" and c[0]["motivo_b"] == "TP"
    assert c[0]["dur_a"] == 1 and c[0]["dur_b"] == 2
    assert 1.3 < c[0]["r"] < 1.5, c[0]["r"]                             # (5% + 10%)/2 / 5% − costos
    assert papel.abiertas() == []


def test_una_a_la_vez():
    _preparar()
    papel.ESTRATEGIAS = {"FAKE": {"detectar": _fake_detectar, "monedas": ["XUSDT"], "prueba_tuberia": True}}
    filas = [(100, 100, 100, 100)] * 320                                # nunca toca SL ni TP
    m = Mercado(filas)
    m.visible = 299
    papel.ciclo(m.fuente)
    m.visible = 305                                                      # dispara otra vez, pero hay una abierta
    assert papel.ciclo(m.fuente)["aperturas"] == []


def test_integridad_detiene_aperturas():
    _preparar()
    papel.ESTRATEGIAS = {"FAKE": {"detectar": _fake_detectar, "monedas": ["XUSDT"], "prueba_tuberia": True}}
    assert arbitro.integridad_ok()
    original = arbitro._hashes
    arbitro._hashes = lambda: {**original(), "metricas.py": "otro"}
    try:
        assert arbitro.integridad() == ["metricas.py"]
        m = _mercado_largo()
        m.visible = 299
        r = papel.ciclo(m.fuente)
        assert r["detenido"] and r["aperturas"] == []
        assert "Integridad rota" in arbitro.informe({})
    finally:
        arbitro._hashes = original
    criterio.VIVO = Path(tempfile.mkdtemp())                             # sin firma: todo cuenta como roto
    assert not arbitro.integridad_ok()


def test_reglas_del_arbitro():
    rev = lambda p, r=0.2: {"30": {"p": p, "r_medio": r}}
    base = {"n": 35, "semanas": 9, "r_medio": 0.2, "p": 0.01, "peor_mes": -2.0, "caida": -3.0,
            "revisiones": rev(0.01), "z_contra": None}
    assert arbitro.decidir({}, base, False)[0] == "LISTA_PARA_RESERVA"
    assert arbitro.decidir({}, base, True)[0] == "CUARENTENA"           # prueba de tubería
    assert arbitro.decidir({}, {**base, "n": 20, "revisiones": {}}, False)[0] == "CUARENTENA"
    assert arbitro.decidir({}, {**base, "semanas": 5}, False)[0] == "CUARENTENA"
    assert arbitro.decidir({}, {**base, "revisiones": rev(0.2)}, False)[0] == "CUARENTENA"
    assert arbitro.decidir({}, {**base, "revisiones": rev(0.03)}, False)[0] == "CUARENTENA"   # 0,05 ya no alcanza
    assert arbitro.decidir({}, {**base, "revisiones": rev(0.01, -0.1)}, False)[0] == "CUARENTENA"
    assert arbitro.decidir({}, {**base, "peor_mes": -7.0}, False)[0] == "CUARENTENA"
    # 10-nov: a las 60 operaciones ya no muere; sigue hasta la revisión de 200
    assert arbitro.decidir({}, {**base, "n": 70, "semanas": 17, "revisiones": rev(0.3)}, False)[0] == "CUARENTENA"
    assert arbitro.decidir({}, {**base, "n": 200, "semanas": 30, "revisiones": rev(0.3)}, False)[0] == "MUERTA"
    # cruzó en la revisión de 30 pero todavía no cumple las 8 semanas: espera, no muere ni a las 200
    assert arbitro.decidir({}, {**base, "n": 200, "semanas": 5}, False)[0] == "CUARENTENA"
    # el papel contradice al entrenamiento: muere sin esperar (salvo la prueba de tubería)
    assert arbitro.decidir({}, {**base, "revisiones": rev(0.3), "z_contra": -2.5}, False)[0] == "MUERTA"
    assert arbitro.decidir({}, {**base, "revisiones": rev(0.3), "z_contra": -2.5}, True)[0] == "CUARENTENA"
    assert arbitro.decidir({}, {**base, "revisiones": rev(0.3), "z_contra": -2.0}, False)[0] == "CUARENTENA"
    al = {"estado": "ALERTA", "degradaciones": 0}
    assert arbitro.decidir(al, {**base, "caida": -9.0}, False)[0] == "CUARENTENA"
    assert arbitro.decidir({**al, "degradaciones": 1}, {**base, "caida": -9.0}, False)[0] == "MUERTA"
    assert arbitro.decidir(al, base, False)[0] == "ALERTA"


def test_metricas_caida_y_peor_mes():
    _preparar()
    dia = 24 * H
    for k, r in enumerate([2.0, -1.0, -4.0, 1.0, 3.0]):
        criterio.agregar("papel_cierres", {"id": f"P{k}", "estrategia": "E", "simbolo": "XUSDT", "estado": "ok",
                                           "dir": 1, "t_entrada": T0 + k * 40 * dia, "t_cierre": T0 + k * 40 * dia,
                                           "dur_a": 1, "dur_b": 2, "neto": r / 100, "r": r})
    m = arbitro.metricas("E", T0, con_nulo=False)
    assert m["n"] == 5 and abs(m["r_total"] - 1.0) < 1e-12
    assert abs(m["caida"] - (-5.0)) < 1e-12                             # de +2 a −3
    assert m["peor_mes"] == -4.0


def _caminata(n=3000, semilla=1):
    rnd = random.Random(semilla)
    p, filas = 100.0, []
    for _ in range(n):
        q = p * (1 + rnd.gauss(0, 0.01))
        filas.append((p, max(p, q) * 1.001, min(p, q) * 0.999, q))
        p = q
    return Mercado(filas)


def test_nulo_distingue_suerte_de_ventaja():
    _preparar()
    m = _caminata()
    o, c = m.df["o"].tolist(), m.df["c"].tolist()
    rnd = random.Random(9)

    def cierre(e, d):
        neto = d * 0.5 * ((c[e + 3] / o[e] - 1) + (c[e + 6] / o[e] - 1)) - arbitro.COSTO
        return {"simbolo": "XUSDT", "dir": d, "dur_a": 3, "dur_b": 6, "neto": neto}

    azar = [cierre(rnd.randrange(0, 2900), rnd.choice((1, -1))) for _ in range(40)]
    sabe = [cierre(e, 1 if c[e + 6] > o[e] else -1) for e in rnd.sample(range(2900), 40)]  # ve el futuro
    p_azar = arbitro.nulo(azar, T0, m.fuente, repeticiones=300)
    p_sabe = arbitro.nulo(sabe, T0, m.fuente, repeticiones=300)
    assert p_sabe < 0.01, p_sabe
    assert p_azar > 0.05, p_azar


HIP_SIMPLE = '''
from estrategias.motor import Senal
FICHA = {"nombre": "F001_prueba", "mecanismo": "-", "regla": "-", "prediccion": "-", "refuta_si": "-",
         "tf": "1h", "calentamiento": 50, "variantes": [{"t_obj": 0}, {"t_obj": 1}]}
def senales(df, t_obj):
    return [Senal(int(i), 1, sl=95.0, tp=110.0, tag="F001") for i in df.index[df["t"] == t_obj]]
'''


def _catalogar(texto=HIP_SIMPLE):
    from estrategias import banco
    banco.HIPOTESIS = Path(tempfile.mkdtemp())
    ruta = banco.HIPOTESIS / "F001_prueba.py"
    ruta.write_text(texto, encoding="utf-8")
    banco._agregar_catalogo({"nombre": "F001_prueba", "archivo": ruta.name, "sha256": banco.sha256(ruta), "tf": "1h",
                             "params": {"t_obj": T0 + 299 * H}, "calentamiento": 50, "monedas": ["XUSDT"],
                             "desde_ms": T0})
    return ruta


def test_catalogo_abre_y_cierra_simple():
    _preparar()
    papel.ESTRATEGIAS = {}
    _catalogar()
    assert list(papel.estrategias()) == ["F001_prueba"]
    m = _mercado_largo()
    m.visible = 299
    r = papel.ciclo(m.fuente)
    assert [p["estrategia"] for p in r["aperturas"]] == ["F001_prueba"], r
    assert papel.ciclo(m.fuente)["cierres"] == []                       # sin barra de entrada sigue abierta
    m.visible = 301
    assert papel.gestionar(m.fuente) == []                               # 106 < TP 110
    m.visible = 302
    c = papel.gestionar(m.fuente)
    assert len(c) == 1 and c[0]["motivo_b"] == "TP" and c[0]["dur_b"] == 2, c
    assert abs(c[0]["r"] - (0.10 - 0.0012) / 0.05) < 1e-9, c[0]["r"]
    assert arbitro.metricas("F001_prueba", T0, m.fuente, con_nulo=False)["n"] == 1


def test_catalogo_rechaza_archivo_cambiado():
    _preparar()
    papel.ESTRATEGIAS = {}
    ruta = _catalogar()
    ruta.write_text(HIP_SIMPLE.replace("sl=95.0", "sl=99.0"), encoding="utf-8")
    m = _mercado_largo()
    m.visible = 299
    assert papel.ciclo(m.fuente)["aperturas"] == []


def test_banco_revisa_el_codigo():
    from estrategias import banco
    assert banco.revisar_codigo(HIP_SIMPLE) == []
    assert banco.revisar_codigo("import os\n")
    assert banco.revisar_codigo("import pandas as pd\nx = pd.read_csv('a')\n")
    assert banco.revisar_codigo("from estrategias.registro import registrar\n")
    assert banco.revisar_codigo("f = open('x')\n")
    assert banco.revisar_codigo("x = ().__class__\n")


def test_banco_cupo_y_nombres_unicos():
    from estrategias import banco
    _preparar()
    carpeta = Path(tempfile.mkdtemp())
    for k in range(1, 6):
        (carpeta / f"F00{k}_x.py").write_text(f"# {k}\n", encoding="utf-8")
    orig = banco.validar, banco.juzgar
    banco.validar = lambda ruta: {"nombre": ruta.stem, "tf": "1h", "mecanismo": "-", "prediccion": "-",
                                  "refuta_si": "-", "variantes": [{}, {}], "calentamiento": 10}
    banco.juzgar = lambda ruta, f: {"veredicto": "NO_PASA", "tramos": {}, "por_moneda": []}
    tope_dia = banco.TOPE_DIA
    banco.TOPE_DIA = 4
    try:
        assert [r["nombre"] for r in banco.pendientes(carpeta)] == ["F001_x", "F002_x", "F003_x"]   # 3 por corrida
        assert banco.cupo() == 1                                                    # techo de 24 h
        assert [r["nombre"] for r in banco.pendientes(carpeta)] == ["F004_x"]
        assert banco.cupo() == 0 and banco.pendientes(carpeta) == []
        criterio._ahora_ms = lambda: T0 + 400 * H + 25 * H                         # pasó el día
        (carpeta / "F001_x.py").write_text("# cambiado\n", encoding="utf-8")
        assert [r["nombre"] for r in banco.pendientes(carpeta)] == ["F005_x"]      # F001 no vuelve
    finally:
        banco.validar, banco.juzgar = orig
        banco.TOPE_DIA = tope_dia


def test_derivados_archivo_va_5_min_adelantado():
    # create_time 00:00 del archivo es el timestamp 00:05 de la API; el cociente pasa a fracción a 4 decimales
    x = pd.DataFrame({"create_time": ["2026-11-01 00:00:00", "2026-11-01 00:00:00"], "sum_open_interest": [10.0, 10.0],
                      "count_toptrader_long_short_ratio": [3.0, 3.0], "sum_toptrader_long_short_ratio": [1.0, 1.0],
                      "count_long_short_ratio": [2.4880, 2.4880]})
    m = datos._normalizar_metrics(x)
    t0 = int(pd.Timestamp("2026-11-01", tz="UTC").timestamp() * 1000)
    assert m["t"].iat[0] == t0 + 300_000
    assert m["largos_top_cuentas"].iat[0] == 0.75 and m["largos_top_posicion"].iat[0] == 0.5
    assert m["largos_cuentas"].iat[0] == 0.7133                     # 2.4880 / 3.4880 = 0.71330…
    assert len(datos._adelgazar(m)) == 1                             # filas repetidas del archivo viejo


def test_biblioteca_lee_ingredientes_sin_ejecutar():
    from estrategias import fabrica
    f = Path(tempfile.mkdtemp()) / "F009_x.py"
    f.write_text('import pandas as pd\nfrom estrategias.catalogo import atr\n'
                 'def senales(df):\n    x = df["oi"].pct_change().rolling(24).mean() + df["tbuy"] + atr(df)\n'
                 '    return [Senal(1, 1, sl=1.0, tp=None, trail=2.0)]\nraise SystemExit("no se ejecuta")\n',
                 encoding="utf-8")
    assert fabrica.ingredientes(f) == {"interés abierto", "tbuy (agresión compradora)", "retornos",
                                       "ventanas móviles", "ATR", "salida trailing"}, fabrica.ingredientes(f)


def test_banco_rechaza_clon_con_otros_numeros():
    from estrategias import banco
    _preparar()
    carpeta = Path(tempfile.mkdtemp())
    orig = (Path(__file__).resolve().parent / "hipotesis" / "F003_absorcion.py").read_text(encoding="utf-8")
    (carpeta / "F003_absorcion.py").write_text(orig, encoding="utf-8")
    criterio.agregar("banco", {"nombre": "F003_absorcion", "archivo": "F003_absorcion.py", "veredicto": "NO_PASA",
                               "sha256": banco.sha256(carpeta / "F003_absorcion.py"), "t_ms": T0})
    import re
    clon = re.sub(r"\b(\d+\.\d+|\d+)\b", lambda m: str(float(m.group(1)) * 1.3), orig)
    (carpeta / "F099_clon.py").write_text(clon.replace("F003_absorcion", "F099_clon"), encoding="utf-8")
    quien, s = banco.parecido(carpeta / "F099_clon.py")
    assert quien == "F003_absorcion" and s >= banco.SIMILITUD_MAX, (quien, s)
    try:
        banco.validar(carpeta / "F099_clon.py")
        raise AssertionError("el clon pasó la validación")
    except banco.Invalida as e:
        assert "misma lógica" in str(e)
    otra = (Path(__file__).resolve().parent / "hipotesis" / "F002_finde.py").read_text(encoding="utf-8")
    (carpeta / "F098_otra.py").write_text(otra, encoding="utf-8")
    assert banco.parecido(carpeta / "F098_otra.py")[1] < banco.SIMILITUD_MAX


def _d1_btc(sube=True, dias=120):
    """D1 sintético de BTC: +0,5%/día (ALCISTA a 90 días) o −0,5%/día (BAJISTA)."""
    import numpy as np
    t0 = T0 - T0 % (24 * H) - dias * 24 * H
    c = 100 * np.cumprod(np.full(dias, 1.005 if sube else 0.995))
    return pd.DataFrame({"t": t0 + 24 * H * np.arange(dias), "o": c, "h": c, "l": c, "c": c, "vol": 1.0, "tbuy": 0.5})


def test_especialista_filtro_y_nulo_en_su_regimen():
    import numpy as np
    from estrategias import banco
    d1 = _d1_btc(sube=True)
    t = pd.Series([int(d1["t"].iat[-1]) + 24 * H + 5 * H, int(d1["t"].iat[10])])   # hoy · al principio
    assert banco.en_regimen(t, d1, "ALCISTA").tolist() == [True, False]          # sin 90 días: SIN_DATOS
    assert banco.en_regimen(t, d1, "BAJISTA").tolist() == [False, False]
    assert banco.en_regimen(t, d1, None).tolist() == [True, True]
    # nulo restringido: solo las barras permitidas rinden +100%; el azar tiene que caer solo ahí
    base = pd.DataFrame({"o": 1.0, "c": [2.0 if i % 3 == 0 else 1.0 for i in range(300)]})
    ops = pd.DataFrame({"dir": [1] * 20, "i_entrada": [0] * 20, "i_salida": [0] * 20})
    perm = np.array([i % 3 == 0 for i in range(300)])
    nl = banco._nulo(base, ops, 0, np.random.default_rng(1), perm)
    assert abs(nl.mean() - (1 - banco.COSTO)) < 1e-12, nl.mean()
    libre = banco._nulo(base, ops, 0, np.random.default_rng(1))
    assert libre.mean() < 0.5                                                      # sin restricción, ~1/3


def test_especialista_en_papel_solo_abre_en_su_regimen():
    for regimen, abre in (("ALCISTA", True), ("BAJISTA", False)):
        _preparar()
        papel.ESTRATEGIAS = {}
        from estrategias import banco
        ruta = _catalogar()
        cat = banco.catalogo()
        cat[0]["regimen"] = regimen
        (criterio.VIVO / "catalogo.json").write_text(__import__("json").dumps(cat), encoding="utf-8")
        m = _mercado_largo()
        m.visible = 299
        d1 = _d1_btc(sube=True)
        fuente = lambda sym, tf, lim, desde_ms=None: d1.tail(lim).reset_index(drop=True) \
            if (sym, tf) == ("BTCUSDT", "1d") else m.fuente(sym, tf, lim, desde_ms)
        r = papel.ciclo(fuente)
        assert bool(r["aperturas"]) is abre, (regimen, r)


def test_seccion_valida_obligatoria_y_amarra_lado():
    # 5-nov: COMPRAS/VENTAS/RANGO fijan régimen y lado; obligatoria desde F046
    from types import SimpleNamespace
    from estrategias import banco

    def ficha(nombre, **extra):
        f = {"nombre": nombre, "mecanismo": "m", "regla": "r", "prediccion": "p", "refuta_si": "x", "tf": "1h",
             "calentamiento": 10, "variantes": [{}, {}], **extra}
        return banco._ficha(SimpleNamespace(FICHA=f, senales=lambda df: []), Path(f"{nombre}.py"))

    for nombre, extra, error in (("F046_a", {}, "falta 'seccion'"), ("F046_b", {"seccion": "ACUMULA"}, "una de"),
                                 ("F046_c", {"seccion": "VENTAS", "regimen": "ALCISTA"}, "va con regimen")):
        try:
            ficha(nombre, **extra)
            raise AssertionError(f"{nombre} pasó la validación")
        except banco.Invalida as e:
            assert error in str(e), (nombre, e)
    assert ficha("F045_vieja").get("regimen") is None                     # las anteriores a F046 siguen igual
    for sec, reg, lado in (("COMPRAS", "ALCISTA", 1), ("VENTAS", "BAJISTA", -1), ("RANGO", "LATERAL", 0),
                           ("RECLAMO", "BAJISTA", 1)):                    # 15-nov: largos con BTC bajista
        f = ficha("F046_" + sec.lower(), seccion=sec)
        assert (f["regimen"], banco.lado_de(f)) == (reg, lado), (sec, f)


def test_seccion_en_papel_no_cruza_el_lado():
    # la hipótesis de prueba es LARGA y BTC sube: abre con COMPRAS; con lado corto forzado no abre
    for seccion, abre in (("COMPRAS", True), ("VENTAS", False)):
        _preparar()
        papel.ESTRATEGIAS = {}
        from estrategias import banco
        _catalogar()
        cat = banco.catalogo()
        cat[0].update(regimen="ALCISTA", seccion=seccion)
        (criterio.VIVO / "catalogo.json").write_text(__import__("json").dumps(cat), encoding="utf-8")
        m = _mercado_largo()
        m.visible = 299
        d1 = _d1_btc(sube=True)
        fuente = lambda sym, tf, lim, desde_ms=None: d1.tail(lim).reset_index(drop=True)             if (sym, tf) == ("BTCUSDT", "1d") else m.fuente(sym, tf, lim, desde_ms)
        r = papel.ciclo(fuente)
        assert bool(r["aperturas"]) is abre, (seccion, r)


def test_observacion_solo_mira_entrenamiento_y_tiene_tope():
    # 5-nov: con sección, entrenamiento ok salvo C3 → papel en observación; el WF no cuenta; máximo OBS_MAX
    _preparar()
    from estrategias import banco
    ok = {"C1_muestra": True, "C2_rentabilidad": True, "C3_deflated_sharpe": False, "C4_regimen": True,
          "C5_meseta": True, "C6_costos": True, "C7_sin_top5": "informativo", "C8_nulo": True, "C9_replica": True,
          "sobrevive": False}

    def rec(nombre, seccion="RANGO", **cambios):
        return {"nombre": nombre, "archivo": f"{nombre}.py", "sha256": "x", "tf": "1h", "variante": {"a": 1},
                "calentamiento": 10, "regimen": "LATERAL", "seccion": seccion, "veredicto": "NO_PASA",
                "tramos": {"entrenamiento": {"criterios": {**ok, **cambios}},
                           "walkforward": {"criterios": {"C1_muestra": False, "sobrevive": False}}}}

    assert banco.observable(rec("F060_a")) is None                       # el WF malo no la frena
    assert "C8_nulo" in banco.observable(rec("F060_b", C8_nulo=False))
    assert banco.observable(rec("F060_c", seccion=None)) == "sin sección"
    assert banco.observable({**rec("F060_d"), "veredicto": "PASA"}) == "no es NO_PASA"
    for k in range(banco.OBS_MAX):
        banco._observar(rec(f"F07{k}_x"))
    cat = banco.catalogo()
    assert len(cat) == banco.OBS_MAX and all(c["via"] == "observacion" and c["seccion"] == "RANGO" for c in cat)
    assert banco.observable(rec("F079_y")).startswith("observación llena")
    assert banco.observable(rec("F070_x")) in ("ya está en el catálogo",)


def test_derivados_sin_lookahead():
    # barra 1h que abre a T0 y cierra a T0+H: ve lo publicado hasta T0+H-10min, no lo de T0+H-5min
    met = pd.DataFrame({"t": [T0 + 30 * 60_000, T0 + 50 * 60_000, T0 + 55 * 60_000],
                        "oi": [1.0, 2.0, 3.0], "largos_top_cuentas": 0.5, "largos_top_posicion": 0.5,
                        "largos_cuentas": 0.5})
    fund = pd.DataFrame({"t": [T0 - 8 * H, T0 + H], "rate": [0.0001, 0.0009]})
    barras = pd.DataFrame({"t": [T0, T0 + H, T0 + 6 * H]})
    r = datos.agregar_derivados(barras, "1h", met, fund)
    assert r["oi"].iat[0] == 2.0, r                                  # el de HH:55 todavía no se sabía
    assert r["funding"].iat[0] == 0.0001                             # el funding liquidado al cierre tampoco
    assert r["oi"].iat[1] == 3.0                                     # siguiente barra: ya se sabe
    assert pd.isna(r["oi"].iat[2])                                   # más de 3 h sin dato: NaN, no arrastre
    # adelgazar no cambia lo que ve ninguna barra
    met5 = pd.DataFrame({"t": T0 + 300_000 * pd.RangeIndex(1, 100)})
    met5["oi"] = met5.index.astype(float)
    for c in datos.COLS_DERIV[1:]:
        met5[c] = 0.5
    b = pd.DataFrame({"t": T0 + H * pd.RangeIndex(0, 9)})
    a1, a2 = datos.agregar_derivados(b, "1h", met5, fund), datos.agregar_derivados(b, "1h", datos._adelgazar(met5), fund)
    assert a1["oi"].equals(a2["oi"]), (a1["oi"], a2["oi"])


def test_anatomia_solo_entrenamiento_y_sin_mirar_adelante():
    import numpy as np
    from estrategias import anatomia, banco
    from estrategias.f1 import WF
    wf = int(WF.timestamp() * 1000)
    m = _caminata(n=900)
    df = m.df.assign(t=wf - 600 * H + H * m.df.index, oi=np.linspace(1, 2, 900), funding=0.0001)
    viejo_c, viejo_f = banco._cargar, datos.cargar_funding
    banco._cargar = lambda tf, sym: df.copy()
    datos.cargar_funding = lambda sym: pd.DataFrame({"t": [wf - H, wf + H], "rate": [0.0, 0.0]})
    try:
        for sym, base, fund, ok, d1 in anatomia._monedas("1h", None):
            assert len(base) == 600 and base["t"].max() < wf and fund["t"].max() < wf, sym
            assert d1["t"].max() < wf
    finally:
        banco._cargar, datos.cargar_funding = viejo_c, viejo_f
    # las etiquetas de una operación no cambian si se borra todo lo posterior a su barra de señal
    base = df.iloc[:600].reset_index(drop=True)
    ops = pd.DataFrame({"i_senal": [200, 450], "dir": [1, -1], "t_entrada": base["t"].iloc[[201, 451]].to_numpy()})
    d1 = _d1_btc()
    todo = anatomia._etiquetas(base, ops, "1h", d1)
    for k in range(2):
        corto = anatomia._etiquetas(base.iloc[:ops["i_senal"].iat[k] + 1], ops.iloc[[k]].reset_index(drop=True), "1h", d1)
        assert corto.iloc[0].tolist() == todo.iloc[k].tolist(), (corto.iloc[0], todo.iloc[k])


def test_anatomia_contraste_y_partes():
    import numpy as np
    from estrategias import anatomia
    from estrategias.motor import Senal
    rnd = np.random.default_rng(3)
    n = 200
    todas = pd.DataFrame({"neto": rnd.normal(0, 0.01, n), "@lado": ["largo"] * 100 + ["corto"] * 100})
    todas["exceso"] = todas["neto"] + np.where(todas["@lado"] == "largo", 0.01, 0.0)
    c = {f["valor"]: f for f in anatomia._cubos(todas)["lado"]}
    assert c["largo"]["contraste_claro"] and c["largo"]["diferencia"] > 0, c
    assert c["corto"]["contraste_claro"] and c["corto"]["diferencia"] < 0, c
    # partes: la invertida espeja los niveles; la entrada sola no deja salidas de la regla
    sen = [Senal(5, 1, sl=95.0, tp=110.0, trail=2.0, max_barras=9)]
    v = anatomia._variaciones(sen, {5: 100.0}, mediana=4)
    inv, sola = v["invertida"][0], v["entrada sola (cierre por tiempo)"][0]
    assert (inv.dir, inv.sl, inv.tp, inv.trail) == (-1, 105.0, 90.0, 2.0), inv
    assert sola.tp is None and sola.trail is None and sola.max_barras == 4 and sola.sl < 100.0, sola
    assert set(v) == {"entrada sola (cierre por tiempo)", "sin trailing", "sin objetivo", "sin vigencia", "invertida"}


def test_busqueda_manual_tema_y_candado():
    import json
    import os
    from estrategias import fabrica
    _preparar()
    p = fabrica._pedido("acumulación\x07 & <4h>" + "x" * 900)
    assert "«acumulación & <4h>" in p and "\x07" not in p and len(p) < fabrica.TEMA_MAX + 600, p
    assert fabrica._pedido("   ") == ""
    viejo = fabrica.CANDADO
    fabrica.CANDADO = criterio.VIVO / "fabrica_corrida.lock"
    try:
        fabrica.CANDADO.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")   # vivo: ocupada
        assert fabrica.ocupada() and "hay otra en curso" in fabrica.corrida(seco=True)
        fabrica.CANDADO.write_text(json.dumps({"pid": 999999}), encoding="utf-8")       # candado huérfano
        assert not fabrica.ocupada()
    finally:
        fabrica.CANDADO.unlink(missing_ok=True)
        fabrica.CANDADO = viejo


def test_fuentes_del_operador_sin_modelo():
    from estrategias import banco, fabrica
    _preparar()
    viejos = fabrica.FUENTES, fabrica.CONOCIMIENTO, banco.HIPOTESIS
    raiz = Path(tempfile.mkdtemp())
    banco.HIPOTESIS, fabrica.FUENTES, fabrica.CONOCIMIENTO = raiz, raiz / "_fuentes", raiz / "_conocimiento"
    try:
        fabrica.FUENTES.mkdir()
        (fabrica.FUENTES / "_LEEME.txt").write_text("instrucciones", encoding="utf-8")
        v = fabrica.FUENTES / "ema_rsi.txt"
        v.write_bytes("cruce de medias en bitcoin\r\nseñal".encode("cp1252"))        # Bloc de notas en ANSI
        assert fabrica.fuentes() == [v] and "señal" in fabrica._leer_fuente(v)
        assert not fabrica.estudiada(v) and "nueva" in fabrica.texto_fuentes()
        # una ficha de ESTE contenido la da por estudiada; si el archivo cambia, se vuelve a estudiar
        fabrica.CONOCIMIENTO.mkdir()
        fabrica._ficha_de(v).write_text(f"<!-- fuente: _fuentes/ema_rsi.txt · sha256: {fabrica._sha_texto(v)} -->\n"
                                        "# Cruce de medias\n## De qué trata\nmedias\n## Hipótesis candidatas\nH1", encoding="utf-8")
        assert fabrica.estudiada(v)
        # una hipótesis que declara la fuente queda ligada a ella en el índice del contexto
        (raiz / "F900_medias.py").write_text('FICHA = {"nombre": "F900_medias", "fuente": "_fuentes/ema_rsi.txt"}\n',
                                            encoding="utf-8")
        assert fabrica._probadas_por_fuente() == {"ema_rsi.txt": ["F900_medias sin juzgar"]}
        idx = fabrica.texto_conocimiento()
        assert "Cruce de medias" in idx and "F900_medias" in idx, idx
        assert fabrica.elegir_fuente("1") == v and fabrica.elegir_fuente("") is None and fabrica.elegir_fuente("7") is None
        p = fabrica._pedido("", v)
        assert "_fuentes/ema_rsi.txt" in p and "_conocimiento/ema_rsi.md" in p and "MÁS FIEL" in p
        v.write_text("otro video", encoding="utf-8")
        assert not fabrica.estudiada(v)
    finally:
        fabrica.FUENTES, fabrica.CONOCIMIENTO, banco.HIPOTESIS = viejos



def test_nulo_paga_funding_como_el_motor():
    import numpy as np
    from estrategias import banco
    # precio plano: el azar solo pierde costo y funding. Liquidación de 0,1% cada 8 h.
    base = pd.DataFrame({"t": T0 + np.arange(400) * H, "o": 100.0, "c": 100.0})
    fund = pd.DataFrame({"t": T0 + np.arange(0, 400, 8) * H, "rate": 0.001})
    ops = pd.DataFrame({"dir": [1] * 30 + [-1] * 30, "i_entrada": [0] * 60, "i_salida": [24] * 60})
    nl = banco._nulo(base, ops, 0, np.random.default_rng(3), None, fund)
    largos, cortos = nl[:, :30], nl[:, 30:]
    # 24 h abiertas = 3 liquidaciones con t_entrada < t <= t_salida: el largo paga 0,3%, el corto cobra 0,3%
    assert np.allclose(largos, -banco.COSTO - 0.003), largos.mean()
    assert np.allclose(cortos, -banco.COSTO + 0.003), cortos.mean()
    # mismo criterio que motor.simular sobre la misma ventana
    from estrategias.motor import Senal, simular
    df = pd.DataFrame({"t": base["t"], "o": 100.0, "h": 100.0, "l": 100.0, "c": 100.0})
    op = simular(df, [Senal(15, 1, sl=50.0, max_barras=25)], fund, comision=banco.COSTO / 2, desliz=0.0).iloc[0]
    e, j = int(op["i_entrada"]), int(op["i_salida"])
    uno = banco._nulo(df, pd.DataFrame({"dir": [1], "i_entrada": [e], "i_salida": [j]}), e, np.random.default_rng(0),
                      np.arange(len(df)) == e, fund)
    assert abs(float(uno.mean()) - float(op["neto"])) < 1e-12, (uno.mean(), op["neto"])
    # sin `fund` (o sin columna t) se comporta como antes
    assert np.allclose(banco._nulo(base, ops, 0, np.random.default_rng(3)), np.r_[[-banco.COSTO]])


def test_columnas_btc_misma_barra_sin_adelantar():
    import numpy as np
    eth = pd.DataFrame({"t": T0 + np.arange(5) * H, "o": 1.0, "h": 1.0, "l": 1.0, "c": [10, 11, 12, 13, 14.0],
                        "vol": 1.0, "tbuy": 0.5, "funding": 0.0001})
    btc = pd.DataFrame({"t": T0 + np.arange(1, 6) * H, "o": 2.0, "h": 2.0, "l": 2.0, "c": [101, 102, 103, 104, 105.0],
                        "vol": 3.0, "tbuy": 1.0, "funding": 0.0002})        # falta la 1ª barra y sobra una al final
    out = datos.agregar_btc(eth, btc)
    assert len(out) == len(eth) and out["c"].tolist() == eth["c"].tolist()
    assert np.isnan(out["btc_c"].iat[0]) and out["btc_c"].tolist()[1:] == [101, 102, 103, 104]
    assert (out["btc_funding"].dropna() == 0.0002).all() and set(datos.COLS_BTC) <= set(out.columns)
    assert datos.agregar_btc(out, btc)["btc_c"].tolist()[1:] == [101, 102, 103, 104]      # idempotente
    propio = datos.agregar_btc(btc, btc)
    assert propio["btc_c"].tolist() == btc["c"].tolist()


def test_columnas_macro_desde_el_cierre_sin_adelantar():
    import numpy as np
    ev = pd.DataFrame({"t": [T0 + 2 * H, T0 + 3 * H + H // 2, T0 + 6 * H], "evento": ["IPC", "FOMC", "EMPLEO"],
                       "aviso": ["programado", "no_programado", "programado"]})
    ev["cod"] = ev["evento"].map(datos.CODIGO_MACRO).astype(float)
    df = pd.DataFrame({"t": T0 + np.arange(6) * H, "c": 1.0})          # barras de 1h; cierran en T0 + (k+1)·H
    out = datos.agregar_macro(df, "1h", ev)
    # barra 1 cierra justo en el IPC: todavía es «hasta» (0 h); barra 2 cierra 1 h después: «desde» 1 h
    assert out["macro_hasta_h"].tolist()[:3] == [1.0, 0.0, 3.0] and out["macro_prox"].iat[1] == 2.0
    assert np.isnan(out["macro_desde_h"].iat[0]) and out["macro_desde_h"].iat[2] == 1.0
    # el FOMC no programado cae dentro de la barra 3: cuenta en «desde», nunca en «hasta»
    assert out["macro_ult"].iat[3] == 1.0 and out["macro_desde_h"].iat[3] == 0.5 and out["macro_prox"].iat[3] == 3.0
    assert np.isnan(out["macro_hasta_h"].iat[5]) or out["macro_hasta_h"].iat[5] >= 0
    corto = datos.agregar_macro(df.iloc[:3], "1h", ev)                  # recortar no cambia lo ya calculado
    assert np.allclose(corto[datos.COLS_MACRO].to_numpy(), out[datos.COLS_MACRO].iloc[:3].to_numpy(), equal_nan=True)
    assert datos.agregar_macro(out, "1h", ev)[datos.COLS_MACRO].equals(out[datos.COLS_MACRO])   # idempotente


def test_papel_y_arbitro_cobran_funding():
    import numpy as np
    _preparar()
    m = Mercado([(100, 100, 100, 100)] * 400)                       # precio plano: solo cuentan costo y funding
    fund = pd.DataFrame({"t": T0 + np.arange(0, 400, 8) * H, "rate": 0.001})
    viejo = papel.DERIVADOS
    papel.DERIVADOS = lambda sym: (pd.DataFrame(columns=["t", *datos.COLS_DERIV]), fund)
    try:
        p = {"id": "x", "estrategia": "F001_prueba", "simbolo": "XUSDT", "tf": "1h", "t_barra": int(T0 + 10 * H),
             "dir": 1, "sl": 50.0, "tp": None, "trail": None, "max_barras": 24, "setup": "F001_prueba"}
        c = papel._gestionar_simple(p, m.fuente)
        assert c["con_funding"] and abs(c["funding"] - 0.003) < 1e-12, c          # 24 h = 3 liquidaciones
        sin = -2 * (0.0005 + 0.0001)                                               # comisión + desliz del motor
        assert abs(c["neto"] - (sin - 0.003)) < 1e-9, c["neto"]
        # árbitro: el azar paga lo mismo; una estrategia apenas mejor que "precio plano + funding" le gana
        base = {"simbolo": "XUSDT", "dir": 1, "dur_a": 24, "dur_b": 24, "neto": -arbitro.COSTO - 0.003 + 1e-6}
        cs = [dict(base, con_funding=True) for _ in range(20)]
        assert arbitro.nulo(cs, T0, m.fuente, repeticiones=50) == 0.0
        # sin la marca (cierres viejos u OP_COMBINADO) el azar no paga funding y sale mejor que el real
        assert arbitro.nulo([dict(base) for _ in range(20)], T0, m.fuente, repeticiones=50) == 1.0
    finally:
        papel.DERIVADOS = viejo


def test_arbitro_revisiones_fijas_y_guardadas():
    """10-nov: el p se mira solo a las 30/60/120/200 operaciones, sobre las primeras k, y no se recalcula."""
    _preparar()
    m = _caminata()
    for k in range(65):
        criterio.agregar("papel_cierres", {"id": f"P{k}", "estrategia": "E", "simbolo": "XUSDT", "estado": "ok",
                                           "dir": 1, "t_entrada": T0 + (k + 1) * 13 * H, "t_cierre": T0 + (k + 1) * 13 * H + 3 * H,
                                           "dur_a": 3, "dur_b": 3, "neto": 0.001 * (1 if k % 2 else -1), "r": 0.1})
    r = arbitro.metricas("E", T0, m.fuente)                 # una entrada cada 13 h: 30 operaciones abarcan 16 días
    assert set(r["revisiones"]) == {"30", "60"} and r["p"] == r["revisiones"]["60"]["p"], r["revisiones"]
    assert all(v["p"] is not None and v["dias"] >= arbitro.DIAS_MIN_REVISION for v in r["revisiones"].values())
    assert r["z_contra"] is None                        # sin registro del banco no hay con qué contrastar
    marca = {"30": {"p": 0.5, "r_medio": 9.9}}
    r2 = arbitro.metricas("E", T0, m.fuente, hechas=marca)
    assert r2["revisiones"]["30"] == marca["30"] and "60" in r2["revisiones"]


def test_arbitro_dia_evento():
    """15-nov (M4, opción B): (1) una revisión cuyas k operaciones abarcan menos de 15 días de entrada se
    anota como omitida y no promueve; (2) el azar se sortea por bloques de día: 40 operaciones que son 5
    eventos repetidos en 8 monedas ya no cuentan como 40 independientes."""
    _preparar()
    m = _caminata()
    for k in range(32):                                     # 8 operaciones por día durante 4 días
        t = T0 + (k // 8) * 24 * H + 5 * H
        criterio.agregar("papel_cierres", {"id": f"P{k}", "estrategia": "E", "simbolo": "XUSDT", "estado": "ok",
                                           "dir": 1, "t_entrada": t, "t_cierre": t + 3 * H,
                                           "dur_a": 3, "dur_b": 3, "neto": 0.02, "r": 1.0})
    r = arbitro.metricas("E", T0, m.fuente)
    v = r["revisiones"]["30"]
    assert v["p"] is None and v["dias"] == 4 and "omitida" in v and r["p"] is None, v
    base = {"n": 32, "semanas": 10, "r_medio": 1.0, "r_total": 32.0, "caida": 0.0, "peor_mes": 0.0,
            "revisiones": r["revisiones"], "z_contra": None}
    est, motivo = arbitro.decidir({}, base, False)
    assert est == "CUARENTENA" and "omitida" in motivo, (est, motivo)

    o, c = m.df["o"].tolist(), m.df["c"].tolist()
    t0 = int(m.df["t"].iat[0])
    ret = lambda e: 0.5 * ((c[e + 3] / o[e] - 1) + (c[e + 6] / o[e] - 1)) - arbitro.COSTO
    buenos = sorted(range(24, 2900, 24), key=ret, reverse=True)[38:43]       # 5 entradas algo mejores que la media
    sueltas = [{"simbolo": "XUSDT", "dir": 1, "dur_a": 3, "dur_b": 6, "neto": ret(e)} for e in buenos for _ in range(8)]
    juntas = [dict(x, t_entrada=t0 + e * H) for x, e in zip(sueltas, [e for e in buenos for _ in range(8)])]
    p_sueltas = arbitro.nulo(sueltas, T0, m.fuente, repeticiones=300)        # como antes: 40 sorteos por repetición
    p_juntas = arbitro.nulo(juntas, T0, m.fuente, repeticiones=300)          # ahora: 5 sorteos por repetición
    assert p_sueltas < 0.01 and p_juntas > 0.05, (p_sueltas, p_juntas)       # antes promovía; por bloques, no


def test_arbitro_al_dia_recupera_la_semanal():
    """10-nov: la tarea horaria rehace la evaluación solo si la última tiene más de 7 días y 6 horas."""
    _preparar()
    viejo_argv, viejo_est = sys.argv, papel.ESTRATEGIAS
    papel.ESTRATEGIAS = {}
    try:
        arbitro._guardar_estados({"E": {"estado": "CUARENTENA", "evaluado_ms": criterio._ahora_ms() - 3 * 24 * H}})
        sys.argv = ["arbitro", "al-dia"]
        assert arbitro.main() == 0 and arbitro._leer_estados()["E"]["evaluado_ms"] == criterio._ahora_ms() - 3 * 24 * H
        arbitro._guardar_estados({})
        assert arbitro.main() == 0                      # sin evaluación previa: la hace (acá no hay estrategias)
    finally:
        sys.argv, papel.ESTRATEGIAS = viejo_argv, viejo_est


def test_fabrica_necesidad_y_tanda():
    """10-nov: el contexto dice qué falta hoy sin filtrar nada, y la tanda dirigida se guarda en el control."""
    from estrategias import fabrica
    _preparar()
    alcista = lambda sym, tf, limite, desde_ms=None: pd.DataFrame(
        {"t": [T0 + (k - 119) * 24 * H for k in range(120)], "c": [100.0 * 1.004 ** k for k in range(120)]})
    t = fabrica.necesidad(alcista)
    assert "régimen **ALCISTA**" in t and "PRIORIDAD: sección COMPRAS" in t, t
    assert "walk" not in t.lower() and "reserva" not in t.lower(), t
    assert fabrica.necesidad(lambda *a, **k: 1 / 0).count("PRIORIDAD") == 0      # sin precios: sin prioridad, sin romper
    viejo, envoltura = sys.argv, fabrica.io.TextIOWrapper
    fabrica.io.TextIOWrapper = lambda b, **k: sys.stdout          # `main` re-envuelve stdout: acá no
    try:
        sys.argv = ["fabrica", "tanda", "3", "COMPRAS", "con", "btc"]
        assert fabrica.main() == 0
        c = fabrica.control()
        assert c["tanda"] == 3 and c["tema"] == "COMPRAS con btc" and not c["pausada"], c
    finally:
        sys.argv, fabrica.io.TextIOWrapper = viejo, envoltura

def test_fabrica_director_y_constructor():
    """10-nov: proponer() son dos llamadas: director (Opus) deja _PLAN.md, constructor (Sonnet) escribe los .py."""
    from estrategias import banco, fabrica
    _preparar()
    viejos = fabrica._llamar, fabrica._claude_exe, banco.HIPOTESIS
    raiz = Path(tempfile.mkdtemp())
    banco.HIPOTESIS = raiz
    fabrica._claude_exe = lambda: "claude-falso"
    llamadas = []
    plan = raiz / fabrica.PLAN
    plan.write_text("plan viejo", encoding="utf-8")

    def falso(director_deja_plan=True, director_ok=True):
        def f(pedido, modelo, effort):
            llamadas.append((modelo, effort, plan.exists()))
            if modelo == fabrica.MODELO:
                if director_deja_plan:
                    plan.write_text("x" * 300, encoding="utf-8")
                return {"ok": director_ok, "texto": "Resumen plan", "costo_usd": 1.5, "turnos": 3,
                        "error": None if director_ok else "boom"}
            return {"ok": True, "texto": "hola\nResumen: F900", "costo_usd": 0.5, "turnos": 2, "error": None}
        return f
    try:
        fabrica._llamar = falso()
        r = fabrica.proponer(2)
        assert [m for m, _, _ in llamadas] == [fabrica.MODELO, fabrica.CONSTRUCTOR_MODELO], llamadas
        assert llamadas[0][2] is False                                    # (5) el plan viejo se borró antes del director
        assert r["ok"] and r["costo_usd"] == 2.0 and r["turnos"] == 5, r  # (4)
        assert r["costo_director"] == 1.5 and r["costo_constructor"] == 0.5 and r["resumen"].startswith("Resumen"), r
        llamadas.clear()
        fabrica._llamar = falso(director_deja_plan=False)                 # (2)
        plan.unlink(missing_ok=True)
        r = fabrica.proponer(2)
        assert not r["ok"] and "plan" in r["error"] and len(llamadas) == 1 and r["costo_usd"] == 1.5, (r, llamadas)
        llamadas.clear()
        fabrica._llamar = falso(director_ok=False)                        # (3)
        r = fabrica.proponer(2)
        assert not r["ok"] and r["error"].startswith("director: ") and len(llamadas) == 1, (r, llamadas)
    finally:
        fabrica._llamar, fabrica._claude_exe, banco.HIPOTESIS = viejos


def test_fabrica_reanuda_plan():
    """10-nov: si el constructor se corta queda _PLAN.pendiente y la corrida siguiente construye solo lo que falta."""
    import os
    import time
    from estrategias import banco, fabrica
    _preparar()
    viejos = fabrica._llamar, fabrica._claude_exe, banco.HIPOTESIS
    raiz = Path(tempfile.mkdtemp())
    banco.HIPOTESIS = raiz
    fabrica._claude_exe = lambda: "claude-falso"
    plan, pend = raiz / fabrica.PLAN, raiz / fabrica.PLAN_PENDIENTE
    llam = []
    texto_plan = "Plan F900_uno.py F901_dos.py F902_tres.py " + "x" * 300
    inv_viejo = fabrica._invalidas_nuevas                # 14-nov: el F900 de mentira no es una hipótesis válida;
    fabrica._invalidas_nuevas = lambda desde: {}         # el reintento por validación tiene su propia prueba

    def falso(construye_ok):
        def g(pedido, modelo, effort):
            llam.append((modelo, pedido))
            if modelo == fabrica.MODELO:
                plan.write_text(texto_plan, encoding="utf-8")
                return {"ok": True, "texto": "Resumen", "costo_usd": 1.5, "turnos": 3, "error": None}
            return {"ok": construye_ok, "texto": "Resumen", "costo_usd": 0.5, "turnos": 2,
                    "error": None if construye_ok else "corte"}
        return g
    try:
        fabrica._llamar = falso(False)                                    # (1) falla el constructor: queda la marca
        r = fabrica.proponer(3)
        assert not r["ok"] and pend.is_file() and plan.is_file() and not r.get("reanudada"), r
        hecho = raiz / "F900_uno.py"                                      # uno que el constructor sí alcanzó a escribir
        hecho.write_text("x", encoding="utf-8")
        t = plan.stat().st_mtime + 10
        os.utime(hecho, (t, t))
        assert fabrica._faltan_del_plan(plan) == ["F901_dos.py", "F902_tres.py"]
        llam.clear()
        fabrica._llamar = falso(True)                                     # (2) reanuda sin director
        r = fabrica.proponer(3)
        assert [m for m, _ in llam] == [fabrica.CONSTRUCTOR_MODELO], llam
        ped = llam[0][1]
        assert "F901_dos.py" in ped and "F902_tres.py" in ped and "F900_uno.py" not in ped and "REANUDACIÓN" in ped, ped
        assert not pend.exists() and r["ok"] and r["reanudada"] is True and r["costo_director"] == 0, r
        assert r["costo_usd"] == 0.5, r
        pend.write_text("x", encoding="utf-8")                            # (3) falla otra vez en la reanudación
        llam.clear()
        fabrica._llamar = falso(False)
        r = fabrica.proponer(3)
        assert not r["ok"] and r["reanudada"] is True and not pend.exists() and len(llam) == 1, (r, llam)
        llam.clear()
        fabrica.proponer(3)                                               # la siguiente ya llama al director
        assert llam[0][0] == fabrica.MODELO, llam
        plan.write_text(texto_plan, encoding="utf-8")                     # (4) plan de más de 24 h: no se reanuda
        pend.write_text("x", encoding="utf-8")
        viejo = time.time() - 25 * 3600
        os.utime(plan, (viejo, viejo))
        llam.clear()
        fabrica._llamar = falso(True)
        fabrica.proponer(3)
        assert llam[0][0] == fabrica.MODELO and not pend.exists(), llam
    finally:
        fabrica._llamar, fabrica._claude_exe, banco.HIPOTESIS = viejos
        fabrica._invalidas_nuevas = inv_viejo


def test_fabrica_sin_cuota_no_gasta():
    """11-nov: una falla por límite de uso no gasta el único reintento del plan ni cuenta como corrida."""
    import os
    from estrategias import banco, fabrica
    _preparar()
    viejos = fabrica._llamar, fabrica._claude_exe, banco.HIPOTESIS
    raiz = Path(tempfile.mkdtemp())
    banco.HIPOTESIS = raiz
    fabrica._claude_exe = lambda: "claude-falso"
    plan, pend = raiz / fabrica.PLAN, raiz / fabrica.PLAN_PENDIENTE

    def falso(error):
        def g(pedido, modelo, effort):
            return {"ok": False, "texto": "", "costo_usd": 0.0, "turnos": 0, "error": error}
        return g
    try:
        plan.write_text("Plan F900_uno.py F901_dos.py " + "x" * 300, encoding="utf-8")
        pend.write_text("x", encoding="utf-8")
        fabrica._llamar = falso("rc=1 · You've hit your session limit · resets 1:30am")   # (a) por cuota
        r = fabrica.proponer(2)
        assert not r["ok"] and r["reanudada"] is True and r.get("sin_cuota") is True and pend.is_file(), r
        pend.write_text("x", encoding="utf-8")
        os.utime(plan, None)
        fabrica._llamar = falso("rc=1 · boom")                         # (b) otra falla: el reintento se gasta
        r = fabrica.proponer(2)
        assert not r["ok"] and r["reanudada"] is True and not pend.exists() and not r.get("sin_cuota"), r
        assert fabrica._sin_cuota("You've hit your 5-hour limit · resets 1:30am")      # (c)
        assert not fabrica._sin_cuota("timeout de 1800 s") and not fabrica._sin_cuota(None)
    finally:
        fabrica._llamar, fabrica._claude_exe, banco.HIPOTESIS = viejos


def test_tablero_arma_pagina_y_tolera_vacios():
    """Con el laboratorio vacío el tablero no revienta, trae el pie obligatorio y no muestra datos ciegos."""
    from estrategias.pagina import tablero
    _preparar()                                  # criterio.VIVO apunta a una carpeta temporal vacía
    pagina = tablero.html()
    assert "Papel, sin dinero. Nada de esto es una orden ni una recomendación." in pagina
    assert "Sin datos" in pagina or "No hay" in pagina
    assert "walkforward" not in pagina.lower()
    assert "reserva:" not in pagina.lower()


def test_fabrica_reintenta_invalida():
    """14-nov (M2): si la validación previa rechaza lo que escribió el constructor, hay UN reintento con el
    motivo; una rechazada por parecerse a otra no se reintenta."""
    from estrategias import banco, fabrica
    _preparar()
    viejos = fabrica._llamar, fabrica._claude_exe, banco.HIPOTESIS, banco.validar, banco.evaluadas
    raiz = Path(tempfile.mkdtemp())
    banco.HIPOTESIS = raiz
    fabrica._claude_exe = lambda: "claude-falso"
    banco.evaluadas = lambda: {}
    llamadas = []
    plan, hip = raiz / fabrica.PLAN, raiz / "F900_prueba.py"

    def falso(pedido, modelo, effort):
        if modelo == fabrica.MODELO:
            llamadas.append("director")
            plan.write_text("x" * 300, encoding="utf-8")
            return {"ok": True, "texto": "Resumen plan", "costo_usd": 1.0, "turnos": 1, "error": None}
        reintento = "rechazó" in pedido
        llamadas.append("reintento" if reintento else "constructor")
        if reintento:
            assert "F900_prueba.py" in pedido and "no genera ninguna señal" in pedido, pedido
        hip.write_text("arreglada" if reintento else "rota", encoding="utf-8")
        return {"ok": True, "texto": "Resumen: F900", "costo_usd": 0.25, "turnos": 2, "error": None}

    def validar_sin_senales(ruta):
        if ruta.read_text(encoding="utf-8") == "rota":
            raise banco.Invalida("senales({}) no genera ninguna señal en entrenamiento de BTC")
        return {}

    def validar_parecida(ruta):
        raise banco.Invalida("misma lógica que F001 (parecido 0.97)")
    try:
        fabrica._llamar, banco.validar = falso, validar_sin_senales
        r = fabrica.proponer(1)
        assert llamadas == ["director", "constructor", "reintento"], llamadas
        assert r["ok"] and r["reintento_invalidas"] == ["F900_prueba.py"] and r["costo_usd"] == 1.5, r
        assert r["costo_constructor"] == 0.5 and r["turnos"] == 5 and "Reintento" in r["resumen"], r
        assert hip.read_text(encoding="utf-8") == "arreglada"
        llamadas.clear()
        hip.unlink()
        banco.validar = validar_parecida
        r = fabrica.proponer(1)
        assert llamadas == ["director", "constructor"] and "reintento_invalidas" not in r, (llamadas, r)
    finally:
        fabrica._llamar, fabrica._claude_exe, banco.HIPOTESIS, banco.validar, banco.evaluadas = viejos


def test_laboratorio_interno_cohesion_archivar_y_restaurar():
    import json
    from estrategias import banco, expedientes
    _preparar()
    viejos = banco.HIPOTESIS, expedientes.LAB
    try:
        banco.HIPOTESIS = Path(tempfile.mkdtemp())
        expedientes.LAB = Path(tempfile.mkdtemp())
        hip = banco.HIPOTESIS / "F900_hija.py"
        hip.write_text("FICHA = {}\n", encoding="utf-8")
        criterio.agregar("banco", {"nombre": "F899_madre", "veredicto": "NO_PASA"})
        criterio.agregar("banco", {"nombre": "F900_hija", "deriva_de": "F899_madre", "veredicto": "NO_PASA"})
        e = {"nombre": "F900_hija", "archivo": hip.name, "sha256": banco.sha256(hip), "tf": "4h", "desde_ms": 1}
        (criterio.VIVO / "catalogo.json").write_text(json.dumps([e]), encoding="utf-8")
        def seg(nombre, anios_r):
            t = lambda a0, a1: {"n": 100 * (a1 - a0), "r_medio": sum(anios_r[a] for a in range(a0, a1)) / (a1 - a0),
                                "r_total": sum(100 * anios_r[a] for a in range(a0, a1)), "monedas_sobre_nulo": "6/8",
                                "por_anio": {str(a): {"n": 100, "r_total": 100 * anios_r[a]} for a in range(a0, a1)},
                                "por_tramo": {"ALCISTA": {"n": 50, "expectativa": 0.001}, "BAJISTA": {"n": 50, "expectativa": -0.001}}}
            d = {"nombre": nombre, "params": {}, "tramos": {"entrenamiento": t(2020, 2024), "ciego": t(2024, 2025), "reserva": t(2025, 2027)}}
            (criterio.VIVO / "seguimiento").mkdir(exist_ok=True)
            (criterio.VIVO / "seguimiento" / f"{nombre}.json").write_text(json.dumps(d), encoding="utf-8")
        seg("F899_madre", {2020: .1, 2021: .1, 2022: .1, 2023: .1, 2024: .05, 2025: .05, 2026: -.1})
        seg("F900_hija", {2020: .2, 2021: .2, 2022: .2, 2023: .2, 2024: .1, 2025: .1, 2026: .1})
        co = expedientes.cohesion("F900_hija")
        assert co["piezas"]["años"] == 1.0 and co["piezas"]["retención"] == 0.5 and co["piezas"]["monedas"] == 0.75, co
        assert co["piezas"]["regímenes"] == 0.5 and co["grado"] == 69 and co["nivel"] == "media", co
        mj = expedientes.mejora("F900_hija", "F899_madre")
        assert mj["fuera"] == {"gana": 3, "de": 3} and mj["entrenamiento"] == {"gana": 4, "de": 4}, mj
        assert expedientes.familia_de("F900_hija") == "F899_madre"
        criterio.agregar("papel", {"id": "P1", "estrategia": "F900_hija"})          # abierta: no se archiva
        try:
            expedientes.archivar("F900_hija", "prueba", rehacer=False)
            raise AssertionError("archivó con una operación abierta")
        except SystemExit:
            pass
        criterio.agregar("papel_cierres", {"id": "P1", "estrategia": "F900_hija", "estado": "ok", "r": 1.0})
        try:
            expedientes.archivar("F900_hija", "prueba", rehacer=False)
            raise AssertionError("archivó sin análisis")
        except SystemExit as ex:
            assert "sin analizarla" in str(ex), ex
        expedientes.fundamentar("F899_madre", "F900_hija", {"fuertes": ["x"], "debiles": ["y"], "riesgos": ["z"],
                                                            "seguir": "sacar", "aprendizaje": "a"})
        dg = expedientes.carpeta_familia("F899_madre") / "diagnosticos"
        dg.mkdir(parents=True, exist_ok=True)
        (dg / "F900_hija_2026-11-30.json").write_text(json.dumps({"estrategia": "F900_hija", "familia": "F899_madre"}), encoding="utf-8")
        assert expedientes.analizada("F900_hija") == []
        d = expedientes.archivar("F900_hija", "prueba", rehacer=False)
        assert banco.catalogo() == [] and hip.is_file(), "sale del catálogo, el código queda en hipotesis/"
        exp = json.loads((d / "expediente.json").read_text(encoding="utf-8"))
        assert exp["familia"] == "F899_madre" and len(exp["papel_cierres"]) == 1 and (d / "seguimiento.json").is_file()
        assert not (criterio.VIVO / "seguimiento" / "F900_hija.json").exists()
        assert expedientes.estado_de("F900_hija") == "archivada"
        assert expedientes.cohesion("F900_hija")["grado"] == 69, "la cohesión se sigue leyendo desde el archivo"
        r = expedientes.restaurar("F900_hija", rehacer=False)
        assert [c["nombre"] for c in banco.catalogo()] == ["F900_hija"] and r["desde_ms"] == criterio._ahora_ms()
        assert expedientes.estado_de("F900_hija") == "en papel"
        hip.write_text("FICHA = {1: 2}\n", encoding="utf-8")                        # código cambiado: no vuelve
        expedientes.archivar("F900_hija", "otra", rehacer=False)            # ya analizada: se puede volver a archivar
        try:
            expedientes.restaurar("F900_hija", rehacer=False)
            raise AssertionError("restauró con el código cambiado")
        except SystemExit:
            pass
    finally:
        banco.HIPOTESIS, expedientes.LAB = viejos


def test_pruebas_ventana_por_familia_y_guardas():
    import json
    from estrategias import expedientes, pruebas
    viejo = expedientes.LAB
    try:
        expedientes.LAB = Path(tempfile.mkdtemp())
        lin = ["F902_nieta", "F901_hija", "F900_raiz"]
        ciego = {"wf_visto": {"F900_raiz": "x"}, "reserva_gastada": {}}
        pruebas.permitido(lin, pruebas.WF_MS)                                   # entrenamiento: siempre
        pruebas.permitido(lin, pruebas.RESERVA_MS, ciego)                      # ciego abierto por la raíz
        for c in ({"wf_visto": {}, "reserva_gastada": {}}, ciego):           # sin ciego / sin reserva: no
            try:
                pruebas.permitido(lin, pruebas.RESERVA_MS + 1 if c is ciego else pruebas.WF_MS + 1, c)
                raise AssertionError("dejó medir un tramo cerrado")
            except SystemExit:
                pass
        pruebas.permitido(lin, pruebas.RESERVA_MS + 1, {"wf_visto": {"F901_hija": 1}, "reserva_gastada": {"F901_hija": 1}})
        assert pruebas.ventana_de(lin)["hasta_ms"] == pruebas.WF_MS                 # sin familias.json: lo de siempre
        (expedientes.LAB / "familias.json").write_text(json.dumps(
            {"F900_raiz": {"entrenamiento_hasta": "2026-01-01", "validacion_hasta_ms": 1794313557665}}), encoding="utf-8")
        v = pruebas.ventana_de(lin)
        assert v["hasta_ms"] == 1767225600000 and v["validacion_hasta_ms"] == 1794313557665 and v["familia"] == "F900_raiz"
        assert v["elegir_desde"] == pruebas.ELEGIR_DESDE                       # sin elegir_desde: el de siempre
        (expedientes.LAB / "familias.json").write_text(json.dumps(
            {"F900_raiz": {"entrenamiento_hasta": "2026-01-01", "validacion_hasta_ms": 1794313557665, "elegir_desde": 2024}}),
            encoding="utf-8")
        assert pruebas.ventana_de(lin)["elegir_desde"] == 2024
        assert pruebas.ventana_de(["F777_sola"])["elegir_desde"] == pruebas.ELEGIR_DESDE
    finally:
        expedientes.LAB = viejo


def test_fundamentacion_se_guarda_y_sale_en_la_ficha():
    from estrategias import expedientes
    _preparar()
    viejo = expedientes.LAB
    try:
        expedientes.LAB = Path(tempfile.mkdtemp())
        try:
            expedientes.fundamentar("F900_raiz", "F900_raiz", {"fuertes": ["a"], "debiles": ["b"]})
            raise AssertionError("aceptó una fundamentación incompleta")
        except SystemExit:
            pass
        expedientes.fundamentar("F900_raiz", "F900_raiz", {"fuertes": ["gana en 3 de 3 años"], "debiles": ["solo largos"],
                                                            "riesgos": ["pocas ganadoras"], "seguir": "mantener: falta papel",
                                                            "aprendizaje": "el dato completo manda"})
        assert expedientes.fundamentacion("F900_raiz", "F900_raiz")["seguir"] == "mantener: falta papel"
        txt = expedientes.ficha_familia("F900_raiz").read_text(encoding="utf-8")
        assert "Fundamentación" in txt and "Puntos fuertes" in txt and "mantener: falta papel" in txt, txt[-600:]
        assert "## Fundamentacion" not in txt
    finally:
        expedientes.LAB = viejo


def test_harness_descartar_exige_analisis_sesiones_y_paginas():
    from estrategias import expedientes
    from estrategias.pagina import tablero as T
    _preparar()
    viejo = expedientes.LAB
    try:
        expedientes.LAB = Path(tempfile.mkdtemp())
        try:
            expedientes.leccion("F900_raiz", "descartado", "no sirve", "F901_hija")
            raise AssertionError("descartó sin análisis")
        except SystemExit:
            pass
        expedientes.leccion("F900_raiz", "descartado", "regla general sin estrategia")          # sin estrategia: vale
        try:
            expedientes.sesion("F900_raiz", {"titulo": "t"})
            raise AssertionError("aceptó una sesión incompleta")
        except SystemExit:
            pass
        expedientes.sesion("F900_raiz", {"titulo": "Primera", "pedido": "«probar»", "hecho": ["midió", "probó"],
                                         "resultado": "no cumple", "decision": "sacar", "bitacora": "§1"})
        h = expedientes.historia("F900_raiz").read_text(encoding="utf-8")
        assert "## 1." in h and "Primera" in h and "- probó" in h and "§1" in h, h
        html = expedientes._md_html("# T\n\n- a **b**\n  - c `d`\n\n| x | y |\n|---|---|\n| 1 | 2 |\n\n```\nz < 3\n```", T)
        for x in ("<h2>T</h2>", "<b>b</b>", "<code>d</code>", "<th>x</th>", "<td>2</td>", "z &lt; 3"):
            assert x in html, (x, html)
        assert html.count("<ul") == html.count("</ul>") == 2, html
        assert expedientes.familias() == [] or all(not f.startswith("_") for f in expedientes.familias())
    finally:
        expedientes.LAB = viejo


if __name__ == "__main__":
    fallas = 0
    for nombre, fn in list(globals().items()):
        if nombre.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"OK    {nombre}")
            except Exception as e:
                fallas += 1
                print(f"FALLA {nombre}: {type(e).__name__}: {e}")
    sys.exit(1 if fallas else 0)
