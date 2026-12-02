"""Motor, métricas y registro sobre barras armadas a mano: cada caso tiene el resultado calculado a mano."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from estrategias import metricas, registro
from estrategias.motor import Senal, simular

Q = 900_000
COSTO = 2 * (0.0005 + 0.0001)


def barras(*ohlc):
    return pd.DataFrame([dict(t=k * Q, o=o, h=h, l=l, c=c) for k, (o, h, l, c) in enumerate(ohlc)])


def cerca(a, b, tol=1e-12):
    assert abs(a - b) <= tol, (a, b)


def test_tp_largo():
    df = barras((99, 100, 98, 100), (100, 105, 97, 104), (104, 111, 103, 108))
    op = simular(df, [Senal(0, 1, sl=95, tp=110)]).iloc[0]
    assert (op.i_entrada, op.i_salida, op.motivo) == (1, 2, "TP")
    cerca(op.entrada, 100)
    cerca(op.bruto, 0.10)
    cerca(op.neto, 0.10 - COSTO)
    cerca(op.r, (0.10 - COSTO) / 0.05)


def test_sl_antes_que_tp_en_barra_ambigua():
    df = barras((99, 100, 98, 100), (100, 112, 94, 101))
    op = simular(df, [Senal(0, 1, sl=95, tp=110)]).iloc[0]
    assert op.motivo == "SL"
    cerca(op.salida, 95)


def test_hueco_a_traves_del_stop_sale_en_la_apertura():
    df = barras((99, 100, 98, 100), (100, 101, 99, 100), (90, 92, 88, 91))
    op = simular(df, [Senal(0, 1, sl=95)]).iloc[0]
    assert (op.motivo, op.i_salida) == ("SL", 2)
    cerca(op.salida, 90)


def test_corto_tp():
    df = barras((101, 102, 100, 100), (100, 101, 96, 97), (97, 98, 89, 90))
    op = simular(df, [Senal(0, -1, sl=105, tp=90)]).iloc[0]
    assert op.motivo == "TP"
    cerca(op.bruto, 0.10)


def test_cierre_por_vigencia():
    df = barras((99, 100, 98, 100), (100, 101, 99, 100.5), (100.5, 102, 100, 101), (101, 103, 100, 102))
    op = simular(df, [Senal(0, 1, sl=90, max_barras=2)]).iloc[0]
    assert (op.motivo, op.i_salida) == ("TIEMPO", 2)
    cerca(op.salida, 101)


def test_trailing_usa_la_barra_anterior():
    # barra 1 llega a 110 -> stop sube a 105 recién para la barra 2, que toca 104
    df = barras((99, 100, 98, 100), (100, 110, 99, 109), (109, 109, 104, 106))
    op = simular(df, [Senal(0, 1, sl=95, trail=5)]).iloc[0]
    assert (op.motivo, op.i_salida) == ("TRAIL", 2)
    cerca(op.salida, 105)


def test_trailing_no_se_mueve_con_la_barra_en_curso():
    # dentro de la barra 1 el máximo es 110 y el mínimo 104: con el stop todavía en 95, sigue abierta
    df = barras((99, 100, 98, 100), (100, 110, 104, 109))
    op = simular(df, [Senal(0, 1, sl=95, trail=5)]).iloc[0]
    assert op.motivo == "FIN"


def test_funding_largo_paga():
    df = barras((99, 100, 98, 100), (100, 101, 99, 100), (100, 111, 99, 110))
    f = pd.DataFrame({"t": [Q // 2, Q + 1, 5 * Q], "rate": [0.01, 0.0001, 0.02]})
    op = simular(df, [Senal(0, 1, sl=90, tp=110)], funding=f).iloc[0]
    cerca(op.funding, 0.0001)            # solo la liquidación entre entrada y salida
    cerca(op.neto, 0.10 - COSTO - 0.0001)


def test_senales_superpuestas_se_ignoran():
    df = barras((99, 100, 98, 100), (100, 101, 99, 100), (100, 111, 99, 110), (110, 111, 109, 110),
                (110, 111, 109, 110))
    ops = simular(df, [Senal(0, 1, sl=90, tp=110), Senal(1, 1, sl=90), Senal(2, -1, sl=120, max_barras=1)])
    assert list(ops.i_senal) == [0, 2], ops   # la de i=1 cae con la primera abierta; la de i=2 entra en 3
    assert ops.iloc[1].i_entrada == 3


def test_apertura_del_otro_lado_del_stop_no_opera():
    df = barras((99, 100, 98, 100), (94, 95, 93, 94))
    assert simular(df, [Senal(0, 1, sl=95)]).empty


def test_metricas_a_mano():
    ops = pd.DataFrame({"neto": [0.02, -0.01, -0.01, 0.03, -0.02], "bruto": [0.02] * 5,
                        "costos": [0.001] * 5, "i_entrada": [0] * 5, "i_salida": [1] * 5,
                        "t_entrada": [0] * 5})
    r = metricas.resumen(ops)
    cerca(r["pf"], 0.05 / 0.04)
    cerca(r["max_dd"], 0.02)             # pico 0.02 -> valle 0.00
    assert r["racha_perdedora"] == 2


def test_deflated_sharpe():
    cerca(metricas.psr(0.0, 100, 0.0, 3.0), 0.5)
    assert metricas.sr_umbral(1, 0.01) == 0.0
    assert metricas.sr_umbral(100, 0.01) > metricas.sr_umbral(10, 0.01) > 0
    sr = 0.2
    assert metricas.dsr(sr, 200, 0, 3, 50, 0.01) < metricas.psr(sr, 200, 0, 3)


def test_tramo_90d_no_mira_el_futuro():
    d1 = pd.DataFrame({"t": [k * 86_400_000 for k in range(200)], "c": [100.0] * 100 + [200.0] * 100})
    # entrada al final del día 100: la última D1 cerrada es la 99 (c=100) -> LATERAL, aunque la 100 cierre en 200
    t = pd.Series([100 * 86_400_000 + 3_600_000])
    assert metricas.tramo_90d(t, d1).iloc[0] == "LATERAL"
    t2 = pd.Series([101 * 86_400_000])   # ahora la D1 100 ya cerró en 200 contra la 10 en 100
    assert metricas.tramo_90d(t2, d1).iloc[0] == "ALCISTA"


def test_registro_alimenta_el_deflated_sharpe():
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / "r.csv"
        for k, sr in enumerate([0.05, 0.10, 0.30]):
            registro.registrar("SX", {"n": k}, "wf", "2024-01", "2025-06", 0.0001,
                               {"n": 150, "expectativa": 0.001, "pf": 1.2, "sr": sr, "asimetria": 0,
                                "curtosis": 3}, ruta=ruta)
        assert len(registro.intentos("SX", ruta)) == 3
        r = {"n": 150, "sr": 0.30, "asimetria": 0.0, "curtosis": 3.0}
        assert registro.dsr_con_registro("SX", r, ruta) < metricas.psr(0.30, 150, 0, 3)


if __name__ == "__main__":
    fallas = 0
    for nombre, fn in list(globals().items()):
        if nombre.startswith("test_"):
            try:
                fn()
                print(f"ok    {nombre}")
            except Exception as e:
                fallas += 1
                print(f"FALLA {nombre}: {e!r}")
    sys.exit(1 if fallas else 0)
