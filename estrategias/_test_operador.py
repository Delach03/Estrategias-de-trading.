"""Reglas del operador: gestión partida calculada a mano y no-lookahead de los 4 setups sobre datos reales."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from estrategias import datos, operador
from estrategias.motor import Senal, verificar_sin_lookahead

Q = 3_600_000
COSTO = 2 * (0.0005 + 0.0001)


def barras(*ohlc):
    return pd.DataFrame([dict(t=k * Q, o=o, h=h, l=l, c=c, vol=1.0) for k, (o, h, l, c) in enumerate(ohlc)])


def cerca(a, b, tol=1e-12):
    assert abs(a - b) <= tol, (a, b)


def test_mitad_a_1R_y_mitad_al_objetivo():
    # largo en 100, SL 95 (1R = 5). A sale en 105; B sigue hasta el objetivo 112
    df = barras((99, 100, 98, 100), (100, 106, 99, 105), (105, 113, 104, 112))
    s = operador._par(0, 1, 100.0, 95.0, 112.0, "SPRING")
    op = operador.simular_partida(df, s).iloc[0]
    assert (op.motivo_a, op.motivo) == ("TP", "TP")
    cerca(op.neto, ((0.05 - COSTO) + (0.12 - COSTO)) / 2)


def test_objetivo_mas_cerca_que_1R_sale_todo_a_1R():
    s = operador._par(0, 1, 100.0, 95.0, 103.0, "SPRING")
    assert s[0].tp == s[1].tp == 105.0


def test_stop_se_lleva_las_dos_mitades():
    df = barras((99, 100, 98, 100), (100, 101, 94, 95))
    op = operador.simular_partida(df, operador._par(0, 1, 100.0, 95.0, 112.0, "SPRING")).iloc[0]
    assert (op.motivo_a, op.motivo) == ("SL", "SL")
    cerca(op.neto, -0.05 - COSTO)


def test_dos_setups_en_la_misma_barra_no_se_cruzan():
    df = barras((99, 100, 98, 100), (100, 106, 99, 105), (105, 113, 104, 112))
    s = operador._par(0, 1, 100.0, 95.0, 112.0, "SPRING") + operador._par(0, -1, 100.0, 120.0, 90.0, "UPTHRUST")
    ops = operador.simular_partida(df, s)
    assert list(ops["setup"]) == ["SPRING"]


def test_sin_lookahead_en_datos_reales():
    h1 = datos.cargar("1h").iloc[:12000].reset_index(drop=True)
    d1 = datos.cargar("1d")
    for nombre, fn in (("spring_upthrust", operador.spring_upthrust), ("ruptura", operador.ruptura),
                       ("techo_mayor", lambda x: operador.techo_mayor(x, d1))):
        p = verificar_sin_lookahead(fn, h1, cortes_al_azar=8)
        assert p == [], (nombre, p[:2])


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
