"""Registro de criterio: generación sin duplicados, respuesta a tiempo / tarde, evaluación e informe.

Sin red y sin Telegram: `_config`, `_enviar` y la fuente de datos se reemplazan, y todo escribe en
una carpeta temporal.
"""
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from estrategias import criterio, datos, operador

H = 3_600_000
CFG = {"polling": {"active_hours_local": {"start": "07:00", "end": "22:00"}}, "telegram": {}}
ENVIADOS = []


def _preparar(horario=True):
    criterio.VIVO = Path(tempfile.mkdtemp())
    criterio._config = lambda: CFG
    criterio.en_horario = lambda cfg, local=None: horario
    ENVIADOS.clear()
    criterio._enviar = lambda cfg, texto: ENVIADOS.append(texto) or True


def _fuente_con_spring():
    """Fuente que corta el H1 real de BTC justo en una barra donde dispara un SPRING."""
    h1 = datos.cargar("1h").iloc[:20000].reset_index(drop=True)
    d1 = datos.cargar("1d").reset_index(drop=True)
    i = next(s.i for s in operador.spring_upthrust(h1) if s.tag == "SPRING|A" and s.i > 5000)
    corte_h1 = h1.iloc[i - 299:i + 1].reset_index(drop=True)
    t_fin = int(corte_h1["t"].iat[-1])
    corte_d1 = d1[d1["t"] + 86_400_000 <= t_fin + H].tail(60).reset_index(drop=True)

    def fuente(sym, tf, limite, desde_ms=None):
        return corte_h1 if tf == "1h" else corte_d1
    return fuente, i, h1


def test_generar_registra_envia_y_no_duplica():
    _preparar(horario=True)
    fuente, i, h1 = _fuente_con_spring()
    criterio.MONEDAS = ["BTCUSDT"]
    nuevas = criterio.generar(fuente=fuente)
    assert any(s["setup"] == "SPRING" for s in nuevas), nuevas
    sp = next(s for s in nuevas if s["setup"] == "SPRING")
    ref = [s for s in operador.spring_upthrust(h1) if s.i == i and s.tag.startswith("SPRING")]
    assert abs(sp["sl"] - ref[0].sl) < 1e-9 and abs(sp["tp2"] - ref[1].tp) < 1e-9
    assert sp["estado_envio"] == "enviada" and len(ENVIADOS) == len(nuevas)
    assert "/tomo " + sp["id"] in ENVIADOS[0]
    assert criterio.generar(fuente=fuente) == []                       # misma barra: nada nuevo


def test_fuera_de_horario_registra_sin_enviar():
    _preparar(horario=False)
    fuente, _, _ = _fuente_con_spring()
    criterio.MONEDAS = ["BTCUSDT"]
    nuevas = criterio.generar(fuente=fuente)
    assert nuevas and all(s["estado_envio"] == "fuera_de_horario" for s in nuevas) and not ENVIADOS


def _senal_manual(id_="S1", t_envio=1_000_000_000_000):
    criterio.agregar("senales", {"id": id_, "clave": id_, "moneda": "BTC", "simbolo": "BTCUSDT", "setup": "SPRING",
                                 "dir": 1, "sl": 95.0, "tp1": 105.0, "tp2": 112.0, "entrada_ref": 100.0,
                                 "t_barra": 0, "t_senal": H, "estado_envio": "enviada", "t_envio": t_envio})


def test_respuestas():
    _preparar()
    _senal_manual()
    t0 = 1_000_000_000
    r = criterio.registrar_respuesta("tomo", "S1", t0 + 600)
    assert "TOMO" in r and "a tiempo" in r, r
    r2 = criterio.registrar_respuesta("paso", "S1", t0 + 700)
    assert "Ya estaba registrada" in r2                                # vale la primera
    assert criterio.leer("respuestas")[0]["decision"] == "TOMO"
    _senal_manual("S2")
    assert "fuera de plazo" in criterio.registrar_respuesta("paso", "2", t0 + 2 * 3600)   # sin "S" también
    assert "No encuentro" in criterio.registrar_respuesta("tomo", "S99", t0)
    assert "Uso:" in criterio.registrar_respuesta("tomo", "", t0)


def test_evaluar_con_gestion_partida():
    _preparar()
    _senal_manual()
    filas = [(99, 100, 98, 100), (100, 106, 99, 105), (105, 113, 104, 112)] + [(112, 113, 111, 112)] * 47
    df = pd.DataFrame([dict(t=k * H, o=o, h=h, l=l, c=c, vol=1.0) for k, (o, h, l, c) in enumerate(filas)])
    res = criterio.evaluar(fuente=lambda *a, **k: df)
    assert res and res[0]["estado"] == "ok", res
    costo = 2 * 0.0006
    esperado = ((0.05 - costo) + (0.12 - costo)) / 2
    assert abs(res[0]["neto"] - esperado) < 1e-12
    assert abs(res[0]["r"] - esperado / 0.05) < 1e-9
    assert criterio.evaluar(fuente=lambda *a, **k: df) == []           # no se evalúa dos veces


def test_informe():
    _preparar()
    for k in range(12):
        criterio.agregar("senales", {"id": f"S{k}", "estado_envio": "enviada", "t_envio": 0})
        criterio.agregar("resultados", {"id": f"S{k}", "estado": "ok", "r": 1.0 if k < 6 else -1.0})
        criterio.agregar("respuestas", {"id": f"S{k}", "decision": "TOMO" if k < 6 else "PASO", "a_tiempo": True})
    out = criterio.informe()
    assert out["grupos"]["TOMO"]["n"] == 6 and out["grupos"]["PASO"]["n"] == 6
    assert out["tomo_menos_paso_r"] == 2.0 and out["p_permutacion"] < 0.01
    _preparar()
    criterio.agregar("senales", {"id": "S1", "estado_envio": "enviada"})
    assert "muestra insuficiente" in criterio.informe()["veredicto"]


def test_horario_real():
    cfg = CFG
    assert criterio.__dict__.get("en_horario")  # sigue existiendo
    import importlib
    c = importlib.reload(criterio)
    assert c.en_horario(cfg, datetime(2026, 11, 2, 10, 0))             # lunes 10:00
    assert not c.en_horario(cfg, datetime(2026, 11, 2, 23, 0))         # lunes 23:00
    assert not c.en_horario(cfg, datetime(2026, 11, 7, 10, 0))         # sábado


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
