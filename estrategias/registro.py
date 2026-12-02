"""Registro de intentos (spec §6.4): cada variante corrida queda acá, gane o pierda.

El Deflated Sharpe castiga por la cantidad de variantes probadas. Si una variante no se registra, el
castigo es menor de lo que debería y el ganador parece mejor de lo que es. Por eso `registrar` va
dentro de la misma función que corre el backtest, no como un paso aparte que se pueda olvidar.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import metricas

REGISTRO = Path(__file__).resolve().parent / "registro_intentos.csv"
CAMPOS = ["fecha_utc", "estrategia", "params", "tramo", "desde", "hasta", "desliz", "n",
          "expectativa", "pf", "sr", "asimetria", "curtosis", "nota"]


def registrar(estrategia: str, params: dict, tramo: str, desde: str, hasta: str, desliz: float,
              r: dict, nota: str = "", ruta: Path = REGISTRO) -> None:
    nuevo = not ruta.is_file()
    with ruta.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        if nuevo:
            w.writeheader()
        w.writerow({
            "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "estrategia": estrategia, "params": json.dumps(params, sort_keys=True), "tramo": tramo,
            "desde": desde, "hasta": hasta, "desliz": desliz, "n": r.get("n", 0),
            **{k: r.get(k, "") for k in ("expectativa", "pf", "sr", "asimetria", "curtosis")},
            "nota": nota,
        })


def intentos(estrategia: str, ruta: Path = REGISTRO) -> pd.DataFrame:
    if not ruta.is_file():
        return pd.DataFrame(columns=CAMPOS)
    df = pd.read_csv(ruta)
    return df[df["estrategia"] == estrategia]


def dsr_con_registro(estrategia: str, r: dict, ruta: Path = REGISTRO, tramo: str | None = None) -> float:
    """Deflated Sharpe de `r` usando como N y Var[SR] TODAS las variantes registradas de la estrategia.

    `tramo` restringe a las corridas de ese tramo: un SR de entrenamiento y uno de walk-forward no son
    dos intentos de la misma pregunta.
    """
    previos = intentos(estrategia, ruta)
    if tramo is not None:
        previos = previos[previos["tramo"] == tramo]
    srs = pd.to_numeric(previos["sr"], errors="coerce").dropna()
    n_int = max(1, len(srs))
    var = float(srs.var(ddof=1)) if len(srs) > 1 else 0.0
    return metricas.dsr(r["sr"], r["n"], r["asimetria"], r["curtosis"], n_int, var)
