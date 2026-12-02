"""Radar diario: qué monedas se van a mover HOY más de lo normal para ellas (ronda 5, A1 y A2).

Lo único con señal fuerte que encontró el banco (IC 0,25–0,58 en entrenamiento y walk-forward).
Dice DÓNDE va a haber movimiento, no hacia dónde: es un filtro de qué mirar y una ayuda para
dimensionar stops, no una señal de entrada. La ronda 6 mostró que no rescata los setups del operador.

Cada corrida deja su predicción en `vivo/radar.jsonl` y `evaluar` la contrasta después con el rango
real del día: así el radar se valida solo, hacia adelante, sin tocar la reserva.

    python -X utf8 -B -m estrategias.radar            # ranking de hoy (velas D1 cerradas hasta ayer)
    python -X utf8 -B -m estrategias.radar --enviar   # además lo manda por Telegram
    python -X utf8 -B -m estrategias.radar evaluar    # aciertos de los días ya cerrados
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone

from . import criterio
from .ronda5 import UNIVERSO

REGISTRO = "radar"                 # vivo/radar.jsonl
TOP = 10


def calcular(fuente=criterio.klines) -> dict:
    """Puntajes de hoy con las 70 últimas velas D1 cerradas de cada moneda."""
    import pandas as pd
    filas, faltan = [], []
    for s in UNIVERSO:
        try:
            d = fuente(s + "USDT", "1d", 70)
        except Exception:
            faltan.append(s)
            continue
        if len(d) < 61:
            faltan.append(s)
            continue
        rng = (d["h"] - d["l"]) / d["o"]
        dv = d["c"] * d["vol"]
        m60 = rng.iloc[-60:].mean()
        if not m60 > 0 or not dv.iloc[-20:].mean() > 0:     # deslistada: velas planas o sin volumen
            faltan.append(s)
            continue
        filas.append({"moneda": s, "t_ultima": int(d["t"].iloc[-1]),
                      "esperado": float(0.4 * rng.iloc[-1] + 0.4 * rng.iloc[-7:].mean() + 0.2 * rng.iloc[-28:].mean()),
                      "normal": float(m60), "relativo": float(rng.iloc[-7:].mean() / m60),
                      "volumen_rel": float(dv.iloc[-1] / dv.iloc[-20:].mean())})
        time.sleep(0.1)
    df = pd.DataFrame(filas)
    viejas = df["t_ultima"] < df["t_ultima"].max()             # una deslistada devuelve velas antiguas
    faltan += df.loc[viejas, "moneda"].tolist()
    df = df[~viejas].copy()
    df["percentil"] = df["relativo"].rank(pct=True)
    df = df.sort_values("relativo", ascending=False).reset_index(drop=True)
    dia = pd.to_datetime(int(df["t_ultima"].max()), unit="ms", utc=True) + pd.Timedelta(days=1)
    return {"dia_utc": str(dia.date()), "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "monedas": len(df), "faltan": faltan, "ranking": df.to_dict("records")}


def texto(r: dict) -> str:
    lin = [f"📡 Radar {r['dia_utc']} (UTC) · {r['monedas']} monedas",
           "Más movimiento que lo normal esperado hoy:", ""]
    for k, f in enumerate(r["ranking"][:TOP], 1):
        lin.append(f"{k:>2}. {f['moneda']:<6} rango esp. {f['esperado']:.1%} (normal {f['normal']:.1%}, "
                   f"×{f['relativo']:.2f}, vol ×{f['volumen_rel']:.1f})")
    lin += ["", "Dice dónde habrá movimiento, NO hacia dónde. No es señal de entrada."]
    return "\n".join(lin)


def evaluar(fuente=criterio.klines) -> dict:
    """Para cada día registrado ya cerrado: Spearman entre `relativo` y el rango real / lo normal,
    y si la primera del ranking quedó entre las 5 que más se movieron (al azar ≈ 5/40)."""
    import pandas as pd
    regs = criterio.leer(REGISTRO)
    hoy = datetime.now(timezone.utc).date().isoformat()
    out = []
    for r in regs:
        if r["dia_utc"] >= hoy or any(o["dia_utc"] == r["dia_utc"] for o in out):
            continue
        t0 = int(pd.Timestamp(r["dia_utc"], tz="UTC").timestamp() * 1000)
        real = {}
        for f in r["ranking"]:
            try:
                d = fuente(f["moneda"] + "USDT", "1d", 1, t0)
            except Exception:
                continue
            if len(d) and int(d["t"].iloc[0]) == t0:
                real[f["moneda"]] = (d["h"].iloc[0] - d["l"].iloc[0]) / d["o"].iloc[0] / f["normal"]
        rk = pd.DataFrame([{"m": f["moneda"], "pred": f["relativo"], "real": real.get(f["moneda"])}
                           for f in r["ranking"]]).dropna()
        if len(rk) < 20:
            continue
        ic = float(rk["pred"].rank().corr(rk["real"].rank()))
        top5 = set(rk.nlargest(5, "real")["m"])
        out.append({"dia_utc": r["dia_utc"], "n": len(rk), "ic": ic,
                    "primera_en_top5": rk.loc[rk["pred"].idxmax(), "m"] in top5})
    return {"dias": len(out), "ic_medio": (sum(o["ic"] for o in out) / len(out)) if out else None,
            "top5": (sum(bool(o["primera_en_top5"]) for o in out) / len(out)) if out else None, "detalle": out}


def main() -> int:
    args = sys.argv[1:]
    if args[:1] == ["evaluar"]:
        e = evaluar()
        print(f"Días evaluados: {e['dias']}")
        if e["dias"]:
            print(f"IC medio {e['ic_medio']:.3f} (backtest 0,25–0,36) · primera en top-5 {e['top5']:.0%} "
                  f"(backtest 44–48%, azar ~13%)")
        return 0
    r = calcular()
    print(texto(r))
    if not any(x["dia_utc"] == r["dia_utc"] for x in criterio.leer(REGISTRO)):
        criterio.agregar(REGISTRO, r)
    if "--enviar" in args:
        ok = criterio._enviar(_cfg(), texto(r))
        print("enviado" if ok else "error al enviar")
    return 0


def _cfg() -> dict:
    import json
    return json.loads(criterio.CONFIG_MONITOR.read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.exit(main())
