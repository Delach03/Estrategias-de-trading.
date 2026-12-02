from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np
import pandas as pd

FICHA = {
    "nombre": "F139_manos_opuestas",
    "mecanismo": (
        "En un lateral, el extremo del rango es donde la cuenta minorista apalancada entra "
        "convencida de la ruptura (largos_cuentas sube) mientras los top traders por tamaño "
        "(largos_top_posicion) reducen esa cohorte. El pinchazo fallido (mecha que supera el "
        "extremo de W barras y cierra adentro) confirma que el empuje fue el último "
        "comprador/vendedor del lado equivocado. La divergencia D mide el movimiento DIFERENCIAL "
        "de las dos cohortes en K barras, normalizado por su propio desvío histórico rodante de "
        "180 barras. Perdedor: la cuenta nueva, al peor precio del rango, con el stop en la "
        "mecha; su salida o liquidación impulsa el retorno al medio del rango. "
        "Calendario macro: la regla NO lo mira. Lo que mide dura un día (K=6 barras de "
        "divergencia); las ventanas FOMC/IPC/empleo son de 1-2 barras y filtrarlas recortaría "
        "muestra sin tocar el mecanismo."
    ),
    "regla": (
        "RANGO 4h, dos lados: en la barra que pincha el extremo de W barras y cierra adentro, "
        "si D (cambio diferencial de largos_top_posicion menos largos_cuentas en K barras) "
        "supera u sigmas de su desvío rodante en el sentido correcto, y Q >= 1 marcas de "
        "calidad, entrar en la apertura siguiente con stop detrás del AEL y tp en el centro "
        "del rango."
    ),
    "prediccion": (
        "E > +0.25% por operación neta en las 8 monedas; aciertos ~38% con payoff ~2.0 R "
        "(tp al medio del rango contra R de 1-2 ATR); ~6-7 operaciones por moneda y año; "
        "racha perdedora esperada ~10, hasta ~14 por correlación entre monedas. "
        "n esperada ~85-110 operaciones en entrenamiento (4h, LATERAL)."
    ),
    "refuta_si": (
        "Invertir el signo de D (entrar del lado del tamaño) da expectativa igual o mejor; "
        "o racha perdedora muy por encima de ~11 con R medio negativo; "
        "o la expectativa viene de una sola moneda (C9 <= 2 de 8)."
    ),
    "tf": "4h",
    "seccion": "RANGO",
    "calentamiento": 320,
    "variantes": [
        {"W": 120, "K": 6,  "u": 0.15, "trail_k": 0.0},
        {"W": 120, "K": 6,  "u": 0.15, "trail_k": 2.0},
        {"W": 90,  "K": 6,  "u": 0.15, "trail_k": 0.0},
        {"W": 120, "K": 12, "u": 0.40, "trail_k": 0.0},
    ],
    "deriva_de": "F008_cohortes",
    "fuente": "_fuentes/positioning - Virtual Barrels Quant Talk Ep 4 Follow the Crowd or Fade Extremes.txt",
}


def senales(df, W, K, u, trail_k):
    """df: t (ms), o, h, l, c, vol, tbuy, largos_top_posicion, largos_cuentas, ...
    Se ejecuta en la apertura de i+1; solo barras cerradas hasta i."""
    c    = df["c"]
    h    = df["h"]
    l    = df["l"]
    vol  = df["vol"]
    tbuy = df["tbuy"]
    ltp  = df["largos_top_posicion"]
    lcu  = df["largos_cuentas"]

    a = atr(df)

    # Rango vigente: usa solo barras cerradas anteriores a i
    techo = h.rolling(W).max().shift(1)
    piso  = l.rolling(W).min().shift(1)
    medio = piso + 0.5 * (techo - piso)

    # Divergencia de cohortes (familia b)
    D = (ltp - ltp.shift(K)) - (lcu - lcu.shift(K))
    s = D.rolling(180).std().shift(1)

    # Volumen relativo
    vol_med = vol.rolling(20).median()

    # Expansión ATR: ATR(14) / ATR(50) > 1.30
    prev_c = c.shift(1)
    tr = pd.concat([
        h - l,
        (h - prev_c).abs(),
        (l - prev_c).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    atr50 = tr.rolling(50).mean()
    expansion = ((atr14 / atr50) > 1.30).fillna(False)

    cn     = c.to_numpy()
    hn     = h.to_numpy()
    ln     = l.to_numpy()
    an     = a.to_numpy()
    tecn   = techo.to_numpy()
    pion   = piso.to_numpy()
    medn   = medio.to_numpy()
    Dn     = D.to_numpy()
    sn     = s.to_numpy()
    vol_n  = vol.to_numpy()
    vm_n   = vol_med.to_numpy()
    tbuy_n = tbuy.to_numpy()
    exp_n  = expansion.to_numpy()

    out = []
    n = len(cn)
    for i in range(2, n):
        ai = an[i]
        if np.isnan(ai) or ai <= 0:
            continue

        ci  = cn[i]
        hi  = hn[i]
        li  = ln[i]
        tc  = tecn[i]
        pi  = pion[i]
        mi  = medn[i]
        Di  = Dn[i]
        si_ = sn[i]

        if np.isnan(tc) or np.isnan(pi) or np.isnan(mi):
            continue
        if np.isnan(Di) or np.isnan(si_) or si_ <= 0:
            continue

        # Gatillo de precio (familia a): pinchazo fallido
        short_trig = (hi > tc) and (ci < tc)
        long_trig  = (li < pi) and (ci > pi)

        if not short_trig and not long_trig:
            continue

        # Divergencia de cohortes (familia b)
        if short_trig and not (Di <= -u * si_):
            continue
        if long_trig and not (Di >= u * si_):
            continue

        # Calidad Q (3 marcas)
        rng_i = hi - li
        if rng_i <= 0:
            continue
        vol_i = vol_n[i]
        vm_i  = vm_n[i]
        tb_i  = tbuy_n[i]
        if np.isnan(vol_i) or np.isnan(vm_i) or vm_i <= 0 or vol_i <= 0:
            continue
        if np.isnan(tb_i):
            continue

        cierre_rel = (ci - li) / rng_i
        vol_rel    = vol_i / vm_i
        tb         = tb_i / vol_i

        if short_trig:
            q = int(cierre_rel <= 0.40) + int(vol_rel >= 1.2) + int(tb >= 0.50)
        else:
            q = int(cierre_rel >= 0.60) + int(vol_rel >= 1.2) + int(tb <= 0.50)

        if q == 0:
            continue

        # Colchón: 1.5×ATR si Q==1 o hay expansión; 1.0×ATR si Q>=2 sin expansión
        colch = 1.5 * ai if (q == 1 or bool(exp_n[i])) else 1.0 * ai

        # AEL y stop estructural
        if short_trig:
            ael = max(hn[i - 2], hn[i - 1], hi)
            sl  = ael + colch
        else:
            ael = min(ln[i - 2], ln[i - 1], li)
            sl  = ael - colch

        tp = mi

        R = abs(ci - sl)
        if np.isnan(R) or R <= 0:
            continue

        # Rechazos en el orden del plan
        if R < 1.0 * ai or R > 5.0 * ai:
            continue
        if ci > 0 and (R / ci) < 0.010:
            continue
        if abs(tp - ci) < R:
            continue
        if short_trig and tp >= ci:
            continue
        if long_trig and tp <= ci:
            continue

        trail = float(trail_k * ai) if trail_k > 0 else None
        direc = -1 if short_trig else 1

        out.append(Senal(
            int(i),
            direc,
            sl=float(sl),
            tp=float(tp),
            trail=trail,
            max_barras=60,
            tag="F139",
        ))

    return out
