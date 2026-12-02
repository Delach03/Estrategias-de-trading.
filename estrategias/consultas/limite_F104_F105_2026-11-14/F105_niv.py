from estrategias.catalogo import atr
from estrategias.motor import Senal
import numpy as np

FICHA = {
    "nombre": "F105_bloque_origen",
    "mecanismo": (
        "La vela contraria que cerró por encima del último máximo de swing confirmado (BOS) "
        "deja dos cohortes pagando: (a) cortos que vendían ese máximo y oferta pasiva apilada ahí, "
        "ahora en pérdida buscando el empate; (b) el comprador que originó el desplazamiento y "
        "llenó solo parte de su tamaño, con inventario pendiente en bids en reposo dentro de la "
        "banda de origen. En el retroceso vende el corto tardío y quien sale a la par. No se arbitra "
        "porque exige inmovilizar capital en una zona que puede no tocarse y la mitad de los "
        "retrocesos la atraviesan: el borde se paga con stop, no con certeza. "
        "Mejora sobre F104: la banda sin BOS no tiene demanda detrás (33 % aciertos, E −0.200 %)."
    ),
    "regla": (
        "1h, solo largos. Detectar BOS (primera barra k con c[k]>SH y c[k-1]<=SH, SH=máximo "
        "de swing confirmado con p barras a cada lado). Vela de origen b: última vela bajista "
        "antes de k con c[k]>h[b] y pierna>=d_imp*ATR. Zona=[l[b], h[b]], entrada al 50 % "
        "(e=0.50). Calidad Q 0–3 según volumen, tbuy y limpieza del BOS; Q=0 descarta. "
        "Stop=l[b]−colchón*ATR, TP=ref+2*(ref−sl), max_barras=96."
    ),
    "prediccion": (
        "n esperada 250–600 en entrenamiento alcista sumando las 8 monedas (piso 150; BOS de 1h "
        "con p=3 es frecuente y solo hay dos filtros). Aciertos 38–45 %, payoff 2R → "
        "E ≈ +0.25 a +0.35 % neto por operación, PF >= 1.25, SR/op >= 0.25. "
        "R típico 1–3 % (costo = 4–12 % de R). Duración mediana 8–40 h, ~10–15 ops por moneda "
        "y año alcista. Racha perdedora esperada ~12 (ln 400/ln(1/0.6)), hasta ~20 por "
        "correlación de las 8 monedas."
    ),
    "refuta_si": (
        "La variante e=0.00 rinde igual o mejor que e=0.50 (la banda no tiene estructura interna). "
        "Los bloques sin BOS rinden igual (cohorte atrapada no es la causa). "
        "Exceso sobre entradas al azar <= 0 pese a E positiva (es el beta del régimen alcista). "
        "La mayoría muere en SL habiendo atravesado zb (no había bids en reposo). "
        "Las zonas Q=3 no rinden mejor que Q=1 (la calidad no mide nada). "
        "n < 150 en entrenamiento, o racha perdedora muy por encima de 20 con R medio negativo."
    ),
    "tf": "1h",
    "seccion": "COMPRAS",
    "calentamiento": 300,
    "variantes": [
        {"e": 0.50, "V": 48, "d_imp": 2.0, "p": 3, "J": 10},
        {"e": 0.00, "V": 48, "d_imp": 2.0, "p": 3, "J": 10},
        {"e": 0.50, "V": 72, "d_imp": 2.5, "p": 5, "J": 10},
    ],
}


def senales(df, e, V, d_imp, p, J):
    """
    Largos en el bloque de origen de un BOS de 1h.
    Solo barras cerradas; entrada en la apertura de i+1.
    """
    o_arr = df["o"].to_numpy()
    h_arr = df["h"].to_numpy()
    l_arr = df["l"].to_numpy()
    c_arr = df["c"].to_numpy()
    vol_arr = df["vol"].to_numpy()
    tbuy_arr = df["tbuy"].to_numpy()
    a_arr = atr(df).to_numpy()
    n = len(c_arr)

    # Mediana de vol sobre las 20 barras que terminan en b-1 (sin lookahead)
    vol_med = df["vol"].rolling(20).median().shift(1).to_numpy()

    result = []
    # zones: lista de dicts con zt, zb, niv, colchn, k_born, vigencia_fin
    zones = []

    for k in range(p + 1, n):
        ck = c_arr[k]

        # --- Paso 1: matar zonas cuya estructura falló (c[k] < zb) o expiraron ---
        zones = [z for z in zones if z["vigencia_fin"] >= k and ck >= z["zb"]]

        # --- Paso 2: chequear entradas en zonas activas ---
        lk = l_arr[k]
        touched = [z for z in zones if lk <= z["niv"]]
        if touched:
            # Emitir la del k_born mayor; consumir todas las tocadas
            touched.sort(key=lambda z: z["k_born"], reverse=True)
            chosen = touched[0]
            zones = [z for z in zones if z not in touched]

            ref = ck
            sl = chosen["zb"] - chosen["colchn"] * a_arr[k]
            risk = ref - sl
            if risk > 0:
                risk_pct = risk / ref
                if 0.008 <= risk_pct <= 0.06 and risk <= 4.0 * a_arr[k]:
                    tp = ref + 2.0 * risk
                    result.append(
                        Senal(k, 1, sl=sl, tp=tp, trail=None, max_barras=96, tag="niv=%.10g" % chosen["niv"])
                    )

        # --- Paso 3: detectar BOS y crear nueva zona ---
        # 3a. Buscar SH: mayor j en [k-120, k-p] que sea pivote alto confirmado
        sh = np.nan
        j_lo = max(p, k - 120)
        j_hi = k - p  # j+p <= k (pivote confirmado en o antes de barra k)
        for j in range(j_hi, j_lo - 1, -1):
            left = j - p
            right = j + p
            if left < 0 or right >= n:
                continue
            if h_arr[j] == np.max(h_arr[left: right + 1]):
                sh = h_arr[j]
                break

        if np.isnan(sh):
            continue

        # 3b. BOS: primera barra que rompe SH por cierre
        if not (ck > sh and c_arr[k - 1] <= sh):
            continue

        # 3c. Vela de origen b: mayor b en [k-J, k-1] bajista, con pierna suficiente
        b_found = -1
        b_lo = max(0, k - J)
        for b in range(k - 1, b_lo - 1, -1):
            if c_arr[b] < o_arr[b]:  # vela bajista
                if ck > h_arr[b] and (ck - l_arr[b]) >= d_imp * a_arr[b]:
                    b_found = b
                    break

        if b_found == -1:
            continue

        b = b_found
        zt = h_arr[b]
        zb = l_arr[b]
        niv = zt - e * (zt - zb)

        # 3d. Calidad Q (0–3)
        q1 = 1 if (not np.isnan(vol_med[b]) and vol_arr[b] >= vol_med[b]) else 0

        if k > b + 1:
            seg_tbuy = np.sum(tbuy_arr[b + 1: k + 1])  # incluye barra k
            seg_vol = np.sum(vol_arr[b + 1: k + 1])
            q2 = 1 if (seg_vol > 0 and seg_tbuy / seg_vol >= 0.55) else 0
        else:
            q2 = 0

        q3 = 1 if (ck - sh) >= 0.25 * a_arr[k] else 0
        Q = q1 + q2 + q3

        if Q == 0:
            continue

        colchn = 1.0 if Q >= 2 else 1.5

        zones.append({
            "zt": zt,
            "zb": zb,
            "niv": niv,
            "colchn": colchn,
            "k_born": k,
            "vigencia_fin": k + V,
        })

    return result
