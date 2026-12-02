# Arma PANEL_LABORATORIO_2026-11-06.xlsx — solo ENTRENAMIENTO 2020-2023 (WF ciego)
import json, re, glob, collections, math
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule

BASE = "G:/Mi unidad/Claude/Conexión Claude a Trading View/codex_v41/estrategias/"
OUT = BASE + "PANEL_LABORATORIO_2026-11-06.xlsx"
rs = {}
for l in open(BASE + "vivo/banco.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("veredicto") in ("PASA", "NO_PASA"):
        rs[r["nombre"]] = r


def raiz(n):
    seen = set()
    while rs.get(n, {}).get("deriva_de") in rs and n not in seen:
        seen.add(n); n = rs[n]["deriva_de"]
    return rs.get(n, {}).get("deriva_de") or n


cat = json.load(open(BASE + "vivo/catalogo.json", encoding="utf-8"))
obs = {e["nombre"] for e in cat if e.get("via") == "observacion"}
ciego = json.load(open(BASE + "ciego.json", encoding="utf-8"))
gastada = set(ciego["reserva_gastada"]); visto = set(ciego["wf_visto"])
fam = {n: raiz(n) for n in rs}


def fallas(n):
    return [k for k, v in rs[n]["tramos"]["entrenamiento"]["criterios"].items() if k != "sobrevive" and v is False]


F = "Arial"
H = Font(name=F, bold=True, color="FFFFFF"); HF = PatternFill("solid", fgColor="1F3864")
B = Font(name=F); BB = Font(name=F, bold=True); T = Font(name=F, bold=True, size=14)
BLUE = Font(name=F, color="0000FF"); YEL = PatternFill("solid", fgColor="FFFF00")
OK = PatternFill("solid", fgColor="C6EFCE"); BAD = PatternFill("solid", fgColor="FFC7CE"); MID = PatternFill("solid", fgColor="FFEB9C")
ACT = PatternFill("solid", fgColor="D9E1F2")
thin = Side(style="thin", color="BFBFBF"); BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
WR = Alignment(wrap_text=True, vertical="top")


def hdr(ws, row, cols):
    for j, c in enumerate(cols, 1):
        x = ws.cell(row, j, c); x.font = H; x.fill = HF; x.border = BOX
        x.alignment = Alignment(wrap_text=True, vertical="center")


def widths(ws, ws_w):
    for j, w in enumerate(ws_w, 1):
        ws.column_dimensions[get_column_letter(j)].width = w


def put(ws, row, vals, font=B, fmt=None):
    for j, v in enumerate(vals, 1):
        x = ws.cell(row, j, v); x.font = font; x.border = BOX; x.alignment = WR
        if fmt and j in fmt:
            x.number_format = fmt[j]


def nota(ws, row, txt, font=B, ncol=8, h=32):
    c = ws.cell(row, 1, txt); c.font = font; c.alignment = WR
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=ncol)
    ws.row_dimensions[row].height = h


wb = Workbook()

# ---------------------------------------------------------------- 1. LEEME_GEMINI
ws = wb.active; ws.title = "LEEME_GEMINI"
L = [
    ("INSTRUCCIONES PARA GEMINI — Laboratorio CODEX (6-nov-2026)", "t"),
    ("Pasale a Gemini el archivo entero y decile: «Leé la hoja LEEME_GEMINI y seguila». Es la única hoja con instrucciones; las demás son datos de apoyo.", ""),
    ("", ""),
    ("1. TU ROL", "b"),
    ("Sos un investigador cuantitativo que PROPONE hipótesis de trading para un banco de pruebas automático. Otro sistema (el banco) las juzga con reglas fijas. Tu trabajo es la idea, su razón económica y el código de señales. No probás, no juzgás y no tocás el sistema.", ""),
    ("", ""),
    ("2. QUÉ PASÓ HASTA AHORA (hojas Diagnostico, Hipotesis, Familias)", "b"),
    ("59 hipótesis juzgadas, 0 aprobadas. Todas fallan C3 (Deflated Sharpe). 11 fallan SOLO C3: tienen ventaja en entrenamiento, pero no alcanza para descartar la suerte después de 276 intentos. La vara pide Sharpe_por_operación × √n ≥ ~4,5. Con Sharpe/op 0,10 hacen falta ~2.000 operaciones; con 0,20, ~500.", ""),
    ("Conclusión: no faltan ideas; las ventajas son chicas y cada variante extra sube la vara para todas. Por eso ahora se piden MENOS variantes y MÁS información (confluencia real) por hipótesis.", ""),
    ("", ""),
    ("3. REGLAS OBLIGATORIAS (si rompés una, la hipótesis se descarta sin juzgar)", "b"),
    ("R1. Temporalidad FIJA: 1h (\"tf\": \"1h\"). No propongas 4h ni 1d: es decisión del operador.", ""),
    ("R2. Sección obligatoria: COMPRAS (solo largos; se juzga con BTC 90 d > +15%), VENTAS (solo cortos; BTC 90 d < −15%) o RANGO (ambos lados; BTC 90 d entre −15% y +15%). Nunca cruzar el mercado.", ""),
    ("R3. MÁXIMO 2 VARIANTES por hipótesis: la principal y una vecina (para medir la meseta, C5). Antes se usaban 4: cada variante es un intento más y sube la vara del DSR para todas.", ""),
    ("R4. Muestra: declarar en 'prediccion' la n esperada en entrenamiento (8 monedas, 2020-2023) y el Sharpe por operación esperado. Comprobá en la hoja Diagnostico que llega a la vara: n ≥ (4,5 / SR_op)². COMPRAS: mínimo 150 operaciones. Si no llega, no la escribas.", ""),
    ("R5. Confluencia REAL, no falsa (hoja Confluencias): cada filtro tiene que venir de una FILA DISTINTA del mapa de eventos. 'Spring + liquidity sweep + falso quiebre' es UN evento con tres nombres, no tres confirmaciones. Máximo 2 filtros además del gatillo.", ""),
    ("R6. Solo los datos de la hoja Datos. No hay otros (nada de libro de órdenes, footprint, noticias ni on-chain). Desde el 6-nov cada moneda trae también las columnas btc_* del futuro perpetuo BTCUSDT de Binance en la misma barra; BTC siempre del perpetuo, nunca spot ni índices (regla del operador).", ""),
    ("R6b. Desde el 6-nov el nulo (C8, C9) paga funding igual que la estrategia real. Los resultados de antes se calcularon sin eso.", ""),
    ("R7. Solo podés razonar con 2020-2023. NO pidas, leas ni uses resultados de 2024 en adelante. En banco.jsonl ignorá todo lo que diga 'walkforward'. Este Excel ya no los trae, a propósito.", ""),
    ("R8. No repetir mecanismos ya probados (hoja Hipotesis, columna Mecanismo). Si es hija de otra, poné 'deriva_de' y cambiá el MECANISMO (otro dato que mide la misma cohorte, otra salida, un filtro con razón económica). Cambiar umbrales o ventanas NO es una hipótesis nueva.", ""),
    ("R9. Costo ida y vuelta 0,12% + deslizamiento. En 1h se come las ventajas chicas: apuntá a E neta ≥ +0,30% por operación o a duraciones medias de 12 h o más.", ""),
    ("R10. Las predicciones (E, n, Sharpe/op, en cuántas de 8 monedas) se escriben ANTES. No se corrigen después de ver el resultado.", ""),
    ("R11. Monedas: son las 8 de siempre y no se proponen otras. Se mueven con BTC (valen por ~1,8 independientes, hoja Monedas): que algo funcione 'en todas las monedas' no es una confirmación fuerte. La razón económica tiene que sostenerse sola.", ""),
    ("", ""),
    ("4. QUÉ PEDIMOS ESTA VEZ", "b"),
    ("Tarea A — 3 hipótesis como máximo: (a) una COMPRAS, porque la cartera C01 (hoja Cartera) no tiene ninguna; (b) las otras, con mecanismos distintos de F008, F025, F049 y F053 (hoja Correlacion), para que la cartera diversifique. Preferí eventos poco explorados (verdes en la hoja Confluencias).", ""),
    ("Tarea B — opcional: si ves una regla mejor para armar una cartera (cómo elegir miembros y pesos SIN mirar resultados), escribila en palabras. Se pre-registra antes de calcularla.", ""),
    ("", ""),
    ("5. FORMATO DE ENTREGA (un archivo .py por hipótesis, igual a los G006/G007/G010 que ya hiciste)", "b"),
    ("FICHA = { 'nombre': 'G0xx_<palabra>', 'seccion', 'deriva_de' (o None), 'mecanismo' (quién pierde y por qué no se arbitra), 'regla' (en palabras, reproducible), 'confluencia': [{'evento': <fila del mapa>, 'medida': <columna o cálculo>}, ...], 'prediccion' (n, E, SR_op, monedas), 'refuta_si', 'tf': '1h', 'calentamiento', 'variantes': [principal, vecina] }", ""),
    ("def senales(df, **params) -> list[Senal]  con  Senal(i, dir, sl=, tp=, trail=None, max_barras=, tag=). Solo puede mirar barras ≤ i (nada del futuro). Usá estrategias.catalogo.atr y las columnas de la hoja Datos.", ""),
    ("Guardá los archivos SOLO en estrategias/revision_externa/. Nunca en hipotesis/ (ahí la fábrica los usaría sola) y nunca mientras la fábrica esté corriendo (preguntale al operador). No escribas código del banco, papel, árbitro, motor ni métricas.", ""),
    ("", ""),
    ("6. CÓMO SE JUZGA (para que sepas qué se va a medir)", "b"),
    ("C1 muestra ≥ 100 ops · C2 E > 0 y PF ≥ 1,15 · C3 Deflated Sharpe ≥ 0,95 · C4 gana en su régimen · C5 la variante vecina también gana · C6 sigue positiva con deslizamiento triple · C8 le gana a entradas al azar de la misma dirección y régimen (p < 0,05) · C9 le gana al azar en ≥ 6 de 8 monedas. Si cumple todo menos C3, entra a papel en observación (máx. 5) y se valida hacia adelante.", ""),
]
ws.column_dimensions["A"].width = 160
for i, (t, st) in enumerate(L, 1):
    c = ws.cell(i, 1, t); c.alignment = WR; c.font = {"t": T, "b": BB, "": B}[st]

# ---------------------------------------------------------------- 2. Diagnostico
ws = wb.create_sheet("Diagnostico")
ws["A1"] = "Diagnóstico — por qué ninguna pasó (solo entrenamiento 2020-2023)"; ws["A1"].font = T
c = collections.Counter(); solo = 0
for n in rs:
    f = fallas(n)
    for k in f:
        c[k] += 1
    solo += f == ["C3_deflated_sharpe"]
hdr(ws, 3, ["Criterio", "Hipótesis que lo fallan", "% del total"])
nombres = {"C1_muestra": "C1 muestra ≥ 100", "C2_rentabilidad": "C2 E > 0 y PF ≥ 1,15", "C3_deflated_sharpe": "C3 Deflated Sharpe",
           "C4_regimen": "C4 régimen", "C5_meseta": "C5 meseta (variantes)", "C6_costos": "C6 costos ×3",
           "C8_nulo": "C8 le gana al azar", "C9_replica": "C9 ≥ 6 de 8 monedas"}
row = 4
for k in ["C3_deflated_sharpe", "C8_nulo", "C2_rentabilidad", "C9_replica", "C6_costos", "C5_meseta", "C4_regimen", "C1_muestra"]:
    put(ws, row, [nombres[k], c[k], f"=B{row}/$B$13"], fmt={3: "0%"}); row += 1
put(ws, 13, ["Total juzgadas", len(rs), None], font=BB)
put(ws, 14, ["Fallan SOLO C3", solo, "=B14/B13"], font=BB, fmt={3: "0%"})
ws["A16"] = "La vara del DSR"; ws["A16"].font = BB
put(ws, 17, ["Intentos contados (entrenamiento)", 276, "Fuente: banco._intentos('entrenamiento') al 6-nov. Sube con cada variante juzgada."])
ws["B17"].font = BLUE
put(ws, 18, ["Vara t (Sharpe/op × √n), aprox.", 4.52, "≈ 2,87 (lo que la mejor de 276 logra por suerte) + 1,65 (PSR 95%). Supone asimetría y curtosis normales."])
ws["B18"].font = BLUE; ws["B18"].fill = YEL
hdr(ws, 20, ["Sharpe por operación (editable)", "Operaciones necesarias (8 monedas)", "Ops por moneda y año (4 años)"])
for i, sr in enumerate([0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]):
    rr = 21 + i
    put(ws, rr, [sr, f"=($B$18/A{rr})^2", f"=B{rr}/8/4"], fmt={1: "0.00", 2: "#,##0", 3: "#,##0"})
    ws.cell(rr, 1).font = BLUE
nota(ws, 30, "Lectura: con Sharpe/op 0,10 cada moneda tendría que operar ~64 veces por año durante 4 años, solo dentro de su sección. Menos variantes = menos intentos = vara más baja para todas. Azul = dato editable; amarillo = supuesto clave.", ncol=3, h=45)
nota(ws, 31, "Prueba de que el filtro no es injusto: las familias F017 y F034 (las que más se acercaron, DSR hasta 0,73) se abrieron en la reserva 2025-07 → 2026-11 con reglas fijadas antes, y se cayeron las dos.", ncol=3, h=45)
widths(ws, [40, 34, 70])

# ---------------------------------------------------------------- 3. Hipotesis
ws = wb.create_sheet("Hipotesis")
cols = ["Nombre", "Familia (raíz)", "Sección", "n", "E neta/op", "PF", "Aciertos", "Sharpe/op", "t = SR·√n", "p vs azar", "DSR",
        "Monedas sobre azar", "Variantes", "Criterios que falla", "Estado", "Mecanismo (primeros 400 caracteres)"]
hdr(ws, 1, cols)
row = 2
for n in sorted(rs):
    r = rs[n]; t = r["tramos"]["entrenamiento"]; s = t.get("resumen", {})
    f = [k.split("_")[0] for k in fallas(n)]
    est = []
    if n in obs: est.append("OBSERVACIÓN (papel)")
    if fam[n] in gastada or n in gastada: est.append("reserva gastada")
    if fam[n] in visto or n in visto: est.append("WF visto")
    put(ws, row, [n, fam[n], r.get("seccion") or "-", s.get("n"), s.get("expectativa"), s.get("pf"), s.get("aciertos"), s.get("sr"),
                  f"=IFERROR(H{row}*SQRT(D{row}),\"\")", t.get("p_nulo"), t.get("dsr"), t.get("monedas_sobre_nulo"),
                  len(t.get("otras_variantes") or []) + 1, ", ".join(f) or "ninguno", " · ".join(est), (r.get("mecanismo") or "")[:400]],
        fmt={5: "0.00%", 6: "0.00", 7: "0%", 8: "0.000", 9: "0.00", 10: "0.000", 11: "0.00"})
    ws.cell(row, 14).fill = OK if f == ["C3"] else (MID if len(f) <= 3 else BAD)
    row += 1
ws.freeze_panes = "B2"; ws.auto_filter.ref = f"A1:P{row - 1}"
ws.conditional_formatting.add(f"E2:E{row - 1}", ColorScaleRule(start_type="num", start_value=-0.01, start_color="F8696B",
                                                              mid_type="num", mid_value=0, mid_color="FFFFFF",
                                                              end_type="num", end_value=0.01, end_color="63BE7B"))
widths(ws, [24, 18, 10, 7, 10, 7, 9, 10, 9, 9, 8, 10, 9, 22, 24, 90])
ws.cell(row + 1, 1, "Solo entrenamiento 2020-2023; walk-forward excluido a propósito (WF ciego). Verde = falla solo C3; amarillo = 2-3 criterios; rojo = 4 o más. Fuente: vivo/banco.jsonl al 6-nov-2026.").font = B

# ---------------------------------------------------------------- 4. Familias
ws = wb.create_sheet("Familias")
hdr(ws, 1, ["Familia (raíz)", "Miembros juzgados", "Fallan solo C3", "Mejor E (ent.)", "Reserva", "WF visto", "Nombres"])
g = collections.defaultdict(list)
for n in rs:
    g[fam[n]].append(n)
row = 2
for k, ms in sorted(g.items(), key=lambda kv: (-len(kv[1]), kv[0])):
    casi_f = [n for n in ms if fallas(n) == ["C3_deflated_sharpe"]]
    bestE = max(rs[n]["tramos"]["entrenamiento"]["resumen"].get("expectativa") or -1 for n in ms)
    put(ws, row, [k, len(ms), len(casi_f), bestE, "GASTADA" if k in gastada else "limpia",
                  "sí" if (k in visto or any(m in visto for m in ms)) else "no", ", ".join(sorted(ms))], fmt={4: "0.00%"})
    ws.cell(row, 5).fill = BAD if k in gastada else OK
    row += 1
widths(ws, [22, 10, 10, 11, 10, 9, 90])

# ---------------------------------------------------------------- 5. Correlacion
casi = [n for n in rs if fallas(n) == ["C3_deflated_sharpe"]]
M = pd.DataFrame({n: pd.Series(rs[n]["tramos"]["entrenamiento"].get("mensual", {})) for n in casi}).sort_index().fillna(0)
M = M.loc[:, (M != 0).any()]
C = M.corr()
ws = wb.create_sheet("Correlacion")
ws["A1"] = "Correlación de resultados MENSUALES en entrenamiento (las que fallan solo C3, 2020-01 → 2023-12)"; ws["A1"].font = BB
hdr(ws, 2, [""] + list(C.columns))
for i, a in enumerate(C.index):
    ws.cell(3 + i, 1, a).font = BB
    for j, b in enumerate(C.columns):
        x = ws.cell(3 + i, 2 + j, round(float(C.loc[a, b]), 2)); x.number_format = "0.00"; x.font = B; x.border = BOX
last = get_column_letter(1 + len(C.columns))
ws.conditional_formatting.add(f"B3:{last}{2 + len(C)}", ColorScaleRule(start_type="num", start_value=-0.5, start_color="5B9BD5",
                                                                     mid_type="num", mid_value=0, mid_color="FFFFFF",
                                                                     end_type="num", end_value=1, end_color="F8696B"))
nota(ws, 4 + len(C), "Lectura: dentro de la familia F034 la correlación es 0,5-0,8 (es la misma idea repetida). Entre familias distintas va de -0,2 a 0,4: esa es la mezcla que diversifica. F004 no aparece porque su registro es anterior a la serie mensual.", ncol=len(C.columns) + 1, h=35)
widths(ws, [24] + [12] * len(C.columns))

# ---------------------------------------------------------------- 6. Cartera
ws = wb.create_sheet("Cartera")
miembros = ["F008_cohortes", "F025_quintil", "F049_renta_ventas", "F053_techo_rentado"]
ws["A1"] = "Cartera C01 — propuesta pre-registrada (INDICATIVA, solo entrenamiento)"; ws["A1"].font = T
reglas = ["Regla de elección (fijada antes de calcular la cartera):",
          "1) Solo hipótesis que cumplen TODO en entrenamiento salvo C3.",
          "2) Una por familia; si hay varias, la de mayor n (no la de mejor resultado).",
          "3) Fuera las familias con reserva gastada o WF visto (F017, F034): contaminarían la prueba.",
          "4) Pesos: igual riesgo (cada miembro dividido por su desvío mensual). Sin optimizar pesos.",
          "Miembros: F008_cohortes, F025_quintil, F049_renta_ventas (VENTAS), F053_techo_rentado (RANGO; queda por sobre F004 por tener más n)."]
for i, t in enumerate(reglas, 2):
    ws.cell(i, 1, t).font = BB if i == 2 else B
hdr(ws, 9, ["Mes"] + miembros + ["Suma simple", "Igual riesgo"])
X = M.reindex(columns=miembros).fillna(0)
n0 = 10; nlast = n0 + len(X) - 1
base = nlast + 2
SD = base + 1                      # fila del desvío mensual
for i, (mes, fila) in enumerate(X.iterrows()):
    rr = n0 + i
    ws.cell(rr, 1, mes).font = B
    for j, m in enumerate(miembros):
        x = ws.cell(rr, 2 + j, float(fila[m])); x.number_format = "0.000"; x.font = B
    ws.cell(rr, 6, f"=SUM(B{rr}:E{rr})").number_format = "0.000"
    ws.cell(rr, 7, f"=AVERAGE(B{rr}/B${SD},C{rr}/C${SD},D{rr}/D${SD},E{rr}/E${SD})").number_format = "0.000"
stats = ["Media mensual", "Desvío mensual", "Sharpe mensual", "t (meses)", "Meses positivos", "Peor mes"]
for k, lab in enumerate(stats):
    rr = base + k
    ws.cell(rr, 1, lab).font = BB
    for j in range(2, 8):
        Lc = get_column_letter(j); rng = f"{Lc}{n0}:{Lc}{nlast}"
        f_ = {"Media mensual": f"=AVERAGE({rng})", "Desvío mensual": f"=STDEV({rng})",
              "Sharpe mensual": f"={Lc}{base}/{Lc}{base + 1}", "t (meses)": f"={Lc}{base + 2}*SQRT(COUNT({rng}))",
              "Meses positivos": f"=COUNTIF({rng},\">0\")", "Peor mes": f"=MIN({rng})"}[lab]
        x = ws.cell(rr, j, f_); x.number_format = "0" if lab == "Meses positivos" else "0.00"; x.font = B
nota(ws, base + 7, "Unidad: suma mensual de retornos netos por operación (8 monedas, variante principal). Fuente: campo 'mensual' de vivo/banco.jsonl. Verificado en Python el 6-nov: igual riesgo t ≈ 2,47 (26 de 48 meses positivos); suma simple t ≈ 1,73. Mejor que cada miembro solo, pero todavía INDICATIVO: no es veredicto del banco.", ncol=7, h=48)
nota(ws, base + 8, "Próximo paso: que el banco juzgue la cartera como UN solo intento (con sus operaciones, no con sus meses) y después mandarla a papel. Es código protegido: lo hace Claude con aviso a Codex y firma, no Gemini.", font=BB, ncol=7, h=32)
widths(ws, [16, 15, 15, 18, 20, 12, 12])
ws.freeze_panes = "B10"

# ---------------------------------------------------------------- 7. Datos
ws = wb.create_sheet("Datos")
hdr(ws, 1, ["Columna / función", "Qué mide", "Desde", "Notas para usarla"])
datos = [
    ("o, h, l, c", "Apertura, máximo, mínimo y cierre de la vela de 1h", "2020-01", "8 monedas, Binance USDT-M perpetuos"),
    ("vol", "Volumen de la vela (en moneda base)", "2020-01", ""),
    ("tbuy", "Volumen comprador TAKER (agresión compradora)", "2020-01", "tbuy/vol > 0,5 = compra agresiva; 2·tbuy − vol = delta neto"),
    ("funding", "Tasa de financiación (cada 8 h: 00/08/16 UTC)", "2020-01", "Positivo = los largos pagan. Las horas de corte son la ventana de cobro"),
    ("oi", "Interés abierto (contratos abiertos)", "2021-12 (7 de 8)", "Antes de 2021-12 no hay dato: baja la n de 2020-21"),
    ("largos_top_cuentas", "% de cuentas TOP en largo", "2021-12", "Posicionamiento de los grandes"),
    ("largos_top_posicion", "% de la posición TOP en largo", "2021-12", ""),
    ("largos_cuentas", "% de TODAS las cuentas en largo", "2021-12", "Minoristas; lectura contraria clásica"),
    ("btc_o, btc_h, btc_l, btc_c", "La MISMA barra de 1h del futuro perpetuo BTCUSDT de Binance (nuevo 6-nov)", "2020-01", "Liderazgo de BTC: ej. la moneda rompe y BTC no acompaña. En BTCUSDT son sus propias columnas"),
    ("btc_vol, btc_tbuy", "Volumen y agresión compradora taker de BTC en esa barra", "2020-01", "Flujo del líder del mercado"),
    ("btc_funding", "Funding del perpetuo BTCUSDT", "2020-01", "Carry del mercado entero vs el de la moneda"),
    ("catalogo.atr(df, n)", "Average True Range", "", "Colchón Q y tamaño del stop"),
    ("catalogo.efficiency_ratio(c, n)", "Kaufman ER: ~1 tendencia limpia, ~0 rango", "", "Separar tendencia de rango en 1h"),
    ("catalogo.percentil_funding(f, 270)", "Percentil del funding contra los 90 días previos", "", "Extremos de carry"),
    ("catalogo._hora(df)", "Hora UTC de la vela", "", "Sesiones Asia/Europa/EE.UU., cortes de funding"),
    ("Régimen (lo pone el banco)", "BTC 90 d: ALCISTA > +15%, BAJISTA < −15%, LATERAL entre medio", "2020-04", "No lo calcules: elegí la sección y el banco filtra"),
    ("Costo", "0,12% ida y vuelta + deslizamiento 0,01% (C6 lo triplica)", "", "Ya incluido en el juicio"),
    ("Días alcistas", "616 días ALCISTA en entrenamiento (285 en walk-forward)", "", "Para estimar la n esperada de una COMPRAS"),
]
for i, d in enumerate(datos, 2):
    put(ws, i, list(d))
widths(ws, [32, 52, 16, 62])

# ---------------------------------------------------------------- 8. Confluencias
ws = wb.create_sheet("Confluencias")
ws["A1"] = "Mapa de eventos del Consultor (knowledge/reference/equivalencias_metodologias.md) traducido a datos de 1h"; ws["A1"].font = BB
hdr(ws, 2, ["Evento de mercado", "Nombres por escuela (cuentan como UNA confirmación)", "Cómo medirlo con nuestros datos en 1h",
            "Palabras buscadas en los mecanismos", "Hipótesis que lo usaron", "Cuántas"])
ev = [
    ("Absorción en un extremo", "Acumulación/Distribución (Wyckoff) · Order block (SMC) · fin de onda 2/4 (Elliott) · OTE 50-61,8% (Fibonacci)",
     "Volumen alto con rango chico cerca del mínimo/máximo de N horas; tbuy/vol opuesto al movimiento sin avance", r"absor"),
    ("Trampa / barrido", "Spring/Upthrust · Liquidity sweep · falso quiebre", "Mecha que perfora el mínimo/máximo de N h y cierra adentro; flujo taker que no acompaña", r"barr|trampa|sweep|reclam|falso"),
    ("Impulso / desplazamiento", "Vela de intención (VSA) · Displacement · onda 3", "Vela > k·ATR con tbuy/vol extremo y cierre en el tercio extremo", r"impuls|desplaz|intenci"),
    ("Ruptura de estructura", "SOS · BOS · nuevo máximo/mínimo de swing", "Cierre sobre el máximo de N h (o bajo el mínimo) después de un pivote", r"ruptur|rompe|quiebr"),
    ("Primer aviso de giro", "UTAD · CHoCH · fin de impulso", "Primer mínimo más alto / máximo más bajo tras tendencia, con ER cayendo", r"giro|cambio de car|choch"),
    ("Retest del nivel roto", "Testeo · Mitigation · onda 2", "Vuelta al nivel roto con volumen menor que el de la ruptura", r"retest|testeo|vuelve al nivel"),
    ("Secado / pausa", "Dry-up · consolidación · contracción", "Volumen y ATR en percentil bajo de 240 h; rango estrecho", r"seca|secado|sequ|quietud|compres|contrac"),
    ("Zona barata vs cara", "Descuento/Premium · bajo/sobre el 50% del rango", "Posición del cierre dentro del rango de N días (0 a 1)", r"descuento|premium|barat|caro"),
    ("Esfuerzo sin resultado", "Ley esfuerzo-resultado · clímax · onda 5 truncada", "Volumen > percentil 90 con desplazamiento < 0,5 ATR", r"esfuerzo|clímax|climax|agot"),
    ("Posicionamiento atrapado (derivados)", "(no está en las escuelas clásicas: dato propio de perpetuos)", "Funding extremo, oi que sube contra el precio, largos_cuentas extremo", r"funding|renta|alquiler|carry|acarreo|atrapad"),
    ("Liquidaciones / desapalancamiento", "(dato propio de perpetuos)", "Caída brusca de oi con vela grande y tbuy extremo", r"liquidaci|cascada|desapal"),
    ("Horario / flujo de sesión", "Sesiones Asia/Europa/EE.UU.", "Hora UTC, apertura de sesión, corte de funding", r"sesi[oó]n|turno|apertura|mesa"),
]
row = 3
for e, nom, med, pat in ev:
    hit = sorted(n for n, r in rs.items() if re.search(pat, (r.get("mecanismo") or "").lower()))
    put(ws, row, [e, nom, med, pat, ", ".join(hit), len(hit)])
    ws.cell(row, 6).fill = OK if len(hit) <= 5 else (MID if len(hit) <= 15 else BAD)
    row += 1
nota(ws, row + 1, "REGLA: confluencia REAL = eventos de FILAS distintas, en secuencia (ej.: Secado → Trampa → Posicionamiento atrapado). Confluencia FALSA = la misma fila con nombres de escuelas distintas. Verde = poco explorado (≤ 5); amarillo = 6-15; rojo = > 15. La búsqueda por palabras es aproximada: leé el mecanismo antes de concluir.", font=BB, ncol=6, h=45)
widths(ws, [28, 44, 52, 26, 60, 8])

# ---------------------------------------------------------------- 9. Monedas
ws = wb.create_sheet("Monedas")
ws["A1"] = "Monedas — DECISIÓN 6-nov: se quedan las 8 actuales, NO se suman monedas"; ws["A1"].font = T
nota(ws, 2, "Por qué: las 8 monedas se mueven con BTC. En entrenamiento 2020-2023 (velas de 1h) la correlación media entre ellas es 0,70 y el movimiento común explica el 74%: las 8 valen por unas 1,8 independientes. Sumar SOL/DOGE/AVAX/ETC agregaría operaciones casi duplicadas, inflaría la n y haría pasar el DSR con evidencia falsa. C9 no se toca. La prueba independiente es el TIEMPO (papel hacia adelante, reserva), no otras monedas.", font=BB, ncol=8, h=75)
actuales = ["BTC", "ETH", "XRP", "LTC", "BCH", "BNB", "ADA", "LINK"]
R = {}
for s_ in actuales:
    d = pd.read_csv(BASE + f"data/{s_}USDT_1h.csv.gz")
    d = d[(d["t"] >= 1577836800000) & (d["t"] < 1704067200000)]          # 2020-01-01 a 2024-01-01 UTC
    R[s_] = pd.Series((d["c"] / d["o"]).apply(math.log).to_numpy(), index=d["t"].to_numpy())
R = pd.DataFrame(R).dropna(); CC = R.corr()
ev = np.linalg.eigvalsh(CC.to_numpy())
ws.cell(4, 1, "Correlación de retornos de 1h con BTC (entrenamiento)").font = BB
hdr(ws, 5, ["Moneda", "Corr. con BTC"])
for i, s_ in enumerate(actuales[1:]):
    put(ws, 6 + i, [s_, round(float(CC.loc[s_, "BTC"]), 2)], fmt={2: "0.00"})
put(ws, 13, ["Media entre las 8", round(float(CC.to_numpy()[np.triu_indices(8, 1)].mean()), 2)], font=BB, fmt={2: "0.00"})
put(ws, 14, ["Factor común (BTC) explica", float(ev[-1] / 8)], font=BB, fmt={2: "0%"})
put(ws, 15, ["Monedas independientes efectivas", round(float(ev.sum() ** 2 / (ev ** 2).sum()), 1)], font=BB, fmt={2: "0.0"})
ws.cell(17, 1, "Referencia (NO se suman): candidatas que habría dado la regla de liquidez").font = BB
hdr(ws, 18, ["Moneda", "Primer dato", "Último dato", "Vol. mediano 2021 (USD M)", "Vol. mediano 2023 (USD M)", "Ranking 2023", "Estado", "Nota"])
actuales = set(actuales)
rows = []
for f in sorted(glob.glob(BASE + "data/*_1d.csv.gz")):
    d = pd.read_csv(f); s = f.replace("\\", "/").split("/")[-1].split("_")[0]
    t = pd.to_datetime(d["t"], unit="ms", utc=True); q = d["vol"] * d["c"]
    rows.append((s[:-4], str(t.min().date()), str(t.max().date()),
                 float(q[t.dt.year == 2021].median() / 1e6), float(q[t.dt.year == 2023].median() / 1e6)))
rows.sort(key=lambda r: -r[4])
nuevas = 0; row = 19
for k, (s, a, b, v21, v23) in enumerate(rows, 1):
    if s in actuales: est = "ACTUAL (se queda)"
    elif b < "2026-10-01": est = "fuera (deslistada)"
    elif nuevas < 8: est = "no se suma"; nuevas += 1
    else: est = ""
    put(ws, row, [s, a, b, v21, v23, k, est, ("datos desde " + a[:7]) if a > "2020-03-01" else ""], fmt={4: "#,##0", 5: "#,##0"})
    ws.cell(row, 7).fill = ACT if est.startswith("ACTUAL") else MID if est == "no se suma" else PatternFill()
    row += 1
row += 1
for t in ["Para qué sirven las 8: para juntar muestra, no para operar 8 monedas. Una sola moneda en 1h da entre 9 y 209 operaciones en 4 años (F053 en BTC: 25), muy poco para separar ventaja de suerte. Al final se puede operar una sola.",
          "C9 (le gana al azar en ≥ 6 de 8 monedas) se mantiene igual. Con monedas correlacionadas es una réplica débil: sirve para detectar una estrategia ajustada a una sola serie, no como prueba independiente.",
          "Opcional, decisión del operador: contar 'eventos' en vez de operaciones (las que abren la misma hora en varias monedas cuentan como una). Haría el banco MÁS estricto, no más fácil. Es código protegido."]:
    nota(ws, row, t); row += 1
widths(ws, [10, 12, 12, 14, 14, 10, 18, 22])

wb.save(OUT)
print("ok", OUT, "base cartera", base, "SD fila", SD)
