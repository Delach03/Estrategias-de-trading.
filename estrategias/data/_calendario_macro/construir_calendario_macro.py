"""17-nov-2026, pedido del operador (idea B2): calendario de eventos macro programados de EE.UU., dic-2019 a 2027.

Fuentes oficiales (bajadas el 17-nov-2026):
- FOMC: https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm (2021–2027) y
  https://www.federalreserve.gov/monetarypolicy/fomchistorical2020.htm (2020). Comunicado 14:00 hora de Nueva York.
- IPC (CPI): https://www.bls.gov/bls/news-release/cpi.htm (la fecha va en el enlace cpi_MMDDYYYY) y
  https://www.bls.gov/schedule/news_release/cpi.htm (programadas). 08:30 hora de Nueva York.
- Empleo (Employment Situation): https://www.bls.gov/bls/news-release/empsit.htm y
  https://www.bls.gov/schedule/news_release/empsit.htm. 08:30 hora de Nueva York.

Uso: python -X utf8 -B construir_calendario_macro.py <salida.csv>
"""
import csv
import sys
from datetime import datetime, date, timezone
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
F_FOMC = "federalreserve.gov/monetarypolicy/fomccalendars.htm"
F_FOMC20 = "federalreserve.gov/monetarypolicy/fomchistorical2020.htm"
F_CPI = "bls.gov/bls/news-release/cpi.htm"
F_CPI_P = "bls.gov/schedule/news_release/cpi.htm"
F_EMP = "bls.gov/bls/news-release/empsit.htm"
F_EMP_P = "bls.gov/schedule/news_release/empsit.htm"

# ---- FOMC: (año, mes, día del comunicado, sep) ; sep = con proyecciones (asterisco en la página)
MES = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                    "September", "October", "November", "December"], 1)}
FOMC_PAG = {  # copiado de la página: (mes de la etiqueta, días)
    2019: [("December", "10-11*")],  # fomchistorical2019.htm
    2020: [("January", "28-29"), ("April", "28-29"), ("June", "9-10*"), ("July", "28-29"), ("September", "15-16*"),
           ("November", "4-5"), ("December", "15-16*")],
    2021: [("January", "26-27"), ("March", "16-17*"), ("April", "27-28"), ("June", "15-16*"), ("July", "27-28"),
           ("September", "21-22*"), ("November", "2-3"), ("December", "14-15*")],
    2022: [("January", "25-26"), ("March", "15-16*"), ("May", "3-4"), ("June", "14-15*"), ("July", "26-27"),
           ("September", "20-21*"), ("November", "1-2"), ("December", "13-14*")],
    2023: [("Jan/Feb", "31-1"), ("March", "21-22*"), ("May", "2-3"), ("June", "13-14*"), ("July", "25-26"),
           ("September", "19-20*"), ("Oct/Nov", "31-1"), ("December", "12-13*")],
    2024: [("January", "30-31"), ("March", "19-20*"), ("Apr/May", "30-1"), ("June", "11-12*"), ("July", "30-31"),
           ("September", "17-18*"), ("November", "6-7"), ("December", "17-18*")],
    2025: [("January", "28-29"), ("March", "18-19*"), ("May", "6-7"), ("June", "17-18*"), ("July", "29-30"),
           ("September", "16-17*"), ("October", "28-29"), ("December", "9-10*")],
    2026: [("January", "27-28"), ("March", "17-18*"), ("April", "28-29"), ("June", "16-17*"), ("July", "28-29"),
           ("September", "15-16*"), ("October", "27-28"), ("December", "8-9*")],
    2027: [("January", "26-27"), ("March", "16-17"), ("April", "27-28"), ("June", "8-9"), ("July", "27-28"),
           ("September", "14-15"), ("October", "26-27"), ("November", "16-17")],
}
# 2020: en junio y septiembre y diciembre hubo proyecciones; la página de 2020 no marca asterisco: se ponen a mano
# (marzo 2020 se canceló, así que no hubo SEP en marzo). Fuente: la propia página histórica lista
# «Projection Materials» en esas reuniones.

def fomc():
    out = []
    for y, filas in FOMC_PAG.items():
        for mes, dias in filas:
            sep = dias.endswith("*")
            dias = dias.rstrip("*")
            d2 = int(dias.split("-")[1])
            if "/" in mes:  # la reunión cruza el mes: el comunicado sale el día 2, en el segundo mes
                m = MES[{"Jan": "February", "Apr": "May", "Oct": "November"}[mes.split("/")[0]]]
            else:
                m = MES[mes]
            out.append(dict(evento="FOMC", dia=date(y, m, d2), hora="14:00", aviso="programado",
                            referencia="con proyecciones" if (sep or (y == 2020 and m in (6, 9, 12))) else "",
                            nota="", fuente={2019: "federalreserve.gov/monetarypolicy/fomchistorical2019.htm", 2020: F_FOMC20}.get(y, F_FOMC)))
    # 2020: reuniones no programadas (nadie las conocía antes): se marcan para que no se usen como «sabido de antemano»
    out.append(dict(evento="FOMC", dia=date(2020, 3, 3), hora="10:00", aviso="no_programado", referencia="",
                    nota="recorte de emergencia de 50 pb", fuente=F_FOMC20))
    out.append(dict(evento="FOMC", dia=date(2020, 3, 15), hora="17:00", aviso="no_programado", referencia="",
                    nota="domingo; recorte de emergencia a 0-0,25 %; reemplazó a la reunión programada del 17-18 de marzo, que se canceló",
                    fuente=F_FOMC20))
    return out

# ---- BLS: códigos MMDDYYYY copiados de los enlaces (mes de referencia -> fecha de publicación)
CPI = """2019-11 12112019 2019-12 01142020 2020-01 02132020 2020-02 03112020 2020-03 04102020 2020-04 05122020 2020-05 06102020 2020-06 07142020
2020-07 08122020 2020-08 09112020 2020-09 10132020 2020-10 11122020 2020-11 12102020 2020-12 01132021
2021-01 02102021 2021-02 03102021 2021-03 04132021 2021-04 05122021 2021-05 06102021 2021-06 07132021
2021-07 08112021 2021-08 09142021 2021-09 10132021 2021-10 11102021 2021-11 12102021 2021-12 01122022
2022-01 02102022 2022-02 03102022 2022-03 04122022 2022-04 05112022 2022-05 06102022 2022-06 07132022
2022-07 08102022 2022-08 09132022 2022-09 10132022 2022-10 11102022 2022-11 12132022 2022-12 01122023
2023-01 02142023 2023-02 03142023 2023-03 04122023 2023-04 05102023 2023-05 06132023 2023-06 07122023
2023-07 08102023 2023-08 09132023 2023-09 10122023 2023-10 11142023 2023-11 12122023 2023-12 01112024
2024-01 02132024 2024-02 03122024 2024-03 04102024 2024-04 05152024 2024-05 06122024 2024-06 07112024
2024-07 08142024 2024-08 09112024 2024-09 10102024 2024-10 11132024 2024-11 12112024 2024-12 01152025
2025-01 02122025 2025-02 03122025 2025-03 04102025 2025-04 05132025 2025-05 06112025 2025-06 07152025
2025-07 08122025 2025-08 09112025 2025-09 10242025 2025-11 12182025 2025-12 01132026
2026-01 02132026 2026-02 03112026 2026-03 04102026 2026-04 05122026 2026-05 06102026 2026-06 07142026
2026-07 08122026 2026-08 09112026 2026-09 10142026 2026-10 11102026"""
CPI_PROG = """2026-11 12102026 2026-12 01132027 2027-01 02112027 2027-02 03102027 2027-03 04132027 2027-04 05122027
2027-05 06102027 2027-06 07142027 2027-07 08112027 2027-08 09142027 2027-09 10142027 2027-10 11102027
2027-11 12102027"""
EMP = """2019-11 12062019 2019-12 01102020 2020-01 02072020 2020-02 03062020 2020-03 04032020 2020-04 05082020 2020-05 06052020 2020-06 07022020
2020-07 08072020 2020-08 09042020 2020-09 10022020 2020-10 11062020 2020-11 12042020 2020-12 01082021
2021-01 02052021 2021-02 03052021 2021-03 04022021 2021-04 05072021 2021-05 06042021 2021-06 07022021
2021-07 08062021 2021-08 09032021 2021-09 10082021 2021-10 11052021 2021-11 12032021 2021-12 01072022
2022-01 02042022 2022-02 03042022 2022-03 04012022 2022-04 05062022 2022-05 06032022 2022-06 07082022
2022-07 08052022 2022-08 09022022 2022-09 10072022 2022-10 11042022 2022-11 12022022 2022-12 01062023
2023-01 02032023 2023-02 03102023 2023-03 04072023 2023-04 05052023 2023-05 06022023 2023-06 07072023
2023-07 08042023 2023-08 09012023 2023-09 10062023 2023-10 11032023 2023-11 12082023 2023-12 01052024
2024-01 02022024 2024-02 03082024 2024-03 04052024 2024-04 05032024 2024-05 06072024 2024-06 07052024
2024-07 08022024 2024-08 09062024 2024-09 10042024 2024-10 11012024 2024-11 12062024 2024-12 01102025
2025-01 02072025 2025-02 03072025 2025-03 04042025 2025-04 05022025 2025-05 06062025 2025-06 07032025
2025-07 08012025 2025-08 09052025 2025-09 11202025 2025-11 12162025 2025-12 01092026
2026-01 02112026 2026-02 03062026 2026-03 04032026 2026-04 05082026 2026-05 06052026 2026-06 07022026
2026-07 08072026 2026-08 09042026 2026-09 10022026 2026-10 11062026"""
EMP_PROG = """2026-11 12042026 2026-12 01082027 2027-01 02052027 2027-02 03052027 2027-03 04022027 2027-04 05072027
2027-05 06042027 2027-06 07022027 2027-07 08062027 2027-08 09032027 2027-09 10082027 2027-10 11052027
2027-11 12032027"""
# Reprogramadas por el cierre del gobierno de EE.UU. (1-oct a 12-nov-2025): la fecha nueva se supo con pocos días.
# Octubre 2025 no se publicó (ni IPC ni empleo).
REPROG = {("IPC", "2025-09"), ("IPC", "2025-11"), ("EMPLEO", "2025-09"), ("EMPLEO", "2025-11")}
# Fechas no habituales sin causa confirmada aquí: se dejan como programadas con una nota.
RARAS = {("EMPLEO", "2026-01"): "miércoles: fecha no habitual, posible reprogramación (no confirmada)",
         ("IPC", "2026-01"): "viernes 13: posible reprogramación (no confirmada)"}


def bls(evento, txt, fuente):
    tok = txt.split()
    assert len(tok) % 2 == 0
    out = []
    for ref, cod in zip(tok[::2], tok[1::2]):
        dia = date(int(cod[4:]), int(cod[:2]), int(cod[2:4]))
        aviso = "reprogramado" if (evento, ref) in REPROG else "programado"
        out.append(dict(evento=evento, dia=dia, hora="08:30", aviso=aviso, referencia=ref,
                        nota=RARAS.get((evento, ref), ""), fuente=fuente))
    return out


def main(salida):
    ev = fomc() + bls("IPC", CPI, F_CPI) + bls("IPC", CPI_PROG, F_CPI_P) + bls("EMPLEO", EMP, F_EMP) \
        + bls("EMPLEO", EMP_PROG, F_EMP_P)
    filas = []
    for e in ev:
        hh, mm = map(int, e["hora"].split(":"))
        ny = datetime(e["dia"].year, e["dia"].month, e["dia"].day, hh, mm, tzinfo=NY)
        u = ny.astimezone(timezone.utc)
        filas.append({"t_utc_ms": int(u.timestamp() * 1000), "utc": u.strftime("%Y-%m-%d %H:%M"),
                      "hora_ny": ny.strftime("%Y-%m-%d %H:%M"), "evento": e["evento"], "aviso": e["aviso"],
                      "referencia": e["referencia"], "nota": e["nota"], "fuente": e["fuente"]})
    filas.sort(key=lambda r: r["t_utc_ms"])
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(len(filas), "eventos")


if __name__ == "__main__":
    main(sys.argv[1])
