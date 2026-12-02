# Estrategias de trading — laboratorio en papel

Código del laboratorio de estrategias sobre futuros perpetuos de Binance USDT-M (BTC y otras 7 monedas,
velas de 4 h). Es un sistema de **investigación en papel**: genera hipótesis, las mide con un backtest
sin mirada al futuro, las juzga contra un modelo nulo y sigue en papel las que sobreviven.

> **Aviso.** Nada de este repositorio envía órdenes ni es una recomendación de inversión. Es material de
> estudio; los resultados pasados de un backtest no garantizan nada.

## Qué hay

Solo código Python (`estrategias/`). **No** se incluyen datos de mercado, resultados, registros del papel,
bitácoras ni credenciales.

| Pieza | Archivo | Qué hace |
|---|---|---|
| Datos | `datos.py` | Baja velas y funding públicos de Binance USDT-M y une los derivados (interés abierto, cohortes de largos) |
| Motor | `motor.py` | Simula señales: entrada en la apertura siguiente, stop antes que objetivo en barra ambigua, costos y funding. `verificar_sin_lookahead` corta la serie al azar y exige que las señales no cambien |
| Métricas | `metricas.py` | Resumen de una corrida, Deflated Sharpe, tramos de 90 días |
| Fábrica | `fabrica.py` | Propone hipótesis nuevas (con un modelo de lenguaje) dentro de `hipotesis/` |
| Banco | `banco.py` | Juzga cada hipótesis: réplica en 8 monedas, modelo nulo de entradas al azar, Deflated Sharpe |
| Papel | `papel.py`, `arbitro.py`, `seguimiento.py` | Sigue en papel las aprobadas y controla la integridad de los archivos firmados |
| Pruebas | `pruebas.py`, `pruebas/` | Variantes de una estrategia madre, medidas en una ventana fija y validadas una sola vez fuera de ella |
| Laboratorio interno | `expedientes.py`, `diagnostico.py`, `laboratorio_interno/` | Archiva y restaura estrategias con su expediente, diagnóstico por año y por lado |
| Hipótesis | `hipotesis/` | Cada estrategia es un archivo con su `FICHA` (mecanismo, regla, predicción, qué la refuta) y su función `senales(df, ...)` |
| Tests | `_test_*.py` | Motor calculado a mano, detector de mirada al futuro, laboratorio |

## La estrategia que está en papel: F008v4 (`pruebas/F008v4_cohortes_adx.py`)

- **Señal (F008v1):** la brecha entre el largo de las cuentas grandes medido por tamaño
  (`largos_top_posicion`) y el largo de todas las cuentas (`largos_cuentas`), cada uno tipificado contra
  su propia media de 120 velas. Cuando la brecha cruza por primera vez su percentil 90 de 180 velas se entra
  largo; cuando cruza el percentil 10, corto. Stop de 2 ATR, sin stop móvil, cierre a las 30 velas (5 días).
- **Filtro (v4):** no se entra si el ADX de Wilder (14) de BTC del último día UTC cerrado es 25 o más.
  Ir contra la multitud funciona con tendencia débil y falla con tendencia fuerte.

## Uso

Requiere Python 3.11+ y `pip install -r requirements.txt`. Se corre desde la carpeta que contiene
`estrategias/`:

```bash
python -X utf8 -B -m estrategias.datos actualizar      # baja los datos públicos a estrategias/data/
python -X utf8 -B -m estrategias._test_motor           # tests del motor
```

Algunos módulos (fábrica, papel, avisos) esperan además la estructura del proyecto original (carpetas
`vivo/`, `monitor/`, configuración de avisos) y no corren solos fuera de él.
