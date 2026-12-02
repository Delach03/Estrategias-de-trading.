"""Envoltorio (30-nov-2026): el diagnóstico de pérdidas ahora vive en `estrategias/diagnostico.py`, que lo guarda en
la carpeta de la familia. Se mantiene este script para que sigan valiendo las rutas citadas en la bitácora §48.

    python -X utf8 -B estrategias/pruebas/mediciones/diagnosticar_perdidas.py F008v1_cohortes_5d <salida.json>
"""
import sys
from estrategias import diagnostico

sys.exit(diagnostico.main(sys.argv[1:]))
