"""Ejecuta el pipeline completo del proyecto, de la descarga a los resultados.

Uso:
    python -m src.run_all

Cada etapa se ejecuta en un subproceso independiente para que un error detenga
el pipeline con un mensaje claro y sin dejar procesos a medias.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STEPS = [
    ("src.01_preprocess", "Descarga, auditoría y limpieza"),
    ("src.02_descriptive", "Análisis descriptivo"),
    ("src.03_diagnostic", "Análisis diagnóstico"),
    ("src.04_predictive", "Modelos predictivos"),
]


def main() -> None:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    started = time.time()
    print("=" * 72)
    print("  PIPELINE DE MINERÍA DE DATOS — ANIME")
    print("=" * 72)
    for i, (module, label) in enumerate(STEPS, start=1):
        print(f"\n[{i}/{len(STEPS)}] {label}  ({module})")
        t0 = time.time()
        result = subprocess.run([sys.executable, "-u", "-m", module], cwd=ROOT,
                                env=env)
        if result.returncode != 0:
            print(f"\n✗ La etapa {module} falló con código {result.returncode}.")
            raise SystemExit(result.returncode)
        print(f"  ✓ completada en {time.time() - t0:.1f} s")
    print("\n" + "=" * 72)
    print(f"  Pipeline completo en {time.time() - started:.1f} s")
    print(f"  Resultados en: {ROOT / 'outputs'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
