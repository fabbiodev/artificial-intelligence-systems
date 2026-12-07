"""Четыре лабораторные работы по системам искусственного интеллекта."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for variable, relative in [('MPLCONFIGDIR', '.cache/matplotlib'),
                           ('TORCH_HOME', '.cache/torch'), ('TEMP', 'tmp'), ('TMP', 'tmp')]:
    location = ROOT / relative
    location.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(location)
