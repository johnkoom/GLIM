"""Preserve failed V2; provide its explicitly missing NumPy global."""
import numpy as np
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).with_name('profile_v2.py')),init_globals={'np':np})
