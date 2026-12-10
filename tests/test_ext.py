import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ornfid import models_ext as X


def test_glide_ext_runs_and_exact_on_polynomial():
    u = np.linspace(0, 1, 60)
    y = 100 + 300 * u - 80 * u ** 2
    p = X.fit_glide_ext(y)
    assert set(X.GLIDE_EXT) <= set(p)
    assert np.sqrt(np.mean((p["poly2"] - y) ** 2)) < 1e-6
    assert all(len(v) == len(y) for v in p.values())


def test_osc_ext_recovers_sinusoid():
    t = np.arange(200) * 0.01
    y = 500 + 40 * np.sin(2 * np.pi * 3.0 * t + 0.5)
    p = X.fit_osc_ext(y)
    assert np.sqrt(np.mean((p["sinusoid_am_drift"] - y) ** 2)) < 1.0
    assert set(X.OSC_EXT) <= set(p)
