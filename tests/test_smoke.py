"""
Smoke tests: import the package, exercise the localizer on a trivial known case,
and (optionally) run the full synthetic self-test. Run with:  pytest -q
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import seiskarst           # torch-first import guard MUST run before numpy/scipy/obspy
import numpy as np
from seiskarst.localize import localize
from seiskarst.features import FeatureConfig, standardize


def test_imports():
    import importlib
    for m in ["features", "changedetect", "model", "signature", "detectors", "localize", "io", "qc"]:
        assert importlib.import_module(f"seiskarst.{m}") is not None


def test_standardize_is_gain_invariant():
    x = np.random.RandomState(0).randn(3, 26, 11).astype("float32")
    a = standardize(x)
    b = standardize(x + 17.0)          # a constant dB offset (a gain change)
    assert np.allclose(a, b, atol=1e-4)


def test_localize_recovers_a_planted_source():
    # sensors on a grid; detectability = decays with distance to a known point
    xs, ys = np.meshgrid(np.linspace(0, 200, 5), np.linspace(0, 200, 5))
    R = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    src = np.array([120.0, 80.0])
    d = np.sqrt((R[:, 0] - src[0])**2 + (R[:, 1] - src[1])**2 + 60.0**2)
    detectability = np.clip(1.0 - d / 250.0, 0, None)     # simple decay
    res = localize(R, detectability)
    err = np.hypot(res["map_xyz"][0] - src[0], res["map_xyz"][1] - src[1])
    assert err < 40, f"localization error {err:.0f} m too large"


if __name__ == "__main__":
    test_imports(); test_standardize_is_gain_invariant(); test_localize_recovers_a_planted_source()
    print("smoke tests passed")
