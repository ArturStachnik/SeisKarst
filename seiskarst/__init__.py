"""
SeisKarst -- Seismic detection and probabilistic localization of karst cascades
(turbulent underground water flow) from surface geophone arrays.

The package is deliberately small and dependency-light. Two products sit on top of
it (``scripts/detect_cascade.py`` and ``scripts/map_source.py``); everything they
need lives in the modules below:

    features    : waveform -> rate-agnostic, band-limited spectrogram tensor
    changedetect: unsupervised change-from-baseline detector (site-adaptive)
    model       : the small CNN + frequency-shift augmentation
    signature   : load/run the trained flow-signature CNN
    detectors   : the dual detector + label-free auto-selection between the two
    localize    : Bayesian amplitude triangulation (a posterior over source location)
    io          : read a folder of MiniSEED and a sensor-coordinate CSV
    qc          : quality control on the input traces

Design principles (see docs/METHODS.md for the full rationale and references):
  * band-limited <50 Hz  -> sampling-rate agnostic
  * per-channel z-score   -> gain / coupling invariant
  * change-vs-own-baseline-> transfers to a new site with a shifted band, no labels
  * report uncertainty, never a false point estimate

IMPORTANT (Windows / conda): PyTorch must be imported before scipy/obspy or its
DLLs fail to load (WinError 127). Importing this package does that first, so keep
``import seiskarst`` (or a submodule) as the first import in any entry point.
"""
import os as _os

# The conda scientific stack ships Intel OpenMP (libiomp5) and PyTorch ships LLVM
# OpenMP (libomp); both loaded in one process trip an abort. This flag tolerates it.
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Import torch FIRST, before scipy/obspy get a chance to preload an incompatible DLL.
import torch as _torch  # noqa: F401

__version__ = "1.0.0"
__all__ = ["features", "changedetect", "model", "signature",
           "detectors", "localize", "io", "qc"]
