"""
Feature extraction: a seismic waveform window -> a fixed-size, band-limited,
sampling-rate-agnostic spectrogram tensor of shape (n_channels, n_freq, n_time).

Why a spectrogram (time-frequency) rather than a flat spectrum?
    Turbulent cascade flow behaves like a modulated pressure source: its energy
    fluctuates in time (surges). A single averaged FFT throws that modulation away;
    a spectrogram keeps it, which is what a CNN can learn from. See Welch (1967)
    for the power-spectral estimate and any DSP text (Oppenheim & Schafer) for the
    short-time Fourier transform (STFT).

Three design choices baked into this module (full rationale in docs/METHODS.md):

  1. BAND-LIMIT to <= fmax_hz (default 50 Hz). The karst-flow signature lives in the
     low band (~10-40 Hz; Perez et al. 2025 report 7-12 Hz spring correlation).
     Discarding >50 Hz makes the representation identical whether the logger runs at
     100, 250 or 500 Hz (any rate with Nyquist >= 50 Hz keeps the whole band), so a
     model trained at one rate runs unchanged at another.

  2. FIXED GRID by interpolation. Whatever the input rate, each component's
     spectrogram is interpolated onto the SAME frequency grid (0..fmax, step
     freq_step_hz) and the SAME number of time frames. Bins above the input Nyquist
     are set to the spectrogram floor (that band was simply not recorded). This is
     what lets one model accept recordings from different instruments.

  3. PER-CHANNEL Z-SCORE (see ``standardize``). Subtracting each channel's mean and
     dividing by its std removes the absolute amplitude level. A gain change is a
     constant offset in dB, so it vanishes -> the model is invariant to sensor
     sensitivity and ground coupling, which differ site to site.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy import signal as ss


@dataclass
class FeatureConfig:
    """All numbers that define the spectrogram representation. Saved inside every
    trained model so inference reconstructs the exact same features."""
    components: tuple = ("DPE", "DPN", "DPZ")   # channel codes, in E, N, Z order
    window_sec: float = 1.0                     # length of one analysis window
    fmax_hz: float = 50.0                       # BAND LIMIT -> rate agnostic
    freq_step_hz: float = 2.0                   # spacing of the fixed frequency grid
    n_time: int = 11                            # number of time frames on the grid
    stft_window_sec: float = 0.5                # STFT segment length (freq resolution)
    stft_hop_sec: float = 0.05                  # STFT hop (time resolution)

    @property
    def freq_bins(self) -> np.ndarray:
        """The fixed frequency grid, e.g. [0, 2, 4, ..., 50] Hz (26 bins)."""
        return np.arange(0.0, self.fmax_hz + 1e-6, self.freq_step_hz)

    @property
    def n_channels(self) -> int:
        return len(self.components)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        d = {k: (tuple(v) if k == "components" else v) for k, v in d.items()}
        return FeatureConfig(**d)


def _one_component(x: np.ndarray, fs: float, cfg: FeatureConfig) -> np.ndarray:
    """A single 1-D trace of one window -> (n_freq, n_time) dB spectrogram on the grid."""
    x = ss.detrend(np.asarray(x, dtype=float))                 # remove drift/offset
    nperseg = min(max(16, int(round(fs * cfg.stft_window_sec))), len(x))
    hop = max(1, int(round(fs * cfg.stft_hop_sec)))
    f, _, S = ss.spectrogram(x, fs=fs, nperseg=nperseg, noverlap=max(0, nperseg - hop))
    S_db = 10.0 * np.log10(S + 1e-12)                          # compress dynamic range
    return _to_grid(S_db, f, cfg)


def _to_grid(S_db: np.ndarray, f: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Interpolate an (F, T) dB spectrogram onto (freq_bins, n_time). Frequencies
    above the input Nyquist fall outside ``f`` and are filled with the floor."""
    target_f = cfg.freq_bins
    floor = float(S_db.min())
    tmp = np.empty((len(target_f), S_db.shape[1]), dtype=float)
    for j in range(S_db.shape[1]):                             # interpolate in frequency
        tmp[:, j] = np.interp(target_f, f, S_db[:, j], left=floor, right=floor)
    ti = np.linspace(0.0, 1.0, S_db.shape[1])                  # then resample time to n_time
    to = np.linspace(0.0, 1.0, cfg.n_time)
    out = np.empty((len(target_f), cfg.n_time), dtype=np.float32)
    for i in range(len(target_f)):
        out[i, :] = np.interp(to, ti, tmp[i, :])
    return out


def stream_to_tensor(stream, cfg: FeatureConfig) -> np.ndarray:
    """ObsPy Stream (already trimmed to ONE window) -> (n_channels, n_freq, n_time).

    Selects ``cfg.components`` in order. Channel NAMES are irrelevant to the model
    (it is convolutional over freq/time); only the count and the E,N,Z ORDER matter.
    Raises if a requested component is missing.
    """
    chans = []
    for comp in cfg.components:
        sel = stream.select(channel=comp)
        if len(sel) == 0:
            raise ValueError(f"component {comp!r} not in stream "
                             f"(have {[tr.stats.channel for tr in stream]})")
        tr = sel[0]
        chans.append(_one_component(tr.data, tr.stats.sampling_rate, cfg))
    return np.stack(chans).astype(np.float32)


def band_spectrum(x3: np.ndarray, fs: float, cfg: FeatureConfig) -> np.ndarray:
    """One window (n_comp, n_samples) -> (n_comp, n_freq) band-limited log-PSD.

    A single spectrum per window (no time axis), used by the change-from-baseline
    detector, which compares spectra to a baseline rather than feeding a CNN.
    """
    out = []
    for c in range(x3.shape[0]):
        f, p = ss.welch(ss.detrend(x3[c].astype(float)), fs=fs,
                        nperseg=min(256, x3.shape[1]))
        out.append(np.interp(cfg.freq_bins, f, 10.0 * np.log10(p + 1e-12)))
    return np.stack(out)


def standardize(x: np.ndarray) -> np.ndarray:
    """Per-sample, per-channel z-score over the (freq, time) axes. Makes the model
    invariant to absolute amplitude (gain / coupling). Accepts (C,F,T) or (N,C,F,T)."""
    x = np.asarray(x, dtype=np.float32)
    m = x.mean(axis=(-2, -1), keepdims=True)
    s = x.std(axis=(-2, -1), keepdims=True) + 1e-6
    return (x - m) / s
