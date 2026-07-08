"""
Unsupervised, site-adaptive CHANGE-FROM-BASELINE detector.

Idea (novelty / change detection): characterise the QUIET spectrum of each sensor
from a baseline window (its own recent silence), then flag windows where new
spectral energy appears relative to that baseline. Because the reference is the
sensor's OWN quiet spectrum, this needs no labels, assumes no absolute band, and
tolerates any gain and sampling rate -- it is the PRIMARY detector at a new site,
where the trained signature may not transfer if the band has shifted.

Score construction (per window):
    z_f = ( logPSD_f - baseline_mean_f ) / baseline_std_f     # per frequency bin
    raw = mean over channels and bins of  max(z_f, 0)          # only NEW energy counts
    raw is smoothed over a few seconds (persistence: a real onset lasts, a glitch
    does not) and squashed to 0..1 with a logistic so it reads like a probability.

The "appearance of a persistent new spectral pattern" is exactly what a passive
karst monitor sees when flow starts, with no operator event needed (unlike the
controlled site-A release). See docs/METHODS.md for references on novelty detection
and ambient-noise karst monitoring.
"""
import numpy as np
import obspy
from obspy import UTCDateTime

from .features import FeatureConfig, band_spectrum


def change_curve(stream, cfg: FeatureConfig, baseline=None, baseline_frac=0.2,
                 step_sec=0.5, smooth_sec=3.0):
    """
    Parameters
    ----------
    stream : ObsPy Stream (any sampling rate; any subset of cfg.components present).
    cfg : FeatureConfig (defines the band and grid; window_sec is the window length).
    baseline : (start_utc, end_utc) known-quiet window. If None, the first
        ``baseline_frac`` of the record is assumed quiet and used as the baseline.
    step_sec, smooth_sec : sliding step and persistence smoothing.

    Returns dict(t_min, t_utc, score01, raw, baseline_mask).
    """
    st = stream.copy()
    st.merge(method=1, fill_value="interpolate")
    comps = [c for c in cfg.components if len(st.select(channel=c))]
    if not comps:
        raise ValueError(f"none of {cfg.components} present "
                         f"(have {sorted({t.stats.channel for t in st})})")
    traces = [st.select(channel=c)[0] for c in comps]
    fs = traces[0].stats.sampling_rate
    t0 = max(tr.stats.starttime for tr in traces)
    tend = min(tr.stats.endtime for tr in traces)
    data = np.stack([tr.slice(t0, tend).data.astype(float) for tr in traces])

    win, step = int(fs * cfg.window_sec), int(fs * step_sec)
    feats, centres = [], []
    for s in range(0, data.shape[1] - win, step):
        feats.append(band_spectrum(data[:, s:s + win], fs, cfg))
        centres.append(t0 + (s + win / 2) / fs)
    F = np.stack(feats)                           # (n_windows, n_comp, n_freq)
    t_min = np.array([(c - t0) / 60.0 for c in centres])

    # ---- define the baseline windows ----
    if baseline is not None:
        a, b = UTCDateTime(baseline[0]), UTCDateTime(baseline[1])
        base = np.array([a <= c < b for c in centres])
        if base.sum() < 5:
            raise ValueError("baseline window too short or outside the recording")
    else:
        base = t_min <= (t_min.max() * baseline_frac)

    # ---- novelty score vs the baseline spectrum ----
    mu = F[base].mean(0)
    sd = F[base].std(0) + 1e-3
    z = np.clip((F - mu) / sd, 0, 10)             # rectified: only energy that APPEARED
    raw = z.mean(axis=(1, 2))
    if smooth_sec > 0:                            # persistence (moving average)
        k = max(1, int(round(smooth_sec / step_sec)))
        ker = np.ones(k) / k
        raw = np.convolve(np.pad(raw, k // 2, mode="edge"), ker, mode="valid")[:len(raw)]
    # Map to 0..1 with a one-sided logistic CALIBRATED to the baseline's own spread,
    # so the score is meaningful whether the change is broadband or concentrated in a
    # few bins: baseline ~0.1, two baseline-sigmas above -> 0.5, four sigmas -> ~0.9.
    b = raw[base]
    b_mu, b_sd = float(b.mean()), float(b.std()) + 1e-6
    score01 = 1.0 / (1.0 + np.exp(-(raw - (b_mu + 2.0 * b_sd)) / b_sd))
    return dict(t_min=t_min, t_utc=centres, score01=score01, raw=raw, baseline_mask=base)
