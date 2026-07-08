"""
The DUAL detector and its label-free AUTO-SELECTION.

Two complementary detectors run on the same recording:
  * change-from-baseline (unsupervised, site-adaptive)  -- module ``changedetect``
  * flow-signature CNN   (supervised, trained on site A) -- module ``signature``

They fail in opposite regimes (established on site A):
  * the change detector wins on strong or band-shifted signal;
  * the signature CNN wins on subtle, same-band signal, but goes flat/noisy if
    site B's band is too different from site A's.

At a new site we have NO labels, so we cannot simply ask "which is right". Instead
each detector is scored by its own CONTRAST: how far its high-signal windows rise
above ITS baseline distribution, in units of that baseline's spread. A detector
producing a clear, sustained elevation above a flat baseline has high contrast and
is informative; a flat/noisy one has low contrast. The combined curve is the
contrast-weighted average, so whichever detector actually carries signal at this
site automatically dominates -- and if the CNN's band does not transfer, it fades
out on its own. Contrast, weights and both raw curves are always reported, so a
human can see which detector did the work.

    contrast = ( P90(score over whole record) - median(score over baseline) )
               / ( MAD(score over baseline) + eps )      # >= 0, clipped

This is a robust, non-parametric separability measure; it needs only the (assumed
quiet) baseline window, no event labels.
"""
import numpy as np

from .features import FeatureConfig
from .changedetect import change_curve
from .signature import signature_curve


def _contrast(score, base_mask):
    """How many baseline 'noise units' the strong windows rise above baseline."""
    b = score[base_mask]
    if b.size < 3:
        return 0.0
    med = np.median(b)
    mad = np.median(np.abs(b - med)) + 1e-6      # robust spread
    return max(0.0, (np.percentile(score, 90) - med) / mad)


def dual_detect(stream, cfg: FeatureConfig, signature_model=None, signature_feat=None,
                baseline=None, step_sec=0.5, smooth_sec=3.0):
    """
    Run both detectors on one sensor's recording and auto-combine them.

    Returns dict with:
      t_min                : window-centre times (minutes from start)
      change, signature    : the two 0..1 curves (signature may be None)
      combined             : contrast-weighted average (0..1)
      weights              : {'change':..,'signature':..} auto-selection weights
      contrast             : per-detector contrast (diagnostic)
      baseline_mask, t_utc : bookkeeping
    """
    cd = change_curve(stream, cfg, baseline=baseline, step_sec=step_sec, smooth_sec=smooth_sec)
    t = cd["t_min"]; base = cd["baseline_mask"]
    change = cd["score01"]

    # Localization observable: the RAW novelty magnitude (before the saturating 0..1
    # squash), which preserves amplitude and therefore DECAYS WITH DISTANCE to the
    # source. The 0..1 score is deliberately saturating (good for a yes/no flag) and
    # would erase that distance information, so it must NOT be used for localization.
    raw = cd["raw"]
    detectability = float(np.percentile(raw, 90) - np.median(raw[base]))

    signature = None
    if signature_model is not None:
        feat = signature_feat
        # channel NAMES don't matter to the CNN; feed the site's channels in E,N,Z order
        feat.components = cfg.components
        if len(cfg.components) == feat.n_channels:
            tm, _, prob = signature_curve(signature_model, feat, stream, step_sec=step_sec)
            # light smoothing + align onto the change-detector time grid
            if smooth_sec > 0:
                k = max(1, int(round(smooth_sec / step_sec)))
                prob = np.convolve(np.pad(prob, k // 2, mode="edge"),
                                   np.ones(k) / k, mode="valid")[:len(prob)]
            signature = np.interp(t, tm, prob)

    # ---- auto-selection by contrast ----
    c_change = _contrast(change, base)
    parts = [("change", change, c_change)]
    if signature is not None:
        parts.append(("signature", signature, _contrast(signature, base)))
    total = sum(c for _, _, c in parts)
    if total <= 0:                               # both flat -> equal weights
        weights = {n: 1.0 / len(parts) for n, _, _ in parts}
    else:
        weights = {n: c / total for n, _, c in parts}
    combined = sum(weights[n] * s for n, s, _ in parts)

    return dict(t_min=t, t_utc=cd["t_utc"], change=change, signature=signature,
                combined=combined, weights=weights, detectability=detectability,
                contrast={n: c for n, _, c in parts}, baseline_mask=base)


def array_detectability(results):
    """Per-sensor localization observable, computed at the ARRAY level.

    A single sensor's raw novelty is a bad distance proxy: a far, noisy sensor
    fires on its own environmental transients as much as a near sensor fires on the
    cascade. The DISCRIMINATIVE quantity is how much each sensor rises SPECIFICALLY
    DURING THE FLOW, relative to its baseline. We find the flow from the array
    consensus (when most sensors are elevated together), then measure each sensor's
    mean elevation there. A sensor whose activity is not synchronised with the flow
    (i.e. it does not really hear the cascade) scores ~0 -- correctly "far".

    ``results`` : list of dual_detect() outputs (same recording span). Returns a
    numpy array of detectability (>= 0), aligned with the input order.
    """
    from sklearn.metrics import roc_auc_score
    t0 = results[0]["t_min"]
    C = np.array([np.interp(t0, r["t_min"], r["combined"]) for r in results])
    base = results[0]["baseline_mask"]
    consensus = np.median(C, axis=0)                       # array-wide activity
    base_lvl = np.median(consensus[base])
    flow = consensus > max(0.5, base_lvl + 0.15)           # when the array is collectively on
    if flow.sum() < 3:                                     # fallback: top 20% of consensus
        flow = consensus >= np.percentile(consensus, 80)
    # Detectability = how well each sensor SEPARATES the flow window from baseline
    # (ROC-AUC of its score, mapped so 0.5 -> 0). Rank-based, so a far sensor whose
    # noise spikes at random times (not synchronised with the flow) scores ~0.
    y = np.r_[np.zeros(base.sum()), np.ones(flow.sum())]
    dety = []
    for i in range(len(results)):
        s = np.r_[C[i][base], C[i][flow]]
        try:
            dety.append(max(roc_auc_score(y, s) - 0.5, 0.0))
        except ValueError:
            dety.append(0.0)
    return np.array(dety)


def summarize(result, min_prob=0.5, min_run_sec=10.0, step_sec=0.5):
    """Turn a combined curve into a yes/no detection + when + how strong.

    A detection is a run of >= ``min_run_sec`` above ``min_prob`` (and above the
    baseline level), which avoids calling isolated spikes a detection.
    """
    t = result["t_min"]; c = result["combined"]; base = result["baseline_mask"]
    thr = max(min_prob, c[base].mean() + 0.2)
    above = c > thr
    need = int(round(min_run_sec / step_sec))
    # find the longest contiguous run above threshold
    best_len = run = 0; best_end = -1
    for i, a in enumerate(above):
        run = run + 1 if a else 0
        if run > best_len:
            best_len, best_end = run, i
    detected = best_len >= need
    if detected:
        i0, i1 = best_end - best_len + 1, best_end
        onset, offset, peak = t[i0], t[i1], float(c[i0:i1 + 1].max())
    else:
        onset = offset = peak = None
    return dict(detected=detected, threshold=float(thr), peak=peak,
                onset_min=onset, offset_min=offset,
                fraction_flagged=float(above.mean()))
