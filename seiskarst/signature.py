"""
The supervised flow-signature detector: load the trained CNN and slide it over a
continuous recording to produce a P(flow) curve.

The model artifact stores its own FeatureConfig and metadata, so inference always
reconstructs the exact features it was trained on. It answers a narrow question --
"does this window look like the turbulent-flow signature learned at site A?" -- and
is the SECOND opinion in the dual detector (the change detector is the first).
"""
import numpy as np
import torch
import obspy

from .features import FeatureConfig, stream_to_tensor, standardize
from .model import SmallCNN


def load_signature_model(path):
    """Load a trained signature model. Returns (model, FeatureConfig, meta_dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    feat = FeatureConfig.from_dict(ckpt["feature_config"])
    model = SmallCNN(n_channels=ckpt["n_channels"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, feat, ckpt.get("meta", {})


def save_signature_model(path, model, feat: FeatureConfig, meta: dict):
    """Persist a trained model together with its feature definition and metadata."""
    torch.save({"state_dict": model.state_dict(),
                "feature_config": feat.to_dict(),
                "n_channels": feat.n_channels,
                "meta": meta, "format_version": 1}, path)


@torch.no_grad()
def _predict(model, X, batch=512):
    Xs = torch.tensor(standardize(X))
    out = [torch.sigmoid(model(Xs[i:i + batch])) for i in range(0, len(Xs), batch)]
    return torch.cat(out).numpy()


def signature_curve(model, feat: FeatureConfig, stream, step_sec=0.5):
    """Slide the signature model over a continuous Stream.

    Returns (t_min, t_utc, prob): window-centre time in minutes from the start,
    the UTCDateTime centres, and P(flow) per window. ``feat.components`` must match
    the channels you pass (override feat.components with the site's codes if needed).
    """
    st = stream.copy()
    st.merge(method=1, fill_value="interpolate")
    traces = []
    for comp in feat.components:
        sel = st.select(channel=comp)
        if len(sel) == 0:
            raise ValueError(f"component {comp!r} not in recording "
                             f"(have {sorted({t.stats.channel for t in st})})")
        traces.append(sel[0])
    t0 = max(tr.stats.starttime for tr in traces)
    tend = min(tr.stats.endtime for tr in traces)

    win = feat.window_sec
    tensors, centres = [], []
    t = t0
    while t + win <= tend:
        wstream = obspy.Stream([tr.slice(t, t + win) for tr in traces])
        tensors.append(stream_to_tensor(wstream, feat))
        centres.append(t + win / 2.0)
        t += step_sec
    if not tensors:
        raise ValueError("recording shorter than one analysis window")
    prob = _predict(model, np.stack(tensors))
    t_min = np.array([(c - t0) / 60.0 for c in centres])
    return t_min, centres, prob
