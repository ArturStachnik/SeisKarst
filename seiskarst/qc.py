"""
Quality control on input recordings. Bad traces silently produce bad detections,
so every recording is checked and problems are reported (not hidden) before use.
"""
import numpy as np


def check_stream(stream, components, min_minutes=2.0):
    """Return a dict of QC flags/warnings for one sensor's Stream.

    Checks: requested components present, gaps/masked samples, dead (flat) channels,
    very short records, and reports the sampling rate. Nothing is dropped -- the
    caller decides what to do with the warnings.
    """
    warns = []
    have = sorted({tr.stats.channel for tr in stream})
    present = [c for c in components if c in have]
    if not present:
        warns.append(f"none of {components} present (have {have})")
    if stream.get_gaps():
        warns.append(f"{len(stream.get_gaps())} gap(s) -> will be interpolated on merge")
    fs = {float(tr.stats.sampling_rate) for tr in stream}
    dur = min((tr.stats.endtime - tr.stats.starttime) for tr in stream) / 60.0
    if dur < min_minutes:
        warns.append(f"short record ({dur:.1f} min < {min_minutes} min)")
    for tr in stream:
        d = tr.data
        if np.ma.isMaskedArray(d):
            d = d.compressed()
        if d.size and float(np.std(d)) == 0.0:
            warns.append(f"channel {tr.stats.channel} is flat (dead sensor?)")
    return dict(ok=len([w for w in warns if "none of" in w]) == 0,
                channels=have, present=present,
                sampling_rate=sorted(fs), duration_min=round(dur, 2), warnings=warns)
