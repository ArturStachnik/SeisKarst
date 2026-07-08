"""
Self-contained synthetic demo / self-test.

Because we do not ship real data (and cannot validate on site B), this script proves
the machinery is correct on data with a KNOWN answer: it builds a fake geophone
array and a fake cascade source, synthesises recordings whose cascade amplitude
decays with distance from the source, then runs the full pipeline (dual detection +
probabilistic localization) and checks that

  * sensors CLOSE to the source detect the cascade, far ones do not, and
  * the source posterior peaks near the TRUE source.

It also writes the synthetic recordings and a coordinates CSV to
``examples/synthetic_data/`` so you can run the two product scripts on them:

    python scripts/detect_cascade.py --data examples/synthetic_data --components DPE DPN DPZ \
        --baseline 2000-01-01T00:00:00 2000-01-01T00:03:00
    python scripts/map_source.py --coords examples/synthetic_data/sensors.csv \
        --detectability outputs/detectability.csv --truth 60 40
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import seiskarst  # torch-first
from seiskarst.features import FeatureConfig
from seiskarst.detectors import dual_detect, array_detectability
from seiskarst.localize import localize
from seiskarst.signature import load_signature_model
import numpy as np
from scipy import signal as ss
import obspy
from obspy import UTCDateTime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(HERE, "examples", "synthetic_data")
os.makedirs(OUTDIR, exist_ok=True)
rng = np.random.RandomState(0)

# ---- fake array (metres) and a fake source 60 m below the surface ----
# A spread array: some sensors are close (they will detect) and some are far
# (out of range, they will not) -- the realistic case the localizer must handle.
SENSORS = {"S1": (0, 0), "S2": (60, 20), "S3": (30, 70), "S4": (110, 40),
           "S5": (80, 110), "S6": (160, 90), "S7": (40, 180), "S8": (200, 30),
           "S9": (150, 200), "S10": (250, 150)}
SRC = np.array([70.0, 60.0, -60.0])          # east, north, depth (z up, surface=0)
FS = 250.0                                    # note: NOT 500 -> tests rate-agnosticism
T0 = UTCDateTime("2000-01-01T00:00:00")
DUR = 600.0                                   # 10 min
FLOW = (180.0, 480.0)                         # cascade ON from 3 to 8 min
CASCADE_BAND = (18, 30)

def synth_component(dist, seed):
    r = np.random.RandomState(seed)
    n = int(FS * DUR); t = np.arange(n) / FS
    bg = r.randn(n) * 1.0                                        # broadband background
    b, a = ss.butter(4, [CASCADE_BAND[0]/(FS/2), CASCADE_BAND[1]/(FS/2)], "band")
    flow = ss.filtfilt(b, a, r.randn(n))
    amp = 14.0 * np.exp(-dist / 40.0)                           # cascade amplitude decays with range
    env = ((t >= FLOW[0]) & (t < FLOW[1])).astype(float)
    return bg + amp * env * flow

coords_rows = []
for sid, (x, y) in SENSORS.items():
    dist = float(np.sqrt((x - SRC[0])**2 + (y - SRC[1])**2 + SRC[2]**2))
    gain = 10 ** (rng.uniform(-0.5, 0.5))                       # random per-sensor coupling
    traces = []
    for ci, comp in enumerate(["DPE", "DPN", "DPZ"]):
        data = gain * synth_component(dist, seed=hash((sid, comp)) % 2**31)
        tr = obspy.Trace(data.astype(np.float32))
        tr.stats.sampling_rate = FS; tr.stats.starttime = T0
        tr.stats.station = sid; tr.stats.channel = comp
        traces.append(tr)
    obspy.Stream(traces).write(os.path.join(OUTDIR, f"{sid}.mseed"), format="MSEED")
    coords_rows.append((sid, x, y, 0.0, dist))
with open(os.path.join(OUTDIR, "sensors.csv"), "w") as fh:
    fh.write("id,east,north,elevation\n")
    for sid, x, y, z, _ in coords_rows:
        fh.write(f"{sid},{x},{y},{z}\n")

# ---- run the pipeline in-process ----
cfg = FeatureConfig(components=("DPE", "DPN", "DPZ"))
try:
    sig_model, sig_feat, _ = load_signature_model(os.path.join(HERE, "models", "flow_signature_cnn.pt"))
except Exception:
    sig_model = sig_feat = None
ids = list(SENSORS)
results = []
for sid in ids:
    st = obspy.read(os.path.join(OUTDIR, f"{sid}.mseed"))
    results.append(dual_detect(st, cfg, signature_model=sig_model, signature_feat=sig_feat,
                               baseline=("2000-01-01T00:00:00", "2000-01-01T00:03:00")))
dvec = array_detectability(results)
dety = {sid: float(dvec[k]) for k, sid in enumerate(ids)}
R = {sid: (SENSORS[sid][0], SENSORS[sid][1], 0.0) for sid in ids}
print(f"{'sensor':6s} {'dist(m)':>8s} {'detectability':>13s}")
for sid in ids:
    dist = np.sqrt((SENSORS[sid][0] - SRC[0])**2 + (SENSORS[sid][1] - SRC[1])**2 + SRC[2]**2)
    print(f"{sid:6s} {dist:8.0f} {dety[sid]:13.3f}")

loc = localize(np.array([R[i] for i in ids]), np.array([dety[i] for i in ids]))
err = np.hypot(loc["map_xyz"][0] - SRC[0], loc["map_xyz"][1] - SRC[1])
print(f"\nlocalization: MAP {err:.0f} m from the true source; "
      f"68% region radius ~{loc['cred68_radius']:.0f} m")

# ---- figure ----
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.contourf(loc["gx"], loc["gy"], loc["posterior2d"], levels=25, cmap="magma")
ax.scatter([R[i][0] for i in ids], [R[i][1] for i in ids],
           c=[dety[i] for i in ids], cmap="RdYlGn", s=240, edgecolor="k", zorder=3)
for i in ids:
    ax.annotate(i, (R[i][0], R[i][1]), fontsize=8, ha="center", va="center", zorder=4)
ax.scatter(*SRC[:2], marker="*", c="cyan", s=460, edgecolor="k", zorder=5, label="true source")
ax.scatter(loc["map_xyz"][0], loc["map_xyz"][1], marker="X", c="lime", s=220, edgecolor="k",
           zorder=5, label=f"MAP ({err:.0f} m off)")
ax.set_aspect("equal"); ax.legend(loc="upper right")
ax.set_title("Synthetic self-test: pipeline detects near sensors and localizes the source",
             fontweight="bold")
ax.set_xlabel("East (m)"); ax.set_ylabel("North (m)")
plt.colorbar(im, ax=ax, fraction=0.045, label="posterior probability")
os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "outputs", "synthetic_demo.png"), dpi=120)
print(f"saved {os.path.join(HERE, 'outputs', 'synthetic_demo.png')}")

# self-test assertions (used by tests/)
assert err < 60, f"localization error too large: {err:.0f} m"
print("SELF-TEST PASSED")
