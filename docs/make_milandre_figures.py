"""
Generate the README result figures from the real Milandre (site A) data by running
the actual SeisKarst pipeline on the 9 surface sensors. Not shipped (needs the raw
data); kept for provenance. Outputs -> docs/img/.
  1_detection_milandre.png   detection curve on the best surface sensor
  2_distance_decay.png       detectability vs distance to the surveyed waterfall
  3_probability_map.png      the source posterior (the headline figure)
"""
import os, sys, glob, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import seiskarst
from seiskarst.features import FeatureConfig
from seiskarst.detectors import dual_detect, summarize, array_detectability
from seiskarst.signature import load_signature_model
from seiskarst.localize import localize
import numpy as np
from scipy.stats import pearsonr
import obspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

FE = r"C:\Users\Artur\Desktop\ML_Seis\fullEx\Milandre_Database_fullEx_ML"
IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = ("2024-08-23T00:32:00", "2024-08-23T00:38:00")   # quiet part of WR3
COORD = {  # real surface coordinates (CH1903+/LV95): east, north, elevation
    "Node_1_1": (2567429.8171, 1257420.5673, 520.2207), "Node_1_2": (2567435.7681, 1257406.6957, 520.5066),
    "Node_1_3": (2567419.7456, 1257408.3212, 520.5557), "Node_2_1": (2567388.3882, 1257289.8172, 523.7761),
    "Node_2_2": (2567399.3589, 1257292.1627, 524.0086), "Node_2_3": (2567391.9915, 1257302.4658, 523.2428),
    "Node_3_1": (2567314.3763, 1257526.0874, 519.7400), "Node_3_2": (2567327.3283, 1257534.9108, 520.1447),
    "Node_3_3": (2567311.5717, 1257510.8987, 519.1718),
}
WF = (2567400.936272, 1257484.593192, 460.0)

cfg = FeatureConfig(components=("DPE", "DPN", "DPZ"))
sig_model, sig_feat, _ = load_signature_model(os.path.join(HERE, "models", "flow_signature_cnn.pt"))

from obspy import UTCDateTime
from sklearn.metrics import roc_auc_score
FLOW = ("2024-08-23T00:42:00", "2024-08-23T00:47:00")   # sustained flow (onset dropped)

# Discriminative detectability: how well each sensor's score separates the KNOWN
# sustained-flow window from the baseline window (ROC-AUC). This is robust to a far
# sensor's environmental noise -- noise raises the score at random times, not
# specifically during the flow, so it does not separate the two windows (AUC ~ 0.5).
ids = list(COORD)
results, dety = {}, {}
fa, fb = UTCDateTime(FLOW[0]), UTCDateTime(FLOW[1])
ba, bb = UTCDateTime(BASELINE[0]), UTCDateTime(BASELINE[1])
for nd in ids:
    st = obspy.read(glob.glob(os.path.join(FE, nd, "ASN", "WR3", "*.mseed"))[0])
    res = dual_detect(st, cfg, signature_model=sig_model, signature_feat=sig_feat, baseline=BASELINE)
    results[nd] = res
    c = np.array(res["t_utc"]); sc = res["combined"]
    bmask = np.array([ba <= x < bb for x in c]); fmask = np.array([fa <= x < fb for x in c])
    y = np.r_[np.zeros(bmask.sum()), np.ones(fmask.sum())]
    dety[nd] = float(roc_auc_score(y, np.r_[sc[bmask], sc[fmask]]))
    d = np.sqrt(sum((COORD[nd][i]-WF[i])**2 for i in range(3)))
    print(f"{nd:10s} dist={d:6.0f} m  detectability(AUC)={dety[nd]:.3f}")

dist = {n: np.sqrt(sum((COORD[n][i]-WF[i])**2 for i in range(3))) for n in COORD}
d_arr = np.array([dist[n] for n in COORD]); a_arr = np.array([dety[n] for n in COORD])
r, p = pearsonr(d_arr, a_arr)
print(f"detectability vs distance: r={r:+.2f} (p={p:.3f})")

# ---- Fig 1: detection curve on the best sensor ----
best = max(COORD, key=lambda n: dety[n]); res = results[best]; s = summarize(res)
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(res["t_min"], res["change"], lw=.8, color="tab:blue", alpha=.7, label="change-from-baseline")
if res["signature"] is not None:
    ax.plot(res["t_min"], res["signature"], lw=.8, color="tab:orange", alpha=.7, label="flow signature (CNN)")
ax.plot(res["t_min"], res["combined"], lw=1.4, color="tab:purple", label="combined")
ax.axhline(s["threshold"], color="k", ls="--", lw=.6)
ax.set_ylim(-.02, 1.02); ax.set_xlabel("minutes into recording"); ax.set_ylabel("P(cascade)")
ax.set_title(f"Detection at surface sensor {best} (Milandre WR3): cascade onset near min 11",
             fontweight="bold")
ax.legend(loc="upper right", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(IMG, "1_detection_milandre.png"), dpi=120); plt.close()

# ---- Fig 2: distance decay ----
fig, ax = plt.subplots(figsize=(7.5, 5))
for n in COORD:
    c = {"1": "tab:green", "2": "tab:red", "3": "tab:orange"}[n.split("_")[1]]
    ax.scatter(dist[n], dety[n], color=c, s=70)
    ax.annotate(n.replace("Node_", ""), (dist[n], dety[n]), fontsize=8, xytext=(4, 3), textcoords="offset points")
ax.set_xlabel("slant distance sensor -> waterfall (m)"); ax.set_ylabel("detectability")
ax.set_title(f"Detectability decays with distance to the source (r = {r:+.2f})\n"
             "this is what the probability map inverts", fontweight="bold", fontsize=11)
plt.tight_layout(); plt.savefig(os.path.join(IMG, "2_distance_decay.png"), dpi=120); plt.close()

# ---- Fig 3: probability map (headline) ----
ids = list(COORD); R = np.array([COORD[n] for n in ids]); A = np.array([dety[n] for n in ids])
loc = localize(R, A)
e0, n0 = R[:, 0].mean(), R[:, 1].mean()
mx, my = loc["map_xyz"][0], loc["map_xyz"][1]
err = np.hypot(mx - WF[0], my - WF[1])
fig, ax = plt.subplots(figsize=(9.5, 9))
im = ax.contourf(loc["gx"] - e0, loc["gy"] - n0, loc["posterior2d"], levels=25, cmap="magma")
ax.contour(loc["gx"] - e0, loc["gy"] - n0, loc["posterior2d"], levels=[loc["cred68_thr"]],
           colors="cyan", linewidths=1.5)
sc = ax.scatter(R[:, 0] - e0, R[:, 1] - n0, c=A, cmap="RdYlGn", s=240, edgecolor="k", zorder=3)
for n in ids:
    ax.annotate(n.replace("Node_", ""), (COORD[n][0]-e0, COORD[n][1]-n0), fontsize=8, ha="center", va="center", zorder=4)
ax.scatter(WF[0]-e0, WF[1]-n0, marker="*", c="cyan", s=460, edgecolor="k", zorder=5, label="TRUE waterfall (surveyed)")
ax.scatter(mx-e0, my-n0, marker="X", c="lime", s=220, edgecolor="k", zorder=5, label=f"MAP estimate ({err:.0f} m off)")
ax.plot([], [], color="cyan", label="68% credible region")
ax.set_xlabel("East of array centroid (m)"); ax.set_ylabel("North of array centroid (m)")
ax.set_title("Probabilistic source map from 9 surface sensors (Milandre)\n"
             f"colour = P(source here); MAP estimate {err:.0f} m from the surveyed waterfall",
             fontweight="bold", fontsize=12)
ax.legend(loc="upper right", fontsize=9); ax.set_aspect("equal")
plt.colorbar(im, ax=ax, fraction=0.045, label="posterior probability")
plt.tight_layout(); plt.savefig(os.path.join(IMG, "3_probability_map.png"), dpi=120); plt.close()
print(f"\nMAP {err:.0f} m from waterfall; 68% radius ~{loc['cred68_radius']:.0f} m")
print("saved 3 figures to docs/img/")
