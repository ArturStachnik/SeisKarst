"""
PRODUCT 2 -- probabilistic source map.

Takes the per-sensor detectability from PRODUCT 1 plus a sensor-coordinate CSV and
produces a POSTERIOR probability map of where the cascade source is, by inverting
the decay of detectability with distance (see seiskarst/localize.py). It needs NO
ground truth and works for any number of sensors and any geometry.

Outputs
    outputs/source_posterior.png   the probability map + sensors + MAP + 68% region
    outputs/source_posterior.npz   the posterior grid (gx, gy, posterior) for reuse
    prints the MAP estimate and the 68% credible-region radius.

Usage
    python scripts/map_source.py --coords sensors.csv --detectability outputs/detectability.csv

Honesty: with a small surface array the posterior is a broad ZONE, not a point, and
DEPTH is not resolvable (see docs/LIMITATIONS.md). The map shows exactly that
uncertainty -- an elongated region where sensors do not surround the source.
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import seiskarst  # noqa: torch-first import guard (keeps import order safe)
from seiskarst import io as skio
from seiskarst.localize import localize
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_detectability(path):
    out = {}
    with open(path, "r", encoding="utf-8-sig") as fh:
        next(fh)  # header
        for line in fh:
            if "," in line:
                k, v = line.strip().split(",")[:2]
                out[k] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser(description="Probabilistic karst-cascade source map.")
    ap.add_argument("--coords", required=True, help="sensor coordinates CSV (id,east,north,elevation)")
    ap.add_argument("--detectability", required=True, help="detectability.csv from detect_cascade.py")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--truth", nargs=2, type=float, default=None,
                    metavar=("EAST", "NORTH"), help="optional known source (to score the estimate)")
    args = ap.parse_args()

    cfg = skio.load_config(args.config) if args.config else {}
    coords = skio.read_coords(args.coords)
    dety = read_detectability(args.detectability)

    ids = [k for k in coords if k in dety]
    if len(ids) < 3:
        sys.exit(f"need >=3 sensors with both coordinates and detectability (have {len(ids)})")
    R = np.array([coords[k] for k in ids])
    A = np.array([dety[k] for k in ids])
    print(f"localizing from {len(ids)} sensors")

    res = localize(R, A,
                   depth_range=tuple(cfg.get("depth_range", (0, 140, 10))),
                   grid_pad=cfg.get("grid_pad", 200))
    gx, gy, P = res["gx"], res["gy"], res["posterior2d"]
    map_xyz = res["map_xyz"]
    print(f"MAP estimate (east, north): {map_xyz[0]:.1f}, {map_xyz[1]:.1f}")
    print(f"68% credible region: ~{res['cred68_area']:.0f} m^2 (radius ~{res['cred68_radius']:.0f} m)")
    print("depth is not resolvable from a surface array (see docs/LIMITATIONS.md)")

    # centre the plot on the sensor centroid for readability
    e0, n0 = R[:, 0].mean(), R[:, 1].mean()
    fig, ax = plt.subplots(figsize=(9.5, 9))
    im = ax.contourf(gx - e0, gy - n0, P, levels=25, cmap="magma")
    ax.contour(gx - e0, gy - n0, P, levels=[res["cred68_thr"]], colors="cyan", linewidths=1.5)
    sc = ax.scatter(R[:, 0] - e0, R[:, 1] - n0, c=A, cmap="RdYlGn", s=240, edgecolor="k", zorder=3)
    for k, sid in enumerate(ids):
        ax.annotate(sid, (R[k, 0] - e0, R[k, 1] - n0), fontsize=8, ha="center", va="center", zorder=4)
    ax.scatter(map_xyz[0] - e0, map_xyz[1] - n0, marker="X", c="lime", s=230, edgecolor="k",
               zorder=5, label="MAP estimate")
    ax.plot([], [], color="cyan", label="68% credible region")
    if args.truth:
        ax.scatter(args.truth[0] - e0, args.truth[1] - n0, marker="*", c="red", s=460,
                   edgecolor="white", zorder=6, label="known source")
        err = np.hypot(map_xyz[0] - args.truth[0], map_xyz[1] - args.truth[1])
        ax.set_title(f"Probabilistic source map  (MAP {err:.0f} m from known source)", fontweight="bold")
    else:
        ax.set_title("Probabilistic source map\ncolour = P(source here) from the array's detectability",
                     fontweight="bold", fontsize=12)
    ax.set_xlabel("East of array centroid (m)"); ax.set_ylabel("North of array centroid (m)")
    ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.045, label="posterior probability")
    plt.colorbar(sc, ax=ax, fraction=0.045, label="sensor detectability")
    os.makedirs(args.out, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "source_posterior.png"), dpi=120)
    np.savez(os.path.join(args.out, "source_posterior.npz"), gx=gx, gy=gy,
             posterior=P, map_xyz=map_xyz, ids=ids, coords=R, detectability=A)
    print(f"saved {os.path.join(args.out, 'source_posterior.png')} and .npz")


if __name__ == "__main__":
    main()
