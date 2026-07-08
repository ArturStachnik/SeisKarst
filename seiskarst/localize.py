"""
Probabilistic source localization by AMPLITUDE (a posterior over location).

Why amplitude and not travel-time / beamforming?
    Turbulent flow is a DIFFUSE, noise-like source: it has no sharp, coherent
    arrival, so there is no clean inter-station delay to triangulate (beamforming
    on the flow band produces a flat, unfocused image). What DOES carry location
    information is that the per-sensor DETECTABILITY falls off with distance to the
    source. We invert that decay.

Method (Bayesian grid search; see Tarantola 2005 and Lomax et al. 2000):
    For every candidate source location on a 3-D grid we compute the distances to
    all sensors, fit the observed detectability as a decreasing function of those
    distances, and turn the misfit into a likelihood. Normalising over the grid
    gives a POSTERIOR probability map. We report the maximum-a-posteriori (MAP)
    point AND a credible region -- never a bare point, because with a small surface
    array the posterior is genuinely broad.

Observable = per-sensor DETECTABILITY (the detector's contrast/score), NOT raw
amplitude. Raw amplitude is contaminated by each sensor's ground coupling (a
well-coupled far sensor can look louder than a poorly-coupled near one), which
wrecks the inversion; detectability is a per-sensor SNR and is far more robust.

Depth note: a planar surface array has little vertical resolution, and amplitude
depth trades off with the (unknown) attenuation law, so DEPTH is effectively
unconstrained. The horizontal posterior (the map) is the usable product. See
docs/LIMITATIONS.md.
"""
import numpy as np


def localize(coords, detectability, depth_range=(0, 140, 10), grid_pad=200,
             grid_n=100, sigma=0.4):
    """
    Parameters
    ----------
    coords : (M, 3) array of sensor positions (x_east, y_north, z_up), any metric CRS.
    detectability : (M,) per-sensor detectability (e.g. the dual detector's contrast
        or peak combined score). Higher = the sensor hears the source better.
    depth_range : (start, stop, step) metres BELOW the array to scan for the source.
    grid_pad, grid_n : horizontal grid extent (m) around the sensors, and resolution.
    sigma : assumed observation noise on the (normalised) detectability.

    Returns dict(gx, gy, posterior2d, map_xyz, cred68_mask, cred68_area,
                 cred68_radius). ``posterior2d`` is the depth-marginalised horizontal
        posterior, peak-normalised for plotting.
    """
    R = np.asarray(coords, float)
    A = np.asarray(detectability, float)
    # Normalise the observable to unit spread so the likelihood width (sigma) is
    # SCALE-INVARIANT: the same sigma is sensible whether detectability is an AUC
    # (0..1) or a contrast (0..40). sigma is then "residual as a fraction of the
    # observable's spread across the array".
    A = (A - A.mean()) / (A.std() + 1e-9)
    x0, x1 = R[:, 0].min() - grid_pad, R[:, 0].max() + grid_pad
    y0, y1 = R[:, 1].min() - grid_pad, R[:, 1].max() + grid_pad
    gx = np.linspace(x0, x1, grid_n)
    gy = np.linspace(y0, y1, int(grid_n * (y1 - y0) / (x1 - x0)) or grid_n)
    GX, GY = np.meshgrid(gx, gy)
    zsurf = R[:, 2].mean()
    depths = np.arange(*depth_range)

    # log-likelihood on the 3-D grid. Forward model: detectability ~ c0 + c1*distance
    # (a decreasing linear fit, fitted per candidate). A candidate that makes the
    # (distance, detectability) relation TIGHT gets a high likelihood.
    post3d = np.empty((len(depths), *GX.shape))
    for k, dz in enumerate(depths):
        zc = zsurf - dz
        for i in range(GX.shape[0]):
            for j in range(GX.shape[1]):
                d = np.sqrt((R[:, 0] - GX[i, j])**2 + (R[:, 1] - GY[i, j])**2 + (R[:, 2] - zc)**2)
                X = np.vstack([np.ones_like(d), d]).T
                coef, *_ = np.linalg.lstsq(X, A, rcond=None)
                ssr = np.sum((A - X @ coef)**2)
                post3d[k, i, j] = -0.5 * ssr / sigma**2

    post3d = np.exp(post3d - post3d.max())
    post3d /= post3d.sum()
    kbest = np.unravel_index(post3d.argmax(), post3d.shape)
    map_xyz = np.array([GX[kbest[1], kbest[2]], GY[kbest[1], kbest[2]],
                        zsurf - depths[kbest[0]]])

    post2d = post3d.sum(axis=0)                    # marginalise over depth
    post2d /= post2d.max()

    # 68% highest-posterior-density credible region (horizontal)
    flat = np.sort(post2d.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    thr68 = flat[np.searchsorted(cum, 0.68)]
    cell = (gx[1] - gx[0]) * (gy[1] - gy[0])
    mask68 = post2d >= thr68
    area68 = mask68.sum() * cell
    return dict(gx=gx, gy=gy, posterior2d=post2d, map_xyz=map_xyz,
                cred68_mask=mask68, cred68_thr=float(thr68),
                cred68_area=float(area68), cred68_radius=float(np.sqrt(area68 / np.pi)))
