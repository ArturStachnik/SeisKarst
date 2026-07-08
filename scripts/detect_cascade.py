"""
PRODUCT 1 -- automatic cascade detection on a seismic array.

Runs the dual detector (change-from-baseline + flow-signature CNN, auto-selected by
contrast) on every MiniSEED recording in a folder, and writes:

  outputs/<sensor>_detection.png   per-sensor curves (change / signature / combined)
  outputs/detection_summary.csv    one row per sensor: detected? peak, onset/offset,
                                   auto-selection weights, contrast
  outputs/detectability.csv        id,detectability  -> the input to PRODUCT 2
  outputs/detection_overview.png   all sensors stacked, sorted by detectability

Everything is driven by files: a data folder, a YAML config and CLI flags. Nothing
is site-specific in the code.

Usage
-----
    python scripts/detect_cascade.py --data DATA_DIR --config config.yaml
    python scripts/detect_cascade.py --data DATA_DIR --components HHE HHN HHZ \
                                     --baseline 2024-09-01T00:00:00 2024-09-01T00:10:00
Site-B tip: give a KNOWN quiet window with --baseline; otherwise the first 20% of
each record is assumed quiet. Trust the change-from-baseline curve first; the
signature CNN is reliable only if B's band is close to site A's (its weight will
fall automatically if it is not).
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import seiskarst  # noqa: torch-first import guard
from seiskarst.features import FeatureConfig
from seiskarst.signature import load_signature_model
from seiskarst.detectors import dual_detect, summarize, array_detectability
from seiskarst import io as skio, qc
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import obspy

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description="Detect a karst cascade across a geophone array.")
    ap.add_argument("--data", required=True, help="folder of MiniSEED (one file per sensor)")
    ap.add_argument("--config", default=None, help="YAML config (optional)")
    ap.add_argument("--components", nargs="+", default=None, help="channel codes, E N Z order")
    ap.add_argument("--baseline", nargs=2, metavar=("START", "END"), default=None)
    ap.add_argument("--model", default=os.path.join(HERE, "models", "flow_signature_cnn.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    args = ap.parse_args()

    cfg_file = skio.load_config(args.config) if args.config else {}
    components = tuple(args.components or cfg_file.get("components", ["DPE", "DPN", "DPZ"]))
    baseline = args.baseline or cfg_file.get("baseline")
    feat_cfg = FeatureConfig(components=components,
                             fmax_hz=cfg_file.get("fmax_hz", 50.0))
    os.makedirs(args.out, exist_ok=True)

    # load the signature model once (optional; the change detector works without it)
    sig_model = sig_feat = None
    try:
        sig_model, sig_feat, _ = load_signature_model(args.model)
        print(f"signature model: {args.model}")
    except Exception as e:
        print(f"signature model unavailable ({e}); using change-from-baseline only")

    recordings = skio.find_recordings(args.data)
    if not recordings:
        sys.exit(f"no MiniSEED found under {args.data}")
    print(f"{len(recordings)} sensors: {', '.join(recordings)}")

    recs = []   # (sid, dual_detect result, summary)
    for sid, path in recordings.items():
        st = obspy.read(path)
        q = qc.check_stream(st, components)
        for w in q["warnings"]:
            print(f"  [{sid}] QC: {w}")
        if not q["present"]:
            continue
        # use only the components actually present, keeping E,N,Z order
        cfg = FeatureConfig(components=tuple(c for c in components if c in q["present"]),
                            fmax_hz=feat_cfg.fmax_hz)
        res = dual_detect(st, cfg, signature_model=sig_model, signature_feat=sig_feat,
                          baseline=baseline)
        summ = summarize(res)
        recs.append((sid, res, summ))
        print(f"  [{sid}] detected={summ['detected']}  peak={summ['peak']}  weights={res['weights']}")

        # per-sensor figure
        fig, ax = plt.subplots(figsize=(12, 3.6))
        ax.plot(res["t_min"], res["change"], lw=.7, color="tab:blue", alpha=.7, label="change-from-baseline")
        if res["signature"] is not None:
            ax.plot(res["t_min"], res["signature"], lw=.7, color="tab:orange", alpha=.7, label="flow signature")
        ax.plot(res["t_min"], res["combined"], lw=1.3, color="tab:purple", label="combined")
        ax.axhline(summ["threshold"], color="k", ls="--", lw=.6)
        ax.set_ylim(-.02, 1.02); ax.set_xlabel("minutes"); ax.set_ylabel("P(flow)")
        ax.set_title(f"{sid}   detected={summ['detected']}   weights={res['weights']}", fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
        plt.tight_layout(); plt.savefig(os.path.join(args.out, f"{sid}_detection.png"), dpi=110); plt.close()

    # Array-level detectability (discriminative: how well each sensor separates the
    # consensus flow from baseline). Decays with distance -> the observable for PRODUCT 2.
    dvec = array_detectability([r for _, r, _ in recs])
    rows, curves = [], []
    for (sid, res, summ), d in zip(recs, dvec):
        rows.append(dict(id=sid, detected=summ["detected"], peak=summ["peak"],
                         onset_min=summ["onset_min"], offset_min=summ["offset_min"],
                         detectability=round(float(d), 3),
                         w_change=round(res["weights"].get("change", 0), 2),
                         w_signature=round(res["weights"].get("signature", 0), 2)))
        curves.append((sid, res, float(d)))

    # summary CSV + detectability CSV (input to PRODUCT 2)
    import csv as _csv
    with open(os.path.join(args.out, "detection_summary.csv"), "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(args.out, "detectability.csv"), "w", newline="") as fh:
        fh.write("id,detectability\n")
        for r in rows:
            fh.write(f"{r['id']},{r['detectability']}\n")

    # overview figure, sensors sorted by detectability
    curves.sort(key=lambda x: -x[2])
    n = len(curves)
    fig, axes = plt.subplots(n, 1, figsize=(12, 1.5 * n + 1), sharex=True, squeeze=False)
    for ax, (sid, res, dety) in zip(axes[:, 0], curves):
        ax.plot(res["t_min"], res["combined"], lw=1, color="tab:purple")
        ax.fill_between(res["t_min"], 0, res["combined"], color="tab:purple", alpha=.15)
        ax.set_ylim(0, 1); ax.set_ylabel(f"{sid}\n{dety:.1f}", fontsize=8, rotation=0, ha="right", va="center")
    axes[-1, 0].set_xlabel("minutes into recording")
    fig.suptitle("Cascade detection across the array (sorted by detectability)", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(os.path.join(args.out, "detection_overview.png"), dpi=120); plt.close()

    ndet = sum(r["detected"] for r in rows)
    print(f"\n{ndet}/{len(rows)} sensors detected the cascade.")
    print(f"outputs in {args.out}:  detection_summary.csv, detectability.csv, "
          f"detection_overview.png, <sensor>_detection.png")
    print("next: python scripts/map_source.py --coords sensors.csv "
          "--detectability outputs/detectability.csv")


if __name__ == "__main__":
    main()
