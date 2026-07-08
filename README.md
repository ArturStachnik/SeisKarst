# SeisKarst

**Seismic detection and probabilistic localization of underground rivers
(turbulent subterranean water flow) from surface geophone arrays.**

Underground rivers in karst systems are invisible from the surface, yet knowing
where they run matters for hydrogeology, water resources, and hazard assessment.
SeisKarst answers two field questions from ordinary surface geophone recordings:

1. **Is underground water flowing, and when?** → `scripts/detect_cascade.py`
2. **Where is the flow?** → `scripts/map_source.py` (a *probability map*)

SeisKarst uses **surface sensors only** — the deployable, transferable case. It
was validated on a controlled experiment at the Milandre cave (Switzerland,
2024), where an underground waterfall (cascade) was switched on and off as a
known, controllable source of turbulent flow — see
[Validation](#validation-the-milandre-cascade-experiment).

> **Status: research proof-of-concept.** The labels come from 3 controlled
> cascade releases at a single site. Every metric is honest
> (leave-one-experiment-out, reported per event), and the tool reports
> uncertainty rather than false precision. See
> [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

---

## How it works

The pipeline has two stages. **Detection** decides, per sensor, whether the
seismic signature of turbulent underground flow is present and how strongly.
**Localization** inverts those per-sensor detection strengths into a posterior
probability map of the source position.

### Stage 1 — Detection

Detection runs **two complementary detectors** on each sensor and combines them:

| Detector | What it does | Why it transfers to a new site |
|---|---|---|
| **change-from-baseline** (unsupervised) | flags a new, persistent spectral pattern relative to each sensor's *own* quiet baseline | site-adaptive: **no labels, no fixed band, any gain or sampling rate** — the primary detector at a new site |
| **flow-signature CNN** (supervised) | "does this look like the turbulent-flow signature learned at Milandre?" | band-limited < 50 Hz (rate-agnostic), per-channel standardised (gain-invariant), frequency-shift augmented (band-shift tolerant) |

They fail in opposite regimes, so a single site cannot know a priori which to
trust. **SeisKarst auto-selects with no labels**: each detector is scored by its
*contrast* — how far its high-signal windows rise above its baseline
distribution — and the combined curve is the contrast-weighted average. If the
CNN's band does not transfer to the new site, its contrast collapses and it
fades out on its own; the change detector then carries the detection. Both
curves and the weights are always reported so you can see which detector did
the work.

### Stage 2 — Localization

Turbulent flow is a **diffuse, noise-like source**: it has no sharp, coherent
seismic arrival, so classic **travel-time triangulation / beamforming does not
work** (we tried — the beam is unfocused). What *does* carry location
information is that **each sensor's detectability falls off with distance to
the source**. We invert that decay in a Bayesian way:

1. **Detectability per sensor.** For every geophone we measure how strongly it
   detects the flow — a number that is large near the source and ~0 far away.

2. **Bayesian grid search.** We lay a grid over the ground (and depth). For
   every candidate source location we compute the distances to all sensors,
   fit the observed detectabilities as a decreasing function of those
   distances, and turn the misfit into a likelihood. Normalising over the grid
   gives a **posterior probability map**. This is a standard
   probabilistic-location approach (Tarantola 2005; Lomax et al. 2000).

3. **Report a distribution, never a bare point.** With a small surface array
   the posterior is genuinely a **zone**, so we always show the credible
   region. And because a flat surface array has almost no vertical resolution
   (and amplitude trades off with the unknown attenuation), **depth is not
   resolvable** — the map is horizontal. This is stated honestly, not hidden.
   See [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

One subtlety worth stressing: the localization observable is **detectability (a
per-sensor signal-to-noise), not raw amplitude**. Raw amplitude is corrupted by
each sensor's ground coupling — a well-coupled far sensor can look louder than
a poorly-coupled near one — which wrecks the inversion. Detectability is
coupling-robust, and it is what makes the map land on the source.

---

## Quickstart

```bash
# 0) install (see requirements.txt); on the original machine: micromamba run -n swe-iso
pip install -r requirements.txt

# 1) prove the whole pipeline works on synthetic data with a KNOWN answer
python examples/synthetic_demo.py

# 2) DETECT underground flow across an array (a folder of MiniSEED, one file per sensor)
python scripts/detect_cascade.py --data DATA_DIR --components HHE HHN HHZ \
       --baseline 2024-09-01T00:00:00 2024-09-01T00:10:00
#    -> outputs/detectability.csv  (+ per-sensor and overview figures)

# 3) MAP the source (needs a sensor-coordinate CSV: id,east,north,elevation)
python scripts/map_source.py --coords sensors.csv \
       --detectability outputs/detectability.csv
#    -> outputs/source_posterior.png  (+ .npz grid)
```

Everything is driven by **files** (a data folder, a coordinates CSV, an optional
YAML config) — nothing is site-specific in the code, so a new site with a
different number of sensors and a different geometry just works. See
`config.example.yaml` and `sensors.example.csv`.

Deployment tips for a new site:
- Give a **known quiet window** with `--baseline`; otherwise the first 20 % of
  each record is assumed quiet.
- **Trust the change-from-baseline curve first**; the CNN is reliable only if
  the new site's band is close to Milandre's (its weight drops automatically if
  not).
- Detection is only expected within roughly **~110 m** of the source (Milandre
  calibration); deploy sensors accordingly, ideally in small clusters and
  **surrounding** the suspected conduit to tighten the posterior.

---

## Validation: the Milandre cascade experiment

You cannot switch a natural underground river on and off — so to validate the
method we used the next best thing: a **controlled cascade experiment** at the
Milandre cave (Switzerland, 2024). An underground waterfall was switched on and
off while a surface + underground geophone array recorded, and the waterfall
position was independently surveyed. The cascade is simply a **controllable,
ground-truthed instance of turbulent underground flow** — exactly the signal
SeisKarst targets. That ground truth is what lets us show the method actually
works.

### Detection at a surface sensor

![Detection at a surface sensor](docs/img/1_detection_milandre.png)

The combined detection curve rises and falls with the controlled on/off cycles
of the cascade, at surface sensors, with no labels used at inference time.

### Detectability decays with distance — the signal is real

![Detectability decays with distance](docs/img/2_distance_decay.png)

On Milandre the decay of per-sensor detectability against the *independently
surveyed* waterfall position is very clear (Pearson r ≈ −0.94). That a faint
surface signal falls off with distance to a source measured by a completely
separate method is exactly what proves the signal is **real flow energy, not
noise or an artifact**. This decay is also the observable the localization
inverts.

### The headline result: a probability map of the source

![Probabilistic source map on Milandre](docs/img/3_probability_map.png)

From 9 surface geophones alone, SeisKarst produces a **posterior probability
map** of where the flow is. On Milandre the maximum-a-posteriori (MAP) estimate
lands **~20 m from the independently surveyed waterfall** (cyan star), and the
true source sits inside the 68 % credible region.

How to read it:
- **Colour = P(source is here)** — the posterior probability over ground
  position.
- **Dots = the geophones**, coloured by how well each one detects the flow
  (green = strong, red = nothing). Notice they cluster: the near sensors
  (`1_x`, `3_x`) are green, the far ones (`2_x`) are red.
- **Green ✕ = the MAP estimate** (most probable point). **Cyan ✕ star = the
  true, surveyed source** (shown here only to validate; it is *not* an input).
- **Cyan contour = the 68 % credible region** — the honest uncertainty. It is
  an elongated "banana", not a disc, because the array does not surround the
  source: there are no sensors to the NE, so the posterior stretches that way.

---

## What's in here

```
seiskarst/            the library (heavily commented; read these to learn the method)
  features.py         waveform -> rate-agnostic, band-limited spectrogram
  changedetect.py     unsupervised change-from-baseline detector
  model.py            the small CNN + frequency-shift augmentation
  signature.py        load / run the trained flow-signature CNN
  detectors.py        the dual detector + label-free auto-selection
  localize.py         Bayesian amplitude localization (the posterior map)
  io.py, qc.py        file loading and quality control
scripts/
  detect_cascade.py   PRODUCT 1 -- detection across an array
  map_source.py       PRODUCT 2 -- probabilistic source map
examples/
  synthetic_demo.py   self-contained self-test (known answer) + example data writer
docs/
  METHODS.md          every method explained in depth, with references
  LIMITATIONS.md      what it can and cannot do (incl. depth), honestly
models/               the trained flow-signature CNN
references.bib        all citations
```

## Methodology & references

Each choice is explained with citations in **[docs/METHODS.md](docs/METHODS.md)**
and collected in `references.bib`. In short: STFT power spectra (Welch 1967);
band-limiting for rate-invariance and per-channel standardisation for gain-
invariance; unsupervised change/novelty detection; frequency-shift augmentation
after SpecAugment (Park et al. 2019); a small CNN with leave-one-event-out
validation; probabilistic amplitude localization (Tarantola 2005; Lomax et al.
2000; array-seismology context in Rost & Thomas 2002); karst ambient-noise
context (Perez et al. 2025). Tools: ObsPy (Beyreuther et al. 2010), SeisBench /
PhaseNet (Woollam et al. 2022; Zhu & Beroza 2019); imbalance-aware metrics
(Saito & Rehmsmeier 2015).

## Environment

Python scientific stack: numpy, scipy, scikit-learn, torch, obspy, matplotlib,
pyyaml (see `requirements.txt`). **Windows note:** PyTorch must be imported
before scipy/obspy or its DLLs fail (`WinError 127`); `import seiskarst` does
this first, so keep it as the first import in any entry point.

## Limitations (read before over-claiming)

Surface detection is real but **weak and short-range** (~110 m); localization
is a **probabilistic zone**, not a metric point; **depth is not resolvable**
from a surface array; and the site-B transfer is *designed for* but not yet
field-validated. Full detail — with the physics of why depth cannot be
recovered — is in **[docs/LIMITATIONS.md](docs/LIMITATIONS.md)**.

---

## Author

Developed by **Artur Stachnik** for **SISKA** (Institut Suisse de Spéléologie et
de Karstologie / Swiss Institute for Speleology and Karst Studies). Built and
validated on the Milandre cascade experiment (Switzerland, 2024).

## Citing this work

If you use SeisKarst (the software, the method, or the results) in academic
work, reports, or derivative software, **please cite it**:

> Stachnik, A. (2026). *SeisKarst: Seismic detection and probabilistic
> localization of underground rivers from surface geophone arrays.* SISKA
> (Institut Suisse de Spéléologie et de Karstologie).

A machine-readable `CITATION.cff` is included, so GitHub shows a **"Cite this
repository"** button and reference managers can import the citation directly.

## License

Released under the **MIT License** — see [LICENSE](LICENSE). You are free to
use, modify and redistribute it, including commercially, provided the copyright
notice and this permission are kept. The software is provided "as is", without
warranty; given the proof-of-concept status, validate before any operational
use.

Copyright © 2026 Artur Stachnik / SISKA.
