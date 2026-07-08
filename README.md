# SeisKarst

**Seismic detection and probabilistic localization of underground rivers
(turbulent subterranean water flow) from surface geophone arrays.**

Underground rivers in karst systems are invisible from the surface, yet their
position matters for hydrogeology, water resources and hazard assessment.
SeisKarst addresses two questions from ordinary surface geophone recordings.

1. Is underground water flowing, and when? (`scripts/detect_cascade.py`)
2. Where is the flow? (`scripts/map_source.py`, a probability map)

SeisKarst uses surface sensors only, which is the deployable and transferable
case. The method was validated on a controlled experiment carried out by SISKA
at the Milandre cave (Switzerland, 2024), in which an underground waterfall
(cascade) was switched on and off as a known, controllable source of turbulent
flow. See [Validation](#validation-on-the-milandre-cascade-experiment).

> **Status.** Research proof of concept. The labels come from 3 controlled
> cascade releases at a single site. All metrics are computed
> leave-one-experiment-out and reported per event, and the tool reports
> uncertainty rather than point estimates. See
> [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## How it works

The pipeline has two stages. Detection decides, per sensor, whether the seismic
signature of turbulent underground flow is present and how strongly.
Localization inverts those per-sensor detection strengths into a posterior
probability map of the source position.

### Stage 1. Detection

Two complementary detectors run on each sensor and are combined.

| Detector | What it does | Why it transfers to a new site |
|---|---|---|
| **change-from-baseline** (unsupervised) | flags a new, persistent spectral pattern relative to each sensor's own quiet baseline | site-adaptive; requires no labels and no fixed band, and works at any gain or sampling rate; the primary detector at a new site |
| **flow-signature CNN** (supervised) | matches the input against the turbulent-flow signature learned at Milandre | band-limited below 50 Hz (rate-agnostic), per-channel standardised (gain-invariant), frequency-shift augmented (band-shift tolerant) |

The two detectors fail in opposite regimes, and which one to trust cannot be
known a priori at a new site. SeisKarst selects between them without labels.
Each detector is scored by its contrast, defined as how far its high-signal
windows rise above its baseline distribution, and the combined curve is the
contrast-weighted average. If the CNN band does not transfer to a new site its
contrast collapses and its weight vanishes, leaving the change detector to
carry the detection. Both curves and the weights are always reported, so the
contribution of each detector is visible.

### Stage 2. Localization

Turbulent flow is a diffuse, noise-like source with no sharp coherent seismic
arrival, so travel-time triangulation and beamforming do not apply (beamforming
was attempted and yields no focused beam). The usable location information is
that each sensor's detectability decreases with distance to the source. This
decay is inverted in a Bayesian framework.

1. **Detectability per sensor.** For every geophone, the strength with which it
   detects the flow is measured, a quantity that is large near the source and
   near zero far away.

2. **Bayesian grid search.** A grid is placed over the ground (and depth). For
   every candidate source location the distances to all sensors are computed,
   the observed detectabilities are fitted as a decreasing function of those
   distances, and the misfit is converted into a likelihood. Normalising over
   the grid yields a posterior probability map. This is a standard
   probabilistic location approach (Tarantola 2005; Lomax et al. 2000).

3. **A distribution, not a point.** With a small surface array the posterior is
   a zone, so the credible region is always reported. Because a flat surface
   array has almost no vertical resolution, and amplitude trades off with the
   unknown attenuation, depth is not resolvable and the map is horizontal. See
   [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

The localization observable is detectability (a per-sensor signal-to-noise
ratio), not raw amplitude. Raw amplitude is corrupted by each sensor's ground
coupling, so a well-coupled far sensor can appear louder than a poorly coupled
near one, which invalidates the inversion. Detectability is robust to coupling.

## Quickstart

```bash
# 0) install (see requirements.txt); on the original machine: micromamba run -n swe-iso
pip install -r requirements.txt

# 1) run the full pipeline on synthetic data with a known answer
python examples/synthetic_demo.py

# 2) detect underground flow across an array (a folder of MiniSEED, one file per sensor)
python scripts/detect_cascade.py --data DATA_DIR --components HHE HHN HHZ \
       --baseline 2024-09-01T00:00:00 2024-09-01T00:10:00
#    -> outputs/detectability.csv  (+ per-sensor and overview figures)

# 3) map the source (needs a sensor-coordinate CSV: id,east,north,elevation)
python scripts/map_source.py --coords sensors.csv \
       --detectability outputs/detectability.csv
#    -> outputs/source_posterior.png  (+ .npz grid)
```

Everything is driven by files (a data folder, a coordinates CSV, an optional
YAML config). Nothing in the code is site-specific, so a new site with a
different number of sensors and a different geometry requires no code changes.
See `config.example.yaml` and `sensors.example.csv`.

Deployment notes for a new site.

- Provide a known quiet window with `--baseline`; otherwise the first 20 % of
  each record is assumed quiet.
- The change-from-baseline curve is the primary reference. The CNN is reliable
  only if the new site's band is close to Milandre's, and its weight drops
  automatically if it is not.
- Detection is expected only within roughly 110 m of the source (Milandre
  calibration). Sensors should be deployed accordingly, ideally in small
  clusters surrounding the suspected conduit, which tightens the posterior.

## Validation on the Milandre cascade experiment

A natural underground river cannot be switched on and off, so the method was
validated on a controlled cascade experiment carried out by SISKA at the
Milandre cave (Switzerland, 2024). An underground waterfall was activated and
deactivated while a surface and underground geophone array recorded, and the
waterfall position was surveyed independently. The cascade is a controllable
instance of turbulent underground flow, the signal SeisKarst targets, and the
surveyed position provides the ground truth against which the method is
evaluated.

### Detection at a surface sensor

![Detection at a surface sensor](docs/img/1_detection_milandre.png)

The combined detection curve rises and falls with the controlled on/off cycles
of the cascade at surface sensors, with no labels used at inference time.

### Detectability decreases with distance

![Detectability decays with distance](docs/img/2_distance_decay.png)

The decay of per-sensor detectability with distance to the independently
surveyed waterfall position is clear (Pearson r ≈ −0.94). A faint surface
signal that decreases with distance to a source located by an independent
method indicates that the signal is real flow energy rather than noise or an
artifact. This decay is also the observable inverted by the localization.

### Probabilistic source map

![Probabilistic source map on Milandre](docs/img/3_probability_map.png)

From 9 surface geophones alone, SeisKarst produces a posterior probability map
of the flow position. On Milandre the maximum a posteriori (MAP) estimate lies
about 20 m from the independently surveyed waterfall (cyan star), and the true
source lies inside the 68 % credible region.

Figure legend.

- Colour shows the posterior probability of the source position.
- Dots mark the geophones, coloured by detection strength (green strong, red
  none). The near sensors (`1_x`, `3_x`) are green and the far ones (`2_x`)
  are red.
- The green cross marks the MAP estimate. The cyan star marks the surveyed
  source, shown only for validation; it is not an input.
- The cyan contour is the 68 % credible region. It is elongated rather than
  circular because the array does not surround the source; with no sensors to
  the NE, the posterior stretches in that direction.

## Repository layout

```
seiskarst/            the library (heavily commented)
  features.py         waveform -> rate-agnostic, band-limited spectrogram
  changedetect.py     unsupervised change-from-baseline detector
  model.py            the small CNN + frequency-shift augmentation
  signature.py        load / run the trained flow-signature CNN
  detectors.py        the dual detector + label-free auto-selection
  localize.py         Bayesian amplitude localization (the posterior map)
  io.py, qc.py        file loading and quality control
scripts/
  detect_cascade.py   detection across an array
  map_source.py       probabilistic source map
examples/
  synthetic_demo.py   self-contained self-test (known answer) + example data writer
docs/
  METHODS.md          every method explained in depth, with references
  LIMITATIONS.md      what the method can and cannot do (incl. depth)
models/               the trained flow-signature CNN
references.bib        all citations
```

## Methodology and references

Each methodological choice is documented with citations in
**[docs/METHODS.md](docs/METHODS.md)** and collected in `references.bib`. The
main components are STFT power spectra (Welch 1967), band-limiting for rate
invariance and per-channel standardisation for gain invariance, unsupervised
change detection, frequency-shift augmentation after SpecAugment (Park et al.
2019), a small CNN with leave-one-event-out validation, and probabilistic
amplitude localization (Tarantola 2005; Lomax et al. 2000; array-seismology
context in Rost & Thomas 2002), with karst ambient-noise context in Perez et
al. (2025). Tools include ObsPy (Beyreuther et al. 2010), SeisBench / PhaseNet
(Woollam et al. 2022; Zhu & Beroza 2019) and imbalance-aware metrics (Saito &
Rehmsmeier 2015).

## Environment

Python scientific stack (numpy, scipy, scikit-learn, torch, obspy, matplotlib,
pyyaml; see `requirements.txt`). On Windows, PyTorch must be imported before
scipy/obspy, otherwise its DLLs fail (`WinError 127`). `import seiskarst`
performs this import first, so it should remain the first import in any entry
point.

## Limitations

Surface detection is real but weak and short-range (about 110 m). Localization
yields a probabilistic zone, not a point. Depth is not resolvable from a
surface array. Transfer to a new site is designed for but not yet
field-validated. Full detail, including the physics of why depth cannot be
recovered, is given in **[docs/LIMITATIONS.md](docs/LIMITATIONS.md)**.

## Authorship

SeisKarst was developed by Artur Stachnik (data science) for SISKA (Institut
Suisse de Spéléologie et de Karstologie / Swiss Institute for Speleology and
Karst Studies). The Milandre cascade experiment and the data acquisition were
carried out by SISKA (Switzerland, 2024).

## Citing this work

If SeisKarst (the software, the method or the results) is used in academic
work, reports or derivative software, please cite it as follows.

> Stachnik, A. (2026). *SeisKarst: Seismic detection and probabilistic
> localization of underground rivers from surface geophone arrays.* SISKA
> (Institut Suisse de Spéléologie et de Karstologie).

A machine-readable `CITATION.cff` is included, so GitHub shows a "Cite this
repository" button and reference managers can import the citation directly.

## License

Released under the MIT License, see [LICENSE](LICENSE). The software may be
used, modified and redistributed, including commercially, provided the
copyright notice and this permission are retained. It is provided "as is",
without warranty. Given the proof-of-concept status, validation is recommended
before any operational use.

Copyright © 2026 Artur Stachnik / SISKA.
