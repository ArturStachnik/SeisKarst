# Methods

Every design choice in SeisKarst, explained, with references (collected in
`references.bib`). The goal throughout is a detector and localizer that **transfer
to a new karst site** — a different array, a different band, an unknown source —
while staying **honest about uncertainty**.

## 1. Representation: band-limited spectrograms

**What.** Each 1 s window of each component is turned into a short-time Fourier
transform (STFT) spectrogram (power spectrum vs time), in decibels, then
interpolated onto a fixed grid of 0–50 Hz × N time frames.
Code: `seiskarst/features.py`. Background: Welch (1967); Oppenheim & Schafer (2010).

**Why a spectrogram, not a flat FFT.** Turbulent cascade flow is a *modulated*
source (surges), so its discriminative information is in the time–frequency
structure. A single averaged spectrum throws the modulation away.

**Why band-limit to < 50 Hz.** The karst-flow signature lives in the low band
(Perez et al. 2025 report spring-flow correlation at ~7–12 Hz; at Milandre the
surface signature sits ~15–35 Hz). Discarding everything above 50 Hz makes the
representation **identical at any sampling rate** whose Nyquist ≥ 50 Hz (100, 250,
500 Hz …), so a model trained at one rate runs unchanged at another.

**Why a fixed grid.** Interpolating every spectrogram onto the same frequency and
time grid (filling bins above the input Nyquist with the floor) lets one model
accept recordings from different instruments without retraining.

## 2. Gain / coupling invariance: per-channel standardization

Each channel's spectrogram is z-scored (subtract mean, divide by std) before the
model sees it. A gain change is a constant dB offset, which the subtraction
removes, so the model is **invariant to sensor sensitivity and ground coupling** —
both of which differ from site to site. Code: `features.standardize`.

## 3. Detector A — change-from-baseline (unsupervised)

**What.** Characterise each sensor's *quiet* spectrum from a baseline window, then
score each later window by how much new spectral energy appears relative to that
baseline (a rectified z-score per frequency bin, averaged, smoothed for
persistence, and calibrated to the baseline's own spread). Code:
`seiskarst/changedetect.py`.

**Why.** This is **novelty / change detection**: the reference is the sensor's own
recent silence, so it needs **no labels, assumes no absolute band, and tolerates
any gain and rate**. It is therefore the *primary* detector at a new site, where a
trained model may not transfer. It also matches the passive-monitoring reality:
"a new, persistent spectral pattern appeared", with no operator event required.
The one-sided, baseline-calibrated score makes it sensitive whether the change is
broadband or concentrated in a few bins.

## 4. Detector B — supervised flow-signature CNN

**What.** A deliberately small 2-D CNN (3 conv blocks, ~24k parameters) trained on
Milandre surface data to answer "does this look like turbulent-flow signature?".
Code: `seiskarst/model.py`, `seiskarst/signature.py`.

**Why small.** Labels come from only 3 cascade releases; a large network memorises
them and reports inflated metrics. A small model is forced to learn the general
spectral shape — the correct choice here, not a compromise.

**Frequency-shift augmentation.** During training the spectrogram is randomly
translated along the frequency axis. This forces the model to key on spectral
*shape*, not an absolute frequency, so it tolerates the band shift between sites — a
spectral analogue of SpecAugment's frequency masking (Park et al. 2019).

## 5. Fusing the two: label-free auto-selection

The two detectors fail in opposite regimes (change wins on strong/band-shifted
signal; the CNN wins on subtle same-band signal but goes flat if the band is too
different). With no labels at a new site we cannot ask "which is right", so each
detector is scored by its **contrast**:

```
contrast = ( P90(score over record) - median(score over baseline) )
           / ( MAD(score over baseline) + eps )
```

a non-parametric separability that needs only the (assumed quiet) baseline. The
combined curve is the contrast-weighted average, so the detector that actually
carries signal at this site dominates automatically, and a non-transferring CNN
fades out on its own. Code: `seiskarst/detectors.py`. Both curves and the weights
are always reported.

## 6. Honest validation

At Milandre we validate with **leave-one-experiment-out** (train on 2 releases,
test on the 3rd; report each fold separately, never averaged), because the 3
releases are the only independent events — a random split would leak near-identical
1 s slices of the same event into train and test and inflate the score. Because the
classes are imbalanced, we report **ROC-AUC and PR-AUC** (Saito & Rehmsmeier 2015),
never accuracy as a headline. Pretrained earthquake pickers (PhaseNet via SeisBench;
Zhu & Beroza 2019; Woollam et al. 2022) were tested and do **not** transfer to the
steady flow signal, which is why we train from the experiment labels.

## 7. Localization — Bayesian amplitude triangulation

**Why not beamforming / travel times.** Turbulent flow is a **diffuse, noise-like**
source with no coherent arrival, so inter-station delays do not focus a beam
(confirmed empirically). Array-seismology delay methods (Rost & Thomas 2002) need a
coherent wavefront that this source does not provide.

**What we invert instead.** Per-sensor **detectability** decays with distance to the
source (on Milandre, Pearson r ≈ −0.94 against the independently surveyed
waterfall). We place a grid over the ground and depth; for each candidate location
we fit the observed detectabilities as a decreasing function of the distances and
convert the misfit to a likelihood; normalising gives a **posterior** map. This is
standard probabilistic location (Tarantola 2005; Lomax et al. 2000). Code:
`seiskarst/localize.py`.

**Observable = detectability, not raw amplitude.** Raw amplitude is corrupted by
per-sensor ground coupling (a well-coupled far sensor can look louder than a poorly-
coupled near one), which inverts the decay and ruins the location. Detectability —
how well a sensor *separates* the flow from its baseline — is a per-sensor SNR and
is coupling-robust. At a new site the flow window comes from the detection consensus
(`detectors.array_detectability`); at Milandre we use the known release time.

**We report a distribution, not a point.** With a small surface array the posterior
is a broad, often elongated zone; we always draw the 68 % credible region. Depth is
not resolvable from a planar array (see LIMITATIONS.md), so the map is horizontal.

## 8. Karst context and further ideas

Passive seismic listening for karst flow is an active field (iCRAG; Perez et al.
2025). A promising extension is **inter-station cross-correlation / coherence**
rather than single-trace features (project background: "Hearing the forest for the
trees", 2026): at Milandre the flow raises inter-station coherence, which both
detects it robustly and, with a denser surrounding array, could sharpen the
localization beyond the amplitude posterior used here.
