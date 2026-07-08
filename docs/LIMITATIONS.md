# Limitations

SeisKarst is a research proof-of-concept. Read this before drawing conclusions.

## Detection

- **Short range.** The surface signal is weak and only detectable within roughly
  **~110 m** of the source (Milandre calibration); by ~190 m it is gone. Far
  sensors correctly report "nothing" — that is physics (the energy does not arrive
  above their noise), not a fixable software issue.
- **Small N.** Training/validation rests on **3 cascade releases in one night**;
  two of them are back-to-back and therefore less independent. Treat metrics as
  indicative, not definitive.
- **Band transfer.** The supervised CNN was trained on Milandre's band. If a new
  site's band is very different, the CNN may not fire; the auto-selection then
  leans on the change-from-baseline detector, which is the intended behaviour, but
  it means the CNN cannot be assumed to add value everywhere.
- **Baseline assumption.** The change detector needs a genuinely quiet baseline
  window. If the "quiet" window actually contains flow (or unusual noise), scores
  are biased. Prefer an explicit `--baseline`.

## Localization

- **A zone, not a point.** With a small surface array the posterior is broad and,
  when the array does not surround the source, elongated. The MAP point is the peak
  of a distribution — always read it together with the 68 % credible region.
- **Geometry matters.** Sensors on one side of the source leave the posterior open
  on the other side. To tighten it, **surround** the suspected conduit.
- **Diffuse source.** Because turbulent flow has no coherent arrival, sharpen-by-
  travel-time methods do not apply; the amplitude posterior is the appropriate tool
  and is inherently lower-resolution.

## Depth is not resolvable (and why)

A **flat surface array cannot recover the source depth**, for three independent
reasons:

1. **No moveout.** Depth is normally read from the curvature of arrival times across
   the array (a deep source gives flatter moveout). A **diffuse** source has no
   clean arrival time, so there is no moveout to measure.
2. **Planar geometry.** All sensors sit at nearly the same elevation, so the array
   has almost no vertical aperture and little intrinsic depth sensitivity.
3. **Amplitude–attenuation trade-off.** In an amplitude-only inversion a *deeper*
   source with *less* attenuation produces the same pattern as a *shallower* source
   with *more* attenuation. Without an independently measured velocity/attenuation
   model these cannot be separated, so the depth likelihood is nearly flat.

Consequently SeisKarst reports the **horizontal** posterior only. Recovering depth
would need one of: coherent arrivals (a more impulsive source or surges), sensors
at different elevations, or a calibrated site velocity/attenuation model.

## Transfer to a new site

Cross-site transfer is *designed for* (band-limiting, standardisation, frequency-
shift augmentation, change-from-baseline) but **not yet field-validated**. The
`examples/synthetic_demo.py` self-test proves the machinery is correct on data with
a known answer; it does not prove performance on any particular real site B.
