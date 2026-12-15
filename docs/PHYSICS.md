# Physics layer: CTF-aware widths and inverse-visibility weighting

This note documents the physics upgrades in `solution/physics.py` and how
they hook into the detector (`solution/measure.py`), the CDF update
(`solution/prior.py`), and the experiment loop (`solution/agent.py`).
All new behaviour is **off by default**; the legacy empirical calibration
reproduces the archived benchmark exactly until the physics calibration
file is selected.

## 1. Two layers of physics

A low W1 score requires both:

1. **Image-formation physics** — each measured fringe spacing must be
   converted to a true geometric diameter at the actual microscope optics.
2. **Sampling physics** — detected tubes must be reweighted so the
   empirical distribution represents the population, not the subset that
   happened to be long, thick, bright, or in-frame.

The legacy agent patched layer 1 with a single empirical ramp
(`+1.613 nm` above 3.5 nm apparent width, `correct_width`) and layer 2
with a hard confidence floor (0.6) plus a mild `sqrt(2/d)` down-weighting.
Those patches work on average but cannot distinguish, for example, a
width bias caused by defocus from one caused by wall geometry, and they
discard faint thin tubes outright.

## 2. Electron optics: conventions verified against tem_sim

The forward model uses the organiser simulator's own conventions
(`tem_sim/crates/optics/src/lib.rs`, `crates/tem/src/lib.rs`):

| Quantity | Value / convention |
|---|---|
| Accelerating voltage | 80 kV (agent sets `ht = 80_000`) |
| Electron wavelength λ(80 kV) | 0.004176 nm (relativistic formula) |
| Spherical aberration Cs | 1.0 mm (lab6 scope default) |
| Defocus sign | Krivanek: **negative = underfocus** (`obj.focus`) |
| Extended Scherzer defocus | −1.2·√(Cs·λ) ≈ **−77.5 nm** at 80 kV, Cs = 1 mm |
| Agent measurement defocus | BALANCED −42 nm, THIN −28 nm, WIDE −65 nm (SURVEY −4000 nm is not used for diameter measurement) |

Aberration phase for spatial frequency q (cycles/nm):

```text
χ(q) = π·λ·q² · (Δf + ½·Cs·λ²·q²)        CTF ∝ sin χ(q)
```

## 3. CTF-aware width inversion (`CTFWidthInverter`)

For a trial true diameter the code:

1. builds the projected material thickness of a hollow cylindrical shell
   (0.34 nm walls; nested shells optional via `n_walls`),
2. forms a weak-phase exit wave `exp(i·0.25·t(x))`,
3. propagates it through `exp(−iχ(q))` with a mild high-q envelope,
4. applies the same difference-of-Gaussians feature the detector uses,
5. locates both wall peaks (parabolic sub-pixel refinement) → apparent spacing.

Tabulating apparent(true) over 0.5–32 nm gives a monotone forward map
that is inverted by interpolation. Two modes:

- **`mode="absolute"`** — `physical = F⁻¹(apparent)`. Full forward-model
  inversion. In the 1-D model the apparent spacing at −42 nm sits ≈0.54 nm
  below the true diameter for d ≥ 2 nm (projected-shell geometry), with a
  defocus-dependent variation of a few tenths of a nm. **Do not deploy
  absolute mode until it has been fitted/validated on the training audit**
  — the simulator's multislice formation, astigmatism, focal spread and
  atomistic wall structure are only approximated here.
- **`mode="relative"` (default)** —
  `physical = apparent + F⁻¹_df(apparent) − F⁻¹_dfref(apparent)`.
  Only the *change* in bias away from the reference defocus (−42 nm,
  BALANCED) is applied; at the reference defocus the correction is
  exactly zero. This composes with the legacy fitted offset without
  double-counting, and bounds the defocus correction (default ±2 nm,
  typically ±0.2 nm between the −28/−42/−65 nm measurement recipes).

In the experiment loop the correction is applied **only to the reported
distribution** (`Tube.physics_diameter_nm`); acquisition decisions
(optics choice, stopping) keep using raw apparent diameters, preserving
the original design rule that calibration must not steer acquisition.

## 4. Inverse-visibility weighting (`VisibilityModel` + `prior.update`)

Detection is easier for thick, many-wall, well-sampled tubes. The model
is a bounded monotone prior

```text
logit p(d) = a0 + a1·ln(d/1.4 nm) − a2·exp(−(d/pixel_nm)/4) + a3·ln(exposure/1.5 s)
```

giving, at 0.235 nm/px, roughly p ≈ 0.26, 0.41, 0.61, 0.68, 0.84, 0.92 for
d = 0.8, 1.2, 2, 2.5, 5, 10 nm. The CDF update multiplies each tube's
mass by `clip(p_ref/p, 0.5, 4)` with p_ref evaluated at 2.5 nm under the
same pixel size/exposure, on top of the existing bounded
`sqrt(2/d)` factor and per-field cap. Thin tubes are therefore
up-weighted (≈1.7× at 1.2 nm, ≈2.6× at 0.8 nm) instead of being silently
discarded by a hard floor alone — the floor still applies to *reported*
distributions, so the first experiment (below) is to refit
`intercept/slope/pixel_penalty` and the floor jointly.

**These parameters are priors, not fitted values.** Fit them on a
regenerated training audit that records per-frame optics (the archived
`training_audit.csv` has no defocus/pixel columns and contains duplicate
matches to the same truth tube — dedupe first; new `tubes.csv` output
does record pixel size, magnification, defocus and exposure per tube):
model detection/matching probability versus truth diameter, pixel size,
exposure and defocus, and select by leave-one-specimen-out W1 of the
*updated* distribution. See `docs/FRINGE_AND_WEIGHTING.md` for the
derivations.


## 5. Sampling-physics hooks already present

- **Length-biased sampling (inspection paradox):** optional
  `length_bias=True` in `update()` multiplies non-censored tubes by
  `clip(median_visible_length / visible_length, 0.5, 2)`. Off by default:
  visible length is a censored proxy for contour length, so enable only
  after validating on simulator truth.
- **Censoring:** `Tube.length_censored` already flags edge-truncated
  segments; the length weight is neutral for them. A fuller treatment
  (survival/Kaplan–Meier for the length distribution) is future work —
  W1 here scores diameters only.
- **Spatial heterogeneity:** survey fields are already spread over a
  seeded grid (`fields()`), each field's CDF influence is capped, and
  successes trigger a fresh survey. A stronger version would stratify
  targets by grid region and cap per-region mass; see the PDF roadmap.
- **Bundling / substrate:** unchanged in this upgrade — the detector's
  persistence/stability tests remain the defence. The forward model
  assumes an isolated tube, so bundle-dominated fields should keep the
  legacy confidence handling until explicitly modelled.

## 6. How to enable

```bash
# legacy (archived benchmark behaviour)
./solution/run.sh --calibration solution/results/calibration.json ...

# experimental physics calibration (relative CTF + visibility weighting)
./solution/run.sh --calibration solution/results/calibration_physics.json ...
```

`calibration_physics.json` keeps the fitted `offset_nm = 1.613` because
relative mode does not absorb the constant geometric bias. To test
absolute mode, set `physics.ctf.mode = "absolute"` **and** refit
`offset_nm` (expect ≈0 if the forward model is right) by LOSO-CV on the
training audit before scoring any public specimen.

## 6b. Offline benchmark result (same archived detections)

`archive_code/benchmark_physics.py` re-scores the archived active detections
against analytic ground truth from the public specimen files (legacy
reconstruction matches `active.npz` to ~1e-15 nm):

| Variant | Mean W1 (nm) | Median |
|---|---:|---:|
| prior only | 1.7009 | 0.8247 |
| legacy (+1.613 ramp) | 1.5000 | 0.7746 |
| relative CTF only | 1.5032 | 0.7774 |
| relative CTF + Hajek visibility **(primary)** | **1.4440** | 0.8247 |
| absolute CTF + Hajek | 1.4492 | 0.7532 |

Primary − legacy = −0.056 nm mean (paired-bootstrap 95% CI [−0.165, +0.043],
improved 7/12 changed specimens; S24/S15/S9 gain, **S3 regresses**
0.78 → 1.41 nm). Relative-CTF alone is a near-no-op at these defocuses, as
the analytic model predicts; the Hajek field-mass/visibility change drives
the difference. **Verdict: promising but not adoptable yet** — refit on the
training audit by LOSO-CV (below) rather than tuning on these public specimens.
Full per-specimen table: `output/results_data/physics_benchmark_per_specimen.csv`.

## 7. Validation checklist before trusting it

1. Refit visibility + width parameters on training specimens only (LOSO-CV).
2. Confirm `training_updated_loo_nm` improves on 0.855 nm without any
   specimen regressing by >0.1 nm.
3. Only then run the 25 public specimens with `--physics` calibration and
   compare per-specimen ΔW1 and area-under-W1-curve against the archived
   active policy (paired bootstrap over specimens).
4. Record defocus/Cs/voltage actually used per frame in `tubes.csv`
   (now emitted) so the audit join remains possible.

## 8. Tests

`tests/test_physics.py` covers: tem_sim-matched wavelength/Scherzer
values, forward→inverse round-trips, zero relative correction at the
reference defocus, bounded corrections elsewhere, visibility monotonicity
and weight bounds, censoring-neutral length weights, the physics-weighted
CDF update shifting weight to thin tubes, and detector integration
(`measure()` with optics + inverter, plus unchanged legacy calls).

```bash
python3 -m pytest tests/test_physics.py -q
```
