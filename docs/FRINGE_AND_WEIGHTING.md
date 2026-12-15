# Defocus fringe shift and CDF weighting — the maths

This note answers the two design questions behind the physics upgrade:

1. How does defocus move the apparent CNT wall fringes, mathematically?
2. How should detected tubes be weighted so the CDF estimates the
   population, not the easy-to-see subset?

It also spells out where the wind-tunnel / Schlieren / ultrasonic
analogies help and where they stop. The implementation is in
`solution/physics.py` (sensor side) and `solution/prior.py::update`
(sampling side); tests are in `tests/test_physics.py`.

## 0. Analogies — useful intuition, not literal physics

| Analogy | What transfers | What does not |
|---|---|---|
| Schlieren knife-edge | You deliberately convert an invisible phase/gradient signal into intensity contrast; the conversion (CTF here, knife-edge there) has its own transfer function that must be inverted. | Schlieren is incoherent shadowgraphy of refractive-index gradients; TEM phase contrast is coherent interference of the exit wave with the unscattered beam. There is no literal knife-edge image of a tube. |
| Pitot-static lag | A sensor with a known dynamic/aberration response needs deconvolution, not a constant offset. | Pitot lag is a temporal first-order response; CTF distortion is spatial-frequency dependent and can change sign across the passband. |
| Pressure taps only in the boundary layer | Sampling location determines what population you estimate; spatial stratification matters. | TEM fields also have *object-dependent* inclusion probabilities (diameter, length, orientation), which taps do not. |
| Ultrasonic C-scan of composite fibres | Line/edge spacing from a wave image needs a wave-propagation model (velocity/aberration ↔ wavelength/defocus). | Ultrasound is pulse-echo time-of-flight; TEM is transmission phase contrast. The shared lesson is "model the instrument response", not the equations. |

## 1. Sensor physics: from tube to fringe spacing

### 1.1 Exit wave and CTF (tem_sim conventions)

A weak carbon tube imposes a phase shift φ(x,y) = σ·V_proj(x,y) on the
electron wave (σ = interaction constant, V_proj = projected potential).
The image is the squared modulus of the exit wave propagated through the
objective transfer function `exp(−iχ)`, with (Krivanek sign, negative =
underfocus, as in `tem_sim/crates/optics`):

```text
χ(q) = π·λ·q² · ( Δf + ½·Cs·λ²·q² ),        CTF(q) ∝ sin χ(q)
```

λ(80 kV) = 0.004176 nm, Cs = 1.0 mm (lab6 scope), and the extended
Scherzer defocus is Δf_Sch = −1.2√(Csλ) ≈ −77.5 nm: the defocus where
sin χ keeps one sign over the widest low-q band. The agent's measurement
recipes (−28, −42, −65 nm) all sit on the underfocus side of Scherzer but
at different distances from it, so their fringe patterns differ.

Two length scales follow immediately:

```text
Fresnel length   ℓF = √( λ · |Δf − Δf_Sch| )
Scherzer point   Δf_Sch = −1.2 √(Cs·λ)
```

ℓF is 0.23 / 0.39 / 0.46 nm at Δf = −65 / −42 / −28 nm — sub-nm, but the
same order as SWCNT diameters, which is why the effect is fractional for
thin tubes and negligible-looking for thick ones.

### 1.2 Paired-fringe shift, perturbatively

Model each wall as a narrow phase line convolved with the symmetric
weak-phase PSF h(x) (inverse transform of
sinχ · envelope · detector DoG response). Two walls at ±d/2 produce
p(x) = h(x−d/2) + h(x+d/2). The right peak sits at a+δ (a = d/2) where
p′(a+δ) = 0; linearising h′(δ) ≈ h″(0)·δ gives the closed form

```text
δ(d, Δf) ≈ − h′(d) / h″(0),        apparent − true ≈ 2δ
h′(d)    = −∫ H(q)·(2πq)·sin(2πqd) dq
h″(0)    = −∫ H(q)·(2πq)² dq
H(q)     = sinχ(q) · E(q) · DoG(q)
```

(`physics.analytic_fringe_shift_nm`). Numerically, at the measurement
defocuses this overlap shift is ≤0.03 nm for d ≥ 2 nm, growing to
~0.1–0.25 nm around d ≈ 1 nm at −28 nm, with sign changes as χ crosses
CTF zeros. Two lessons:

- The *defocus-varying* part of the bias is concentrated where the two
  wall profiles overlap (thin tubes) and near CTF sign changes — it is
  not a uniform percentage error.
- The large, roughly diameter-independent bias in the full forward
  model (≈ −0.5 nm at −42 nm for d ≥ 2 nm) is **geometric/processing**,
  not Fresnel: fringe peaks track the inner edge of the projected
  shell, smoothed by the detector's 0.8 nm background Gaussian. A
  constant offset is therefore the right *shape* for that part — but it
  must not be asked to also absorb defocus variation.

### 1.3 Full forward model and decomposition

`CTFWidthInverter` therefore simulates the whole chain (projected shell
→ complex exit wave → `exp(−iχ)` → intensity → detector DoG → peak
finding) and inverts the resulting monotone map F(true; Δf, Cs, V).
Bias decomposes as

```text
apparent − true = geometry/processing (d, walls, pixel)
                + CTF/Fresnel variation (d, Δf, Cs, V)
                + noise (dose, support, bundles)
```

The default *relative* mode subtracts only the second term's change
from the −42 nm reference, leaving the first term to the legacy fitted
ramp. The audit-fitted variant (`fit_width_bias_model` →
`FittedWidthBiasModel`) regresses
`apparent − true` on `[1, ramp(d), analytic_shift(d,Δf), ℓF·exp(−d/2)]`
using training-audit rows, so the data — not the 1-D model — decide how
much of the bias is geometric vs defocus-driven. Report its RMSE next
to the legacy intercept+ramp RMSE before trusting either.

Validity limits: the analytic shift assumes weak-phase, aberration-only
transfer (no astigmatism/focal spread) and breaks down far from the
measurement defocus range (e.g. the −4000 nm survey setting, where CTF
zeros cut through the passband) — one more reason survey frames are used
for targeting, never for diameter measurement. Multi-wall tubes add
nested-shell fringes that the single-shell default averages over;
`n_walls` is exposed in the forward model for audit fitting.

## 2. Sampling physics: weighting the CDF like a survey statistician

### 2.1 The estimand and the bias

Let the population CDF be F(t) = P(D ≤ t). A frame does not draw tubes
uniformly: tube i is detected with inclusion probability

```text
π_i ≈ p_detect(d_i, pixel, exposure, defocus)      (visibility)
    × p_intersect(L_i, frame, orientation)          (length-biased sampling)
    × p_region(x_i, y_i)                            (spatial clumping)
```

Counting detections equally estimates the *detected* distribution
F_det(t) ∝ ∫ₜ π(d)·dF(d), which over-weights thick, long, well-lit tubes.
With the current detector only 37/76 active detections passed the
confidence floor and 13/25 specimens had none — F_det is exactly the
wrong target there.

### 2.2 Horvitz–Thompson / Hájek estimator (implemented)

`prior.update(..., weighting="hajek")` implements the survey-standard
ratio estimator per field:

```text
w_i = confidence_i / π̂_i              (Horvitz–Thompson numerator)
F̂(t) = [prior mass] + Σ_fields scaled Σ_i w_i·1(d_i ≤ t)
       ─────────────────────────────────────────────────
                    total mass
```

with three safeguards that keep the estimator honest at tiny counts:

1. **ESS clipping.** Raw 1/π weights explode for faint tubes.
   `clip_weights_for_ess` finds the gentlest cap keeping the per-field
   effective sample size (Σw)²/Σw² at ≥ `min_ess_fraction` × n — a
   data-driven bound, not a magic constant. The legacy mode's fixed
   `p_ref/p ≤ 4` clip remains available for comparison.
2. **Field-mass cap (Hájek rescaling).** Each field's weights are
   rescaled to at most `field_mass_cap` (2.0) total mass, preserving
   within-field proportions. One dense bundle cannot dominate; a field
   of faint thin tubes can still reach the cap through its 1/π weights
   instead of being normalised away (the flaw in purely relative
   per-field normalisation).
3. **Diagnostics.** `diagnostics=True` returns ESS (global and per
   field), field masses, max weight share, and clipped fraction. If ESS
   collapses, the *reported* distribution should not be trusted — print
   these in every future benchmark run.

Prior blending is unchanged in form: prior quantiles carry total mass
`strength`, observations carry their capped masses, and the combined
weighted CDF is interpolated back onto 1000 quantiles. Length bias
enters π̂ as a bounded `median(L)/L_i` factor for non-censored tubes
(censored: neutral 1.0 — visible length is a lower bound, and pretending
otherwise manufactures precision). Spatial clumping is mitigated by the
survey grid + per-field caps + fresh-survey-after-success rule; a full
region-stratified version needs stage coordinates carried on Tube
objects (the CSV writer already records them per measurement).

### 2.3 Fitting π̂ instead of asserting it

`VisibilityModel`'s current parameters are a monotone prior, not a fit.
To turn π̂ into a measurement:

1. Regenerate the training audit recording, per detection *and per
   missed accessible truth tube*: true d, pixel nm, exposure, defocus,
   confidence, bundle flag. (The archived `training_audit.csv` lacks
   optics columns and contains duplicate matches to the same truth tube
   — dedupe by (sample, frame, truth) first.)
2. Fit logistic `p_detect` on detected-vs-accessible by diameter/pixel/
   exposure/defocus; fit the width-bias model of §1.3 on matched rows.
3. Select floor/strength/ESS settings by leave-one-specimen-out W1 of
   the *updated* distribution. Only then score public specimens.

## 3. How to run the comparison

```bash
python3 -m pytest tests/test_physics.py -q   # fringe-shift + weighting tests

# legacy reported distribution (archived behaviour)
--calibration solution/results/calibration.json
# physics reported distribution (relative CTF + Hajek visibility weighting)
--calibration solution/results/calibration_physics.json
```

Compare per-specimen ΔW1 (paired bootstrap over specimens), final W1,
area under the W1-over-time curve, and the new ESS diagnostics — not the
mean alone. The specimens to watch are the 13 currently untouched (do
they gain detections without false positives?) and S4/S23 (which the
legacy update made worse).
