"""Tests for the CTF / visibility physics layer (solution/physics.py)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solution"))

import physics as P
from physics import CTFWidthInverter, VisibilityModel


def test_electron_optics_constants_match_tem_sim():
    # tem_sim crates/optics tests: 200 kV -> 2.5079 pm, 300 kV -> 1.9687 pm.
    assert abs(P.electron_wavelength_nm(200_000) - 0.0025079) < 1e-6
    assert abs(P.electron_wavelength_nm(300_000) - 0.0019687) < 1e-6
    # Extended Scherzer, Cs=1 mm at 80 kV: -1.2*sqrt(Cs*lambda) ~= -77.5 nm.
    assert abs(P.scherzer_defocus_nm(1.0, 80_000) + 77.54) < 0.1
    # Krivanek phase vanishes on axis and grows ~q^2 near it.
    assert P.aberration_phase(0.0, -42.0, 1.0, 80_000) == 0.0


def test_ctf_forward_inverse_roundtrip():
    inv = CTFWidthInverter(mode="absolute")
    for df in (-42.0, -100.0):
        for d in (2.0, 4.0, 8.0, 16.0):
            apparent = inv.apparent_spacing(d, df)
            assert np.isfinite(apparent) and apparent > 0.5
            assert abs(inv.invert(apparent, df) - d) < 0.2


def test_relative_mode_is_zero_at_reference_and_bounded_elsewhere():
    inv = CTFWidthInverter(mode="relative", reference_defocus_nm=-42.0)
    for apparent in (1.0, 2.0, 5.0, 10.0):
        assert abs(inv.correction(apparent, -42.0)) < 1e-9
    for df in (-28.0, -65.0, -200.0, -400.0):
        corr = inv.correction(5.0, df)
        assert np.isfinite(corr) and abs(corr) <= inv.max_correction_nm


def test_visibility_probability_monotone_and_weights_bounded():
    vm = VisibilityModel()
    probs = [vm.probability(d, pixel_nm=0.235, exposure_s=1.5)
             for d in (0.8, 1.2, 2.0, 5.0, 10.0)]
    assert probs == sorted(probs)
    # Coarser pixels (more nm/px) hide thin tubes.
    assert vm.probability(1.2, pixel_nm=0.5) < vm.probability(1.2, pixel_nm=0.1)
    thin_w = vm.weight(0.8, pixel_nm=0.235, exposure_s=1.5)
    wide_w = vm.weight(10.0, pixel_nm=0.235, exposure_s=1.5)
    assert thin_w > 1.0 > wide_w
    assert vm.min_weight <= wide_w and thin_w <= vm.max_weight


def test_length_bias_weight_censoring():
    assert P.length_bias_weight(10.0, False, 20.0) == 2.0  # clipped
    assert P.length_bias_weight(40.0, False, 20.0) == 0.5  # clipped
    assert P.length_bias_weight(10.0, True, 20.0) == 1.0   # censored: neutral
    assert P.length_bias_weight(10.0, False, 0.0) == 1.0


def _stub(diameter, physics_diameter, confidence=0.9, length=10.0, censored=False):
    return SimpleNamespace(
        diameter_nm=diameter, physics_diameter_nm=physics_diameter,
        confidence=confidence, visible_length_nm=length,
        length_censored=censored, pixel_nm=0.235, exposure_s=1.5)


def test_update_physics_weights_thin_tubes_more():
    from prior import update
    prior = np.linspace(0.5, 5.0, 1000)
    field = [_stub(1.0, 1.2), _stub(8.0, 8.2)]
    legacy = update(prior, [field], strength=4.0, offset_nm=0.0, confidence_floor=0.0)
    phys = update(prior, [field], strength=4.0, offset_nm=0.0, confidence_floor=0.0,
                  use_physics_widths=True, visibility_model=VisibilityModel())
    # Thin tube is up-weighted relative to the wide tube -> lower mean.
    assert phys.mean() < legacy.mean()
    assert np.all(np.diff(phys) >= 0) and len(phys) == 1000


def test_update_legacy_default_unchanged_shape():
    from prior import update
    prior = np.linspace(0.5, 5.0, 1000)
    out = update(prior, [[_stub(2.0, 2.0)]], strength=4.0, offset_nm=1.613818303934044,
                 confidence_floor=0.6)
    assert len(out) == 1000 and np.all(np.diff(out) >= 0)


def _synthetic_tube_frame(angle=30.0, width_nm=4.3, length_nm=21.0, dx=0.15, seed=3):
    y, x = np.indices((192, 192), dtype=float) - 95.5
    a = np.deg2rad(angle)
    across = (y * np.cos(a) - x * np.sin(a)) * dx
    along = (x * np.cos(a) + y * np.sin(a)) * dx
    walls = sum(np.exp(-0.5 * ((across - j * width_nm / 2) / 0.18) ** 2) for j in (-1, 1))
    window = 0.5 + 0.5 * np.tanh((length_nm / 2 - np.abs(along)) / 0.4)
    noise = np.random.default_rng(seed).normal(0, 0.18, x.shape)
    return 40 + noise - 2.0 * walls * window


def test_measure_records_physics_fields():
    from measure import measure
    optics = SimpleNamespace(defocus_nm=-42.0, magnification=120_000.0,
                             exposure_s=1.5, voltage_v=80_000.0, cs_mm=1.0)
    inv = CTFWidthInverter(mode="relative", reference_defocus_nm=-42.0)
    results = measure(_synthetic_tube_frame(), 0.15, optics=optics, physics=inv)
    assert results, "detector found no tube in synthetic frame"
    tube = results[0]
    assert tube.apparent_diameter_nm == tube.diameter_nm
    assert abs(tube.physics_diameter_nm - tube.diameter_nm) < 1e-9  # at reference defocus
    assert 0.0 < tube.detection_probability <= 1.0
    assert tube.pixel_nm == 0.15 and tube.defocus_nm == -42.0
    # Legacy call without optics/physics still works and reports apparent width.
    legacy = measure(_synthetic_tube_frame(), 0.15)
    assert legacy and legacy[0].physics_diameter_nm == legacy[0].diameter_nm


def test_analytic_fringe_shift_and_fresnel_scale():
    assert P.fresnel_length_nm(-77.5437) < 0.01  # zero at Scherzer defocus
    assert P.fresnel_length_nm(-42.0) > P.fresnel_length_nm(-65.0) > 0
    # Paired-fringe overlap shift decays with diameter (PSF is ~0.3 nm wide).
    shifts = [abs(P.analytic_fringe_shift_nm(d, -42.0)) for d in (1.0, 2.0, 8.0)]
    assert shifts[0] > shifts[2]
    assert all(np.isfinite(s) for s in shifts)


def test_fit_width_bias_model_recovers_synthetic_bias():
    rng = np.random.default_rng(0)
    true_d = rng.uniform(1.0, 12.0, 300)
    defs = rng.choice([-65.0, -42.0, -28.0], size=300)
    # Synthetic bias: constant geometry -0.5 nm plus a wide-tube ramp.
    bias = -0.5 - 1.6 * np.clip((true_d - 3.5) / 2.0, 0.0, 1.0)
    apparent = true_d + bias + rng.normal(0, 0.02, 300)
    fit = P.fit_width_bias_model(true_d, apparent, defs)
    assert fit["n"] == 300
    assert fit["rmse_nm"] < 0.1
    assert set(fit["feature_names"]) == {
        "intercept", "wide_ramp", "analytic_fringe_shift", "fresnel_exp_decay"}
    model = P.FittedWidthBiasModel.from_fit(fit)
    # Bias at true=7.1 nm is -0.5-1.6 = -2.1 nm, so apparent 5.0 -> true 7.1.
    assert abs(model.physical_diameter(5.0, -42.0) - 7.1) < 0.35


def test_ess_clipping_bounds_weight_collapse():
    from prior import clip_weights_for_ess, effective_sample_size
    w = np.array([100.0, 1.0, 1.0, 1.0, 1.0])
    clipped, was = clip_weights_for_ess(w, min_ess_fraction=0.5)
    assert was
    assert effective_sample_size(clipped) >= 0.5 * len(w) - 1e-9
    assert clipped.max() < w.max()


def test_hajek_update_and_diagnostics():
    from prior import update
    prior = np.linspace(0.5, 5.0, 1000)
    # One field with a faint thin tube and an easy wide tube (equal confidence).
    field = [_stub(1.0, 1.2), _stub(8.0, 8.2)]
    # Isolate the visibility effect: same Hajek form, with and without 1/p.
    plain, _ = update(prior, [field], strength=4.0, offset_nm=0.0, confidence_floor=0.0,
                      use_physics_widths=True, weighting="hajek", diagnostics=True)
    hajek, diag = update(prior, [field], strength=4.0, offset_nm=0.0, confidence_floor=0.0,
                         use_physics_widths=True, visibility_model=VisibilityModel(),
                         weighting="hajek", diagnostics=True, min_ess_fraction=0.5)
    assert hajek.mean() < plain.mean()
    assert diag["n_accepted"] == 2 and diag["weighting"] == "hajek"
    assert diag["total_observation_mass"] <= 2.0 + 1e-9
    assert diag["ess"] > 0 and diag["max_weight_share"] <= 1.0
    assert len(diag["ess_per_field"]) == 1


def test_stabilized_hajek_defaults_reproduce_plain_hajek():
    from prior import update
    prior = np.linspace(0.5, 5.0, 1000)
    field = [_stub(1.0, 1.2), _stub(8.0, 8.2)]
    kw = dict(strength=4.0, offset_nm=0.0, confidence_floor=0.0,
              use_physics_widths=True, visibility_model=VisibilityModel(),
              weighting="hajek")
    plain = update(prior, [field], **kw)
    explicit_default = update(prior, [field], hajek_min_p=0.03, hajek_tempering=1.0, **kw)
    assert np.allclose(plain, explicit_default)
    # Tempered/raised-floor variant: finite, still mass-capped, valid quantiles.
    stab = update(prior, [field], hajek_min_p=0.15, hajek_tempering=0.5, **kw)
    assert np.all(np.isfinite(stab)) and np.all(np.diff(stab) >= -1e-9)


def test_kernel_matrices_and_ensemble_predict():
    import prior as PR

    x = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 0.5, -0.5, 0.25]])
    for kern in ("rbf", "matern15", "matern25", "rbf_ard"):
        k = PR.kernel_matrix(x, x, kern, 1.4)
        assert np.allclose(np.diag(k), 1.0), kern
        assert np.all(np.isfinite(k))
    klin = PR.kernel_matrix(x, x, "linear", 1.4)
    assert np.allclose(np.diag(klin), (x**2).sum(axis=1) / 4)
    assert PR.DEFAULT_KERNEL == "linear_rbf"

    def _sub(value):
        return {"x": np.zeros((1, 4)), "center": np.zeros(4), "scale": np.ones(4),
                "coef": np.vstack([np.zeros((1, 1000)),
                                   np.full((1, 1000), np.log(value))]),
                "length": 1.4, "ridge": 0.15, "kernel": "rbf"}
    ens = {"kernel": "ensemble3", "models": [_sub(2.0), _sub(8.0)]}
    from prior import predict_prior, prior_uncertainty
    assert np.allclose(predict_prior(ens, np.zeros(4)), 4.0)  # log-mean of 2 and 8
    assert 0.0 <= prior_uncertainty(ens, np.zeros(4)) <= 1.0
