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
