"""Reactor-log prior. Simulator specimen geometry is only read in train/scoring code."""
import re
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from physics import DEFAULT_VISIBILITY_MODEL, length_bias_weight
try:
    import tomllib
except ImportError:
    import tomli as tomllib

QUANTILES = (np.arange(1000) + 0.5) / 1000
REACTOR_KEYS = ("catalyst_nm", "temperature_C", "feed", "time_min")


def reactor_log(first_line):
    if not first_line.startswith("# reactor:"):
        raise ValueError("the first line must contain the reactor log")
    values = dict(re.findall(r"(\w+)\s*=\s*([-+\d.eE]+)", first_line))
    return np.array([float(values[key]) for key in REACTOR_KEYS])


def reference_quantiles(path):
    kinds = [kind for field in tomllib.loads(path.read_text())["cnt"] for kind in field["kind"]]
    weights = np.array([kind["weight"] for kind in kinds], dtype=float)
    weights /= weights.sum()
    medians, sigmas = np.array([kind["d"] for kind in kinds]).T
    log_d = np.linspace(np.log(0.4), np.max(np.log(medians) + 6 * sigmas), 4096)
    cdf = (ndtr((log_d[:, None] - np.log(medians)) / sigmas) * weights).sum(axis=1)
    return np.exp(np.interp(QUANTILES, cdf, log_d))


def fit_prior(training, omit=None):
    paths = sorted(p for p in Path(training).glob("S*.toml") if p.stem != omit)
    if len(paths) < 3:
        raise ValueError(f"expected training sample files in {training}")
    x = np.array([reactor_log(p.read_text().splitlines()[0]) for p in paths])
    y = np.log(np.array([reference_quantiles(p) for p in paths]))
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
    x = (x - center) / scale
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=-1)
    # LOO predicts each specimen with the reactor log available and its geometry held out.
    # An unpenalized intercept keeps predictions sensible away from the training runs.
    ones = np.ones((len(x), 1))

    def solve(kernel, ridge):
        matrix = np.block([[kernel + ridge * np.eye(len(x)), ones],
                           [ones.T, np.zeros((1, 1))]])
        inverse = np.linalg.inv(matrix)
        coefficients = np.einsum("ij,jk->ik", inverse[:, :-1], y)
        predicted_loo = y - coefficients[:-1] / np.diag(inverse)[:-1, None]
        err = np.abs(np.exp(y) - np.exp(predicted_loo)).mean()
        return err, coefficients

    candidates = []
    for length in (0.7, 1.4, 2.8, 5.6):
        for ridge in (0.03, 0.15, 0.6, 2.0):
            err, coef = solve(np.exp(-d2 / (2 * length**2)), ridge)
            candidates.append((err, length, ridge, coef))
    error, length, ridge, coef = min(candidates, key=lambda row: row[0])
    return {"x": x, "center": center, "scale": scale, "coef": coef,
            "length": length, "ridge": ridge, "loo_w1_nm": error}


def predict_prior(model, log):
    x = (log - model["center"]) / model["scale"]
    d2 = ((model["x"] - x) ** 2).sum(axis=1)
    kernel = np.exp(-d2 / (2 * model["length"]**2))
    q = np.exp((kernel[:, None] * model["coef"][:-1]).sum(axis=0) + model["coef"][-1])
    return np.sort(np.maximum(0.4, q))


def correct_width(widths, offset_nm):
    return widths + offset_nm * np.clip((widths - 3.5) / 2.0, 0.0, 1.0)


def effective_sample_size(weights) -> float:
    """(Σw)²/Σw² — effective number of equally-weighted samples."""
    w = np.asarray([float(v) for v in weights], dtype=float)
    w = w[np.isfinite(w) & (w > 0)]
    if w.size == 0:
        return 0.0
    return float(w.sum() ** 2 / np.sum(w ** 2))


def clip_weights_for_ess(weights, min_ess_fraction: float = 0.5):
    """Clip the largest weights just enough that ESS ≥ fraction × n.

    Inverse-probability weights can explode for very faint tubes.  Rather
    than a fixed cap, this finds (by bisection on the cap) the gentlest
    clipping that keeps the effective sample size at the requested
    fraction of the nominal count.  Returns (clipped_weights, was_clipped).
    """
    w = np.asarray(weights, dtype=float)
    if w.size <= 1:
        return w.copy(), False
    target = min(float(w.size), max(1.0, float(min_ess_fraction) * w.size))
    if effective_sample_size(w) >= target:
        return w.copy(), False
    lo, hi = float(np.min(w)), float(np.max(w))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if effective_sample_size(np.minimum(w, mid)) >= target:
            lo = mid
        else:
            hi = mid
    clipped = np.minimum(w, lo)
    return clipped, bool(np.any(clipped < w - 1e-12))


def update(prior, observations, strength=16.0, offset_nm=0.0, confidence_floor=0.0,
           use_physics_widths=False, visibility_model=None, length_bias=False,
           max_visibility_weight=4.0, weighting="legacy", diagnostics=False,
           min_ess_fraction: float = 0.5, field_mass_cap: float = 2.0):
    """Update an empirical CDF, capping each field's influence and retaining prior tails.

    Physics options (all off by default, preserving legacy behaviour):
    ``use_physics_widths`` uses each tube's CTF-corrected
    ``physics_diameter_nm`` (when present) before the legacy width ramp;
    ``visibility_model`` (a VisibilityModel, or True for the default model)
    applies inverse-detection-probability weights so faint thin tubes are
    not drowned out by easy-to-see wide tubes; ``length_bias`` applies a
    bounded inverse-visible-length weight to non-censored tubes.

    ``weighting="legacy"`` reproduces the original multiplicative factors.
    ``weighting="hajek"`` is the survey-statistics form: each tube's mass is
    ``confidence / inclusion_probability`` (Horvitz–Thompson), clipped only
    enough to keep the per-field effective sample size at
    ``min_ess_fraction`` of its count, then rescaled so a field contributes
    at most ``field_mass_cap`` total mass (Hájek self-normalisation against
    the prior mass ``strength``).  With ``diagnostics=True`` returns
    ``(quantiles, diagnostics_dict)`` including ESS and weight shares, so
    silent weight collapse is detectable instead of invisible.
    """
    empty_diag = {"n_accepted": 0, "ess": 0.0, "ess_per_field": [],
                  "field_masses": [], "max_weight_share": 0.0,
                  "clipped_fraction": 0.0, "total_observation_mass": 0.0,
                  "weighting": weighting}
    if not observations:
        return (prior.copy(), empty_diag) if diagnostics else prior.copy()
    model = None
    if visibility_model is not None:
        model = DEFAULT_VISIBILITY_MODEL if visibility_model is True else visibility_model

    # First pass: accepted tubes and (physics-corrected) widths per field.
    fields = []
    all_lengths = []
    for field in observations:
        accepted = [item for item in field if item.confidence >= confidence_floor]
        if not accepted:
            continue
        if use_physics_widths:
            widths = np.array([
                getattr(item, "physics_diameter_nm", 0.0) or item.diameter_nm
                for item in accepted])
        else:
            widths = np.array([item.diameter_nm for item in accepted])
        widths = correct_width(widths, offset_nm)
        fields.append((accepted, widths))
        if length_bias:
            all_lengths.extend(float(item.visible_length_nm) for item in accepted
                               if item.visible_length_nm > 0
                               and not getattr(item, "length_censored", False))
    if not fields:
        return (prior.copy(), empty_diag) if diagnostics else prior.copy()
    global_ref_len = float(np.median(all_lengths)) if all_lengths else 0.0

    d, weights = [], []
    ess_per_field, field_masses = [], []
    n_clipped = n_total = 0
    for accepted, widths in fields:
        scores = np.array([item.confidence for item in accepted], dtype=float)
        if weighting == "hajek":
            # Horvitz-Thompson design weights: quality / inclusion probability.
            inv = np.ones(len(accepted))
            if model is not None:
                for i, (item, width) in enumerate(zip(accepted, widths)):
                    p = model.probability(
                        float(width),
                        float(getattr(item, "pixel_nm", 0.0) or 0.0),
                        getattr(item, "exposure_s", None) or None)
                    inv[i] *= 1.0 / max(float(p), 1e-9)
            if length_bias:
                inv = inv * np.array([
                    length_bias_weight(float(item.visible_length_nm),
                                       bool(getattr(item, "length_censored", False)),
                                       global_ref_len)
                    for item in accepted])
            score = scores * inv
            before = score.copy()
            score, _was_clipped = clip_weights_for_ess(score, min_ess_fraction)
            n_clipped += int(np.sum(score < before - 1e-12))
            n_total += len(accepted)
            total = score.sum()
            if total > field_mass_cap:
                score = score * (field_mass_cap / total)
        else:
            # Legacy multiplicative factors (unchanged archived behaviour).
            score = scores * np.clip(np.sqrt(2.0 / widths), 0.5, 1.5)
            if model is not None:
                factors = []
                for item, width in zip(accepted, widths):
                    p = model.probability(
                        float(width),
                        float(getattr(item, "pixel_nm", 0.0) or 0.0),
                        getattr(item, "exposure_s", None) or None)
                    p_ref = model.reference_probability(
                        float(getattr(item, "pixel_nm", 0.0) or 0.0),
                        getattr(item, "exposure_s", None) or None)
                    factors.append(np.clip(p_ref / max(p, 1e-9), 0.5, max_visibility_weight))
                score = score * np.array(factors)
            if length_bias:
                lengths = np.array([item.visible_length_nm for item in accepted], dtype=float)
                usable = [float(v) for v, item in zip(lengths, accepted)
                          if v > 0 and not getattr(item, "length_censored", False)]
                ref_len = float(np.median(usable)) if usable else 0.0
                score = score * np.array([
                    length_bias_weight(float(v), bool(getattr(item, "length_censored", False)), ref_len)
                    for v, item in zip(lengths, accepted)])
            score = score / max(1.0, score.sum() / field_mass_cap)
            n_total += len(accepted)
        ess_per_field.append(effective_sample_size(score))
        field_masses.append(float(score.sum()))
        weights.extend(score)
        d.extend(widths)
    values = np.r_[prior, d]
    mass = np.r_[np.full(len(prior), strength / len(prior)), weights]
    order = np.argsort(values)
    cdf = (np.cumsum(mass[order]) - mass[order] / 2) / mass.sum()
    quantiles = np.interp(QUANTILES, cdf, values[order])
    if not diagnostics:
        return quantiles
    w = np.asarray(weights, dtype=float)
    diag = {
        "n_accepted": int(len(w)),
        "ess": effective_sample_size(w),
        "ess_per_field": [float(v) for v in ess_per_field],
        "field_masses": field_masses,
        "max_weight_share": float(w.max() / w.sum()) if w.size and w.sum() > 0 else 0.0,
        "clipped_fraction": float(n_clipped / n_total) if n_total else 0.0,
        "total_observation_mass": float(w.sum()),
        "weighting": weighting,
    }
    return quantiles, diag
