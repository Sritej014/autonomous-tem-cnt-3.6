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


def update(prior, observations, strength=16.0, offset_nm=0.0, confidence_floor=0.0,
           use_physics_widths=False, visibility_model=None, length_bias=False,
           max_visibility_weight=4.0):
    """Update an empirical CDF, capping each field's influence and retaining prior tails.

    Physics options (all off by default, preserving legacy behaviour):
    ``use_physics_widths`` uses each tube's CTF-corrected
    ``physics_diameter_nm`` (when present) before the legacy width ramp;
    ``visibility_model`` (a VisibilityModel, or True for the default model)
    applies clipped inverse-detection-probability weights so faint thin
    tubes are not drowned out by easy-to-see wide tubes; ``length_bias``
    applies a bounded inverse-visible-length weight to non-censored tubes.
    """
    if not observations:
        return prior.copy()
    d, weights = [], []
    for field in observations:
        accepted = [item for item in field if item.confidence >= confidence_floor]
        if not accepted:
            continue
        scores = np.array([item.confidence for item in accepted])
        # Bright, wide tubes are easier to detect. Keep this correction bounded.
        if use_physics_widths:
            widths = np.array([
                getattr(item, "physics_diameter_nm", 0.0) or item.diameter_nm
                for item in accepted])
        else:
            widths = np.array([item.diameter_nm for item in accepted])
        widths = correct_width(widths, offset_nm)
        score = scores * np.clip(np.sqrt(2.0 / widths), 0.5, 1.5)
        if visibility_model is not None:
            model = DEFAULT_VISIBILITY_MODEL if visibility_model is True else visibility_model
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
        score /= max(1.0, score.sum() / 2.0)
        weights.extend(score)
        d.extend(widths)
    if not d:
        return prior.copy()
    values = np.r_[prior, d]
    mass = np.r_[np.full(len(prior), strength / len(prior)), weights]
    order = np.argsort(values)
    cdf = (np.cumsum(mass[order]) - mass[order] / 2) / mass.sum()
    return np.interp(QUANTILES, cdf, values[order])
