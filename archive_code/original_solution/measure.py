"""Image-only paired-wall measurements in a calibrated microscope frame."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, rotate
from scipy.signal import find_peaks

from physics import DEFAULT_VISIBILITY_MODEL


@dataclass(frozen=True)
class Tube:
    diameter_nm: float  # apparent fringe spacing (raw detector output)
    visible_length_nm: float
    length_censored: bool
    confidence: float
    x_px: float
    y_px: float
    angle_deg: float
    # Physics layer (defaults keep legacy construction working):
    apparent_diameter_nm: float = 0.0
    physics_diameter_nm: float = 0.0
    ctf_correction_nm: float = 0.0
    detection_probability: float = 0.0
    pixel_nm: float = 0.0
    magnification: float = 0.0
    defocus_nm: float = 0.0
    exposure_s: float = 0.0


def _optics_value(optics, name, default=0.0):
    if optics is None:
        return default
    if isinstance(optics, dict):
        return optics.get(name, default)
    return getattr(optics, name, default)


def measure(image, pixel_nm, bright=False, optics=None, physics=None):
    """Find persistent parallel fringes. Return projected visible lengths and apparent outer diameters."""
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not (np.isfinite(pixel_nm) and pixel_nm > 0):
        raise ValueError("expected a 2D image and a positive pixel size in nm")
    if min(image.shape) < 32 or not np.isfinite(image).all():
        return []
    image = -image if not bright else image
    image -= np.median(image)
    noise = np.median(np.abs(np.diff(image, axis=1))) / 0.954
    if noise <= 0:
        return []
    image /= noise
    image = np.clip(image, -8, 8)
    h, w = image.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    # Crop the rotation to the original detector. Rotate a support mask the same way.
    mask = np.ones_like(image)
    margin = max(3, round(0.7 / pixel_nm))
    width_lo = max(3, int(np.ceil(0.55 / pixel_nm)))
    width_hi = min(h // 2, int(32 / pixel_nm))
    if width_lo > width_hi:
        return []
    lengths = sorted({min(w - 2 * margin, max(24, int(nm / pixel_nm))) for nm in (12, 24, 42)})
    candidates = []
    for angle in range(0, 180, 5):
        a = np.deg2rad(angle)
        rr = rotate(image, angle, reshape=False, order=1, prefilter=False)
        valid = rotate(mask, angle, reshape=False, order=0, prefilter=False) > 0
        # Contrast at a wall, suppressing slow intensity variation and residual pixel noise.
        fine = gaussian_filter1d(rr, 0.7, axis=0)
        feature = fine - gaussian_filter1d(rr, max(2, 0.8 / pixel_nm), axis=0)
        for span in lengths:
            step = max(8, span // 2)
            for x0 in range(margin, w - margin - span + 1, step):
                x1 = x0 + span
                counts = valid[:, x0:x1].sum(axis=1)
                ok = counts == span
                profile = feature[:, x0:x1].mean(axis=1)
                usable = profile[ok]
                if len(usable) < 16:
                    continue
                floor = max(0.30 / np.sqrt(span), 1.4826 * np.median(np.abs(usable - np.median(usable))))
                peaks, props = find_peaks(profile, prominence=2.7 * floor, distance=2)
                peaks = peaks[np.argsort(props["prominences"])[-14:]]
                peaks = sorted(y for y in peaks if margin <= y < h - margin and ok[y])
                for i, lo in enumerate(peaks):
                    for hi in peaks[i + 1:i + 4]:
                        distance = hi - lo
                        if not width_lo <= distance <= width_hi or not ok[lo:hi + 1].all():
                            continue
                        border = max(2, min(distance // 3, 5))
                        if lo < border or hi + border >= h:
                            continue
                        if not ok[lo - border:hi + border + 1].all():
                            continue
                        middle = fine[lo + distance // 3:hi - distance // 3 + 1].mean(axis=0)
                        upper = fine[lo] - 0.5 * (fine[lo - border:lo].mean(axis=0) + middle)
                        lower = fine[hi] - 0.5 * (fine[hi + 1:hi + border + 1].mean(axis=0) + middle)
                        wall = np.array([upper, lower])
                        signal = wall[:, x0:x1].mean(axis=1)
                        if signal.min() < 3.2 * floor or signal.min() < 0.33 * signal.max():
                            continue
                        split = np.array([part.mean(axis=1) for part in np.array_split(wall[:, x0:x1], 3, axis=1)])
                        stability = np.min(split, axis=0) / signal
                        if stability.min() < 0.22:
                            continue
                        # Extend from the matched segment until either wall fades or touches the image edge.
                        smooth = gaussian_filter1d(wall, max(2, min(span / 10, 1.0 / pixel_nm)), axis=1)
                        present = (smooth > (0.5 * signal[:, None])).all(axis=0)
                        support = valid[lo - border:hi + border + 1].all(axis=0)
                        present &= support
                        seed = x0 + int(np.argmax(smooth[:, x0:x1].min(axis=0)))
                        if not present[seed]:
                            continue
                        left, right = seed, seed + 1
                        while left > 0 and present[left - 1]:
                            left -= 1
                        while right < w and present[right]:
                            right += 1
                        if min(right, x1) - max(left, x0) < 0.60 * span:
                            continue
                        y, x = (lo + hi) / 2 - cy, (left + right - 1) / 2 - cx
                        ox, oy = x * np.cos(a) - y * np.sin(a) + cx, x * np.sin(a) + y * np.cos(a) + cy
                        strength = signal.min() / floor
                        score = strength * np.sqrt(span) * min(1.0, stability.min() + 0.2)
                        confidence = float(np.clip((strength - 2) / 7, 0.1, 1.0))
                        # Parabolic peak interpolation removes most of the integer pixel bias.
                        def vertex(j):
                            l, c, r = profile[j - 1:j + 2]
                            return j + np.clip(0.5 * (l - r) / min(-1e-9, l - 2 * c + r), -0.5, 0.5)
                        apparent = float((vertex(hi) - vertex(lo)) * pixel_nm)
                        defocus_nm = float(_optics_value(optics, "defocus_nm", 0.0))
                        if physics is not None:
                            physics_d = float(physics.physical_diameter(apparent, defocus_nm))
                        else:
                            physics_d = apparent
                        exposure_kwargs = _optics_value(optics, "exposure_s", None)
                        detection_p = (DEFAULT_VISIBILITY_MODEL.probability(
                            physics_d, float(pixel_nm), exposure_kwargs)
                            if optics is not None else 0.0)
                        tube = Tube(
                            apparent,
                            (right - left) * pixel_nm,
                            bool(left == 0 or right == w or not support[left - 1] or not support[right]),
                            confidence, float(ox), float(oy), float(angle),
                            apparent_diameter_nm=apparent,
                            physics_diameter_nm=physics_d,
                            ctf_correction_nm=float(physics_d - apparent),
                            detection_probability=float(detection_p),
                            pixel_nm=float(pixel_nm),
                            magnification=float(_optics_value(optics, "magnification", 0.0)),
                            defocus_nm=defocus_nm,
                            exposure_s=float(exposure_kwargs or 0.0),
                        )
                        if confidence >= 0.48 and tube.visible_length_nm >= 8.0:
                            candidates.append((score, tube))
    selected = []
    for _, tube in sorted(candidates, key=lambda item: -item[0]):
        if all(not overlaps(tube, other, pixel_nm) for other in selected):
            selected.append(tube)
        if len(selected) == 6:
            break
    return selected


def overlaps(tube, other, pixel_nm):
    delta = abs(tube.angle_deg - other.angle_deg)
    if min(delta, 180 - delta) > 17:
        return False
    a = np.deg2rad(other.angle_deg)
    x, y = tube.x_px - other.x_px, tube.y_px - other.y_px
    transverse = abs(x * np.sin(a) - y * np.cos(a)) * pixel_nm
    longitudinal = abs(x * np.cos(a) + y * np.sin(a)) * pixel_nm
    return (transverse < max(1.1, 0.65 * max(tube.diameter_nm, other.diameter_nm))
            and longitudinal < (tube.visible_length_nm + other.visible_length_nm) / 2 + 6)


def scout_targets(image, pixel_nm):
    """Return well-separated candidate image-shift offsets (m) from a coarse TEM frame."""
    arr = np.asarray(image, dtype=float)
    h, w = arr.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    yy, xx = np.indices(arr.shape)
    # The illuminated disc edge is often the strongest line in a survey.
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 < (0.34 * min(h, w)) ** 2
    p1, p99 = np.percentile(arr[mask], [1, 99])
    if p99 <= p1:
        return []
    arr = -np.clip(arr, p1, p99)
    span = max(15, round(100 / pixel_nm))
    candidates = []
    for angle in range(0, 180, 8):
        a = np.deg2rad(angle)
        rr = rotate(arr, angle, reshape=False, order=1, prefilter=False)
        # Match dark strokes of a few pixels against nearby parallel background.
        narrow = gaussian_filter1d(rr, 0.8, axis=0)
        line = narrow - gaussian_filter1d(rr, 3.2, axis=0)
        matched = gaussian_filter1d(line, span / 4, axis=1)
        core = (yy - cy) ** 2 + (xx - cx) ** 2 < (0.34 * min(h, w) - span / 2) ** 2
        values = matched[core]
        if not len(values):
            continue
        median = np.median(values)
        sigma = 1.4826 * np.median(np.abs(values - median))
        if sigma <= 0:
            continue
        evidence = np.where(core, (matched - median) / sigma, -np.inf)
        for _ in range(4):
            row, col = np.unravel_index(evidence.argmax(), evidence.shape)
            score = evidence[row, col]
            if score < 5.2:
                break
            half = span // 2
            thirds = np.array_split(line[row, col - half:col + half + 1], 3)
            if all(part.mean() > 1.3 * sigma for part in thirds):
                y, x = row - cy, col - cx
                ox, oy = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
                candidates.append((score, np.array([ox, oy]) * pixel_nm * 1e-9))
            evidence[max(0, row - 5):row + 6, max(0, col - span):col + span + 1] = -np.inf
    offsets = []
    for _, xy in sorted(candidates, key=lambda item: -item[0]):
        if all(np.linalg.norm(xy - prev) > 160e-9 for prev in offsets):
            offsets.append(xy)
        if len(offsets) == 3:
            break
    return offsets
