"""
Autonomous TEM agent for sample-efficient CNT diameter-distribution estimation.

Designed for the cab-ucf/tem_sim `temtwin` API.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

try:
    from scipy.stats import wasserstein_distance
except Exception:  # pragma: no cover
    def wasserstein_distance(u, v):  # fallback
        u = np.sort(np.asarray(u, dtype=float).ravel())
        v = np.sort(np.asarray(v, dtype=float).ravel())
        if len(u) == 0 or len(v) == 0:
            return float("inf")
        # quantile-based 1-W approximation
        q = (np.arange(1000) + 0.5) / 1000
        return float(np.mean(np.abs(np.quantile(u, q) - np.quantile(v, q))))


@dataclass
class Measurement:
    diameters_nm: list[float] = field(default_factory=list)
    lengths_nm: list[float] = field(default_factory=list)
    x: float = 0.0
    y: float = 0.0
    mag: float = 0.0
    exposure: float = 0.0
    t: float = 0.0
    dx_nm: float = 0.0
    n_tubes: int = 0


@dataclass
class AgentConfig:
    # survey
    survey_mag: float = 12000.0
    survey_exposure: float = 0.25
    survey_grid: int = 3          # 3x3 survey
    survey_step_frac: float = 0.7 # fraction of FOV per step
    # measurement
    measure_mag: float = 80000.0
    measure_exposure: float = 0.5
    focus_mag: float = 80000.0
    focus_exposure: float = 0.2
    focus_range_nm: tuple[float, ...] = (-500.0, -250.0, -120.0, -60.0, -20.0, 0.0)
    # stopping
    max_measurements: int = 10
    min_measurements: int = 3
    target_w1_nm: float = 0.08    # convergence threshold on running distribution
    max_instrument_time_s: float = 900.0
    # image / detection
    min_tube_area_px: int = 80
    max_tube_area_frac: float = 0.35
    diameter_clip_nm: tuple[float, float] = (0.4, 30.0)
    length_clip_nm: tuple[float, float] = (5.0, 20000.0)
    # motion
    settle_dt: float = 0.2


def _to_gray(frame_data: np.ndarray) -> np.ndarray:
    img = np.asarray(frame_data, dtype=np.float32)
    if img.ndim != 2:
        img = img[..., 0]
    # robust normalize
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    if hi <= lo:
        hi = lo + 1.0
    img = np.clip((img - lo) / (hi - lo), 0, 1)
    return img


def _score_frame(frame_data: np.ndarray) -> float:
    """How much usable structure (tubes/edges) a frame contains."""
    g = _to_gray(frame_data)
    # Laplacian variance = sharpness/content; combine with dark-pixel fraction
    lap = cv2.Laplacian((g * 255).astype(np.uint8), cv2.CV_32F)
    sharp = float(lap.var())
    # CNTs are darker than background in BF-TEM
    dark = float((g < (np.median(g) - 0.05)).mean())
    return sharp * (0.2 + dark)


def autofocus(scope: Any, cfg: AgentConfig) -> dict[str, float]:
    """Sweep objective defocus and pick highest-contrast setting."""
    best = None
    best_score = -1.0
    scores = {}
    for df_nm in cfg.focus_range_nm:
        scope.set({"obj.focus": df_nm * 1e-9})
        scope.wait(0.1, dt=0.05)
        frame = scope.acquire(cfg.focus_exposure)
        s = _score_frame(frame.data)
        scores[df_nm] = s
        if s > best_score:
            best_score = s
            best = df_nm
    if best is None:
        best = -80.0
    scope.set({"obj.focus": best * 1e-9})
    scope.wait(0.1, dt=0.05)
    return {"best_defocus_nm": best, "scores": scores}


def _smooth(img: np.ndarray, k: int = 5) -> np.ndarray:
    k = max(3, k | 1)
    return cv2.GaussianBlur(img, (k, k), 0)


def _tube_mask(gray: np.ndarray) -> np.ndarray:
    """
    Segment dark tube-like structures on bright background.
    Returns uint8 mask (0/255).
    """
    g = (gray * 255).astype(np.uint8)
    # adaptive threshold catches tubes under uneven illumination
    bg = cv2.medianBlur(g, 31)
    # dark structures: bg - g large
    diff = cv2.subtract(bg, g)
    # Otsu on diff
    thr, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # if Otsu is too permissive (almost all foreground), fall back
    frac = mask.mean() / 255.0
    if frac > 0.45:
        thr2 = np.percentile(diff, 92)
        _, mask = cv2.threshold(diff, max(10, float(thr2)), 255, cv2.THRESH_BINARY)
    # clean
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    # remove tiny specks
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 60:
            out[labels == i] = 255
    return out


def _skeletonize(mask: np.ndarray, max_iter: int = 500, max_coverage: float = 0.45) -> np.ndarray:
    # Morphological skeletonization, guarded against non-termination.
    # Eroding an all-white mask never empties it, so the previous unbounded
    # ``while True`` loop hung on near-full Canny-fallback masks. Reject
    # empty/near-full masks outright and cap the erosion iterations
    # (mirrors archive_code/analysis.safe_skeletonize; no skimage dependency).
    if mask is None or mask.size == 0:
        return np.zeros_like(mask, dtype=np.uint8) if mask is not None else np.zeros((0, 0), np.uint8)
    img = (mask > 0).astype(np.uint8)
    coverage = float(img.mean())
    if coverage == 0.0 or coverage > max_coverage:
        return np.zeros_like(img) * 255
    skel = np.zeros_like(img)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(max_iter):
        eroded = cv2.erode(img, element)
        opened = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return (skel > 0).astype(np.uint8) * 255


def _estimate_tubes_from_mask(mask: np.ndarray, dx_nm: float, cfg: AgentConfig, gray: np.ndarray | None = None) -> tuple[list[float], list[float]]:
    """
    Estimate per-tube diameter and length from a binary mask.
    Uses distance-transform width sampling along skeleton components; when a grayscale
    image is provided, refines width by measuring dark-wall spacing across the local normal.
    """
    diameters: list[float] = []
    lengths: list[float] = []
    if mask is None or mask.max() == 0 or float((mask > 0).mean()) > 0.45:
        return diameters, lengths

    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    skel = _skeletonize(mask)
    if skel.max() == 0:
        return diameters, lengths

    n, labels, stats, _ = cv2.connectedComponentsWithStats((skel > 0).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        ys, xs = np.where(labels == i)
        if len(xs) < 10:
            continue
        coords = np.column_stack([xs, ys]).astype(np.float32)
        centered = coords - coords.mean(axis=0)
        cov = np.cov(centered.T) if len(coords) > 2 else np.eye(2)
        vals, vecs = np.linalg.eigh(cov)
        main_axis = vecs[:, -1]
        normal = np.array([-main_axis[1], main_axis[0]], dtype=np.float32)
        order = np.argsort(centered @ main_axis)
        ordered = centered[order]
        diffs = np.diff(ordered, axis=0)
        seglen = float(np.sqrt((diffs ** 2).sum(axis=1)).sum()) * dx_nm
        if not (cfg.length_clip_nm[0] <= seglen <= cfg.length_clip_nm[1] * 2):
            # still allow; length can be clipped
            pass
        if seglen < cfg.length_clip_nm[0]:
            continue

        widths_dt = dist[ys, xs] * 2.0 * dx_nm
        if len(widths_dt) > 20:
            trim = max(2, len(widths_dt) // 10)
            widths_dt_trim = widths_dt[trim:-trim]
        else:
            widths_dt_trim = widths_dt
        if len(widths_dt_trim) == 0:
            continue
        d_dt = float(np.median(widths_dt_trim))

        d_refined = d_dt
        # Refine using grayscale profile across normal when possible (helps hollow CNT walls).
        if gray is not None and len(xs) >= 20:
            h, w = gray.shape
            prof_widths = []
            sample_idx = np.linspace(0, len(xs) - 1, min(30, len(xs)), dtype=int)
            # sample in original skeleton point set but spaced
            for idx in sample_idx:
                x0, y0 = float(xs[idx]), float(ys[idx])
                r = max(4, int(round((d_dt / dx_nm) * 1.5)) + 3)
                ts = np.arange(-r, r + 1)
                sx = np.round(x0 + normal[0] * ts).astype(int)
                sy = np.round(y0 + normal[1] * ts).astype(int)
                ok = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
                if ok.sum() < max(8, r):
                    continue
                prof = gray[sy[ok], sx[ok]].astype(np.float32)
                # local baseline from edges of profile
                baseline = np.median(np.r_[prof[: max(2, len(prof)//6)], prof[-max(2, len(prof)//6):]])
                # dark region = below baseline - small margin
                dark = prof < (baseline - 0.03)
                if dark.sum() < 2:
                    continue
                # width as contiguous dark span around center (closest to middle)
                center = len(prof) // 2
                # find connected dark run nearest center
                runs = []
                s = None
                for j, v in enumerate(dark):
                    if v and s is None:
                        s = j
                    elif not v and s is not None:
                        runs.append((s, j - 1))
                        s = None
                if s is not None:
                    runs.append((s, len(dark) - 1))
                if not runs:
                    continue
                # pick run containing center or nearest
                best = min(runs, key=lambda rr: 0 if rr[0] <= center <= rr[1] else min(abs(center-rr[0]), abs(center-rr[1])))
                width_px = (best[1] - best[0] + 1)
                # For hollow tubes, look for two minima (walls). Use peak-to-peak distance.
                if len(prof) >= 9:
                    inv = baseline - prof
                    # simple local minima detection
                    mins = [j for j in range(1, len(inv)-1) if inv[j] >= inv[j-1] and inv[j] >= inv[j+1] and inv[j] > 0.03]
                    if len(mins) >= 2:
                        # take two strongest minima that are reasonably separated
                        mins_sorted = sorted(mins, key=lambda j: inv[j], reverse=True)[:4]
                        mins_sorted = sorted(mins_sorted)
                        # choose pair with max separation but within plausible diameter
                        best_sep = None
                        for a in range(len(mins_sorted)):
                            for b in range(a+1, len(mins_sorted)):
                                sep = (mins_sorted[b] - mins_sorted[a]) * dx_nm
                                if cfg.diameter_clip_nm[0] <= sep <= cfg.diameter_clip_nm[1]:
                                    if best_sep is None or abs(sep - d_dt) < abs(best_sep - d_dt):
                                        best_sep = sep
                        if best_sep is not None:
                            width_px = best_sep / dx_nm
                prof_widths.append(width_px * dx_nm)
            if len(prof_widths) >= 5:
                d_ref = float(np.median(prof_widths))
                # accept refinement if plausible
                if cfg.diameter_clip_nm[0] <= d_ref <= cfg.diameter_clip_nm[1]:
                    d_refined = d_ref

        d_nm = d_refined
        if not (cfg.diameter_clip_nm[0] <= d_nm <= cfg.diameter_clip_nm[1]):
            continue
        # reject noisy segments (often bundles/clumps)
        if len(widths_dt_trim) > 5 and np.std(widths_dt_trim) > max(2.5, 0.9 * d_nm):
            if np.median(np.abs(widths_dt_trim - d_dt)) > 0.7 * d_dt:
                continue
        diameters.append(d_nm)
        lengths.append(min(seglen, cfg.length_clip_nm[1]))
    return diameters, lengths


def measure_frame(frame_data: np.ndarray, dx_m: float, cfg: AgentConfig) -> tuple[list[float], list[float], dict[str, Any]]:
    """Return (diameters_nm, lengths_nm, debug_info)."""
    dx_nm = float(dx_m) * 1e9
    gray = _to_gray(frame_data)
    mask = _tube_mask(gray)
    diams, lens = _estimate_tubes_from_mask(mask, dx_nm, cfg)

    # If mask found very little but image has content, try a stronger threshold.
    if len(diams) < 2:
        g = (gray * 255).astype(np.uint8)
        edges = cv2.Canny(g, 20, 60)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        # fill enclosed-ish regions via distance from edges (cheap fallback)
        mask2 = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        d2, l2 = ([], []) if float((mask2 > 0).mean()) > 0.45 else _estimate_tubes_from_mask(mask2, dx_nm, cfg)
        if len(d2) > len(diams):
            diams, lens, mask = d2, l2, mask2

    info = {
        "dx_nm": dx_nm,
        "mask_frac": float((mask > 0).mean()) if mask is not None else 0.0,
        "n": len(diams),
    }
    return diams, lens, info


def _quantiles(x: np.ndarray, q: np.ndarray | None = None) -> np.ndarray:
    if q is None:
        q = (np.arange(1000) + 0.5) / 1000
    x = np.asarray(x, dtype=float).ravel()
    if len(x) == 0:
        return np.zeros_like(q)
    return np.quantile(x, q)


def distribution_distance_nm(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    """1-Wasserstein distance (nm) via quantiles, matching scorer semantics."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    q = (np.arange(1000) + 0.5) / 1000
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def _frame_field_of_view_m(scope: Any, frame: Any) -> tuple[float, float]:
    h, w = frame.data.shape[:2]
    dx = float(frame.dx)
    return w * dx, h * dx


def _candidate_positions(scope: Any, cfg: AgentConfig, center_x: float, center_y: float, fov_w: float, fov_h: float) -> list[tuple[float, float]]:
    step_x = fov_w * cfg.survey_step_frac
    step_y = fov_h * cfg.survey_step_frac
    n = cfg.survey_grid
    off = (n - 1) / 2.0
    pts = []
    for j in range(n):
        for i in range(n):
            pts.append((center_x + (i - off) * step_x, center_y + (j - off) * step_y))
    # visit center first, then outward
    pts.sort(key=lambda p: (p[0] - center_x) ** 2 + (p[1] - center_y) ** 2)
    return pts


def _safe_move(scope: Any, x: float, y: float, cfg: AgentConfig) -> None:
    # prefer the API's move_to (it waits for settle)
    if hasattr(scope, "move_to"):
        scope.move_to(x, y)
    else:
        scope.set({"stage.x": x, "stage.y": y})
        scope.wait(cfg.settle_dt, dt=cfg.settle_dt)
    scope.wait(cfg.settle_dt, dt=cfg.settle_dt)


def _ensure_screen_up(scope: Any) -> None:
    try:
        if scope.get("screen.up") < 0.5:
            scope.set("screen.up", 1)
    except Exception:
        pass


def _set_measurement_conditions(scope: Any, cfg: AgentConfig, mag: float, exposure: float) -> None:
    _ensure_screen_up(scope)
    try:
        scope.set("beam.blank", 0)
    except Exception:
        pass
    scope.set({"mag": float(mag), "exposure": float(exposure)})
    scope.wait(0.1, dt=0.05)


def survey(scope: Any, cfg: AgentConfig) -> list[dict[str, Any]]:
    """Low-mag survey over a grid; return scored candidate locations."""
    _set_measurement_conditions(scope, cfg, cfg.survey_mag, cfg.survey_exposure)
    # read current position as center
    try:
        c = scope.console()
        cx, cy = float(c.get("obs.stage_x", 0.0)), float(c.get("obs.stage_y", 0.0))
    except Exception:
        cx, cy = 0.0, 0.0

    # get FOV at survey mag
    frame0 = scope.acquire(cfg.survey_exposure)
    fov_w, fov_h = _frame_field_of_view_m(scope, frame0)
    candidates = _candidate_positions(scope, cfg, cx, cy, fov_w, fov_h)

    results = []
    for x, y in candidates:
        _safe_move(scope, x, y, cfg)
        frame = scope.acquire(cfg.survey_exposure)
        score = _score_frame(frame.data)
        # rough content estimate
        gray = _to_gray(frame.data)
        mask = _tube_mask(gray)
        frac = float((mask > 0).mean())
        results.append({
            "x": x, "y": y, "score": score, "mask_frac": frac,
            "dx_m": float(frame.dx), "t": float(frame.t),
        })
    # prioritize locations with some but not overwhelming content
    def key(r):
        frac = r["mask_frac"]
        # prefer moderate coverage (tubes present, not a clump/wall)
        frac_quality = math.exp(-((frac - 0.12) ** 2) / (2 * 0.10 ** 2))
        return r["score"] * (0.3 + frac_quality)
    results.sort(key=key, reverse=True)
    return results


def run_characterization(scope: Any, truth: Any | None = None, cfg: AgentConfig | None = None) -> dict[str, Any]:
    """
    Main entry point. Drives `scope` (temtwin Instrument-like) and returns estimates.

    Returns dict with:
      - diameters_nm: list of measured tube diameters
      - lengths_nm: list of measured tube lengths
      - measurements: per-acquisition metadata
      - history: running distribution snapshots (for convergence / W1-over-time plot)
      - elapsed_instrument_s: instrument time used
      - elapsed_wall_s: wall time used
    """
    cfg = cfg or AgentConfig()
    t_wall = time.time()
    t0 = float(getattr(scope, "t", 0.0))

    _ensure_screen_up(scope)
    # reasonable starting state
    try:
        scope.set({"beam.blank": 0, "screen.up": 1})
    except Exception:
        pass

    # 1) low-mag survey
    candidates = survey(scope, cfg)

    # 2) measure at promising sites
    measurements: list[Measurement] = []
    all_diams: list[float] = []
    all_lengths: list[float] = []
    history: list[dict[str, Any]] = []

    def record_history():
        arr = np.array(all_diams, dtype=float)
        snap = {
            "t_instrument_s": float(getattr(scope, "t", 0.0)) - t0,
            "n_diameters": int(arr.size),
            "n_measurements": len(measurements),
        }
        if arr.size:
            snap["mean_nm"] = float(arr.mean())
            snap["median_nm"] = float(np.median(arr))
            snap["std_nm"] = float(arr.std())
            snap["p10_nm"] = float(np.quantile(arr, 0.1))
            snap["p90_nm"] = float(np.quantile(arr, 0.9))
        # convergence vs previous snapshot
        if len(history) >= 1 and history[-1].get("n_diameters", 0) > 0 and arr.size > 0:
            prev = np.array([d for m in measurements[:-1] for d in m.diameters_nm], dtype=float)
            if prev.size > 0:
                snap["delta_w1_nm"] = distribution_distance_nm(prev, arr)
        history.append(snap)

    # autofocus once at first good candidate
    focused = False
    for cand in candidates:
        if len(measurements) >= cfg.max_measurements:
            break
        if (float(getattr(scope, "t", 0.0)) - t0) >= cfg.max_instrument_time_s:
            break
        # skip empty/clumped sites
        if cand["mask_frac"] < 0.005:
            continue
        if cand["mask_frac"] > 0.55:
            continue

        _safe_move(scope, cand["x"], cand["y"], cfg)
        _set_measurement_conditions(scope, cfg, cfg.measure_mag, cfg.measure_exposure)

        if not focused:
            autofocus(scope, cfg)
            focused = True

        frame = scope.acquire(cfg.measure_exposure)
        diams, lens, info = measure_frame(frame.data, frame.dx, cfg)

        # if low yield, try one small local nudge (stay within original FOV)
        if len(diams) < 3:
            fov_w, fov_h = _frame_field_of_view_m(scope, frame)
            for dx, dy in [(0.2 * fov_w, 0.0), (-0.2 * fov_w, 0.0), (0.0, 0.2 * fov_h), (0.0, -0.2 * fov_h)]:
                _safe_move(scope, cand["x"] + dx, cand["y"] + dy, cfg)
                frame = scope.acquire(cfg.measure_exposure)
                diams2, lens2, info2 = measure_frame(frame.data, frame.dx, cfg)
                if len(diams2) > len(diams):
                    diams, lens, info = diams2, lens2, info2
                if len(diams) >= 3:
                    break

        if len(diams) == 0:
            continue

        m = Measurement(
            diameters_nm=diams,
            lengths_nm=lens,
            x=cand["x"], y=cand["y"],
            mag=cfg.measure_mag,
            exposure=cfg.measure_exposure,
            t=float(frame.t),
            dx_nm=float(frame.dx) * 1e9,
            n_tubes=len(diams),
        )
        measurements.append(m)
        all_diams.extend(diams)
        all_lengths.extend(lens)
        record_history()

        # stopping rule: enough measurements and distribution stabilized
        if len(measurements) >= cfg.min_measurements:
            last = history[-1].get("delta_w1_nm", None)
            if last is not None and last < cfg.target_w1_nm and len(all_diams) >= 30:
                break

    # 3) fallback: if nothing found, do a higher-mag sweep around center
    if not all_diams:
        _set_measurement_conditions(scope, cfg, cfg.measure_mag, cfg.measure_exposure)
        try:
            c = scope.console()
            cx, cy = float(c.get("obs.stage_x", 0.0)), float(c.get("obs.stage_y", 0.0))
        except Exception:
            cx, cy = 0.0, 0.0
        frame0 = scope.acquire(cfg.measure_exposure)
        fov_w, fov_h = _frame_field_of_view_m(scope, frame0)
        for j in range(3):
            for i in range(3):
                x = cx + (i - 1) * fov_w * 0.7
                y = cy + (j - 1) * fov_h * 0.7
                _safe_move(scope, x, y, cfg)
                frame = scope.acquire(cfg.measure_exposure)
                diams, lens, info = measure_frame(frame.data, frame.dx, cfg)
                if diams:
                    measurements.append(Measurement(
                        diameters_nm=diams, lengths_nm=lens, x=x, y=y,
                        mag=cfg.measure_mag, exposure=cfg.measure_exposure,
                        t=float(frame.t), dx_nm=float(frame.dx) * 1e9, n_tubes=len(diams),
                    ))
                    all_diams.extend(diams)
                    all_lengths.extend(lens)
                    record_history()
        if not all_diams:
            record_history()

    result = {
        "diameters_nm": [float(x) for x in all_diams],
        "lengths_nm": [float(x) for x in all_lengths],
        "measurements": [m.__dict__ for m in measurements],
        "history": history,
        "n_tubes": len(all_diams),
        "elapsed_instrument_s": float(getattr(scope, "t", 0.0)) - t0,
        "elapsed_wall_s": time.time() - t_wall,
        "config": cfg.__dict__,
    }
    if all_diams:
        arr = np.asarray(all_diams)
        result["summary"] = {
            "count": int(arr.size),
            "mean_nm": float(arr.mean()),
            "median_nm": float(np.median(arr)),
            "std_nm": float(arr.std()),
            "min_nm": float(arr.min()),
            "max_nm": float(arr.max()),
        }
    else:
        result["summary"] = {"count": 0}
    return result


def score_against_truth(diameters_nm: list[float], truth: Any, x0=-1e-6, y0=-1e-6, x1=1e-6, y1=1e-6) -> dict[str, float]:
    """Compute W1 against simulator ground truth for tubes in an area."""
    tubes = truth.tubes(x0, y0, x1, y1)
    true_d = [float(t["outer"]) * 1e9 for t in tubes]  # m -> nm
    if not true_d or not diameters_nm:
        return {"w1_nm": float("inf"), "n_true": len(true_d), "n_est": len(diameters_nm)}
    return {
        "w1_nm": distribution_distance_nm(diameters_nm, true_d),
        "n_true": len(true_d),
        "n_est": len(diameters_nm),
        "true_mean_nm": float(np.mean(true_d)),
        "est_mean_nm": float(np.mean(diameters_nm)),
    }
