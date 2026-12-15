"""Core analysis used by the CNT 3.6 notebook (archive_code).

Primary evidence (deterministic, archived organiser benchmark):
  solution/results/benchmark/{organizer_scores.txt,summary.txt,trace.csv,
  tubes.csv,active.npz,fixed.npz,prior.npz}  (25 public specimens S1-S25,
  12-frame budget per imaging policy; see solution/README.md).

Live reproduction (secondary, runs on Linux without temtwin):
  SyntheticScope (synthetic_scope.py) + the top-level agent measurement code
  (agent.py) with two documented safety fixes in safe_measure_frame below.

Why the fixes are needed: agent.measure_frame falls back to a Canny+close
mask when the primary mask finds <2 tubes. On sparse synthetic frames that
fallback fills the whole frame (mask fraction 1.0) and
agent._skeletonize then never terminates (eroding an all-white frame with
OpenCV's default border stays all-white). safe_measure_frame caps skeleton
iterations and skips masks covering >45% of the frame. No other agent logic
(detection thresholds, distance-transform width, clip range) is changed.
The macOS temtwin binary in solution/.runtime cannot run on Linux
("invalid ELF header"), so the real simulator benchmark is analysed from
its archived outputs rather than re-run here.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

POLICIES = ["active", "fixed", "prior"]
COLORS = {"active": "#00616e", "fixed": "#ab4c27", "prior": "#58636b"}


# ---------------------------------------------------------------- benchmark
def load_organizer_scores(path: Path) -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = {p: {} for p in POLICIES}
    current = None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line in {"[active]", "[fixed]", "[prior]"}:
            current = line.strip("[]")
        elif line.startswith("mean"):
            continue
        elif current and line:
            parts = line.split()
            if len(parts) == 2 and parts[0].startswith("S"):
                scores[current][parts[0]] = float(parts[1])
    return scores


def benchmark_summary(scores) -> dict:
    samples = sorted(scores["active"], key=lambda s: int(s[1:]))
    out = {"samples": samples, "per_policy": {}, "per_specimen": {}}
    for p in POLICIES:
        vals = [scores[p][s] for s in samples]
        out["per_policy"][p] = {
            "mean_w1_nm": float(np.mean(vals)),
            "median_w1_nm": float(np.median(vals)),
            "min_w1_nm": float(np.min(vals)),
            "max_w1_nm": float(np.max(vals)),
            "n_specimens": len(vals),
        }
    for s in samples:
        out["per_specimen"][s] = {p: scores[p][s] for p in POLICIES}
        out["per_specimen"][s]["active_improvement_vs_prior_nm"] = (
            scores["prior"][s] - scores["active"][s])
        out["per_specimen"][s]["active_best"] = (
            scores["active"][s] <= min(scores["fixed"][s], scores["prior"][s]))
    a = out["per_policy"]["active"]["mean_w1_nm"]
    f = out["per_policy"]["fixed"]["mean_w1_nm"]
    pr = out["per_policy"]["prior"]["mean_w1_nm"]
    out["comparison"] = {
        "active_vs_fixed_pct": 100.0 * (f - a) / f,
        "active_vs_prior_pct": 100.0 * (pr - a) / pr,
        "active_n_best_of_25": int(sum(v["active_best"] for v in out["per_specimen"].values())),
    }
    return out


def load_trace(path: Path):
    rows = list(csv.DictReader(open(path)))
    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["w1_nm"]:
            data[r["policy"]][r["sample"]].append(
                (float(r["instrument_s"]), float(r["w1_nm"]), int(r["detections"])))
    return rows, data


def trace_curves(data):
    """Mean W1 vs instrument time, last value carried forward (report.py logic)."""
    samples = sorted(set.intersection(*(set(g) for g in data.values())),
                     key=lambda s: int(s[1:]))
    end = max(t[-1][0] for g in data.values() for t in g.values())
    times = np.arange(0, end + 0.1, 0.1)
    if times[-1] < end:
        times = np.r_[times, end]
    curves, meta = {}, {}
    for policy, group in data.items():
        initial, final, seconds, counts, curve = [], [], [], [], []
        for sample in samples:
            t, v, d = np.array(sorted(group[sample])).T
            initial.append(v[0]); final.append(v[-1])
            seconds.append(t[-1]); counts.append(d[-1])
            curve.append(v[np.searchsorted(t, times, side="right") - 1])
        curves[policy] = np.mean(curve, axis=0)
        meta[policy] = {
            "initial_nm": float(np.mean(initial)), "final_nm": float(np.mean(final)),
            "mean_time_s": float(np.mean(seconds)), "detections": int(sum(counts)),
            "time_avg_nm": float(np.sum(curves[policy][:-1] * np.diff(times)) / times[-1]),
        }
    return samples, times, curves, meta


def load_tubes_summary(path: Path) -> dict:
    rows = list(csv.DictReader(open(path)))
    used = [r for r in rows if r["used_in_distribution"] == "True"]
    def f(rs, k): return [float(r[k]) for r in rs]
    return {
        "n_rows": len(rows), "n_used": len(used),
        "n_samples_with_used": len({r["sample"] for r in used}),
        "diameter_nm_used": {"median": float(np.median(f(used, "calibrated_diameter_nm"))) if used else None,
                             "min": float(np.min(f(used, "calibrated_diameter_nm"))) if used else None,
                             "max": float(np.max(f(used, "calibrated_diameter_nm"))) if used else None},
        "visible_length_nm_used_median": float(np.median(f(used, "visible_length_nm"))) if used else None,
        "confidence_used_median": float(np.median(f(used, "confidence"))) if used else None,
        "rows": rows,
    }


def load_npz(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path)
    return {k: d[k] for k in d.files}


# ---------------------------------------------------------------- synthetic
def w1_nm(a, b) -> float:
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    q = (np.arange(1000) + 0.5) / 1000
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def safe_skeletonize(mask: np.ndarray, max_iter: int = 500) -> np.ndarray:
    img = (mask > 0).astype(np.uint8)
    skel = np.zeros_like(img)
    el = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(max_iter):
        er = cv2.erode(img, el)
        skel = cv2.bitwise_or(skel, cv2.subtract(img, cv2.dilate(er, el)))
        img = er
        if cv2.countNonZero(img) == 0:
            break
    return (skel > 0).astype(np.uint8) * 255


def safe_measure_frame(frame_data, dx_m, cfg):
    """agent.measure_frame without the fill-all Canny fallback (see module doc)."""
    import agent as A
    A._skeletonize = safe_skeletonize
    dx_nm = float(dx_m) * 1e9
    gray = A._to_gray(frame_data)
    mask = A._tube_mask(gray)
    frac = float((mask > 0).mean())
    if frac > 0.45:
        return [], [], {"dx_nm": dx_nm, "mask_frac": frac, "n": 0}
    diams, lens = A._estimate_tubes_from_mask(mask, dx_nm, cfg, gray=gray)
    return diams, lens, {"dx_nm": dx_nm, "mask_frac": frac, "n": len(diams)}


def run_synthetic_demo(seed: int = 7, n_px: int = 384, mag: float = 80_000.0,
                       max_attempts: int = 40, target_n: int = 60,
                       pos_seed: int = 42) -> dict:
    import agent as A
    from synthetic_scope import SyntheticScope

    rng = np.random.default_rng(seed)
    true = np.clip(np.concatenate([rng.normal(1.2, 0.15, 60),
                                   rng.normal(2.8, 0.25, 40)]), 0.5, 8.0)
    scope = SyntheticScope(true_diameters_nm=true, seed=1, n=n_px)
    scope.set({"mag": float(mag), "exposure": 0.5})
    cfg = A.AgentConfig()
    pos_rng = np.random.default_rng(pos_seed)
    est: list[float] = []
    trace: list[dict] = []
    example = None
    for attempt in range(1, max_attempts + 1):
        x, y = pos_rng.uniform(-1.5e-6, 1.5e-6, 2)
        scope.move_to(float(x), float(y))
        frame = scope.acquire(0.5)
        d, _lens, info = safe_measure_frame(frame.data, frame.dx, cfg)
        est.extend(d)
        if example is None and len(d) >= 3:
            example = {"data": frame.data.copy(), "dx_nm": float(frame.dx) * 1e9,
                       "mask": A._tube_mask(A._to_gray(frame.data)),
                       "diameters_nm": list(d), "attempt": attempt}
        trace.append({
            "attempt": attempt, "instrument_s": float(scope.t),
            "frame_n": len(d), "mask_frac": info["mask_frac"],
            "cum_n": len(est),
            "cum_mean_nm": float(np.mean(est)) if est else None,
            "w1_nm": w1_nm(est, true) if est else None,
        })
        if len(est) >= target_n:
            break
    def stats(a):
        a = np.asarray(a, float)
        return {"n": int(len(a)), "mean_nm": float(a.mean()), "median_nm": float(np.median(a)),
                "std_nm": float(a.std()), "min_nm": float(a.min()), "max_nm": float(a.max())}
    return {
        "true_diameters_nm": true, "est_diameters_nm": np.asarray(est, float),
        "trace": trace, "example": example, "scope_t_s": float(scope.t),
        "config": {"seed": seed, "n_px": n_px, "mag": mag,
                   "max_attempts": max_attempts, "target_n": target_n, "pos_seed": pos_seed},
        "true_stats": stats(true), "est_stats": stats(est) if est else None,
        "w1_nm": w1_nm(est, true) if est else float("inf"),
        "attempts_used": len(trace),
    }


# ---------------------------------------------------------------- plots
def make_plots(scores, bench, trace_data, tubes, synth, npz, outdir: Path) -> list[Path]:
    import matplotlib
    try:  # headless-safe; avoid re-switching an already-live inline backend
        if matplotlib.get_backend().lower() not in ("agg", "inline"):
            matplotlib.use("Agg")
    except Exception:
        pass
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    samples_key = lambda s: int(s[1:])  # noqa: E731

    # 01 W1 vs instrument time (recomputed from trace.csv)
    _s, times, curves, meta = trace_curves(trace_data)
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for p in POLICIES:
        ax.step(times, curves[p], where="post", label=p, lw=1.9, color=COLORS[p])
    ax.set_xlabel("Instrument time (s)"); ax.set_ylabel("Mean Wasserstein-1 (nm)")
    ax.set_title("Benchmark: mean W1 vs instrument time (25 specimens, carry-forward)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False); paths.append(outdir / "01_wasserstein_vs_time.png")
    fig.savefig(paths[-1], dpi=180); plt.close(fig)

    # 02 per-specimen grouped bars
    samples = bench["samples"]
    x = np.arange(len(samples)); w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.4), layout="constrained")
    for i, p in enumerate(POLICIES):
        ax.bar(x + (i - 1) * w, [scores[p][s] for s in samples], w,
               label=p, color=COLORS[p], alpha=0.9)
    ax.set_xticks(x); ax.set_xticklabels(samples)
    ax.set_ylabel("Final W1 (nm)"); ax.set_xlabel("Specimen")
    ax.set_title("Final W1 per specimen — organiser scores (active / fixed / prior)")
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False); paths.append(outdir / "02_per_specimen_w1.png")
    fig.savefig(paths[-1], dpi=180); plt.close(fig)

    # 03 policy summary panels (mean W1 and mean time from trace meta)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    finals = [meta[p]["final_nm"] for p in POLICIES]
    axes[0].bar(POLICIES, finals, color=[COLORS[p] for p in POLICIES])
    for i, v in enumerate(finals):
        axes[0].text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=10)
    axes[0].set_ylabel("Mean final W1 (nm)"); axes[0].set_title("Accuracy"); axes[0].grid(axis="y", alpha=0.25)
    times_m = [meta[p]["mean_time_s"] for p in POLICIES]
    axes[1].bar(POLICIES, times_m, color=[COLORS[p] for p in POLICIES])
    for i, v in enumerate(times_m):
        axes[1].text(i, v + 0.8, f"{v:.2f}s", ha="center", fontsize=10)
    axes[1].set_ylabel("Mean instrument time (s)"); axes[1].set_title("Cost"); axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Policy summary (recomputed from trace.csv; matches summary.txt)")
    paths.append(outdir / "03_policy_summary.png"); fig.savefig(paths[-1], dpi=180); plt.close(fig)

    # 04 quantile functions for specimens where active helped most
    gains = sorted(samples, key=lambda s: scores["prior"][s] - scores["active"][s],
                   reverse=True)[:3]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained", sharey=False)
    q = (np.arange(1000) + 0.5) / 1000
    for ax, s in zip(axes, gains):
        ax.plot(q, npz["active"][s], color=COLORS["active"], lw=1.8, label="active")
        ax.plot(q, npz["prior"][s], color=COLORS["prior"], lw=1.4, ls="--", label="prior")
        ax.set_title(f"{s}: W1 active {scores['active'][s]:.3f} vs prior {scores['prior'][s]:.3f} nm")
        ax.set_xlabel("Quantile"); ax.grid(alpha=0.25)
    axes[0].set_ylabel("Diameter quantile (nm)"); axes[0].legend(frameon=False)
    fig.suptitle("Estimated diameter distributions (1000 quantiles) — largest active gains")
    paths.append(outdir / "04_diameter_distributions_examples.png"); fig.savefig(paths[-1], dpi=180); plt.close(fig)

    # 05 synthetic example frame + mask
    ex = synth["example"]
    if ex is not None:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        lo, hi = np.percentile(ex["data"], [1, 99.5])
        axes[0].imshow(np.clip((ex["data"] - lo) / max(hi - lo, 1e-9), 0, 1), cmap="gray")
        axes[0].set_title(f"Synthetic frame (attempt {ex['attempt']}, dx={ex['dx_nm']:.3f} nm/px)")
        axes[1].imshow(ex["mask"] > 0, cmap="gray")
        axes[1].set_title(f"Tube mask — {len(ex['diameters_nm'])} tubes detected")
        for ax in axes: ax.set_xticks([]); ax.set_yticks([])
        paths.append(outdir / "05_synthetic_frame_and_mask.png"); fig.savefig(paths[-1], dpi=180); plt.close(fig)

    # 06 synthetic true vs estimated
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    axes[0].hist(synth["true_diameters_nm"], bins=18, alpha=0.65, label="true", color="#58636b")
    axes[0].hist(synth["est_diameters_nm"], bins=18, alpha=0.65, label="estimated", color=COLORS["active"])
    axes[0].set_xlabel("Diameter (nm)"); axes[0].set_ylabel("Count"); axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)
    for arr, lab, c in [(synth["true_diameters_nm"], "true", "#58636b"),
                        (synth["est_diameters_nm"], "estimated", COLORS["active"])]:
        srt = np.sort(arr); axes[1].plot(srt, (np.arange(len(srt)) + 0.5) / len(srt), label=lab, color=c, lw=1.8)
    axes[1].set_xlabel("Diameter (nm)"); axes[1].set_ylabel("ECDF"); axes[1].legend(frameon=False); axes[1].grid(alpha=0.25)
    fig.suptitle(f"Synthetic smoke test: true vs estimated (W1 = {synth['w1_nm']:.3f} nm, n_est = {len(synth['est_diameters_nm'])})")
    paths.append(outdir / "06_synthetic_true_vs_est.png"); fig.savefig(paths[-1], dpi=180); plt.close(fig)

    # 07 synthetic convergence
    tr = [r for r in synth["trace"] if r["w1_nm"] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    if tr:
        axes[0].plot([r["cum_n"] for r in tr], [r["w1_nm"] for r in tr], "o-", color=COLORS["active"], ms=4)
        axes[0].set_xlabel("Cumulative tubes measured"); axes[0].set_ylabel("W1 to synthetic truth (nm)")
        axes[0].grid(alpha=0.25)
        axes[1].plot([r["instrument_s"] for r in tr], [r["w1_nm"] for r in tr], "o-", color=COLORS["active"], ms=4)
        axes[1].set_xlabel("Instrument time (s)"); axes[1].set_ylabel("W1 to synthetic truth (nm)")
        axes[1].grid(alpha=0.25)
    fig.suptitle("Synthetic convergence: W1 falls as samples accumulate (noisy at small n)")
    paths.append(outdir / "07_synthetic_w1_convergence.png"); fig.savefig(paths[-1], dpi=180); plt.close(fig)

    # 08 tube detections (tubes.csv)
    rows = tubes["rows"]
    if rows:
        fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
        used = [r for r in rows if r["used_in_distribution"] == "True"]
        rest = [r for r in rows if r["used_in_distribution"] != "True"]
        for rs, lab, mk, al in [(rest, "not used", "x", 0.7), (used, "used in distribution", "o", 0.9)]:
            if rs:
                ax.scatter([float(r["visible_length_nm"]) for r in rs],
                           [float(r["calibrated_diameter_nm"]) for r in rs],
                           c=[float(r["confidence"]) for r in rs], cmap="viridis",
                           marker=mk, alpha=al, label=lab, vmin=0, vmax=1, s=36)
        ax.set_xlabel("Visible segment length (nm)"); ax.set_ylabel("Calibrated diameter (nm)")
        ax.set_title("Archived detections (tubes.csv), colour = confidence")
        ax.grid(alpha=0.25); ax.legend(frameon=False)
        fig.colorbar(ax.collections[0], ax=ax, label="confidence")
        paths.append(outdir / "08_tube_detections.png"); fig.savefig(paths[-1], dpi=180); plt.close(fig)
    return paths
