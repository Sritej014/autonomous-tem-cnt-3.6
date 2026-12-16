"""Offline physics-layer benchmark on the archived active detections.

Question: given *exactly the same* archived detections (same frames, same
acquisition policy), does replacing the reported-distribution layer
(legacy +1.613 nm ramp + confidence floor) with CTF-aware widths and
inverse-visibility (Hajek) weighting improve W1 against ground truth?

Ground truth is the analytic population quantiles from the public
specimen files (``prior.reference_quantiles`` on cab-ucf/tem_cnt_data
``eval/S1..S25.toml``) — the same target the agent's own scorer uses.
It reproduces every archived trace final W1 exactly and the organiser's
published scores to <=0.014 nm.

This is deliberately *not* a simulator rerun: acquisition is held fixed
so the comparison isolates the reporting layer (width correction +
weighting), which is where the physics changes act.  A full rerun needs
a Linux build of temtwin (see docs/PHYSICS.md validation checklist).

Usage:
    git clone --depth 1 https://github.com/cab-ucf/tem_cnt_data /tmp/tem_cnt_data
    python3 archive_code/benchmark_physics.py --cnt-data /tmp/tem_cnt_data

Writes output/results_data/physics_benchmark{,_per_specimen}.json/.csv
and output/visualisations/09_physics_benchmark.png
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "solution"))

from physics import CTFWidthInverter, VisibilityModel
from prior import reference_quantiles, update

BENCH = ROOT / "solution" / "results" / "benchmark"
OUT_DATA = ROOT / "output" / "results_data"
OUT_VIS = ROOT / "output" / "visualisations"
LEGACY = {"strength": 4.0, "offset_nm": 1.612818303934044, "confidence_floor": 0.6}
VARIANTS = ["prior_only", "legacy", "rel_ctf", "rel_ctf_relvis",
            "rel_ctf_hajek", "rel_ctf_hajek_len", "rel_ctf_hajek_stab",
            "abs_ctf", "abs_ctf_hajek"]
# Stabilized Hajek candidate (not primary): raised prob. floor + tempered IPW.
STAB_KW = {"hajek_min_p": 0.15, "hajek_tempering": 0.5}
PRIMARY = "rel_ctf_hajek"


def w1(q, truth):
    return float(np.mean(np.abs(np.sort(np.asarray(q, float))
                                - np.sort(np.asarray(truth, float)))))


def load_inputs(cnt_data: Path):
    prior_npz = np.load(BENCH / "prior.npz")
    samples = sorted(prior_npz.files, key=lambda s: int(s[1:]))
    truth = {s: reference_quantiles(cnt_data / "eval" / f"{s}.toml") for s in samples}
    trace = {(r["sample"], r["policy"], int(r["frame"])): r
             for r in csv.DictReader(open(BENCH / "trace.csv"))}
    rows = [r for r in csv.DictReader(open(BENCH / "tubes.csv")) if r["policy"] == "active"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["sample"], int(r["frame"]))].append(r)
    return prior_npz, samples, truth, trace, groups


def build_observations(sample, groups, trace, inverter):
    obs = []
    for frame in sorted(f for (s, f) in groups if s == sample):
        tubes = []
        for r in groups[(sample, frame)]:
            tr = trace.get((sample, "active", frame), {})
            df = float(tr.get("defocus_nm") or -42.0)
            app = float(r["diameter_nm"])
            phys = inverter.physical_diameter(app, df) if inverter else app
            tubes.append(SimpleNamespace(
                diameter_nm=app, physics_diameter_nm=phys,
                confidence=float(r["confidence"]),
                visible_length_nm=float(r["visible_length_nm"]),
                length_censored=(r["length_censored"] == "True"),
                pixel_nm=float(r["pixel_nm"]),
                exposure_s=float(tr.get("exposure_s") or 0) or None))
        obs.append(tubes)
    return obs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cnt-data", type=Path, required=True,
                    help="clone of cab-ucf/tem_cnt_data (eval/S*.toml)")
    args = ap.parse_args()

    prior_npz, samples, truth, trace, groups = load_inputs(args.cnt_data)
    rel = CTFWidthInverter(mode="relative", reference_defocus_nm=-42.0)
    absinv = CTFWidthInverter(mode="absolute")
    vm = VisibilityModel()

    per_specimen = {v: {} for v in VARIANTS}
    diagnostics = {}
    recon_max_diff = 0.0
    archived_active = np.load(BENCH / "active.npz")
    for s in samples:
        prior = prior_npz[s]
        obs_none = build_observations(s, groups, trace, None)
        obs_rel = build_observations(s, groups, trace, rel)
        obs_abs = build_observations(s, groups, trace, absinv)
        legacy_q = update(prior, obs_none, **LEGACY) if obs_none else prior
        recon_max_diff = max(recon_max_diff, float(np.max(np.abs(legacy_q - archived_active[s]))))
        per_specimen["prior_only"][s] = w1(prior, truth[s])
        per_specimen["legacy"][s] = w1(legacy_q, truth[s])
        per_specimen["rel_ctf"][s] = w1(update(
            prior, obs_rel, **LEGACY, use_physics_widths=True), truth[s])
        per_specimen["rel_ctf_relvis"][s] = w1(update(
            prior, obs_rel, **LEGACY, use_physics_widths=True, visibility_model=vm), truth[s])
        q_hajek, diag = update(
            prior, obs_rel, **LEGACY, use_physics_widths=True, visibility_model=vm,
            weighting="hajek", diagnostics=True)
        per_specimen[PRIMARY][s] = w1(q_hajek, truth[s])
        if diag["n_accepted"]:
            diagnostics[s] = diag
        per_specimen["rel_ctf_hajek_len"][s] = w1(update(
            prior, obs_rel, **LEGACY, use_physics_widths=True, visibility_model=vm,
            weighting="hajek", length_bias=True), truth[s])
        per_specimen["rel_ctf_hajek_stab"][s] = w1(update(
            prior, obs_rel, **LEGACY, use_physics_widths=True, visibility_model=vm,
            weighting="hajek", **STAB_KW), truth[s])
        abs_kw = {"strength": 4.0, "offset_nm": 0.0, "confidence_floor": 0.6}
        per_specimen["abs_ctf"][s] = w1(update(
            prior, obs_abs, **abs_kw, use_physics_widths=True), truth[s])
        per_specimen["abs_ctf_hajek"][s] = w1(update(
            prior, obs_abs, strength=4.0, offset_nm=0.0, confidence_floor=0.0,
            use_physics_widths=True, visibility_model=vm, weighting="hajek"), truth[s])

    summary = {}
    for v in VARIANTS:
        vals = np.array([per_specimen[v][s] for s in samples])
        summary[v] = {"mean_w1_nm": float(vals.mean()), "median_w1_nm": float(np.median(vals)),
                      "max_w1_nm": float(vals.max())}
    # Paired bootstrap (over specimens) for primary - legacy mean difference.
    rng = np.random.default_rng(0)
    d = np.array([per_specimen[PRIMARY][s] - per_specimen["legacy"][s] for s in samples])
    boots = [float(np.mean(rng.choice(d, size=len(d), replace=True))) for _ in range(10000)]
    ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    changed = [s for s in samples if abs(per_specimen[PRIMARY][s] - per_specimen["legacy"][s]) > 1e-9]
    n_improved = int(sum(per_specimen[PRIMARY][s] < per_specimen["legacy"][s] - 1e-9 for s in changed))

    result = {
        "truth_source": "prior.reference_quantiles on tem_cnt_data eval/S*.toml "
                        "(analytic population quantiles; reproduces trace final W1 exactly)",
        "scope": "same archived active detections/acquisition for every variant; "
                 "only the reported-distribution layer changes. Not a simulator rerun.",
        "primary_variant": PRIMARY,
        "legacy_reconstruction_max_quantile_diff_nm": recon_max_diff,
        "variants": summary,
        "primary_vs_legacy": {
            "mean_delta_w1_nm": float(d.mean()),
            "bootstrap95_ci_nm": ci,
            "n_changed_specimens": len(changed),
            "n_improved_of_changed": n_improved,
            "changed_specimens": changed,
        },
        "hajek_diagnostics_changed_specimens": diagnostics,
        "per_specimen_w1_nm": per_specimen,
    }
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    (OUT_DATA / "physics_benchmark.json").write_text(json.dumps(result, indent=2))
    with open(OUT_DATA / "physics_benchmark_per_specimen.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["specimen"] + VARIANTS + [f"{PRIMARY}_minus_legacy"])
        for s in samples:
            w.writerow([s] + [round(per_specimen[v][s], 6) for v in VARIANTS]
                       + [round(per_specimen[PRIMARY][s] - per_specimen["legacy"][s], 6)])

    # ---- plot -------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT_VIS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    names = ["prior_only", "legacy", PRIMARY, "abs_ctf_hajek"]
    labels = ["prior", "legacy", "physics\n(relative CTF + Hajek)", "absolute CTF\n+ Hajek"]
    cols = ["#58636b", "#ab4c27", "#00616e", "#7fb3b0"]
    axes[0].bar(labels, [summary[v]["mean_w1_nm"] for v in names], color=cols)
    for i, v in enumerate(names):
        axes[0].text(i, summary[v]["mean_w1_nm"] + 0.03, f"{summary[v]['mean_w1_nm']:.3f}", ha="center")
    axes[0].set_ylabel("Mean W1 (nm)"); axes[0].set_title("Mean W1 — same detections, new reporting layer")
    axes[0].grid(axis="y", alpha=0.25)
    order = sorted(changed, key=lambda s: per_specimen["legacy"][s], reverse=True)
    y = np.arange(len(order))
    for yi, s in zip(y, order):
        axes[1].plot([per_specimen["legacy"][s], per_specimen[PRIMARY][s]], [yi, yi],
                     color="#9db8bc", lw=1.2, zorder=1)
    axes[1].scatter([per_specimen["legacy"][s] for s in order], y,
                    color="#ab4c27", label="legacy", zorder=3)
    axes[1].scatter([per_specimen[PRIMARY][s] for s in order], y,
                    color="#00616e", label="physics (primary)", zorder=3)
    axes[1].set_yticks(y); axes[1].set_yticklabels(order)
    axes[1].set_xlabel("W1 (nm)"); axes[1].set_title("Changed specimens only (12 of 25)")
    axes[1].grid(alpha=0.25); axes[1].legend(frameon=False)
    fig.suptitle("Physics-layer offline benchmark (archived detections, analytic truth)")
    fig.savefig(OUT_VIS / "09_physics_benchmark.png", dpi=180)
    plt.close(fig)

    print(f"legacy reconstruction max diff: {recon_max_diff:.2e} nm")
    for v in VARIANTS:
        print(f"{v:18s} mean {summary[v]['mean_w1_nm']:.4f}  median {summary[v]['median_w1_nm']:.4f}")
    print(f"primary-legacy mean delta {d.mean():+.4f} nm  95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]  "
          f"improved {n_improved}/{len(changed)} changed")
    print("wrote", OUT_DATA / "physics_benchmark.json", "and", OUT_VIS / "09_physics_benchmark.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
