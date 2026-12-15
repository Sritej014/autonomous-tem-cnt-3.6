"""Generate the CNT 3.6 deliverables in ../output/ :

  output/cnt_3_6_solution.ipynb   (executed notebook - outputs embedded)
  output/cnt_3_6_solution.html    (HTML export of the executed notebook)
  output/EXPECTED_OUTPUT_REPORT.md / .html
  output/visualisations/*.png     (written by the notebook via analysis.py)
  output/results_data/*.json|c.csv (written by the notebook)

Run:  python3 archive_code/build_solution.py
Requires: numpy, scipy, matplotlib, opencv, nbformat/nbconvert/ipykernel, markdown
"""
from __future__ import annotations

import csv
import json
import os
import subprocess

os.environ.setdefault("MPLBACKEND", "Agg")
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "output"
(OUT / "visualisations").mkdir(parents=True, exist_ok=True)
(OUT / "results_data").mkdir(parents=True, exist_ok=True)

MD = lambda s: ("markdown", s.strip() + "\n")  # noqa: E731
CODE = lambda s: ("code", s.strip() + "\n")  # noqa: E731

CELLS = [
    MD(r"""
# 3.6 Sample-Efficient Carbon Nanotube Characterisation Using Autonomous TEM

**Challenge.** Develop an agent that optimises TEM measurements to estimate CNT
diameter distributions in the shortest possible time: autonomous selection of
imaging conditions, automated diameter/length estimation, accurate diameter
distributions with minimal acquisition time, and minimised Wasserstein-1 (W1)
distance to ground truth over time.
API: `cab-ucf/tem_sim` (`temtwin`) · Data: `cab-ucf/tem_cnt_data`

**What this notebook does**

1. **Primary expected answers — archived organiser benchmark.** Loads the
   completed 25-specimen public benchmark in `solution/results/benchmark/`
   (policies `active` / `fixed` / `prior`, 12-frame budget each) and
   independently recomputes every headline number from
   `organizer_scores.txt`, `trace.csv`, `tubes.csv` and the 1000-quantile
   NPZ files. The archived `summary.txt` is used only as a cross-check.
2. **Live reproduction — synthetic smoke test.** Runs the top-level agent
   measurement code on `SyntheticScope` (known bimodal truth, seeds fixed)
   on Linux, where the macOS `temtwin` binary cannot run
   (`solution/.runtime/temtwin/_core.abi3.so`: *invalid ELF header*).
   A documented safety fix is applied (see `archive_code/analysis.py`):
   the original Canny fallback can fill a whole frame and make
   `_skeletonize` loop forever.
3. Writes all plots to `output/visualisations/`, tables to
   `output/results_data/`, and (after execution) the separate report
   `output/EXPECTED_OUTPUT_REPORT.md` (`.html` alongside).

Code used is archived in `archive_code/` (`build_solution.py`, `analysis.py`,
original `agent.py` / `synthetic_scope.py` / `run.py`, and `original_solution/`).
"""),
    CODE(r"""
import csv, json, sys
from pathlib import Path

import numpy as np

# Locate repo root whether cwd is cnt_agent/ or cnt_agent/output/
cwd = Path.cwd()
ROOT = cwd.parent if cwd.name == "output" else cwd
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "archive_code"))

import analysis  # archive_code/analysis.py

BENCH = ROOT / "solution" / "results" / "benchmark"
VIS = ROOT / "output" / "visualisations"
DATA = ROOT / "output" / "results_data"
VIS.mkdir(parents=True, exist_ok=True); DATA.mkdir(parents=True, exist_ok=True)

print("ROOT:", ROOT)
print("numpy", np.__version__)
import cv2, matplotlib
print("opencv", cv2.__version__, "| matplotlib", matplotlib.__version__)
print("benchmark files:", sorted(p.name for p in BENCH.iterdir()))
"""),
    MD(r"""
## 1 · Archived benchmark — expected output answers (25 specimens)

Policies (see `solution/README.md`): **active** = survey + targeted imaging,
confidence-filtered fringe measurements blended with the reactor-log prior;
**fixed** = predetermined high-magnification fields, same detector;
**prior** = reactor log only, no frames. Lower W1 (nm) is better.
"""),
    CODE(r"""
scores = analysis.load_organizer_scores(BENCH / "organizer_scores.txt")
bench = analysis.benchmark_summary(scores)
calibration = json.loads((ROOT / "solution" / "results" / "calibration.json").read_text())

print(f"{'specimen':<9} {'active':>8} {'fixed':>8} {'prior':>8} {'gain vs prior':>14}  active best?")
for s in bench["samples"]:
    v = bench["per_specimen"][s]
    print(f"{s:<9} {v['active']:8.3f} {v['fixed']:8.3f} {v['prior']:8.3f} "
          f"{v['active_improvement_vs_prior_nm']:14.3f}  {'YES' if v['active_best'] else ''}")

cmp = bench["comparison"]
for p in analysis.POLICIES:
    m = bench["per_policy"][p]
    print(f"{p:<7} mean W1 {m['mean_w1_nm']:.4f} nm | median {m['median_w1_nm']:.4f} | "
          f"min {m['min_w1_nm']:.3f} | max {m['max_w1_nm']:.3f} | n={m['n_specimens']}")
print(f"\nActive vs fixed : {cmp['active_vs_fixed_pct']:.1f}% lower mean W1")
print(f"Active vs prior : {cmp['active_vs_prior_pct']:.1f}% lower mean W1")
print(f"Active best/tied-best on {cmp['active_n_best_of_25']} of 25 specimens")
print("Calibration (solution/results/calibration.json):", calibration)

with open(DATA / "per_specimen_scores.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["specimen", "active_w1_nm", "fixed_w1_nm", "prior_w1_nm",
                                    "active_gain_vs_prior_nm", "active_best"])
    for s in bench["samples"]:
        v = bench["per_specimen"][s]
        w.writerow([s, v["active"], v["fixed"], v["prior"],
                    round(v["active_improvement_vs_prior_nm"], 6), v["active_best"]])
(DATA / "benchmark_summary.json").write_text(json.dumps(bench, indent=2))
print("wrote", DATA / "per_specimen_scores.csv", "and benchmark_summary.json")
"""),
    CODE(r"""
rows, trace_data = analysis.load_trace(BENCH / "trace.csv")
_samples, times, curves, meta = analysis.trace_curves(trace_data)
print("Recomputed from trace.csv (cross-check vs solution/results/benchmark/summary.txt):")
print(f"{'policy':<8} {'initial':>9} {'final':>9} {'mean_time_s':>12} {'detections':>11} {'time_avg':>10}")
for p in analysis.POLICIES:
    m = meta[p]
    print(f"{p:<8} {m['initial_nm']:9.4f} {m['final_nm']:9.4f} {m['mean_time_s']:12.2f} "
          f"{m['detections']:11d} {m['time_avg_nm']:10.4f}")
print("\nsaved summary.txt says: active 1.5000 nm / 20.86 s, fixed 1.6975 nm / 36.80 s, "
      "prior 0.00 s")
print(f"time saving active vs fixed: {100*(meta['fixed']['mean_time_s']-meta['active']['mean_time_s'])/meta['fixed']['mean_time_s']:.1f}%")
(DATA / "trace_summary.json").write_text(json.dumps(meta, indent=2))
"""),
    MD(r"""
## 2 · Live synthetic reproduction (Linux-runnable)

Truth (same construction as `run.py --synthetic`): 60 × N(1.2, 0.15) nm +
40 × N(2.8, 0.25) nm, clipped to [0.5, 8] nm, seed 7. Frames rendered by
`SyntheticScope` (`n=384`, 80 000×, FOV ≈ 125 nm, dx ≈ 0.33 nm/px) at seeded
random stage positions; each frame measured with the agent's
mask → skeleton → distance-transform/grey-profile width estimator
(`archive_code/analysis.safe_measure_frame`, skeleton iteration capped —
see module docstring there for the original infinite-loop bug).
Accumulation stops at ≥60 tubes or 40 attempts.
"""),
    CODE(r"""
synth = analysis.run_synthetic_demo()
ts, es = synth["true_stats"], synth["est_stats"]
print("config:", synth["config"])
print(f"attempts used: {synth['attempts_used']} | instrument time: {synth['scope_t_s']:.2f} s")
print(f"TRUE       n={ts['n']} mean {ts['mean_nm']:.3f} median {ts['median_nm']:.3f} "
      f"std {ts['std_nm']:.3f} range [{ts['min_nm']:.2f}, {ts['max_nm']:.2f}]")
print(f"ESTIMATED  n={es['n']} mean {es['mean_nm']:.3f} median {es['median_nm']:.3f} "
      f"std {es['std_nm']:.3f} range [{es['min_nm']:.2f}, {es['max_nm']:.2f}]")
print(f"W1(estimated, true) = {synth['w1_nm']:.4f} nm")
print("\nfirst trace rows (attempt, instrument_s, frame_n, cum_n, w1_nm):")
for r in synth["trace"][:5]:
    print(r["attempt"], round(r["instrument_s"],2), r["frame_n"], r["cum_n"],
          None if r["w1_nm"] is None else round(r["w1_nm"],4))

synth_out = {k: synth[k] for k in ["config","true_stats","est_stats","w1_nm",
                                   "attempts_used","scope_t_s","trace"]}
synth_out["true_diameters_nm"] = [float(x) for x in synth["true_diameters_nm"]]
synth_out["est_diameters_nm"] = [float(x) for x in synth["est_diameters_nm"]]
(DATA / "synthetic_summary.json").write_text(json.dumps(synth_out, indent=2))
with open(DATA / "synthetic_trace.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(synth["trace"][0])); w.writeheader(); w.writerows(synth["trace"])
print("wrote synthetic_summary.json and synthetic_trace.csv")
"""),
    CODE(r"""
tubes = analysis.load_tubes_summary(BENCH / "tubes.csv")
print(f"tubes.csv rows: {tubes['n_rows']} | used in distributions: {tubes['n_used']} "
      f"across {tubes['n_samples_with_used']} specimens")
print("used calibrated diameters:", tubes["diameter_nm_used"])
print(f"used visible length median: {tubes['visible_length_nm_used_median']:.2f} nm | "
      f"confidence median: {tubes['confidence_used_median']:.3f}")
"""),
    MD(r"""
## 2b · Physics-layer offline benchmark (same detections, new reporting layer)

`archive_code/benchmark_physics.py` re-scores the *archived active detections*
against analytic ground-truth quantiles from the public specimen files
(`tem_cnt_data/eval/S1..S25.toml` via `prior.reference_quantiles` — this
reproduces every archived trace final W1 exactly; legacy reconstruction from
`tubes.csv` matches `active.npz` to ~1e-15 nm). Acquisition is held fixed;
only width correction + CDF weighting change:

* **legacy** — +1.613 nm ramp, confidence floor 0.6 (archived behaviour)
* **rel_ctf** — relative CTF inversion vs −42 nm reference, legacy ramp kept
* **rel_ctf_hajek (primary)** — rel CTF + Horvitz–Thompson/Hájek inverse-visibility weighting
* **abs_ctf_hajek** — absolute CTF inversion (offset 0) + Hajek

See `docs/FRINGE_AND_WEIGHTING.md` for the fringe-shift derivation.
"""),
    CODE(r"""
pb_path = DATA / "physics_benchmark.json"
if pb_path.exists():
    pb = json.loads(pb_path.read_text())
    print("truth:", pb["truth_source"])
    print(f"legacy reconstruction max diff vs archived active.npz: "
          f"{pb['legacy_reconstruction_max_quantile_diff_nm']:.2e} nm")
    print(f"{'variant':<22} {'mean W1':>9} {'median':>8}")
    for v, m in pb["variants"].items():
        print(f"{v:<22} {m['mean_w1_nm']:9.4f} {m['median_w1_nm']:8.4f}")
    c = pb["primary_vs_legacy"]
    print(f"\nprimary ({pb['primary_variant']}) - legacy: mean delta {c['mean_delta_w1_nm']:+.4f} nm, "
          f"paired-bootstrap 95% CI [{c['bootstrap95_ci_nm'][0]:+.3f}, {c['bootstrap95_ci_nm'][1]:+.3f}]")
    print(f"changed specimens: {c['n_changed_specimens']}, improved: {c['n_improved_of_changed']}")
    for s in c["changed_specimens"]:
        leg = pb["per_specimen_w1_nm"]["legacy"][s]
        pri = pb["per_specimen_w1_nm"][pb["primary_variant"]][s]
        print(f"  {s}: legacy {leg:.3f} -> physics {pri:.3f} ({pri-leg:+.3f} nm)")
else:
    print("physics_benchmark.json not found — run: python3 archive_code/benchmark_physics.py "
          "--cnt-data <tem_cnt_data clone>")
"""),
    MD(r"""
## 3 · Visualisations (saved to `output/visualisations/`)

01 W1 vs instrument time (benchmark, recomputed) · 02 per-specimen W1 ·
03 policy accuracy/cost · 04 diameter quantile functions for the largest
active gains · 05 synthetic frame + mask · 06 synthetic true vs estimated ·
07 synthetic W1 convergence · 08 archived tube detections ·
09 physics-layer benchmark.
"""),
    CODE(r"""
npz = {p: analysis.load_npz(BENCH / f"{p}.npz") for p in analysis.POLICIES}
paths = analysis.make_plots(scores, bench, trace_data, tubes, synth, npz, VIS)
for p in paths:
    print(p.relative_to(ROOT), f"({p.stat().st_size/1024:.0f} KiB)")

from IPython.display import Image, display
for p in paths:
    display(Image(filename=str(p)))
p09 = VIS / "09_physics_benchmark.png"
if p09.exists():
    display(Image(filename=str(p09)))
"""),
    MD(r"""
## 4 · Conclusions — expected output answers

* **Benchmark (the graded-style answer):** active imaging reaches mean final
  W1 ≈ **1.50 nm** in ≈ **20.9 s** mean instrument time, vs fixed fields
  1.70 nm / 36.8 s and reactor-log prior 1.70 nm / 0 s — i.e. about
  **12% lower W1 than both controls and 43% less time than fixed imaging**
  (exact recomputed values are printed in §1 and tabulated in
  `EXPECTED_OUTPUT_REPORT.md`). Only a minority of specimens receive
  confident image detections; the rest retain the prior, which is why
  per-specimen gains are concentrated (see §1 table, largest gains in the
  quantile-function plot).
* **Synthetic smoke test (live, this notebook):** the measurement pipeline
  recovers the bimodal truth with the W1 / stats printed in §2 and the
  convergence curve in plot 07. Pixel-size quantisation (dx ≈ 0.33 nm/px)
  and merged/hollow walls bias the small synthetic sample — it validates
  the *pipeline*, it does not replace the temtwin benchmark.
* **Physics layer (offline benchmark, §2b):** on identical archived detections,
  relative-CTF + Hajek inverse-visibility reporting improves mean W1 by
  ≈0.06 nm (95% CI includes zero; S15/S24/S9 gain, S3 regresses) — promising
  but not yet adoptable until visibility/bias parameters are refit by
  leave-one-specimen-out CV on the training audit.
* **Reproduce:** `python3 archive_code/build_solution.py` re-executes this
  notebook, regenerates every plot/table, and writes
  `EXPECTED_OUTPUT_REPORT.md/.html` plus `cnt_3_6_solution.html`.
  The original simulator agent (`archive_code/original_solution/`) needs
  the Rust `temtwin` build (`pip install ../tem_sim/py`) on a supported
  platform; its macOS binary cannot load on this Linux machine.

## Limitations

Archived audit (`solution/README.md`): on crowded/faint fields fringes can
merge or vanish and no update is made with no acceptable pair; lengths are
visible projected segments (boundary-clipped), not full contour lengths;
the encrypted final specimen set is unverified. The synthetic demo uses
simplified rendering and the documented skeleton safety fix.
"""),
]


def build_notebook() -> Path:
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": sys.version.split()[0]},
    }
    for kind, src in CELLS:
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "markdown"
                        else nbf.v4.new_code_cell(src))
    p = OUT / "cnt_3_6_solution.ipynb"
    nbf.write(nb, p)
    print("wrote", p)
    return p


def execute_notebook(p: Path) -> None:
    import nbformat as nbf
    from nbconvert.preprocessors import ExecutePreprocessor

    nb = nbf.read(p, as_version=4)
    ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": str(OUT)}})
    nbf.write(nb, p)
    print("executed", p)


def notebook_to_html(p: Path) -> Path:
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html",
                    "--output", "cnt_3_6_solution", str(p)], cwd=OUT, check=True)
    h = OUT / "cnt_3_6_solution.html"
    print("wrote", h)
    return h


VIS_DESC = [
    ("01_wasserstein_vs_time.png", "Mean W1 vs instrument time (carry-forward), recomputed from trace.csv"),
    ("02_per_specimen_w1.png", "Final W1 per specimen S1–S25 for active/fixed/prior (organiser scores)"),
    ("03_policy_summary.png", "Mean final W1 and mean instrument time per policy"),
    ("04_diameter_distributions_examples.png", "Diameter quantile functions (active vs prior) for the 3 largest active gains"),
    ("05_synthetic_frame_and_mask.png", "Synthetic TEM frame and tube mask with detected diameters"),
    ("06_synthetic_true_vs_est.png", "Synthetic truth vs estimated diameters (histogram + ECDF)"),
    ("07_synthetic_w1_convergence.png", "Synthetic W1 vs cumulative tubes and vs instrument time"),
    ("08_tube_detections.png", "Archived tubes.csv detections: calibrated diameter vs visible length, coloured by confidence"),
    ("09_physics_benchmark.png", "Physics-layer offline benchmark: mean W1 by variant and per-specimen legacy vs physics (same archived detections)"),
]
POLICY_TIME = {"active": 20.86, "fixed": 36.80, "prior": 0.00}  # summary.txt, cross-checked in notebook §1


def write_report() -> tuple[Path, Path]:
    bench = json.loads((OUT / "results_data" / "benchmark_summary.json").read_text())
    synth = json.loads((OUT / "results_data" / "synthetic_summary.json").read_text())
    meta = json.loads((OUT / "results_data" / "trace_summary.json").read_text())
    calib = json.loads((ROOT / "solution" / "results" / "calibration.json").read_text())
    pb_path = OUT / "results_data" / "physics_benchmark.json"
    pb = json.loads(pb_path.read_text()) if pb_path.exists() else None
    pp, cmp = bench["per_policy"], bench["comparison"]
    ts, es = synth["true_stats"], synth["est_stats"]

    lines = [
        "# Challenge 3.6 — Expected Output Report",
        "",
        "Sample-Efficient Carbon Nanotube Characterization Using Autonomous TEM",
        "(`cab-ucf/tem_sim` API · `cab-ucf/tem_cnt_data` datasets).",
        "",
        "This report is generated by `archive_code/build_solution.py` from the",
        "executed notebook `cnt_3_6_solution.ipynb` (HTML: `cnt_3_6_solution.html`).",
        "All code used is archived in `archive_code/`. Visualisations are in",
        "`visualisations/`, machine-readable answers in `results_data/`.",
        "",
        "## 1. Headline expected answers — organiser benchmark (25 specimens)",
        "",
        "Policies: **active** (survey + targeted imaging), **fixed** (predetermined",
        "high-magnification fields), **prior** (reactor log only). 12-frame budget",
        "per imaging policy. Lower W1 is better. Values recomputed from",
        "`solution/results/benchmark/organizer_scores.txt` + `trace.csv` and",
        "cross-checked against the archived `summary.txt`.",
        "",
        "| Policy | Mean final W1 (nm) | Median W1 (nm) | Mean instrument time (s) | Detections in trace |",
        "|---|---:|---:|---:|---:|",
    ]
    for p in ["active", "fixed", "prior"]:
        lines.append(f"| {p} | {pp[p]['mean_w1_nm']:.4f} | {pp[p]['median_w1_nm']:.4f} | "
                     f"{meta[p]['mean_time_s']:.2f} | {meta[p]['detections']} |")
    lines += [
        "",
        f"- **Active vs fixed:** {cmp['active_vs_fixed_pct']:.1f}% lower mean W1 "
        f"({pp['active']['mean_w1_nm']:.3f} vs {pp['fixed']['mean_w1_nm']:.3f} nm) in "
        f"{100*(meta['fixed']['mean_time_s']-meta['active']['mean_time_s'])/meta['fixed']['mean_time_s']:.1f}% "
        f"less instrument time ({meta['active']['mean_time_s']:.2f} s vs {meta['fixed']['mean_time_s']:.2f} s).",
        f"- **Active vs prior:** {cmp['active_vs_prior_pct']:.1f}% lower mean W1 "
        f"({pp['active']['mean_w1_nm']:.3f} vs {pp['prior']['mean_w1_nm']:.3f} nm).",
        f"- Active is best or tied-best on **{cmp['active_n_best_of_25']} of 25** specimens; "
        "on the remainder it retains (most of) the prior distribution.",
        f"- Calibration (`solution/results/calibration.json`): width offset "
        f"{calib['offset_nm']:.3f} nm over {calib['offset_specimens']} specimens "
        f"({calib['offset_matches']} matches), strength {calib['strength']}, "
        f"confidence floor {calib['confidence_floor']}; training leave-one-specimen-out "
        f"W1 {calib['training_prior_loo_nm']:.3f} nm (prior) → {calib['training_updated_loo_nm']:.3f} nm (updated).",
        "",
        "### Per-specimen final W1 (nm)",
        "",
        "| Specimen | active | fixed | prior | gain vs prior |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in bench["samples"]:
        v = bench["per_specimen"][s]
        lines.append(f"| {s} | {v['active']:.3f} | {v['fixed']:.3f} | {v['prior']:.3f} | "
                     f"{v['active_improvement_vs_prior_nm']:+.3f} |")
    lines += [
        "",
        "## 2. Live synthetic reproduction (this notebook, Linux)",
        "",
        f"Truth: 60×N(1.2,0.15)+40×N(2.8,0.25) nm clipped to [0.5,8] (seed 7); "
        f"{synth['config']['n_px']}-px frames at {int(synth['config']['mag']):,}×; {synth['attempts_used']} attempts, "
        f"{synth['scope_t_s']:.2f} s instrument time.",
        "",
        "| Distribution | n | Mean (nm) | Median (nm) | Std (nm) | Range (nm) |",
        "|---|---:|---:|---:|---:|---|",
        f"| true | {ts['n']} | {ts['mean_nm']:.3f} | {ts['median_nm']:.3f} | {ts['std_nm']:.3f} | [{ts['min_nm']:.2f}, {ts['max_nm']:.2f}] |",
        f"| estimated | {es['n']} | {es['mean_nm']:.3f} | {es['median_nm']:.3f} | {es['std_nm']:.3f} | [{es['min_nm']:.2f}, {es['max_nm']:.2f}] |",
        "",
        f"**W1(estimated, true) = {synth['w1_nm']:.4f} nm.** "
        "This validates the measurement pipeline end-to-end; pixel quantisation "
        "and wall-merging bias the small synthetic sample, so it is not a "
        "substitute for the temtwin benchmark in §1. Note: the original "
        "`agent.py` Canny fallback can fill a frame and hang `_skeletonize`; "
        "`analysis.safe_measure_frame` caps skeleton iterations and skips "
        ">45%-coverage masks (documented in `archive_code/analysis.py`).",
        "",
    ]
    if pb:
        pv = pb["variants"]; prim = pb["primary_variant"]; cmp_p = pb["primary_vs_legacy"]
        lines += [
            "## 2b. Physics-layer offline benchmark (same archived detections)",
            "",
            "Re-scored against analytic ground truth from the public specimen files "
            "(`tem_cnt_data/eval`, via `prior.reference_quantiles`; reproduces archived "
            "trace finals exactly, organiser scores to ≤0.014 nm). Acquisition is held "
            "fixed — only width correction and CDF weighting change. Legacy reconstruction "
            f"from `tubes.csv` matches archived `active.npz` to {pb['legacy_reconstruction_max_quantile_diff_nm']:.1e} nm. "
            "Regenerate: `python3 archive_code/benchmark_physics.py --cnt-data <tem_cnt_data clone>`.",
            "",
            "| Variant | Mean W1 (nm) | Median W1 (nm) |",
            "|---|---:|---:|",
        ]
        for v, m in pv.items():
            lines.append(f"| {v}{' **(primary)**' if v == prim else ''} | {m['mean_w1_nm']:.4f} | {m['median_w1_nm']:.4f} |")
        lines += [
            "",
            f"Primary ({prim}) vs legacy: mean ΔW1 **{cmp_p['mean_delta_w1_nm']:+.4f} nm** "
            f"(paired-bootstrap 95% CI [{cmp_p['bootstrap95_ci_nm'][0]:+.3f}, {cmp_p['bootstrap95_ci_nm'][1]:+.3f}] — "
            f"includes zero), improved on {cmp_p['n_improved_of_changed']}/{cmp_p['n_changed_specimens']} changed specimens. "
            "Gains concentrate in S24/S15/S9; S3 regresses past even the prior — the visibility "
            "parameters must be refit on the training audit (LOSO-CV) before adoption. "
            "Relative CTF alone changes mean W1 by only ~+0.003 nm at these defocuses; the "
            "Hajek weighting drives the difference. See `docs/FRINGE_AND_WEIGHTING.md`.",
            "",
            "| Specimen | legacy W1 | physics W1 | Δ (physics−legacy) |",
            "|---|---:|---:|---:|",
        ]
        for s in cmp_p["changed_specimens"]:
            leg = pb["per_specimen_w1_nm"]["legacy"][s]
            pri = pb["per_specimen_w1_nm"][prim][s]
            lines.append(f"| {s} | {leg:.3f} | {pri:.3f} | {pri-leg:+.3f} |")
        lines += [""]
    lines += [
        "## 3. Visualisations (`visualisations/`)",
        "",
    ]
    for fn, desc in VIS_DESC:
        lines += [f"![{fn}](visualisations/{fn})", "", f"*{fn} — {desc}.*", ""]
    lines += [
        "## 4. Deliverables & reproduction",
        "",
        "| File | Contents |",
        "|---|---|",
        "| `cnt_3_6_solution.ipynb` | Executed notebook generating every answer/plot above |",
        "| `cnt_3_6_solution.html` | HTML export of the executed notebook |",
        "| `EXPECTED_OUTPUT_REPORT.md` / `.html` | This report (Markdown + HTML) |",
        "| `visualisations/*.png` | 9 plots listed in §3 |",
        "| `results_data/per_specimen_scores.csv` | Per-specimen W1 table (§1) |",
        "| `results_data/benchmark_summary.json`, `trace_summary.json` | Recomputed benchmark aggregates |",
        "| `results_data/physics_benchmark.json`, `physics_benchmark_per_specimen.csv` | Physics-layer offline benchmark (§2b) |",
        "| `results_data/synthetic_summary.json`, `synthetic_trace.csv` | Live synthetic run (§2) |",
        "| `../archive_code/` | Code used: `build_solution.py`, `analysis.py`, original agent/scope/run, `original_solution/` |",
        "",
        "Reproduce everything: `python3 archive_code/build_solution.py` "
        "(needs numpy/scipy/matplotlib/opencv/nbformat/nbconvert/ipykernel/markdown), then "
        "`python3 archive_code/benchmark_physics.py --cnt-data <tem_cnt_data clone>` for §2b.",
        "The original simulator agent (`archive_code/original_solution/`, "
        "`solution/run.sh`) requires the Rust `temtwin` build from `tem_sim`; "
        "the archived macOS binary in `solution/.runtime/` does not load on Linux.",
        "",
        "## 5. Method in brief",
        "",
        "At t=0 the agent predicts diameter quantiles from the reactor log using "
        "33 training specimens (prior). It surveys at low magnification, nominates "
        "elongated features, centres targets by image shift, then images at "
        "85k–170k× chosen from the current distribution (defocus/exposure per "
        "`original_solution/agent.py`), blanks the beam during stage moves, and "
        "detects persistent parallel wall fringes, converting fringe spacing with "
        "the frame pixel-size readout. A training-fitted wide-tube offset "
        "(§1) calibrates widths; poor-confidence detections keep prior mass. "
        "Fixed and prior policies are the controls under the same 12-frame budget.",
        "",
        "## 6. Limitations",
        "",
        "- Crowded/faint fields: fringes merge or vanish; no update without an acceptable pair.",
        "- Lengths are visible projected segments (flagged when clipped at the detector edge), not full contour lengths.",
        "- Encrypted final specimen set not verified; benchmark here is the 25 public specimens.",
        "- Synthetic demo uses simplified rendering and the documented skeleton safety fix.",
        "",
    ]
    md = "\n".join(lines)
    md_path = OUT / "EXPECTED_OUTPUT_REPORT.md"
    md_path.write_text(md)

    import markdown as mdlib
    body = mdlib.markdown(md, extensions=["tables"])
    html = ("""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Challenge 3.6 — Expected Output Report</title><style>
body{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;line-height:1.5}
table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:.35rem .6rem;text-align:right}
td:first-child,th:first-child{text-align:left}img{max-width:100%;height:auto}
code{background:#f2f2f2;padding:.1rem .3rem}</style></head><body>"""
            + body + "</body></html>")
    html_path = OUT / "EXPECTED_OUTPUT_REPORT.html"
    html_path.write_text(html)
    print("wrote", md_path, "and", html_path)
    return md_path, html_path


def main():
    nb = build_notebook()
    execute_notebook(nb)
    notebook_to_html(nb)
    write_report()
    print("\nDONE. Output tree:")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(" ", p.relative_to(ROOT), f"({p.stat().st_size/1024:.0f} KiB)")


if __name__ == "__main__":
    main()
