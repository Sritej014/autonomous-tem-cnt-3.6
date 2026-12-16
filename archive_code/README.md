# archive_code — code used to generate the CNT 3.6 solution

Regenerate **all** deliverables (executed notebook, HTML, report,
visualisations, result tables) from the repo root:

```sh
python3 archive_code/build_solution.py
```

Requires: `numpy scipy matplotlib opencv nbformat nbconvert ipykernel markdown`
(e.g. `pip install --break-system-packages nbformat nbconvert ipykernel markdown` where pip is externally managed).
For the PDF explanation (`build_pdf.py`, output `CNT_3_6_Explanation_and_Improvements.pdf`):
`reportlab Pillow` (`pip install --break-system-packages reportlab Pillow`).

## Contents

| File | Role |
|---|---|
| `build_solution.py` | Generator: builds `output/cnt_3_6_solution.ipynb`, executes it, exports `cnt_3_6_solution.html`, writes `EXPECTED_OUTPUT_REPORT.md/.html` from the notebook's result JSONs |
| `build_pdf.py` | Builds `output/CNT_3_6_Explanation_and_Improvements.pdf` (explain + improvement guide) from the generated JSONs/plots |
| `analysis.py` | Core analysis imported by the notebook: organiser-score/trace/tubes loading + recomputation, safe synthetic measurement, synthetic demo run, plots 01–08 (09 from `benchmark_physics.py`) |
| `benchmark_physics.py`, `fit_physics_loso.py`, `evaluate_kernels.py`, `audit_specimens.py`, `overlap_analysis.py` | Offline physics benchmark (§6b), LOSO width-bias gate, prior-kernel LOSO selection (§3.1), S3/zero-detection audits, faint×ignored-image overlap (§5) |
| `agent.py`, `synthetic_scope.py`, `run.py` | Copies of the top-level Linux-runnable agent, synthetic scope, and runner (synced with the fixed top-level `agent.py`) |
| `original_solution/` | Copies of the simulator solution (`agent.py`, `measure.py`, `prior.py`, `report.py`, `calibrate.py`, `fit_calibration.py`, `check_measure.py`, `run.sh`, `README.md`, `calibration.json`), synced with current `solution/` code (kernels, survey cap, faint-THIN, bracketing) |

## Notes / known issues found while reproducing

- `solution/.runtime/temtwin/_core.abi3.so` is a macOS binary — it fails to
  load on Linux (`invalid ELF header`), so the 25-specimen benchmark is
  analysed from its archived outputs in `solution/results/benchmark/`
  rather than re-run. Running the original agent needs the Rust `temtwin`
  build from https://github.com/cab-ucf/tem_sim on a supported platform.
- Top-level `agent.measure_frame` previously hung: its fallback (Canny +
  morphological close) could fill an entire sparse frame and `_skeletonize`
  never terminated on an all-white mask. **Fixed** in top-level `agent.py`
  (reject >45%-coverage masks + cap skeleton iterations at 500; no skimage
  dependency) — `python3 run.py --synthetic` now completes in ~7 s.
  `analysis.safe_measure_frame` (the notebook path) is unchanged.
- `solution/.venv` is a broken symlink to a macOS python path; the system
  `python3` is used instead.
