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
| `analysis.py` | Core analysis imported by the notebook: organiser-score/trace/tubes loading + recomputation, safe synthetic measurement, synthetic demo run, all 8 plots |
| `agent.py`, `synthetic_scope.py`, `run.py` | Unmodified copies of the top-level Linux-runnable agent, synthetic scope, and runner |
| `original_solution/` | Unmodified copies of the archived simulator solution (`agent.py`, `measure.py`, `prior.py`, `report.py`, `calibrate.py`, `fit_calibration.py`, `check_measure.py`, `run.sh`, `README.md`, `calibration.json`) |

## Notes / known issues found while reproducing

- `solution/.runtime/temtwin/_core.abi3.so` is a macOS binary — it fails to
  load on Linux (`invalid ELF header`), so the 25-specimen benchmark is
  analysed from its archived outputs in `solution/results/benchmark/`
  rather than re-run. Running the original agent needs the Rust `temtwin`
  build from https://github.com/cab-ucf/tem_sim on a supported platform.
- Top-level `agent.measure_frame` has a fallback (Canny + morphological
  close) that can fill an entire sparse frame; `_skeletonize` then never
  terminates (eroding an all-white frame stays all-white) — `python3 run.py
  --synthetic` hangs. `analysis.safe_measure_frame` caps skeleton
  iterations and rejects masks covering >45% of the frame; detection
  logic itself is unchanged. Originals here are kept unmodified for audit.
- `solution/.venv` is a broken symlink to a macOS python path; the system
  `python3` is used instead.
