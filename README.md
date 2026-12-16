# Autonomous TEM Carbon Nanotube Characterisation — Challenge 3.6

Sample-efficient estimation of carbon nanotube (CNT) diameter distributions using an autonomous transmission-electron-microscopy (TEM) agent.

The agent starts from a reactor-log prior, surveys the specimen, targets promising tubes, measures paired-wall fringes at high magnification, calibrates the diameter measurements, and updates the diameter distribution while minimising Wasserstein-1 (W1) distance per unit instrument time.

## Headline benchmark result

25 public specimens, 12-frame budget per policy. Lower W1 is better.

| Policy | Mean final W1 (nm) | Mean instrument time |
|---|---:|---:|
| **Active survey + targeted imaging** | **1.499** | **20.86 s** |
| Fixed high-magnification fields | 1.697 | 36.80 s |
| Reactor log only (prior) | 1.701 | 0 s |

Active imaging gives approximately **11.7% lower W1 than fixed imaging** and **11.9% lower W1 than the prior**, while using **43.3% less instrument time than fixed imaging**. Only 12 of the 25 specimens received confidence-filtered image updates; the remainder retained the prior distribution.

Live synthetic reproduction: **W1 = 0.445 nm** against known synthetic ground truth.

**Prior kernel upgrade (2026-12-16):** seven kernels LOSO-evaluated on the 33 training specimens;
**linear+RBF selected as the default prior kernel** (`solution/prior.py: DEFAULT_KERNEL`). Train LOSO
prior/updated W1 0.974/0.805 nm vs archived RBF 1.147/0.855 nm; public-eval offline check (archived
detections, fixed acquisition) 0.927/0.871 nm vs RBF 1.701/1.500 nm. See PDF §3.1.

## Deliverables

- [`output/CNT_3_6_Explanation_and_Improvements.pdf`](output/CNT_3_6_Explanation_and_Improvements.pdf) — explanation of the solution and prioritised improvement roadmap
- [`output/cnt_3_6_solution.ipynb`](output/cnt_3_6_solution.ipynb) — executed analysis notebook
- [`output/cnt_3_6_solution.html`](output/cnt_3_6_solution.html) — HTML notebook export
- [`output/EXPECTED_OUTPUT_REPORT.md`](output/EXPECTED_OUTPUT_REPORT.md) — expected-output report
- [`output/visualisations/`](output/visualisations/) — nine result visualisations
- [`output/results_data/`](output/results_data/) — recomputed benchmark and synthetic-result tables

## Repository structure

```text
.
├── agent.py                  # Linux-runnable synthetic measurement pipeline
├── synthetic_scope.py        # synthetic microscope used for smoke tests
├── run.py                    # synthetic runner
├── archive_code/
│   ├── analysis.py           # benchmark recomputation and synthetic demo
│   ├── build_solution.py     # regenerates notebook, HTML, report, plots and tables
│   ├── build_pdf.py          # regenerates the explanation PDF
│   ├── benchmark_physics.py  # offline physics reporting benchmark (§6b)
│   ├── fit_physics_loso.py   # LOSO width-bias gate (training only)
│   ├── evaluate_kernels.py   # prior-kernel LOSO comparison + selection (§3.1)
│   ├── audit_specimens.py    # S3 forensic + zero-detection taxonomy
│   └── overlap_analysis.py   # faint/crowded × ignored-image overlap (§5)
│   └── original_solution/    # archived temtwin agent code
├── solution/                 # original simulator solution (+ physics.py, benchmark outputs)
├── docs/PHYSICS.md           # CTF / visibility physics documentation
├── tests/                    # 26 tests: physics, benchmark integrity, bracketing, survey cap, faint-THIN
└── output/                   # notebook, reports, PDF, plots and result data
```

## How to understand the code

Start in this order:

1. Read `output/CNT_3_6_Explanation_and_Improvements.pdf`, sections 1–2.
2. Read `solution/README.md`.
3. Read `archive_code/original_solution/prior.py` — reactor-log prior and CDF update.
4. Run/inspect `archive_code/original_solution/check_measure.py`, then read `measure.py`.
5. Read `experiment()` in `archive_code/original_solution/agent.py`.
6. For the runnable Linux pipeline, inspect `run_synthetic_demo()` in `archive_code/analysis.py`.

## Reproduce the generated outputs

Install the Python analysis dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Regenerate the notebook, HTML, Markdown report, plots and result tables:

```bash
python3 archive_code/build_solution.py
```

Regenerate the explanation PDF:

```bash
python3 archive_code/build_pdf.py
```

Refresh the offline benchmarks/audits and run the tests:

```bash
python3 archive_code/benchmark_physics.py --cnt-data <tem_cnt_data clone>
python3 archive_code/fit_physics_loso.py --cnt-data <tem_cnt_data clone>   # training only
python3 archive_code/evaluate_kernels.py --cnt-data <tem_cnt_data clone>   # kernel selection (§3.1)
python3 -m pytest tests/ -q                                                # 26 tests

## Original simulator agent

The simulator solution under `solution/` uses the organiser's `temtwin` API from <https://github.com/cab-ucf/tem_sim>. Its archived runtime is a macOS binary and does not load on Linux; running it locally requires building `temtwin` from source on a supported platform. See `solution/README.md` and `solution/run.sh`.

The completed public benchmark outputs are preserved under `solution/results/benchmark/`.

## Physics upgrade (experimental)

`solution/physics.py` adds two physics layers on top of the legacy empirical calibration, both **off by default**:

- **CTF-aware width inversion** — forward-simulates apparent fringe spacing through the simulator's Krivanek aberration function (80 kV, Cs = 1 mm, Scherzer ≈ −77.5 nm) and inverts it. Default *relative* mode corrects only defocus-induced changes from the −42 nm reference, preserving the fitted legacy offset; *absolute* mode is available after audit validation.
- **Inverse-visibility weighting** — detected tubes are reweighted in the CDF update by inverse detection probability `1/p(d, pixel size, exposure)` (Horvitz–Thompson, Hájek-normalised per field, ESS-clipped, with diagnostics) so faint thin tubes are not drowned out by easy-to-see wide tubes. Optional inverse-length (inspection-paradox) weighting for non-censored tubes is also included. An analytic paired-fringe shift model and audit-fit width-bias regression are in `physics.py`.

Enable with `solution/results/calibration_physics.json`; see [`docs/PHYSICS.md`](docs/PHYSICS.md) for conventions/limitations and [`docs/FRINGE_AND_WEIGHTING.md`](docs/FRINGE_AND_WEIGHTING.md) for the fringe-shift derivation and CDF-weighting maths. Tests: `python3 -m pytest tests/ -q` (26 tests).

**Offline physics benchmark** (same archived detections, analytic ground truth, `archive_code/benchmark_physics.py`): relative-CTF + Hájek reporting gives mean W1 **1.444 nm** vs legacy 1.500 nm (Δ −0.056 nm, bootstrap 95% CI includes zero; S3 regresses) — promising, pending training-audit refit. Details in `output/EXPECTED_OUTPUT_REPORT.md` §2b.

## Known limitations

- The benchmark is the 25 public specimens; the encrypted final set is not included.
- Thirteen specimens received no confidence-filtered update and therefore retained the prior.
- Detector recall and width bias remain the main improvement opportunities.
- Visible tube lengths are projected segments and may be censored at image boundaries.
- The top-level synthetic agent's skeletonisation hang on near-full fallback masks is **fixed** (coverage guards + iteration cap in `agent.py`; `python3 run.py --synthetic` completes in ~7 s). The notebook's capped/safe implementation in `archive_code/analysis.py` remains for reproducibility.

## Challenge links

- Simulator/API: <https://github.com/cab-ucf/tem_sim>
- CNT datasets: <https://github.com/cab-ucf/tem_cnt_data>
- Simulator documentation: <https://cab-ucf.github.io/tem/>
