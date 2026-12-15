# Task 3.6 · Autonomous CNT characterization

The agent drives the organizer’s `temtwin` simulator and produces diameter distributions in the organizer’s NPZ format. It conducts a wide survey, nominates elongated features from camera pixels, centers promising locations using image shift, and selects magnification, defocus and exposure for the next measurement. It blanks the beam during stage motion and uses 80 kV in the simulator.

## Public benchmark

The [organizer’s scorer](results/benchmark/organizer_scores.txt) evaluated all 25 public specimens. Each imaging policy had a 12-frame budget.

| Policy | Mean final Wasserstein-1 (nm) | Mean instrument time (s) |
| --- | ---: | ---: |
| Active survey and targeted imaging | **1.499** | **20.86** |
| Fixed high-magnification fields | 1.697 | 36.80 |
| Reactor log only | 1.701 | 0.00 |

Active imaging reduced mean error by 12% and instrument time by 43% relative to fixed imaging. It contributed 37 confidence-filtered measurements across 12 specimens. The median visible segment length among those measurements was 18 nm. The remaining specimens retained their reactor-log distributions.

[Wasserstein distance over instrument time](results/benchmark/wasserstein_vs_time.png) carries the last available estimate forward after a run ends.

## Run locally

From this directory, the local runtime and runner are ready on this Mac.

```sh
./run.sh --samples S4 S8 S15 --frames 12 --pixels 384 \
  --policies active fixed prior --calibration results/calibration.json --out results/check

./run.sh --frames 12 --pixels 384 --policies active fixed prior \
  --calibration results/calibration.json --out results/reproduction

python3 report.py results/reproduction --plot
```

Set `TEM_PYTHON` to an interpreter with NumPy and SciPy if needed. The report also uses Matplotlib for plots. For a fresh install, create a Python environment, install `numpy scipy matplotlib` and `tomli` for Python before 3.11, then use `python3 -m pip install ../../../repositories/cab-ucf/tem_sim/py`. The TEM extension requires Rust. Use `--no-score` for blind prediction and `--save-frames` to retain the camera inputs.

## Measurement and validation

- At zero instrument seconds, the agent predicts diameter quantiles from the reactor log using the 33 organizer training specimens. Target geometry is used only by the simulator and the separate scoring code.
- At high magnification, the detector looks for persistent parallel wall fringes and converts their spacing using the frame’s pixel-size readout. It estimates projected length from the contiguous visible wall segment and flags clipping at the detector boundary.
- The training audit matched image detections to simulator tubes. It fitted a wide-tube outer-diameter correction and selected the confidence threshold and image weight by leave-one-specimen-out evaluation. The calibrated estimate retains prior mass for poorly visible tubes. Calibration is used in the reported distribution. The acquisition decisions use the raw image measurements.
- The fixed control samples predetermined fields with the same high-resolution detector and calibration. The reactor-log control acquires no frames. Comparisons use the same specimens and a maximum of 12 camera frames per imaging policy. Acquisition time includes stage motion and camera exposure from an already loaded specimen.

## Outputs

- [Benchmark](results/benchmark/) contains the distributions, instrument-time traces, detection metadata, plot, and organizer scores.
- [Training calibration](results/calibration.json) records the fitted width correction and weighting. [Training audit](results/training_audit.csv) lists the paired-wall detections and accessible simulator matches. To reproduce it, run `python3 calibrate.py --frames 12 --survey-c2 20.0 --out audit.csv` with `temtwin` importable, then `python3 fit_calibration.py audit.csv calibration.json`. The archived audit uses the original survey intensity setting of 20.0. The final agent uses 20.8 after a training-only comparison of target yield.
- `trace.csv` records Wasserstein-1 distance, instrument seconds, settings and detections after each frame. `tubes.csv` records apparent and calibrated diameters, visible lengths, confidence and coordinates.

On crowded or faint fields, fringes can merge, disappear, or be confused with the support. No image update is made when the detector yields no acceptable pair. Length values describe the visible projected segment. Full contour lengths, live microscope behavior, and the encrypted final set have yet to be verified.
