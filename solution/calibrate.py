"""Audit paired-wall widths on labeled training frames, outside the operator agent."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import temtwin

from agent import DATA, SURVEY, experiment, write_csv
from prior import fit_prior, predict_prior, reactor_log


class TrainingAudit:
    def __init__(self, scope, truth):
        self.scope = scope
        self.truth = truth
        self.frames = []

    def __getattr__(self, name):
        return getattr(self.scope, name)

    def acquire(self, exposure):
        frame = self.scope.acquire(exposure)
        obs = self.truth.obs()
        center = np.array([obs["obs.view_x"], obs["obs.view_y"]])
        half = np.array(frame.data.shape[::-1]) * frame.dx / 2
        segments = self.truth.tubes(*(center - half), *(center + half))
        self.frames.append((center, half, segments))
        return frame


def match(tube, geometry):
    center, half, segments = geometry
    position = center - half + (np.array([tube["x_px"], tube["y_px"]]) + 0.5) * tube["pixel_nm"] * 1e-9
    angle = np.deg2rad(tube["angle_deg"])
    direction = np.array([np.cos(angle), np.sin(angle)])
    best = None
    for segment in segments:
        a, b = np.array(segment["a"])[:2], np.array(segment["b"])[:2]
        vector = b - a
        length = np.linalg.norm(vector)
        if length == 0 or abs(vector @ direction / length) < np.cos(np.deg2rad(22)):
            continue
        frac = np.clip((position - a) @ vector / length**2, 0, 1)
        error_nm = np.linalg.norm(position-a-frac*vector) * 1e9
        d_nm = segment["outer"] * 1e9
        if error_nm < max(0.9, 0.28 * d_nm) and (best is None or error_nm < best[0]):
            best = error_nm, d_nm, segment["bundle"]
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("training_audit.csv"))
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--samples", nargs="+")
    parser.add_argument("--survey-c2", type=float, default=20.0)
    args = parser.parse_args()
    prior = fit_prior(DATA / "train")
    rows = []
    for path in sorted((DATA / "train").glob("S*.toml"), key=lambda f: int(f.stem[1:])):
        if args.samples and path.stem not in args.samples:
            continue
        specimen = path.read_text()
        scope, truth = temtwin.open("train-" + path.stem, samples=[specimen], n=384, seed=19)
        scope_audit = TrainingAudit(scope, truth)
        p = predict_prior(prior, reactor_log(specimen.splitlines()[0]))
        _, _, measurements = experiment(scope_audit, p, policy="active", frames=args.frames, seed=19,
                                        survey=replace(SURVEY, c2_dial=args.survey_c2))
        for tube in measurements:
            paired = match(tube, scope_audit.frames[tube["frame"] - 1])
            rows.append(dict(sample=path.stem, frame=tube["frame"], measured_nm=tube["diameter_nm"],
                             confidence=tube["confidence"], truth_nm=paired[1] if paired else "",
                             distance_nm=paired[0] if paired else "", bundle=paired[2] if paired else ""))
        print(path.stem, len(measurements), "measurements", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.out, rows, ["sample", "frame", "measured_nm", "confidence",
                                   "truth_nm", "distance_nm", "bundle"])


if __name__ == "__main__":
    main()
