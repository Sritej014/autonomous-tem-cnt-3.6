"""Fit a width correction and choose image/prior weighting using training data only."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from agent import DATA
from prior import fit_prior, predict_prior, reactor_log, reference_quantiles, update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.audit.open() as stream:
        rows = list(csv.DictReader(stream))
    apparent = defaultdict(lambda: defaultdict(list))
    residual = defaultdict(list)
    for row in rows:
        sample = row["sample"]
        width, confidence = float(row["measured_nm"]), float(row["confidence"])
        apparent[sample][int(row["frame"])].append(SimpleNamespace(diameter_nm=width, confidence=confidence))
        if confidence >= 0.60 and width >= 5.5 and row["truth_nm"] and int(row["bundle"]) == 0:
            residual[sample].append(float(row["truth_nm"]) - width)
    if len(residual) < 4:
        raise ValueError("need matches on at least four training samples to fit a wide-wall correction")
    # Give each training specimen equal weight, even if it supplies several views of one tube.
    offset = float(np.clip(np.median([np.median(x) for x in residual.values()]), -2.5, 2.5))
    errors = defaultdict(list)
    base = []
    for path in sorted((DATA / "train").glob("S*.toml")):
        prior = predict_prior(fit_prior(DATA / "train", omit=path.stem), reactor_log(path.read_text().splitlines()[0]))
        target = reference_quantiles(path)
        fields = list(apparent[path.stem].values())
        validation_offset = [np.median(values) for sample, values in residual.items() if sample != path.stem]
        fold_offset = float(np.clip(np.median(validation_offset), -2.5, 2.5))
        base.append(np.abs(prior - target).mean())
        for strength in (4.0, 8.0, 16.0, 32.0):
            for floor in (0.48, 0.60, 0.72):
                q = update(prior, fields, strength=strength, offset_nm=fold_offset, confidence_floor=floor)
                errors[(strength, floor)].append(np.abs(q-target).mean())
    strength, floor = min(errors, key=lambda k: np.mean(errors[k]))
    output = dict(strength=strength, offset_nm=offset, confidence_floor=floor,
                  training_prior_loo_nm=float(np.mean(base)),
                  training_updated_loo_nm=float(np.mean(errors[(strength, floor)])),
                  offset_specimens=len(residual), offset_matches=sum(map(len, residual.values())))
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
