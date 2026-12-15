"""Summarize instrument time versus W1 for runs on the same sample set."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    with (args.results / "trace.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    data = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["w1_nm"]:
            data[row["policy"]][row["sample"]].append(
                (float(row["instrument_s"]), float(row["w1_nm"]), int(row["detections"]))
            )
    if not data:
        parser.error("trace contains no scored rows")
    samples = sorted(set.intersection(*(set(group) for group in data.values())))
    if not samples:
        parser.error("no common scored specimens")
    end = max(t[-1][0] for group in data.values() for t in group.values())
    times = np.arange(0, end + 0.1, 0.1)
    if times[-1] < end:
        times = np.r_[times, end]
    print(f"{len(samples)} matched specimens")
    print("policy     initial_nm  final_nm  mean_time_s   detections  time_avg_nm")
    curves = {}
    for policy, group in data.items():
        initial, final, seconds, counts, curve = [], [], [], [], []
        for sample in samples:
            t, v, d = np.array(sorted(group[sample])).T
            initial.append(v[0])
            final.append(v[-1])
            seconds.append(t[-1])
            counts.append(d[-1])
            curve.append(v[np.searchsorted(t, times, side="right") - 1])
        y = curves[policy] = np.mean(curve, axis=0)
        area = np.sum(y[:-1] * np.diff(times)) / times[-1] if times[-1] else y[0]
        print(f"{policy:10} {np.mean(initial):10.4f} {np.mean(final):9.4f}"
              f" {np.mean(seconds):12.2f} {sum(counts):12.0f} {area:12.4f}")
    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.1, 3.8), layout="constrained")
        colors = {"active": "#00616e", "fixed": "#ab4c27", "prior": "#58636b"}
        for label, y in curves.items():
            ax.step(times, y, where="post", label=label, linewidth=1.8, color=colors.get(label))
        ax.set(xlabel="Instrument time (s)", ylabel="Mean Wasserstein-1 distance (nm)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        fig.savefig(args.results / "wasserstein_vs_time.png", dpi=180)


if __name__ == "__main__":
    main()
