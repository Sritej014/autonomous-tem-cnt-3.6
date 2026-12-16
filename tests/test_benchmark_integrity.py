"""Schema/invariant tests for the archived 25-specimen benchmark outputs.

Guards the files every downstream table/plot is recomputed from
(solution/results/benchmark/*) against silent drift. Uses only
numpy + stdlib csv (no pandas dependency).
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "solution" / "results" / "benchmark"
sys.path.insert(0, str(ROOT))


def test_npz_quantiles_valid():
    npz_files = sorted(BENCH.glob("*.npz"))
    assert [p.stem for p in npz_files] == ["active", "fixed", "prior"], npz_files
    for path in npz_files:
        data = np.load(path)
        assert sorted(data.files, key=lambda s: int(s[1:])) == [f"S{i}" for i in range(1, 26)], path
        for key in data.files:
            q = data[key]
            assert q.shape == (1000,), f"{path.name}:{key} must have 1000 quantiles"
            assert np.all(np.isfinite(q)), f"{path.name}:{key} contains NaN/Inf"
            assert np.all(np.diff(q) >= -1e-9), f"{path.name}:{key} not monotone non-decreasing"
            assert np.all((q > 0.2) & (q < 50.0)), f"{path.name}:{key} unphysical diameters"


def test_tubes_confidence_gate():
    with open(BENCH / "tubes.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert rows, "tubes.csv empty"
    for col in ("sample", "policy", "confidence", "used_in_distribution"):
        assert col in rows[0], f"tubes.csv missing column {col}"
    for r in rows:
        used = r["used_in_distribution"] == "True"
        assert used == (float(r["confidence"]) >= 0.6), (
            f"used flag disagrees with 0.6 floor for {r['sample']}/{r['policy']} "
            f"conf={r['confidence']} used={r['used_in_distribution']}")


def _organizer_scores():
    scores, policy = {}, None
    for line in (BENCH / "organizer_scores.txt").read_text().splitlines():
        line = line.strip()
        if line.startswith("["):
            policy = line.strip("[]")
        elif line and policy:
            parts = line.split()
            if len(parts) == 2 and parts[0].startswith("S"):
                scores[(parts[0], policy)] = float(parts[1])
    return scores


def test_trace_finals_match_organizer_and_are_monotone():
    with open(BENCH / "trace.csv") as fh:
        rows = list(csv.DictReader(fh))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["sample"], r["policy"])].append(r)
    assert len(groups) == 75  # 25 specimens x 3 policies
    finals = {}
    for key, grp in groups.items():
        grp.sort(key=lambda r: int(r["frame"]))
        times = [float(r["instrument_s"]) for r in grp]
        dets = [int(r["detections"]) for r in grp]
        assert all(b >= a for a, b in zip(times, times[1:])), f"{key}: instrument_s decreases"
        assert all(b >= a for a, b in zip(dets, dets[1:])), f"{key}: detections decrease"
        finals[key] = float(grp[-1]["w1_nm"])
    scores = _organizer_scores()
    assert len(scores) == 75
    for key, expected in scores.items():
        # Organiser scores are rounded to 3 dp; observed max diff is 0.0137 nm.
        assert abs(finals[key] - expected) <= 0.015, f"{key}: trace final {finals[key]} vs {expected}"


def test_skeletonize_terminates_on_full_and_empty_masks():
    # Regression test for the P0-1 hang: eroding an all-white mask never empties.
    # Load the TOP-LEVEL synthetic agent by path under a unique name:
    # solution/agent.py shares the module name "agent" (and other test
    # modules put solution/ on sys.path), so a plain `import agent` is fragile.
    import importlib.util

    spec = importlib.util.spec_from_file_location("top_level_agent", ROOT / "agent.py")
    assert spec is not None and spec.loader is not None
    top_agent = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = top_agent  # dataclasses look up sys.modules[cls.__module__]
    spec.loader.exec_module(top_agent)

    assert top_agent._skeletonize(np.full((40, 40), 255, np.uint8)).max() == 0
    assert top_agent._skeletonize(np.zeros((40, 40), np.uint8)).max() == 0
    line = np.zeros((40, 40), np.uint8)
    line[20:23, :] = 255
    assert top_agent._skeletonize(line).max() == 255
