"""Overlap analysis: faint/crowded-tube evidence vs ignored images (13/25).

Question: among the 13 specimens active imaging leaves unchanged
(active == prior), how do failure modes overlap?
  - FAINT: detections exist but all confidence < 0.6 calibration floor
    (fringes too weak to pass the reported-distribution gate).
  - IGNORED IMAGES (survey): budget burned on low-mag survey frames that
    nominate no target (scout finds nothing), leaving few/no high-mag attempts.
  - IGNORED IMAGES (measure): high-mag target/field frames that yield zero
    detector rows (measure() finds no paired-wall fringes at all).
  - CROWDED (proxy): many/short/censored detections per measure frame among
    the rows that do exist (crowding truncates visible segments).

Uses only archived workspace data (trace.csv, tubes.csv,
benchmark_summary.json) — no simulator or external data needed.
Writes output/results_data/faint_crowded_overlap.json.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "solution/results/benchmark"
OUT = ROOT / "output/results_data/faint_crowded_overlap.json"


def main():
    bench = json.loads((ROOT / "output/results_data/benchmark_summary.json").read_text())
    tubes = [r for r in csv.DictReader(open(BENCH / "tubes.csv")) if r["policy"] == "active"]
    trace = [r for r in csv.DictReader(open(BENCH / "trace.csv")) if r["policy"] == "active"]
    tubes_by_s = defaultdict(list)
    for r in tubes:
        tubes_by_s[r["sample"]].append(r)
    trace_by_s = defaultdict(list)
    for r in trace:
        trace_by_s[r["sample"]].append(r)

    per = []
    for s in bench["samples"]:
        rs = tubes_by_s.get(s, [])
        tr = sorted(trace_by_s[s], key=lambda r: int(r["frame"]))
        ev = Counter(r["event"] for r in tr)
        # rows attributed to measure frames (target/field events by frame no.)
        ev_by_frame = {int(r["frame"]): r["event"] for r in tr}
        rows_by_event = Counter(ev_by_frame.get(int(r["frame"]), "?") for r in rs)
        # measure frames with zero yield: cumulative detections flat across the frame
        zero_yield = 0
        prev_det = 0
        for r in tr:
            if r["event"] in ("target", "field"):
                if int(r["detections"]) == prev_det:
                    zero_yield += 1
            prev_det = int(r["detections"])
        confs = [float(r["confidence"]) for r in rs]
        lens = [float(r["visible_length_nm"]) for r in rs]
        max_conf = max(confs) if confs else None
        unchanged = abs(bench["per_specimen"][s]["active"] - bench["per_specimen"][s]["prior"]) < 1e-9
        faint = bool(rs) and max_conf is not None and max_conf < 0.6
        survey_heavy = ev.get("survey", 0) >= 8
        per.append({
            "specimen": s,
            "unchanged_13": unchanged,
            "prior_w1_nm": bench["per_specimen"][s]["prior"],
            "active_w1_nm": bench["per_specimen"][s]["active"],
            "n_rows": len(rs),
            "n_used": sum(r["used_in_distribution"] == "True" for r in rs),
            "max_confidence": max_conf,
            "mean_confidence": float(np.mean(confs)) if confs else None,
            "faint_below_floor": faint,
            "median_visible_length_nm": float(np.median(lens)) if lens else None,
            "frac_length_censored": float(np.mean([r["length_censored"] == "True" for r in rs])) if rs else None,
            "median_diameter_nm": float(np.median([float(r["diameter_nm"]) for r in rs])) if rs else None,
            "survey_frames": ev.get("survey", 0),
            "target_frames": ev.get("target", 0),
            "field_frames": ev.get("field", 0),
            "measure_frames_zero_yield": zero_yield,
            "rows_from_target_frames": rows_by_event.get("target", 0),
            "rows_from_field_frames": rows_by_event.get("field", 0),
            "survey_heavy_ge8": survey_heavy,
        })

    unch = [r for r in per if r["unchanged_13"]]
    chg = [r for r in per if not r["unchanged_13"]]

    def _mean(rows, key):
        vals = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    def _frac(rows, key):
        return float(np.mean([bool(r[key]) for r in rows])) if rows else None

    overlap = {
        "n_unchanged": len(unch),
        "faint_below_floor": sum(r["faint_below_floor"] for r in unch),
        "survey_heavy_ge8": sum(r["survey_heavy_ge8"] for r in unch),
        "faint_AND_survey_heavy": sum(r["faint_below_floor"] and r["survey_heavy_ge8"] for r in unch),
        "faint_only": sum(r["faint_below_floor"] and not r["survey_heavy_ge8"] for r in unch),
        "survey_heavy_only_no_rows_or_used": sum(
            r["survey_heavy_ge8"] and not r["faint_below_floor"] for r in unch),
        "neither_faint_nor_survey_heavy": sum(
            not r["faint_below_floor"] and not r["survey_heavy_ge8"] for r in unch),
        "zero_rows_at_all": sum(r["n_rows"] == 0 for r in unch),
        "targets_tried_but_measure_zero_rows": [
            r["specimen"] for r in unch if r["n_rows"] == 0 and r["target_frames"] > 0],
        "survey_exhaustion_no_target": [
            r["specimen"] for r in unch if r["n_rows"] == 0 and r["target_frames"] == 0],
    }
    compare = {
        "unchanged_13": {"mean_survey_frames": _mean(unch, "survey_frames"),
                         "mean_target_frames": _mean(unch, "target_frames"),
                         "frac_faint": _frac(unch, "faint_below_floor"),
                         "frac_survey_heavy": _frac(unch, "survey_heavy_ge8"),
                         "mean_rows": _mean(unch, "n_rows"),
                         "mean_zero_yield_measure_frames": _mean(unch, "measure_frames_zero_yield")},
        "changed_12": {"mean_survey_frames": _mean(chg, "survey_frames"),
                       "mean_target_frames": _mean(chg, "target_frames"),
                       "frac_faint": _frac(chg, "faint_below_floor"),
                       "frac_survey_heavy": _frac(chg, "survey_heavy_ge8"),
                       "mean_rows": _mean(chg, "n_rows"),
                       "mean_zero_yield_measure_frames": _mean(chg, "measure_frames_zero_yield")},
    }
    result = {"per_specimen": per, "overlap_unchanged_13": overlap,
              "changed_vs_unchanged": compare,
              "definitions": {
                  "faint": "tube rows exist but max confidence < 0.6 (calibration floor)",
                  "survey_heavy": ">=8 of 12 frames spent on low-mag survey (scout nominating few/no targets)",
                  "measure_zero_yield": "target/field frame after which cumulative detections did not increase",
                  "crowded_proxy": "among existing rows: short median visible length / high length_censored fraction (crowding truncates segments); rows are sparse in the unchanged group, so crowding is not the dominant visible mode there"}}
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(overlap, indent=2))
    print(json.dumps(compare, indent=2))
    print(f"{'spec':4} {'unch':5} {'rows':4} {'maxconf':8} {'faint':6} {'surv':4} {'targ':4} {'zeroY':5} {'medLen':7} {'cens%':6}")
    for r in per:
        print(f"{r['specimen']:4} {str(r['unchanged_13']):5} {r['n_rows']:4} "
              f"{('%.3f' % r['max_confidence']) if r['max_confidence'] is not None else '-':8} "
              f"{str(r['faint_below_floor']):6} {r['survey_frames']:4} {r['target_frames']:4} "
              f"{r['measure_frames_zero_yield']:5} "
              f"{('%.1f' % r['median_visible_length_nm']) if r['median_visible_length_nm'] else '-':7} "
              f"{('%.2f' % r['frac_length_censored']) if r['frac_length_censored'] is not None else '-':6}")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
