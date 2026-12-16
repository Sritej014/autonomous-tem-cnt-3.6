"""Forensic audits: (1) why S3 regresses under Hajek reporting, and
(2) a failure taxonomy for the 13 specimens active imaging leaves unchanged.

S3 question: legacy W1 0.775 nm vs Hajek 1.408 nm (prior 1.156 nm), with
only 2 accepted detections. Was it a weight spike (tiny p), mis-calibrated
confidence/widths, or full-mass saturation? This script recomputes the
per-tube weights exactly as ``prior.update`` does and runs counterfactuals
(field-mass caps, leave-one-tube-out, stronger prior).

Taxonomy question: for the 13 active==prior specimens, did the detector
find nothing at all, or find tubes that all fell below the 0.6 calibration
floor? Uses archived trace.csv/tubes.csv only.

Usage:
    python3 archive_code/audit_specimens.py --cnt-data /tmp/opencode/tem_cnt_data
Writes output/results_data/s3_audit.json and zero_detection_diagnosis.{json,csv}.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "solution"))
sys.path.insert(0, str(HERE))

from physics import CTFWidthInverter, VisibilityModel  # noqa: E402
from prior import correct_width, reference_quantiles, update  # noqa: E402

BENCH = ROOT / "solution/results/benchmark"
OUT = ROOT / "output/results_data"
LEGACY = {"strength": 4.0, "offset_nm": 1.612818303934044, "confidence_floor": 0.6}


def w1(q, truth):
    return float(np.mean(np.abs(np.sort(np.asarray(q, float)) - np.sort(np.asarray(truth, float)))))


def audit_s3(cnt_data: Path):
    prior = np.load(BENCH / "prior.npz")["S3"]
    truth = reference_quantiles(cnt_data / "eval/S3.toml")
    trace = {(r["sample"], r["policy"], int(r["frame"])): r
             for r in csv.DictReader(open(BENCH / "trace.csv"))}
    rows = [r for r in csv.DictReader(open(BENCH / "tubes.csv"))
            if r["sample"] == "S3" and r["policy"] == "active"]
    rel = CTFWidthInverter(mode="relative", reference_defocus_nm=-42.0)
    vm = VisibilityModel()
    tubes, detail = [], []
    for r in rows:
        df = float(trace[("S3", "active", int(r["frame"]))].get("defocus_nm") or -42.0)
        app = float(r["diameter_nm"])
        phys = rel.physical_diameter(app, df)
        corr = float(correct_width(np.array([phys]), LEGACY["offset_nm"])[0])
        p = float(vm.probability(corr, float(r["pixel_nm"]), 1.5))
        conf = float(r["confidence"])
        tubes.append(SimpleNamespace(
            diameter_nm=app, physics_diameter_nm=phys, confidence=conf,
            visible_length_nm=float(r["visible_length_nm"]),
            length_censored=r["length_censored"] == "True",
            pixel_nm=float(r["pixel_nm"]), exposure_s=1.5))
        detail.append({
            "frame": int(r["frame"]), "defocus_nm": df,
            "apparent_nm": app, "physics_nm": phys, "corrected_nm": corr,
            "confidence": conf, "visible_length_nm": float(r["visible_length_nm"]),
            "visibility_p_at_corrected_width": p,
            "legacy_weight": conf * float(np.clip(np.sqrt(2.0 / corr), 0.5, 1.5)),
            "hajek_weight_precap": conf / p,
            "truth_percentile_of_corrected": float(np.mean(truth <= corr)),
            "prior_percentile_of_corrected": float(np.mean(prior <= corr)),
        })
    obs = [tubes]
    variants = {
        "prior_only": w1(prior, truth),
        "legacy": w1(update(prior, obs, **LEGACY), truth),
        "hajek": w1(update(prior, obs, **LEGACY, use_physics_widths=True,
                           visibility_model=vm, weighting="hajek"), truth),
        "hajek_stab": w1(update(prior, obs, **LEGACY, use_physics_widths=True,
                                visibility_model=vm, weighting="hajek",
                                hajek_min_p=0.15, hajek_tempering=0.5), truth),
        "hajek_cap1.0": w1(update(prior, obs, **LEGACY, use_physics_widths=True,
                                  visibility_model=vm, weighting="hajek",
                                  field_mass_cap=1.0), truth),
        "hajek_cap0.5": w1(update(prior, obs, **LEGACY, use_physics_widths=True,
                                  visibility_model=vm, weighting="hajek",
                                  field_mass_cap=0.5), truth),
        "hajek_strength16": w1(update(prior, obs, strength=16.0, offset_nm=LEGACY["offset_nm"],
                                      confidence_floor=0.6, use_physics_widths=True,
                                      visibility_model=vm, weighting="hajek"), truth),
        "legacy_cap2_as_is": w1(update(prior, obs, **LEGACY), truth),
    }
    loo = {}
    for i in range(len(tubes)):
        sub = [[t for j, t in enumerate(tubes) if j != i]]
        loo[f"drop_tube{i}"] = {
            "hajek": w1(update(prior, sub, **LEGACY, use_physics_widths=True,
                               visibility_model=vm, weighting="hajek"), truth),
            "legacy": w1(update(prior, sub, **LEGACY), truth)}
    _, diag = update(prior, obs, **LEGACY, use_physics_widths=True,
                     visibility_model=vm, weighting="hajek", diagnostics=True)
    events = [trace[("S3", "active", f)]["event"] for f in range(13)
              if ("S3", "active", f) in trace]
    return {
        "truth_median_nm": float(np.median(truth)),
        "prior_median_nm": float(np.median(prior)),
        "events_frame0_12": events,
        "n_tube_rows": len(rows), "tubes": detail,
        "legacy_total_mass": float(sum(d["legacy_weight"] for d in detail)),
        "hajek_precap_mass": float(sum(d["hajek_weight_precap"] for d in detail)),
        "hajek_diagnostics": diag,
        "w1_by_variant": variants,
        "leave_one_tube_out": loo,
        "conclusion": (
            "Both S3 detections are wide (corrected ~8.4/8.2 nm, truth percentile "
            f"{detail[0]['truth_percentile_of_corrected']:.2f}), confidence-saturated (1.0), "
            "at WIDE/-65nm after a failed BALANCED target. Legacy down-weights wide tubes "
            "(sqrt factor -> 0.5 each, total mass ~1.0); Hajek conf/p with p~high for wide "
            "tubes gives precap mass >2.0, saturated to the 2.0 cap — doubling the pull of "
            "2 tail tubes. Not a tiny-p weight spike (ESS~2, max share 0.50), not a "
            "confidence mis-calibration (both 1.0; widths are detector-consistent). "
            "Counterfactual caps show the regression is mass-driven."),
    }


def diagnose_zero(cnt_data: Path):
    bench = json.loads((OUT / "benchmark_summary.json").read_text())
    unchanged = [s for s in bench["samples"]
                 if abs(bench["per_specimen"][s]["active"] - bench["per_specimen"][s]["prior"]) < 1e-9]
    tubes = list(csv.DictReader(open(BENCH / "tubes.csv")))
    trace = list(csv.DictReader(open(BENCH / "trace.csv")))
    by_sample = defaultdict(list)
    for r in tubes:
        if r["policy"] == "active":
            by_sample[r["sample"]].append(r)
    tr_by = defaultdict(list)
    for r in trace:
        if r["policy"] == "active":
            tr_by[r["sample"]].append(r)
    out = []
    for s in unchanged:
        rs = by_sample.get(s, [])
        ev = Counter(r["event"] for r in tr_by[s])
        optics = sorted({(r["magnification"], r["defocus_nm"]) for r in tr_by[s]
                         if r["event"] in ("target", "field")})
        max_conf = max([float(r["confidence"]) for r in rs], default=None)
        if not rs:
            cat = "no_detections_at_all"
        elif max_conf is not None and max_conf < 0.6:
            cat = "detections_all_below_calibration_floor"
        else:  # pragma: no cover - would contradict unchanged
            cat = "has_used_detections_unexpected"
        truth = reference_quantiles(cnt_data / "eval" / f"{s}.toml")
        # Counterfactual: what if the calibration floor were lowered to the
        # detector gate (0.48) or 0.55 for this specimen's archived rows?
        prior_q = np.load(BENCH / "prior.npz")[s]
        cf = {}
        if rs:
            obs_cf = [[SimpleNamespace(diameter_nm=float(r["diameter_nm"]),
                                        confidence=float(r["confidence"])) for r in rs]]
            for fl in (0.48, 0.55):
                cf[f"legacy_floor_{fl}"] = w1(update(
                    prior_q, obs_cf, strength=4.0, offset_nm=LEGACY["offset_nm"],
                    confidence_floor=fl), truth)
        subtype = None
        if cat == "no_detections_at_all":
            subtype = ("survey_exhaustion_no_target" if ev.get("target", 0) == 0
                       else "targets_tried_measure_found_nothing")
        out.append({
            "specimen": s, "category": cat,
            "prior_w1_nm": bench["per_specimen"][s]["prior"],
            "truth_median_nm": float(np.median(truth)),
            "n_active_tube_rows": len(rs),
            "n_used": sum(r["used_in_distribution"] == "True" for r in rs),
            "max_confidence": max_conf,
            "n_conf_ge_0.48_detector_gate": sum(float(r["confidence"]) >= 0.48 for r in rs),
            "median_diameter_nm": float(np.median([float(r["diameter_nm"]) for r in rs])) if rs else None,
            "median_visible_length_nm": float(np.median([float(r["visible_length_nm"]) for r in rs])) if rs else None,
            "subtype": subtype,
            "counterfactual_floor_w1_nm": cf,
            "trace_events": dict(ev),
            "target_field_optics_tried": [list(o) for o in optics],
            "instrument_time_s": float(tr_by[s][-1]["instrument_s"]) if tr_by[s] else 0.0,
        })
    return {"n_unchanged": len(out), "by_category": dict(Counter(r["category"] for r in out)),
            "specimens": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cnt-data", type=Path, required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    s3 = audit_s3(args.cnt_data)
    (OUT / "s3_audit.json").write_text(json.dumps(s3, indent=2))
    print("S3 w1:", {k: round(v, 4) for k, v in s3["w1_by_variant"].items()})
    print("S3 tubes:", [(round(d["apparent_nm"], 2), round(d["corrected_nm"], 2),
                          round(d["visibility_p_at_corrected_width"], 3),
                          round(d["legacy_weight"], 3), round(d["hajek_weight_precap"], 3))
                         for d in s3["tubes"]])
    print("S3 LOO:", {k: {m: round(v, 3) for m, v in d.items()} for k, d in s3["leave_one_tube_out"].items()})
    diag = diagnose_zero(args.cnt_data)
    (OUT / "zero_detection_diagnosis.json").write_text(json.dumps(diag, indent=2))
    with open(OUT / "zero_detection_diagnosis.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["specimen", "category", "prior_w1_nm", "truth_median_nm", "n_rows", "n_used",
                    "max_confidence", "n_target_frames", "n_field_frames", "n_survey_frames"])
        for r in diag["specimens"]:
            ev = r["trace_events"]
            w.writerow([r["specimen"], r["category"], round(r["prior_w1_nm"], 3),
                        round(r["truth_median_nm"], 3), r["n_active_tube_rows"], r["n_used"],
                        r["max_confidence"], ev.get("target", 0), ev.get("field", 0), ev.get("survey", 0)])
    print("zero-detection categories:", diag["by_category"])
    for r in diag["specimens"]:
        print(r["specimen"], r["category"], "rows", r["n_active_tube_rows"],
              "maxconf", r["max_confidence"], "priorW1", round(r["prior_w1_nm"], 2), r["trace_events"])
    print("wrote s3_audit.json, zero_detection_diagnosis.{json,csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
