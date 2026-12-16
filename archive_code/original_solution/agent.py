"""Run an autonomous TEM diameter experiment with the organizer's simulator."""
import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import time

import numpy as np

from measure import measure, scout_targets
from physics import CTFWidthInverter, VisibilityModel
from prior import correct_width, fit_prior, predict_prior, reactor_log, reference_quantiles, update

DATA = Path(__file__).resolve().parents[3] / "repositories" / "cab-ucf" / "tem_cnt_data"


@dataclass(frozen=True)
class Optics:
    magnification: float
    exposure_s: float
    defocus_nm: float  # Krivanek sign: negative = underfocus (tem_sim convention)
    c2_dial: float
    voltage_v: float = 80_000.0  # agent sets ht=80 kV in acquire()
    cs_mm: float = 1.0           # tem_sim lab6 objective Cs


SURVEY = Optics(6_000, 1.0, -4_000, 20.8)
BALANCED = Optics(120_000, 1.5, -42, 21.0)
THIN = Optics(170_000, 2.0, -28, 21.0)
WIDE = Optics(85_000, 1.5, -65, 21.0)


def choose_optics(distribution, retry, faint=False):
    if retry:
        return WIDE
    if faint:
        # Opt-in faint trigger: previous measure frame(s) produced only
        # sub-floor (0.48-0.60) detections; THIN's finer pixels + longer
        # exposure resolve faint walls better. Checked before median rule.
        return THIN
    if np.quantile(distribution, 0.30) < 1.6:
        return THIN
    if np.median(distribution) > 6.0:
        return WIDE
    return BALANCED


# Experimental defocus bracketing (opt-in via --defocus-bracketing; default
# off, archived behaviour unchanged). On a zero-detection targeted frame the
# same target (image shift only, no stage move) is retried at the next
# underfocus in its recipe's bracket. All values are negative (underfocus,
# tem_sim convention); the BALANCED/WIDE brackets pass through Scherzer
# (~-77.5 nm at 80 kV, Cs=1 mm) toward stronger phase contrast. These values
# are unvalidated on the simulator — do not enable for scored runs without
# the P1-1 audit in the PDF roadmap.
DEFOCUS_BRACKETS = {
    "THIN": (-28.0, -42.0, -77.5),
    "BALANCED": (-42.0, -77.5, -110.0),
    "WIDE": (-65.0, -110.0, -180.0),
    "SURVEY": (-4_000.0,),
}
_RECIPE_NAMES = {SURVEY: "SURVEY", BALANCED: "BALANCED", THIN: "THIN", WIDE: "WIDE"}


def next_bracket_optics(optics, attempt_idx):
    """Return `optics` with the attempt_idx-th bracketed defocus (dataclass-aware)."""
    name = _RECIPE_NAMES.get(optics)
    if name is None:  # already bracketed/custom optics: keep its own defocus
        return optics
    defoci = DEFOCUS_BRACKETS[name]
    idx = min(max(int(attempt_idx), 0), len(defoci) - 1)
    return replace(optics, defocus_nm=float(defoci[idx]))


def fields(seed, n, spacing):
    """Seeded coarse positions, starting at center and then spreading across the specimen."""
    rng = np.random.default_rng(seed)
    side = max(3, 2 * int(np.ceil(np.sqrt(n) / 2)) + 1)
    grid = (np.arange(side) - side // 2) * spacing
    points = np.array([(x, y) for x in grid for y in grid])
    rng.shuffle(points)
    center = np.linalg.norm(points, axis=1).argmin()
    points[[0, center]] = points[[center, 0]]
    return iter(points[:n])


def acquire(scope, xy, optics, offset=(0.0, 0.0)):
    if xy is not None:
        scope.set({"beam.blank": 1, "image.shift_x": 0.0, "image.shift_y": 0.0})
        scope.move_to(*xy, dt=0.1)
    scope.set({
        "mag": optics.magnification, "obj.focus": optics.defocus_nm * 1e-9,
        "beam.blank": 0, "mode": 0, "stem": 0, "ht": 80_000, "c2": optics.c2_dial,
        "image.shift_x": offset[0], "image.shift_y": offset[1],
    })
    return scope.acquire(optics.exposure_s)


def _physics_inverter(calibration):
    """Build the CTF inverter requested by a calibration dict (or None)."""
    if not calibration or not calibration.get("use_physics_widths"):
        return None
    return CTFWidthInverter(**(calibration.get("ctf") or {}))


def _reported_kwargs(calibration):
    """update() kwargs for the *reported* distribution from a calibration dict."""
    if not calibration:
        return {}
    kwargs = {k: calibration[k] for k in ("strength", "offset_nm", "confidence_floor")
              if k in calibration}
    if calibration.get("use_physics_widths"):
        kwargs["use_physics_widths"] = True
        if calibration.get("visibility") is not None:
            kwargs["visibility_model"] = calibration["visibility"]
        if calibration.get("length_bias"):
            kwargs["length_bias"] = True
        if calibration.get("max_visibility_weight") is not None:
            kwargs["max_visibility_weight"] = calibration["max_visibility_weight"]
        if calibration.get("weighting"):
            kwargs["weighting"] = calibration["weighting"]
        if calibration.get("min_ess_fraction") is not None:
            kwargs["min_ess_fraction"] = calibration["min_ess_fraction"]
        if calibration.get("field_mass_cap") is not None:
            kwargs["field_mass_cap"] = calibration["field_mass_cap"]
    return kwargs


def _calibrated_width(tube, calibration):
    """Reported width for one tube: physics width (if enabled) + legacy ramp."""
    if not calibration:
        return float(tube.diameter_nm)
    base = float(tube.physics_diameter_nm or tube.diameter_nm) \
        if calibration.get("use_physics_widths") else float(tube.diameter_nm)
    return float(correct_width(np.array([base]), calibration.get("offset_nm", 0.0))[0])


def experiment(scope, prior, *, policy, frames, seed, save_frames=None, calibration=None, survey=SURVEY,
               defocus_bracketing=False, max_empty_surveys=0, faint_thin_trigger=False):
    """Operator-only code. This function sees no specimen file or Truth object."""
    elapsed_start = scope.t
    records, observations, measurements = [], [], []
    estimate = prior.copy()
    reported = estimate
    records.append((0.0, reported, 0, "prior", None))
    positions = fields(seed, frames, 1.45e-6 if policy == "active" else 0.65e-6)
    # Physics layer affects only the *reported* distribution; acquisition
    # decisions (estimate / stopping) keep using raw apparent diameters.
    inverter = _physics_inverter(calibration)
    reported_kwargs = _reported_kwargs(calibration)
    targets, detection_count, retries = [], 0, 0
    bracket_state = None  # {"offset", "recipe", "idx"} while a bracket retry is pending
    empty_surveys = 0  # consecutive surveys nominating no target (survey-burn guard)
    faint = False  # last measure frame produced only sub-floor detections
    # max_empty_surveys>0 (opt-in, --max-empty-surveys): after that many
    # consecutive empty surveys, force a BALANCED field frame instead of
    # another survey. Archived behaviour (0) surveyed until the last frame
    # (e.g. S1/S18/S20: 11 surveys, 0 targets, 1 field).
    for ix in range(1, frames + 1):
        offset = (0.0, 0.0)
        if policy == "active" and defocus_bracketing and bracket_state is not None:
            event, xy = "target", None
            offset = bracket_state["offset"]
            optics = next_bracket_optics(bracket_state["recipe"], bracket_state["idx"])
        elif policy == "active" and targets:
            event, xy, offset = "target", None, targets.pop(0)
            optics = choose_optics(estimate, retries > 0,
                                   faint=faint_thin_trigger and faint)
            if defocus_bracketing:
                bracket_state = {"offset": offset, "recipe": optics, "idx": 0}
        elif (policy == "active" and ix < frames
              and not (max_empty_surveys and empty_surveys >= max_empty_surveys)):
            event, xy, optics = "survey", next(positions), survey
        else:
            event, xy, optics = "field", next(positions), BALANCED
        frame = acquire(scope, xy, optics, offset)
        elapsed = scope.t - elapsed_start
        if event == "survey":
            targets = scout_targets(frame.data, frame.dx * 1e9)[:2]
            retries = 0
            empty_surveys = 0 if targets else empty_surveys + 1
        else:
            empty_surveys = 0  # any measure frame resets the survey-burn counter
            tubes = measure(frame.data, frame.dx * 1e9, optics=optics, physics=inverter)
            if tubes:
                faint = max(t.confidence for t in tubes) < 0.6
            observations.append(tubes)
            detection_count += len(tubes)
            estimate = update(prior, observations)
            reported = update(prior, observations, **reported_kwargs) if calibration else estimate
            if tubes:
                targets = []  # new survey rather than measuring the same object twice
                bracket_state = None
            else:
                retries += 1
                if defocus_bracketing and event == "target" and bracket_state is not None:
                    bracket_state["idx"] += 1
                    recipe = _RECIPE_NAMES.get(bracket_state["recipe"])
                    if recipe is None or bracket_state["idx"] >= len(DEFOCUS_BRACKETS[recipe]):
                        bracket_state = None  # bracket exhausted: fall back to normal flow
            for tube in tubes:
                measurements.append({
                    "frame": ix, "time_s": elapsed, "pixel_nm": frame.dx * 1e9,
                    "stage_x_um": frame.console["obs.stage_x"] * 1e6,
                    "stage_y_um": frame.console["obs.stage_y"] * 1e6,
                    "shift_x_nm": offset[0] * 1e9, "shift_y_nm": offset[1] * 1e9,
                    "calibrated_diameter_nm": _calibrated_width(tube, calibration)
                    if calibration else "",
                    "used_in_distribution": not calibration or tube.confidence >= calibration["confidence_floor"],
                    **asdict(tube),
                })
        records.append((elapsed, reported, detection_count, event, optics))
        if save_frames is not None:
            np.savez_compressed(save_frames / f"frame-{ix:02}.npz", image=frame.data,
                                pixel_nm=frame.dx * 1e9, elapsed_s=elapsed, event=event)
        count = sum(bool(field) for field in observations)
        if policy == "active" and count >= 4 and detection_count >= 8 and all(observations[-2:]):
            # Only stop after two successive successful fields stabilize the CDF.
            q0, q1, q2 = (update(prior, observations[:k]) for k in (-2, -1, len(observations)))
            if max(np.abs(q1-q0).mean(), np.abs(q2-q1).mean()) < 0.08:
                break
    return reported, records, measurements


def open_specimen(path, n, seed):
    """Load the specimen into the simulator; pass only the operator API and log downstream."""
    import temtwin
    specimen = path.read_text()
    scope, _ = temtwin.open(f"{path.parent.name}-{path.stem}", samples=[specimen], n=n, seed=seed)
    return scope, reactor_log(specimen.splitlines()[0])


def write_csv(path, rows, columns):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--split", choices=("train", "eval", "test"), default="eval")
    parser.add_argument("--samples", nargs="+", help="sample IDs, e.g. S4 S12 S19")
    parser.add_argument("--policies", nargs="+", choices=("active", "fixed", "prior"), default=["active", "fixed"])
    parser.add_argument("--frames", type=int, default=8, help="maximum frames per sample")
    parser.add_argument("--pixels", type=int, default=384)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--calibration", type=Path, help="training-only width calibration JSON")
    parser.add_argument("--no-score", action="store_true", help="keep target specimen geometry out of scoring")
    parser.add_argument("--defocus-bracketing", action="store_true",
                        help="experimental: retry empty targets at bracketed defoci (default off)")
    parser.add_argument("--max-empty-surveys", type=int, default=0,
                        help="force a field frame after this many consecutive target-less surveys "
                             "(0 = legacy survey-until-last-frame behaviour)")
    parser.add_argument("--faint-thin-trigger", action="store_true",
                        help="opt-in: use THIN optics on targets following sub-floor-only detections")
    args = parser.parse_args()
    if args.frames < 1 or args.pixels < 64:
        parser.error("use at least one frame and 64 detector pixels")
    paths = sorted((args.data / args.split).glob("S*.toml"), key=lambda p: int(p.stem[1:]))
    if args.samples:
        paths = [p for p in paths if p.stem in args.samples]
        missing = set(args.samples) - {p.stem for p in paths}
        if missing:
            parser.error(f"unknown samples: {', '.join(sorted(missing))}")
    if not paths:
        parser.error(f"no specimens in {args.data / args.split}")
    model = fit_prior(args.data / "train")
    print(f"Prior training leave-one-out W1 = {model['loo_w1_nm']:.3f} nm", flush=True)
    calibration = None
    if args.calibration:
        cfg = json.loads(args.calibration.read_text())
        calibration = {key: cfg[key] for key in ("strength", "offset_nm", "confidence_floor")}
        physics_cfg = cfg.get("physics") or {}
        if physics_cfg.get("use_physics_widths", cfg.get("use_physics_widths", False)):
            calibration["use_physics_widths"] = True
            calibration["ctf"] = physics_cfg.get("ctf", {})
            if physics_cfg.get("visibility", True):
                calibration["visibility"] = VisibilityModel(
                    **physics_cfg.get("visibility_params", {}))
            calibration["length_bias"] = bool(physics_cfg.get("length_bias", False))
            if physics_cfg.get("max_visibility_weight") is not None:
                calibration["max_visibility_weight"] = physics_cfg["max_visibility_weight"]
            for key in ("weighting", "min_ess_fraction", "field_mass_cap"):
                if physics_cfg.get(key) is not None:
                    calibration[key] = physics_cfg[key]
    args.out.mkdir(parents=True, exist_ok=True)
    trace, all_measurements, archives = [], [], {policy: {} for policy in args.policies}
    for path in paths:
        target = None if args.no_score else reference_quantiles(path)
        # This is the only specimen metadata available to the policy.
        with path.open() as stream:
            log = reactor_log(stream.readline())
        prior = predict_prior(model, log)
        for policy in args.policies:
            t0 = time.monotonic()
            if policy == "prior":
                distribution, records, measured = prior, [(0, prior, 0, "prior", None)], []
            else:
                scope, _ = open_specimen(path, args.pixels, args.seed)
                save_frames = None
                if args.save_frames:
                    save_frames = args.out / policy / path.stem
                    save_frames.mkdir(parents=True, exist_ok=True)
                distribution, records, measured = experiment(
                    scope, prior, policy=policy, frames=args.frames, seed=args.seed,
                    save_frames=save_frames, calibration=calibration,
                    defocus_bracketing=args.defocus_bracketing,
                    max_empty_surveys=args.max_empty_surveys,
                    faint_thin_trigger=args.faint_thin_trigger,
                )
            archives[policy][path.stem] = distribution
            for number, (elapsed, q, count, event, optics) in enumerate(records):
                trace.append(dict(sample=path.stem, policy=policy, frame=number, event=event,
                                  instrument_s=elapsed, detections=count,
                                  w1_nm="" if target is None else float(np.abs(q-target).mean()),
                                  **(asdict(optics) if optics else {})))
            for tube in measured:
                all_measurements.append({"sample": path.stem, "policy": policy, **tube})
            score = "" if target is None else f", W1 {trace[-1]['w1_nm']:.3f} nm"
            print(f"{path.stem:>3} {policy:6} {len(records)-1:2} frames, {records[-1][0]:5.1f} instrument s, "
                  f"{records[-1][2]:2} detections{score} ({time.monotonic()-t0:.1f} wall s)", flush=True)
            np.savez_compressed(args.out / f"{policy}.npz", **archives[policy])
            write_csv(args.out / "trace.csv", trace, ["sample", "policy", "frame", "event", "instrument_s",
                      "detections", "w1_nm", "magnification", "exposure_s", "defocus_nm", "c2_dial",
                      "voltage_v", "cs_mm"])
            write_csv(args.out / "tubes.csv", all_measurements, ["sample", "policy", "frame", "time_s",
                       "pixel_nm", "stage_x_um", "stage_y_um", "shift_x_nm", "shift_y_nm", "diameter_nm",
                       "apparent_diameter_nm", "physics_diameter_nm", "ctf_correction_nm",
                       "detection_probability", "magnification", "defocus_nm", "exposure_s",
                       "calibrated_diameter_nm", "used_in_distribution", "visible_length_nm",
                       "length_censored", "confidence", "x_px", "y_px", "angle_deg"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
