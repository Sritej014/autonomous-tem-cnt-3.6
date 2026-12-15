"""
Run the CNT characterization agent.

Usage examples:
  # Real temtwin (requires built temtwin python package)
  python run.py --scene /path/to/sample.toml --out result.npz

  # Smoke test on synthetic frames (no tem_sim build needed)
  python run.py --synthetic --out synthetic_result.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agent import AgentConfig, run_characterization, score_against_truth


def run_synthetic(out: str | None):
    """Smoke test without tem_sim: synthetic frames with known diameters."""
    from synthetic_scope import SyntheticScope
    rng = np.random.default_rng(7)
    true_diams = np.concatenate([
        rng.normal(1.2, 0.15, 60),
        rng.normal(2.8, 0.25, 40),
    ])
    true_diams = np.clip(true_diams, 0.5, 8.0)
    scope = SyntheticScope(true_diameters_nm=true_diams, seed=1)
    cfg = AgentConfig(max_measurements=6, min_measurements=2)
    result = run_characterization(scope, None, cfg)
    # score against known truth
    from agent import distribution_distance_nm
    result["synthetic_true_diameters_nm"] = [float(x) for x in true_diams]
    result["synthetic_w1_nm"] = distribution_distance_nm(result["diameters_nm"], true_diams)
    _save(result, out)
    print(json.dumps({
        "n_tubes": result["n_tubes"],
        "summary": result.get("summary"),
        "synthetic_w1_nm": result["synthetic_w1_nm"],
        "elapsed_instrument_s": result["elapsed_instrument_s"],
    }, indent=2))


def run_tem(scene: str, out: str | None, samples: list[str] | None = None):
    import temtwin
    sample_texts = [Path(s).read_text() for s in (samples or [])]
    if sample_texts:
        scope, truth = temtwin.open(scene, samples=sample_texts)
    else:
        # scene can be a built-in name or a path-like sample loaded via samples
        p = Path(scene)
        if p.exists():
            scope, truth = temtwin.open(p.stem, samples=[p.read_text()])
        else:
            scope, truth = temtwin.open(scene)
    cfg = AgentConfig()
    result = run_characterization(scope, truth, cfg)
    # score against ground truth visible in current loaded specimen
    try:
        result["truth_score"] = score_against_truth(result["diameters_nm"], truth, -2e-6, -2e-6, 2e-6, 2e-6)
    except Exception as e:
        result["truth_score_error"] = str(e)
    _save(result, out)
    print(json.dumps({
        "n_tubes": result["n_tubes"],
        "summary": result.get("summary"),
        "truth_score": result.get("truth_score"),
        "elapsed_instrument_s": result["elapsed_instrument_s"],
    }, indent=2))


def _save(result: dict, out: str | None):
    if not out:
        return
    p = Path(out)
    if p.suffix == ".npz":
        np.savez(p, diameters_nm=np.array(result["diameters_nm"], dtype=float),
                 lengths_nm=np.array(result["lengths_nm"], dtype=float))
    elif p.suffix == ".json":
        p.write_text(json.dumps(result, indent=2))
    else:
        p.write_text(json.dumps(result, indent=2))
    print(f"saved: {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", help="temtwin scene name or sample TOML path")
    ap.add_argument("--samples", nargs="*", help="additional sample TOML files to load")
    ap.add_argument("--out", help="output .json or .npz")
    ap.add_argument("--synthetic", action="store_true", help="run synthetic smoke test (no tem_sim)")
    args = ap.parse_args()
    if args.synthetic:
        run_synthetic(args.out)
    elif args.scene:
        run_tem(args.scene, args.out, args.samples)
    else:
        ap.error("provide --scene or --synthetic")


if __name__ == "__main__":
    main()
