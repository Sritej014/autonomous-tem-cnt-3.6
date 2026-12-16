"""Tests for the opt-in faint-THIN trigger and kernel selection in prior.py."""
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOLUTION = ROOT / "solution"
sys.path.insert(0, str(SOLUTION))

_spec = importlib.util.spec_from_file_location("solution_agent", SOLUTION / "agent.py")
assert _spec is not None and _spec.loader is not None
sol_agent = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sol_agent
_spec.loader.exec_module(sol_agent)


@dataclass
class FakeTube:
    diameter_nm: float = 2.0
    physics_diameter_nm: float = 2.0
    confidence: float = 0.55
    visible_length_nm: float = 15.0
    length_censored: bool = False
    pixel_nm: float = 0.1176
    exposure_s: float = 2.0


class FakeScope:
    def __init__(self):
        self.t = 0.0

    def set(self, controls):
        pass

    def move_to(self, x, y, dt=0.1):
        self.t += dt

    def acquire(self, exposure):
        self.t += exposure
        return SimpleNamespace(
            data=np.zeros((64, 64)), dx=1e-9,
            console={"obs.stage_x": 0.0, "obs.stage_y": 0.0})


def _target_mags(monkeypatch, **kw):
    calls = {"n": 0}

    def measure(*a, **k):
        calls["n"] += 1
        return [FakeTube()] if calls["n"] == 1 else []

    monkeypatch.setattr(sol_agent, "scout_targets", lambda *a, **k: [(0.0, 0.0)])
    monkeypatch.setattr(sol_agent, "measure", measure)
    prior = np.linspace(0.5, 5.0, 1000)  # q30=1.85 (>1.6), median 2.75 -> BALANCED
    _, records, _ = sol_agent.experiment(
        FakeScope(), prior, policy="active", frames=6, seed=19, **kw)
    return [r[4].magnification for r in records if r[3] == "target"]


def test_faint_trigger_off_stays_balanced(monkeypatch):
    assert _target_mags(monkeypatch)[:2] == [120_000, 120_000]


def test_faint_trigger_selects_thin_after_subfloor_detections(monkeypatch):
    assert _target_mags(monkeypatch, faint_thin_trigger=True)[:2] == [120_000, 170_000]


def test_choose_optics_faint_beats_median_rule():
    dist = np.linspace(0.5, 20.0, 1000)  # median >6 would pick WIDE
    assert sol_agent.choose_optics(dist, retry=False, faint=True) is sol_agent.THIN
    assert sol_agent.choose_optics(dist, retry=True, faint=True) is sol_agent.WIDE
