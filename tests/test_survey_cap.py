"""Tests for the opt-in survey-burn cap in solution/agent.py experiment().

Fake-scope tests: scout always nominates nothing by default, reproducing
the archived S1/S18/S20 pattern (11 surveys, 0 targets, 1 last field).
Loaded under a unique module name (solution/agent.py vs top-level agent.py).
"""
import importlib.util
import sys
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


def _run(monkeypatch, scout, **kw):
    monkeypatch.setattr(sol_agent, "scout_targets", scout)
    monkeypatch.setattr(sol_agent, "measure", lambda *a, **k: [])
    prior = np.linspace(0.5, 5.0, 1000)
    _, records, _ = sol_agent.experiment(
        FakeScope(), prior, policy="active", frames=12, seed=19, **kw)
    return [r[3] for r in records[1:]]


def test_legacy_surveys_until_last_frame(monkeypatch):
    events = _run(monkeypatch, lambda *a, **k: [])
    assert events == ["survey"] * 11 + ["field"]


def test_cap_forces_field_after_max_empty_surveys(monkeypatch):
    events = _run(monkeypatch, lambda *a, **k: [], max_empty_surveys=3)
    assert events == (["survey"] * 3 + ["field"]) * 3


def test_successful_scout_resets_empty_counter(monkeypatch):
    calls = iter([[], [(0.0, 0.0)]])
    def scout(*a, **k):
        return next(calls, [])
    events = _run(monkeypatch, scout, max_empty_surveys=2)
    # survey(empty) -> survey(target queued) -> target -> survey(empty)
    # -> survey(empty, cap) -> forced field
    assert events[:6] == ["survey", "survey", "target", "survey", "survey", "field"]
