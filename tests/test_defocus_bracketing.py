"""Unit tests for the opt-in defocus bracketing helper in solution/agent.py.

Loaded under a unique module name because solution/agent.py and the
top-level synthetic agent.py share the module name ``agent``.
"""
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOLUTION = ROOT / "solution"
sys.path.insert(0, str(SOLUTION))

_spec = importlib.util.spec_from_file_location("solution_agent", SOLUTION / "agent.py")
assert _spec is not None and _spec.loader is not None
sol_agent = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sol_agent  # dataclasses look up sys.modules[cls.__module__]
_spec.loader.exec_module(sol_agent)


def test_next_bracket_optics_walks_underfocus_brackets():
    assert sol_agent.next_bracket_optics(sol_agent.THIN, 0).defocus_nm == -28.0
    assert sol_agent.next_bracket_optics(sol_agent.THIN, 1).defocus_nm == -42.0
    assert sol_agent.next_bracket_optics(sol_agent.THIN, 2).defocus_nm == -77.5
    # Index clamps at the end of the bracket instead of overrunning.
    assert sol_agent.next_bracket_optics(sol_agent.THIN, 99).defocus_nm == -77.5
    assert sol_agent.next_bracket_optics(sol_agent.BALANCED, 1).defocus_nm == -77.5
    assert sol_agent.next_bracket_optics(sol_agent.WIDE, 2).defocus_nm == -180.0


def test_next_bracket_optics_preserves_other_fields_and_custom_optics():
    out = sol_agent.next_bracket_optics(sol_agent.WIDE, 1)
    assert (out.magnification, out.exposure_s, out.c2_dial) == (
        sol_agent.WIDE.magnification, sol_agent.WIDE.exposure_s, sol_agent.WIDE.c2_dial)
    custom = replace(sol_agent.BALANCED, defocus_nm=-999.0)
    assert sol_agent.next_bracket_optics(custom, 2) is custom
    # All bracket defoci are underfocus (negative) by construction.
    assert all(df < 0 for seq in sol_agent.DEFOCUS_BRACKETS.values() for df in seq)
