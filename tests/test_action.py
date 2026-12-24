"""The composite GitHub Action must install this package from its own checkout.

``tcp-prioritize`` is not on PyPI, and ``pip install -e .`` installs whatever
repository the workflow runs in, so neither installs this package for users.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ACTION_DIR = ROOT / ".github" / "actions" / "tcp-action"


def _install_step() -> str:
    action = yaml.safe_load((ACTION_DIR / "action.yml").read_text())
    steps = [s for s in action["runs"]["steps"] if s.get("name") == "Install tcp"]
    assert len(steps) == 1
    return steps[0]["run"]


def test_action_installs_package_from_its_own_checkout() -> None:
    run = _install_step()
    assert '"$GITHUB_ACTION_PATH/../../.."' in run
    package_root = (ACTION_DIR / ".." / ".." / "..").resolve()
    pyproject = tomllib.loads((package_root / "pyproject.toml").read_text())
    assert pyproject["project"]["name"] == "tcp"


def test_action_does_not_install_unrelated_packages() -> None:
    run = _install_step()
    assert "tcp-prioritize" not in run
    assert "-e ." not in run
