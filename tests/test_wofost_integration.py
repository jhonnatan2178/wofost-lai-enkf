"""Runs WOFOST itself. Needs network on the first run (crop parameters come from GitHub)."""
import numpy as np
import pytest
import yaml

pytest.importorskip("pcse")
from wofost_enkf.assimilate import run_ensemble  # noqa: E402


@pytest.mark.integration
def test_open_loop_ensemble_runs():
    cfg = yaml.safe_load(open("configs/winter_wheat_nl.yaml"))
    rng = np.random.default_rng(0)
    out = run_ensemble(cfg, [{"TDWI": 50.0}, {"TDWI": 80.0}], None, rng)
    assert len(out["summary"]) == 2
    assert (out["summary"]["TWSO"] > 1000).all()
