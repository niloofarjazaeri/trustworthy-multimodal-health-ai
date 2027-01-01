import json

import pytest

from healthai import experiment
from healthai.report import END, START, report
from healthai.simulate import simulate


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    simulate(root / "data", subjects=15, minutes=1)
    models = ["fusion_lmu", "fusion_lmu+drop"]
    experiment.run(root / "data", root / "out", models, seeds=[0, 1], epochs=1)
    return root


def test_simulated_results_never_reach_the_readme(finished, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"a {START} keep {END} b")
    tables = report(finished / "out", tmp_path / "results", readme)
    assert "keep" in readme.read_text() and not (tmp_path / "results").exists()
    assert len(tables["uncertainty"]) == 15 * 2 * len(experiment.SCENARIOS)


def test_complete_real_run_fills_the_readme(finished, tmp_path):
    cfg_path = finished / "out" / "config.json"
    original = cfg_path.read_text()
    cfg_path.write_text(json.dumps({**json.loads(original), "simulated": False}))
    try:
        readme = tmp_path / "README.md"
        readme.write_text(f"before\n{START}\nPLACEHOLDER\n{END}\nafter")
        report(finished / "out", tmp_path / "results", readme)
    finally:
        cfg_path.write_text(original)
    text = readme.read_text()
    assert text.startswith("before") and text.endswith("after") and "PLACEHOLDER" not in text
    assert "MAE ± SD" in text and (tmp_path / "results" / "coverage.png").exists()


def test_settings_cannot_change_mid_run(finished):
    with pytest.raises(ValueError, match="different models, epochs"):
        experiment.run(finished / "data", finished / "out", ["lmu"], seeds=[0, 1], epochs=2)
