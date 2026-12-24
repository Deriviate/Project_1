import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import election as project  # noqa: E402


def test_cleaning_removes_all_missing_values():
    train, test = project.load_data()
    assert not train[project.FEATURES].isna().any().any()
    assert not test[project.FEATURES].isna().any().any()


def test_model_beats_the_baseline():
    train, test = project.load_data()
    results = project.evaluate(train, test, depths=(5,))
    baseline = (test[project.TARGET] == train[project.TARGET].mode()[0]).mean()
    assert results["test"][0] > baseline
