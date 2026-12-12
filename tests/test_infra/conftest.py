"""Fixtures of the task tests (test_tasks.py, test_tasks_hints.py)."""
from argparse import Namespace

import numpy as np
import pytest

import pipeline.session_builder
import tests.fakes
import verification.paths
from infra import worker_detector
from infra.settings import get_settings
from tests.model_registry import use_registry
from verification import cache

FRAMES = 12


@pytest.fixture
def env(tmp_path, monkeypatch):
    folder = tmp_path / "drive"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for i in range(FRAMES):
        rng.uniform(-20, 20, (300, 4)).astype("<f4").tofile(folder / f"{i:06d}.bin")
    results = tmp_path / "results"
    monkeypatch.setattr(verification.paths, "RESULTS_DIR", results)
    monkeypatch.setattr(pipeline.session_builder, "RESULTS_DIR", results)
    monkeypatch.setenv("LAL_WORKER_DETECTOR_FACTORY", "tests.fakes:FakeDetector")
    monkeypatch.setattr(cache, "_warned", set())
    use_registry(monkeypatch)                     # fake_a (default), fake_b, fake_missing (no weights)
    worker_detector.reset()
    tests.fakes.LOADS = 0
    yield Namespace(folder=folder, results=results)
    worker_detector.reset()
    get_settings.cache_clear()
