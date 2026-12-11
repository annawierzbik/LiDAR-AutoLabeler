"""The per-model detector fingerprints in Redis (docs/adr/0040; marker `worker`: the Redis of
docker-compose.db.yml): one key per available model, with a TTL, kept alive by a heartbeat, gone
when the heartbeat stops. The fake registry (tests/fake_models) has two available models."""
from __future__ import annotations

import time

import pytest

from tests.model_registry import use_registry
from tests.test_worker.test_celery_worker import REDIS_URL

pytestmark = [pytest.mark.worker]


@pytest.fixture
def celery_mode(monkeypatch):
    import redis

    import infra.worker_detector as wd
    from infra.settings import get_settings

    use_registry(monkeypatch)
    monkeypatch.setenv("LAL_JOB_QUEUE", "celery")
    monkeypatch.setenv("LAL_REDIS_URL", REDIS_URL)
    get_settings.cache_clear()
    r = redis.Redis.from_url(REDIS_URL)

    def clear():
        for k in r.scan_iter(f"{wd.FINGERPRINT_KEY}:*"):
            r.delete(k)

    clear()
    yield wd, r
    clear()
    get_settings.cache_clear()


def test_each_available_model_has_a_fingerprint_that_expires_without_a_heartbeat(celery_mode):
    from detection.registry import get_registry

    wd, r = celery_mode
    assert wd.published_fingerprints() == {}
    assert all(m["available"] is None for m in wd.availability())                 # no GPU worker yet
    fps = wd.publish_fingerprints(ttl=0.5)
    reg = get_registry()
    assert fps == {m: reg.get(m).fingerprint for m in ("fake_a", "fake_b")}       # not fake_missing
    assert wd.published_fingerprints() == fps
    assert 0 < r.pttl(f"{wd.FINGERPRINT_KEY}:fake_b") <= 500
    assert wd.published_fingerprint("fake_b") == fps["fake_b"] and wd.published_fingerprint("fake_missing") is None
    assert {m["id"]: m["available"] for m in wd.availability()} == {"fake_a": True, "fake_b": True,
                                                                    "fake_missing": False}
    time.sleep(0.7)
    assert wd.published_fingerprints() == {} and not list(r.scan_iter(f"{wd.FINGERPRINT_KEY}:*"))


def test_a_fingerprint_that_differs_from_the_registry_is_not_the_model(celery_mode):
    import json

    wd, r = celery_mode
    r.set(f"{wd.FINGERPRINT_KEY}:fake_a", json.dumps({"detector_config_hash": "other", "checkpoint_hash": "x",
                                                      "score_threshold": 0.6}), px=5000)
    assert wd.published_fingerprint("fake_a") is None


def test_a_heartbeat_keeps_them_until_the_worker_stops(celery_mode):
    wd, _ = celery_mode
    beat = wd.start_fingerprint_heartbeat(ttl=0.6)
    try:
        time.sleep(1.8)                                                   # three TTLs
        assert sorted(wd.published_fingerprints()) == ["fake_a", "fake_b"]   # refreshed every 0.2 s
    finally:
        beat.stop.set()                                                   # the worker stops
        beat.join(2)
    time.sleep(0.8)
    assert wd.published_fingerprints() == {}
