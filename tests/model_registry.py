"""Model registries for the tests (docs/adr/0040).

    FAKE_REGISTRY                      tests/fake_models/registry.yaml: fake_a (default), fake_b, fake_missing
    use_registry(monkeypatch, path)    point LAL_DETECTOR_REGISTRY at `path` and forget cached settings
    write_registry(path, models)       a registry file for models made of arbitrary files
"""
from __future__ import annotations

from pathlib import Path

FAKE_REGISTRY = Path(__file__).with_name("fake_models") / "registry.yaml"


def use_registry(monkeypatch, path: Path = FAKE_REGISTRY, default: str | None = None) -> None:
    from detection import registry
    from infra.settings import get_settings

    monkeypatch.setenv("LAL_DETECTOR_REGISTRY", str(path))
    if default:
        monkeypatch.setenv("LAL_DEFAULT_DETECTOR", default)
    else:
        monkeypatch.delenv("LAL_DEFAULT_DETECTOR", raising=False)
    get_settings.cache_clear()
    registry.clear_cache()


def write_registry(path: Path, models: dict[str, tuple[Path, Path]], default: str | None = None,
                   score_threshold: float = 0.6, hint_min_score: float = 0.4) -> Path:
    """Registry with one entry per id -> (config, checkpoint); hashes recorded from the files now."""
    import yaml

    from verification import cache

    entries = [{"id": i, "name": f"Model {i}", "description": "", "config": str(c), "checkpoint": str(k),
                "classes": ["Car", "Pedestrian", "Cyclist"], "score_threshold": score_threshold,
                "hint_min_score": hint_min_score, "config_hash": cache.config_hash(c),
                "checkpoint_hash": cache.file_hash(k)} for i, (c, k) in models.items()]
    path.write_text(yaml.safe_dump({"default": default or next(iter(models)), "models": entries}), encoding="utf-8")
    return path
