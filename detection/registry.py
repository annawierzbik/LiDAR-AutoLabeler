"""The detector models the application offers (docs/adr/0040). No torch import: the API and the cpu
workers read it too.

    reg = get_registry()                 # detection/registry.yaml, or LAL_DETECTOR_REGISTRY
    entry = reg.get("second")            # UnknownModel for an id not in the registry
    entry.available(), entry.reason()    # files present and equal to the recorded hashes
    reg.default                          # LAL_DEFAULT_DETECTOR, else the file's `default`

A model whose files are missing or differ is unavailable (with a reason); nothing here raises
because of it, so the application starts with any subset of the models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from detection.paths import PROJECT_ROOT

DEFAULT_REGISTRY = Path(__file__).with_name("registry.yaml")
UNKNOWN = "unknown"          # sessions whose model cannot be recovered (migration 0006)


class UnknownModel(KeyError):
    """A model id that is not in the registry."""

    def __str__(self) -> str:
        return f"unknown model '{self.args[0]}'"


@dataclass(frozen=True)
class ModelEntry:
    id: str
    name: str
    description: str
    config: Path
    checkpoint: Path
    classes: tuple[str, ...]
    score_threshold: float
    hint_min_score: float
    config_hash: str
    checkpoint_hash: str
    _state: dict = field(default_factory=dict, compare=False, repr=False)

    def _status(self) -> tuple[bool, str]:
        """(available, reason), computed from the files again whenever one changed (size, mtime)."""
        from verification import cache

        files = [self.checkpoint, *cache.config_files(self.config)]       # the config with its base configs
        stamp = tuple((p.stat().st_size, p.stat().st_mtime_ns) if p.is_file() else None for p in files)
        if self._state.get("stamp") != stamp:
            if stamp[1] is None:
                status = (False, "config missing")
            elif stamp[0] is None:
                status = (False, "weights missing")
            elif not config_matches(self.config, self.config_hash):
                status = (False, "config differs from the registry")
            elif cache.file_hash(self.checkpoint) != self.checkpoint_hash:
                status = (False, "weights differ from the registry")
            else:
                status = (True, "")
            self._state.update(stamp=stamp, status=status)
        return self._state["status"]

    def available(self) -> bool:
        return self._status()[0]

    def reason(self) -> str:
        return self._status()[1]

    @property
    def fingerprint(self) -> dict:
        """What a GPU worker publishes for the model and what a cache entry is judged by."""
        return {"detector_config_hash": self.config_hash, "checkpoint_hash": self.checkpoint_hash,
                "score_threshold": self.score_threshold}

    def view(self, default: str) -> dict:
        return {"id": self.id, "name": self.name, "description": self.description, "classes": list(self.classes),
                "score_threshold": self.score_threshold, "hint_min_score": self.hint_min_score,
                "default": self.id == default, "checkpoint_hash": self.checkpoint_hash}


class Registry:
    def __init__(self, entries: list[ModelEntry], default: str) -> None:
        self.entries = {e.id: e for e in entries}
        if len(self.entries) != len(entries):
            raise ValueError("duplicate model id in the registry")
        if default not in self.entries:
            raise ValueError(f"default model '{default}' is not in the registry")
        self.default = default

    def get(self, model_id: str | None) -> ModelEntry:
        """The entry of `model_id`; None means the default."""
        model_id = self.default if model_id is None else model_id
        try:
            return self.entries[model_id]
        except KeyError:
            raise UnknownModel(model_id) from None

    def __iter__(self):
        return iter(self.entries.values())

    def by_hashes(self, config_hash: str | None, checkpoint_hash: str | None) -> ModelEntry | None:
        """The entry with these recorded hashes (the model that made a cache entry or a session)."""
        return next((e for e in self if e.config_hash == config_hash and e.checkpoint_hash == checkpoint_hash), None)

    def name_of(self, model_id: str | None) -> str | None:
        if model_id is None:
            return None
        if model_id == UNKNOWN:
            return "unknown model"
        e = self.entries.get(model_id)
        return e.name if e else model_id


def config_matches(cfg_file: Path, recorded: str) -> bool:
    """Whether the config (with its base configs) is the recorded one, whatever its line endings:
    `verification.cache.config_hash` hashes the bytes, and the same OpenPCDet config has CRLF
    endings in a Windows checkout and LF in the Linux image (docs/adr/0040)."""
    import hashlib

    from verification import cache

    if cache.config_hash(cfg_file) == recorded:
        return True
    files = cache.config_files(cfg_file)
    to_lf = lambda b: b.replace(b"\r\n", b"\n")                      # noqa: E731
    to_crlf = lambda b: to_lf(b).replace(b"\n", b"\r\n")             # noqa: E731
    for convert in (to_lf, to_crlf):
        h = hashlib.sha256()
        for f in files:
            h.update(f.name.encode())
            h.update(convert(f.read_bytes()) if f.is_file() else b"<missing>")
        if h.hexdigest()[:16] == recorded:
            return True
    return False


def _resolve(p: str, root: Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else root / path


def load_registry(path: Path | str = DEFAULT_REGISTRY, default: str | None = None,
                  root: Path = PROJECT_ROOT) -> Registry:
    """Read a registry file; relative paths in it are relative to `root` (the repository)."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    entries = []
    for m in data["models"]:
        entries.append(ModelEntry(
            id=str(m["id"]), name=str(m["name"]), description=str(m.get("description", "")),
            config=_resolve(m["config"], root), checkpoint=_resolve(m["checkpoint"], root),
            classes=tuple(m["classes"]), score_threshold=float(m["score_threshold"]),
            hint_min_score=float(m["hint_min_score"]), config_hash=str(m["config_hash"]),
            checkpoint_hash=str(m["checkpoint_hash"])))
    return Registry(entries, default or data["default"])


@lru_cache
def _cached(path: str, default: str | None) -> Registry:
    return load_registry(path, default)


def get_registry() -> Registry:
    """The registry of the settings (LAL_DETECTOR_REGISTRY, LAL_DEFAULT_DETECTOR)."""
    from infra.settings import get_settings

    s = get_settings()
    return _cached(str(s.detector_registry or DEFAULT_REGISTRY), s.default_detector)


def clear_cache() -> None:
    """Forget loaded registries (tests that change the settings)."""
    _cached.cache_clear()
