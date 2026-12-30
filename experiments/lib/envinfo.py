"""Git state, library versions, hardware, nvidia-smi and the shared resources (links to another
checkout, state of the OpenPCDet patch), recorded in every result file."""
from __future__ import annotations

import importlib
import os
import platform
import subprocess
import sys
from pathlib import Path

from experiments.lib.paths import CHECKPOINTS_DIR, OPENPCDET_ROOT, PROJECT_ROOT

LIBRARIES = ("numpy", "scipy", "torch", "spconv", "cumm", "numba", "pcdet", "open3d",
             "matplotlib", "pandas", "yaml", "nuscenes", "motmetrics")


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                             timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


RESULT_DIRS = ("results/",)   # where runs write; untracked files there do not make the code dirty


def git_info(repo: Path = PROJECT_ROOT) -> dict:
    """{"commit", "dirty", "dirty_files", "untracked_results"}; commit is None when `repo` is not a
    git checkout.

    dirty = a tracked file is modified, or an untracked, not ignored file exists outside the result
    folders (git status --porcelain). Untracked result files (the runs' own output) are listed in
    `untracked_results` instead; they say nothing about the code that ran."""
    commit = _git(repo, "rev-parse", "HEAD")
    status = _git(repo, "status", "--porcelain")
    lines = status.splitlines() if status else []
    # "XY path"; the leading blank of " M path" may have been stripped from the first line
    entries = [(ln.startswith("??"), ln[2:].lstrip()) for ln in lines]
    results = [path for untracked, path in entries if untracked and path.startswith(RESULT_DIRS)]
    code = [path for untracked, path in entries if not (untracked and path.startswith(RESULT_DIRS))]
    return {"commit": commit, "dirty": bool(code) if status is not None else None,
            "dirty_files": code[:50], "untracked_results": results[:50]}


def library_versions(names=LIBRARIES) -> dict:
    """Version string per library, or None when it is not installed. torch is imported first
    because the compiled pcdet ops need its DLLs on Windows."""
    out = {}
    for name in names:
        try:
            mod = importlib.import_module(name)
        except Exception:  # noqa: BLE001  (broken optional installs must not stop a run)
            out[name] = None
            continue
        out[name] = str(getattr(mod, "__version__", "unknown"))
    return out


def cuda_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"available": False}
    if not torch.cuda.is_available():
        return {"available": False, "torch_cuda": torch.version.cuda}
    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": props.name,
        "total_memory_mib": props.total_memory // 2**20,
        "capability": f"{props.major}.{props.minor}",
    }


NVIDIA_FIELDS = ("name", "driver_version", "memory.used", "memory.total", "utilization.gpu", "temperature.gpu")

# resources the experiments read that are not versioned with the code and may be links to the main
# checkout (the experiments worktree, experiments/README.md "Code version and shared resources")
SHARED = ("OpenPCDet", "checkpoints", "data/raw/training", "data/raw/testing")
PATCH_FILE = PROJECT_ROOT / "deploy" / "openpcdet_windows_fixes.patch"


def nvidia_smi() -> dict | None:
    """The GPU state when the run starts (nvidia-smi --query-gpu, one dict per GPU, values as
    printed, memory in MiB); None without nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(NVIDIA_FIELDS)}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    gpus = [dict(zip(NVIDIA_FIELDS, (v.strip() for v in line.split(",")), strict=False))
            for line in out.splitlines() if line.strip()]
    return {"gpus": gpus}


def shared_resources(root: Path = PROJECT_ROOT, names=SHARED) -> dict:
    """For each shared resource: whether it exists, whether it is a link (symlink or Windows
    junction) and where it really is. A link means another checkout's copy is used."""
    out = {}
    for name in names:
        path = root / name
        real = os.path.realpath(path)
        out[name] = {"exists": path.exists(), "link": os.path.normcase(real) != os.path.normcase(os.path.abspath(path)),
                     "target": real}
    return out


def openpcdet_patch(repo: Path = OPENPCDET_ROOT, patch: Path = PATCH_FILE) -> dict:
    """Whether the project's OpenPCDet patch is applied to `repo`: "applied" (it reverses cleanly),
    "not_applied" (it applies cleanly), otherwise "unknown" (partly applied or changed)."""
    if not patch.exists() or not (repo / ".git").exists():
        return {"state": "unknown", "patch": str(patch), "reason": "no patch file or no OpenPCDet git checkout"}

    def check(*args) -> bool:
        try:
            subprocess.run(["git", "-C", str(repo), "apply", "--check", *args, str(patch)],
                           capture_output=True, text=True, timeout=60, check=True)
            return True
        except (OSError, subprocess.SubprocessError):
            return False

    state = "applied" if check("--reverse") else "not_applied" if check() else "unknown"
    return {"state": state, "patch": patch.name}


def environment() -> dict:
    """Everything except the experiment-specific part of a result file's metadata."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git": git_info(PROJECT_ROOT),
        "openpcdet_git": git_info(OPENPCDET_ROOT),
        "libraries": library_versions(),
        "cuda": cuda_info(),
        "nvidia_smi": nvidia_smi(),
        "shared_resources": shared_resources(),
        "openpcdet_patch": openpcdet_patch(),
    }


def available_weights(cfg_dir: Path = OPENPCDET_ROOT / "tools" / "cfgs" / "kitti_models",
                      ckpt_dir: Path = CHECKPOINTS_DIR) -> dict:
    """KITTI model configs and the local checkpoint files whose name starts with the config name
    (e.g. pointpillar.yaml -> pointpillar_7728.pth). The name match is a convention, not a check
    that the weights belong to that config; loading them is the real check."""
    ckpts = sorted(p.name for p in ckpt_dir.glob("*.pth")) if ckpt_dir.exists() else []
    out = {}
    for cfg in sorted(cfg_dir.glob("*.yaml")):
        out[cfg.stem] = [c for c in ckpts if c.rsplit("_", 1)[0] == cfg.stem]
    return out
