"""Run metadata about shared resources (experiments/lib/envinfo.py): links to another checkout, the
state of the OpenPCDet patch, nvidia-smi."""
import os
import shutil
import subprocess
import sys

import pytest

from experiments.lib import envinfo


def make_link(link, target) -> None:
    """A Windows junction (no privilege needed) or a POSIX symlink."""
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        os.symlink(target, link, target_is_directory=True)


def test_shared_resources_tell_links_from_folders(tmp_path):
    main, work = tmp_path / "main", tmp_path / "work"
    (main / "OpenPCDet").mkdir(parents=True)
    (work / "checkpoints").mkdir(parents=True)
    make_link(work / "OpenPCDet", main / "OpenPCDet")
    out = envinfo.shared_resources(work, ("OpenPCDet", "checkpoints", "data/raw/training"))
    assert out["OpenPCDet"]["link"] is True and os.path.samefile(out["OpenPCDet"]["target"], main / "OpenPCDet")
    assert out["checkpoints"] == {**out["checkpoints"], "exists": True, "link": False}
    assert out["data/raw/training"]["exists"] is False


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_patch_state_is_applied_not_applied_or_unknown(tmp_path):
    repo, patch = tmp_path / "repo", tmp_path / "fix.patch"
    repo.mkdir()

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (repo / "a.txt").write_text("one\n")
    git("add", "a.txt")
    git("commit", "-qm", "base")
    (repo / "a.txt").write_text("two\n")
    patch.write_text(git("diff"))
    git("checkout", "-q", "--", "a.txt")
    assert envinfo.openpcdet_patch(repo, patch)["state"] == "not_applied"
    git("apply", str(patch))
    assert envinfo.openpcdet_patch(repo, patch)["state"] == "applied"
    (repo / "a.txt").write_text("something else\n")
    assert envinfo.openpcdet_patch(repo, patch)["state"] == "unknown"


def test_nvidia_smi_is_none_without_the_tool(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(envinfo.subprocess, "run", missing)
    assert envinfo.nvidia_smi() is None


def test_every_run_records_them():
    env = envinfo.environment()
    assert {"nvidia_smi", "shared_resources", "openpcdet_patch"} <= set(env)
    assert set(env["shared_resources"]) == set(envinfo.SHARED)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_untracked_results_do_not_make_the_code_dirty(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (repo / "code.py").write_text("x = 1\n")
    git("add", "code.py")
    git("commit", "-qm", "base")
    (repo / "results" / "E1").mkdir(parents=True)
    (repo / "results" / "E1" / "run.json").write_text("{}")
    info = envinfo.git_info(repo)
    assert info["dirty"] is False and info["untracked_results"] == ["results/"]
    (repo / "notes.py").write_text("y = 2\n")                    # untracked code outside results/
    assert envinfo.git_info(repo)["dirty"] is True
    (repo / "notes.py").unlink()
    (repo / "code.py").write_text("x = 2\n")                     # modified tracked file
    info = envinfo.git_info(repo)
    assert info["dirty"] is True and info["dirty_files"] == ["code.py"]
