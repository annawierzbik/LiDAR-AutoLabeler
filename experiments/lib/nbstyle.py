"""Shared style and I/O of the result notebooks (notebooks/10_detectors, 20_tracking, 30_effort,
99_results_overview). Notebooks only read saved result files; nothing here runs a model or a GPU.

* Data source: the `results/` folder of the experiments worktree (where the runs wrote their files),
  `C:/Users/aniaw/LiDAR-AutoLabeler-exp/results` by default, i.e. the sibling folder
  `LiDAR-AutoLabeler-exp` of this repository; override with the environment variable
  `LIDAR_EXP_RESULTS`. The main repository's `results/` (older E0 runs) is used only through
  `MAIN_RESULTS`, and a notebook says so where it does.
* Output: figures as PDF in `figures/`, LaTeX tables (booktabs, experiments.lib.report) in `tables/`.
* `provenance(runs)` lists run id, code version (git describe / commit, dirty flag) and split of every
  file a notebook uses; each notebook prints it next to the numbers.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

from experiments.lib.paths import PROJECT_ROOT
from experiments.lib.report import latex_table

EXP_RESULTS = Path(os.environ.get("LIDAR_EXP_RESULTS", PROJECT_ROOT.parent / "LiDAR-AutoLabeler-exp" / "results"))
MAIN_RESULTS = PROJECT_ROOT / "results"
FIGURES = PROJECT_ROOT / "figures"
TABLES = PROJECT_ROOT / "tables"

CLASSES = ("Car", "Pedestrian", "Cyclist")
# fixed categorical order; a colour follows the entity, never its rank
CLASS_COLORS = {"Car": "#2a78d6", "Pedestrian": "#eb6834", "Cyclist": "#1baf7a"}
MODEL_COLORS = {"clean_666": "#2a78d6", "clean_1": "#2a78d6", "full_666": "#eb6834", "zoo": "#1baf7a",
                "second": "#8a5cd6", "pv_rcnn": "#c2417a", "voxel_rcnn_car": "#6b7280"}
MODEL_LABELS = {"clean_666": "PointPillars czysty (ziarno 666)", "clean_1": "PointPillars czysty (ziarno 1)",
                "full_666": "PointPillars pełny (ziarno 666)", "zoo": "PointPillars zoo",
                "second": "SECOND (zoo)", "pv_rcnn": "PV-RCNN (zoo)", "voxel_rcnn_car": "Voxel R-CNN Car (zoo)"}
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"


def apply() -> None:
    """Matplotlib defaults: thin marks, recessive grid and axes, no top/right spines."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.figsize": (6.0, 3.4), "figure.dpi": 110, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 2.0, "lines.markersize": 5,
        "legend.frameon": False, "pdf.fonttype": 42,
    })


def results_dir(experiment: str, root: Path = EXP_RESULTS) -> Path:
    folder = Path(root) / experiment
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} does not exist; set LIDAR_EXP_RESULTS to the experiments worktree's results/")
    return folder


def load(experiment: str, root: Path = EXP_RESULTS) -> dict[str, dict]:
    """{run_id: run record} of one experiment, oldest first; start records are skipped."""
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(results_dir(experiment, root).glob("*.json")) if not p.name.endswith(".start.json")}


def run(experiment: str, run_id: str, root: Path = EXP_RESULTS) -> dict:
    """One run record by its id (a fixed id, so a later run never silently replaces it)."""
    path = results_dir(experiment, root) / f"{run_id}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def code_version(r: dict) -> str:
    g = r.get("git") or {}
    v = g.get("describe") or (g.get("commit") or "?")[:7]
    return v + (" (dirty)" if g.get("dirty") else "")


def provenance(runs: Iterable[dict], root: Path = EXP_RESULTS) -> list[list[str]]:
    """Rows [run_id, code version, split, model, FOV] and a printed table of them."""
    rows = [[r["run_id"], code_version(r), str(r.get("split")), str(r.get("model")), str(r.get("detector_fov"))]
            for r in runs]
    print(f"data source: {root}")
    w = [max(len(x[i]) for x in rows + [["run_id", "code", "split", "model", "fov"]]) for i in range(5)]
    for row in [["run_id", "code", "split", "model", "fov"], *rows]:
        print("  " + "  ".join(c.ljust(w[i]) for i, c in enumerate(row)))
    return rows


def save_pdf(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.pdf"
    fig.savefig(path, metadata={"CreationDate": None})   # same bytes when the data are the same
    return path


def write_table(rows: Sequence[Sequence], columns: Sequence[str], name: str, caption: str, label: str,
                **kwargs) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"{name}.tex"
    path.write_text(latex_table(rows, columns, caption, label, **kwargs), encoding="utf-8")
    return path
