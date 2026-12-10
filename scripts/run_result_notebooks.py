"""Execute the result notebooks (tables/*.tex, figures/*.pdf) from the committed result files, CPU only.

    python -m scripts.run_result_notebooks                     # 10_detectors, 20_tracking, 30_effort, 99_results_overview
    python -m scripts.run_result_notebooks 30_effort           # only these
    python -m scripts.run_result_notebooks --results <dir>     # another results/ folder (default: <repo>/results)

Sets LIDAR_EXP_RESULTS (experiments/lib/nbstyle.py) to the results folder, so a fresh clone needs no
experiments worktree, and runs each notebook with nbclient in notebooks/ as working directory. The
notebooks write tables/ and figures/; the .ipynb files themselves are not rewritten (their stored
outputs stay as committed). Exit code 1 if a notebook fails or imports torch (nothing here may use a model).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ("10_detectors", "20_tracking", "30_effort", "99_results_overview")
CHECK = "import sys; print('torch' in sys.modules)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", default=list(NOTEBOOKS), help="notebook names without .ipynb")
    ap.add_argument("--results", type=Path, default=PROJECT_ROOT / "results", help="results/ folder to read")
    args = ap.parse_args(argv)

    import nbformat
    from nbclient import NotebookClient

    os.environ["LIDAR_EXP_RESULTS"] = str(args.results.resolve())   # inherited by the kernels
    failed = False
    for name in args.names:
        path = PROJECT_ROOT / "notebooks" / f"{name}.ipynb"
        nb = nbformat.read(path, as_version=4)
        nb.cells.append(nbformat.v4.new_code_cell(CHECK))
        try:
            NotebookClient(nb, timeout=600, kernel_name="python3",
                           resources={"metadata": {"path": str(path.parent)}}).execute()
        except Exception as exc:  # noqa: BLE001 - report every notebook, then fail
            print(f"FAILED {name}: {type(exc).__name__}: {str(exc)[:500]}")
            failed = True
            continue
        torch_loaded = nb.cells[-1].outputs[0]["text"].strip() == "True"
        print(f"{name}: ok{' (torch was imported!)' if torch_loaded else ''}")
        failed |= torch_loaded
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
