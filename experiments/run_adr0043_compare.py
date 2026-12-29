"""ADR 0043: old -> new for every recomputed result (pairing of scans and labels by frame number).

Reads pairs of result files (old run id, new run id) from results/, flattens their `metrics` and
lists every numeric value that changed, plus the headline numbers of each pair. CPU only, result
files only. Also diffs the cells of two folders of LaTeX tables (tables/ before and after).

    python -m experiments.run_adr0043_compare --pairs <pairs.json> [--old-tables <dir> --new-tables <dir>]
        [--out results/ADR0043/compare.json]

pairs.json: [{"experiment": "E1", "old": "<run id>", "new": "<run id>", "what": "..."}, ...]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiments.lib.paths import PROJECT_ROOT, RESULTS_ROOT

DEFAULT_OUT = PROJECT_ROOT / "results" / "ADR0043" / "compare.json"
SKIP_KEYS = {"time", "timing", "time_detector", "pooled_time", "seconds", "mean_ms", "median_ms"}


def flatten(node, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(node, dict):
        for k, v in node.items():
            if k in SKIP_KEYS or k.endswith(("_ms", "_s")):
                continue
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out.update(flatten(v, f"{prefix}[{i}]"))
    elif isinstance(node, (bool, int, float)):
        out[prefix] = float(node)
    return out


def changed(old: dict, new: dict, rel: float = 1e-12) -> list[dict]:
    rows = []
    for k in sorted(set(old) | set(new)):
        a, b = old.get(k), new.get(k)
        same = a is not None and b is not None and (math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)
                                                    or (math.isnan(a) and math.isnan(b)))
        if not same:
            rows.append({"key": k, "old": a, "new": b})
    return rows


def tex_cells(path: Path) -> list[list[str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "&" in line and line.rstrip().endswith("\\\\"):
            rows.append([c.strip() for c in line.rstrip()[:-2].split("&")])
    return rows


def table_diff(old_dir: Path, new_dir: Path) -> dict:
    out = {}
    for new in sorted(new_dir.glob("*.tex")):
        old = old_dir / new.name
        if not old.is_file():
            out[new.name] = {"status": "new table"}
            continue
        a, b = tex_cells(old), tex_cells(new)
        cells = []
        for i in range(max(len(a), len(b))):
            ra, rb = (a[i] if i < len(a) else []), (b[i] if i < len(b) else [])
            for j in range(max(len(ra), len(rb))):
                ca, cb = (ra[j] if j < len(ra) else None), (rb[j] if j < len(rb) else None)
                if ca != cb:
                    cells.append({"row": i, "col": j, "row_label": (rb or ra)[0] if (rb or ra) else "",
                                  "header": (b[0] if b else a[0])[j] if j < len(b[0] if b else a[0]) else "",
                                  "old": ca, "new": cb})
        out[new.name] = {"status": "changed" if cells else "unchanged", "cells": cells}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--old-tables", type=Path)
    p.add_argument("--new-tables", type=Path)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
    out = {"note": "ADR 0043: values that changed between the old and the recomputed runs", "pairs": []}
    for pr in pairs:
        old = json.loads((RESULTS_ROOT / pr["experiment"] / f"{pr['old']}.json").read_text(encoding="utf-8"))
        new = json.loads((RESULTS_ROOT / pr["experiment"] / f"{pr['new']}.json").read_text(encoding="utf-8"))
        a, b = flatten(old.get("metrics", {})), flatten(new.get("metrics", {}))
        diff = changed(a, b)
        out["pairs"].append({**pr, "new_git": new["git"]["commit"], "values": len(b), "changed": len(diff),
                             "changed_values": diff})
        print(f"{pr['experiment']} {pr['old']} -> {pr['new']}: {len(diff)} of {len(b)} values changed")
    if args.old_tables and args.new_tables:
        out["tables"] = table_diff(args.old_tables, args.new_tables)
        for name, t in out["tables"].items():
            print(f"  {name}: {t['status']}{'' if t['status'] != 'changed' else ' (' + str(len(t['cells'])) + ' cells)'}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"result: {args.out}")


if __name__ == "__main__":
    main()
