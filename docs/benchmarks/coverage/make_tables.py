"""Per-package statement and branch coverage from coverage.py JSON reports (README.md).

    python docs/benchmarks/coverage/make_tables.py <unit.json> <all.json> > tables.md
Also writes summary.json next to this file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PACKAGES = ("common", "ingestion", "detection", "tracking", "verification", "export", "pipeline", "infra", "api",
            "evaluation")


def per_package(report: dict) -> dict:
    out = {p: {"statements": 0, "covered_statements": 0, "branches": 0, "covered_branches": 0, "files": 0}
           for p in PACKAGES}
    for name, f in report["files"].items():
        pkg = Path(name).parts[0]
        if pkg not in out:
            raise SystemExit(f"file outside the measured packages: {name}")
        s, o = f["summary"], out[pkg]
        o["files"] += 1
        o["statements"] += s["num_statements"]
        o["covered_statements"] += s["covered_lines"]
        o["branches"] += s["num_branches"]
        o["covered_branches"] += s["covered_branches"]
    t = report["totals"]
    out["TOTAL"] = {"statements": t["num_statements"], "covered_statements": t["covered_lines"],
                    "branches": t["num_branches"], "covered_branches": t["covered_branches"],
                    "files": len(report["files"])}
    for o in out.values():
        o["statement_pct"] = 100.0 * o["covered_statements"] / o["statements"] if o["statements"] else None
        o["branch_pct"] = 100.0 * o["covered_branches"] / o["branches"] if o["branches"] else None
        n = o["statements"] + o["branches"]       # coverage.py's combined figure: statements and branches together
        o["combined_pct"] = 100.0 * (o["covered_statements"] + o["covered_branches"]) / n if n else None
    return out


def pct(v):
    return "–" if v is None else f"{v:.1f}"


def main() -> None:
    unit, full = (json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:3])
    u, a = per_package(unit), per_package(full)
    lines = [("| package | statements | branches | unit: stmt % | unit: branch % | all levels: stmt % | all levels: branch % "
             "| combined: unit % | combined: all levels % |"),
             "|---|---|---|---|---|---|---|---|---|"]
    for p in (*PACKAGES, "TOTAL"):
        name = f"**{p}**" if p == "TOTAL" else p
        lines.append(f"| {name} | {a[p]['statements']} | {a[p]['branches']} | {pct(u[p]['statement_pct'])} | "
                     f"{pct(u[p]['branch_pct'])} | {pct(a[p]['statement_pct'])} | {pct(a[p]['branch_pct'])} | "
                     f"{pct(u[p]['combined_pct'])} | {pct(a[p]['combined_pct'])} |")
    print("\n".join(lines))
    meta = {k: unit["meta"].get(k) for k in ("version", "timestamp", "branch_coverage")}
    (Path(__file__).parent / "summary.json").write_text(json.dumps(
        {"coverage": meta, "unit": u, "all_levels": a}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
