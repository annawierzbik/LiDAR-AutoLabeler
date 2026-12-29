"""Lines of the application code, of the tests and of the own JavaScript in web/ (sizes.json).

    python docs/benchmarks/size/count_lines.py            # writes docs/benchmarks/size/sizes.json

Counted from the files in the working tree (git-tracked files only):
* Python: application packages common, ingestion, detection, tracking, verification, export, pipeline,
  infra, api, evaluation (the SQL migrations in migrations/ are not part of any package and are not
  counted); tests: every .py under tests/.
* JavaScript: web/static/*.js plus the inline <script> blocks of web/static/*.html; web/static/vendor/
  (three.js, Swagger UI, fonts) is excluded.
Per file two numbers: "lines" = physical lines; "code" = lines with code, i.e. without blank lines,
comment-only lines and (Python) docstrings. Python is split with `tokenize`, JavaScript by stripping
// and /* */ comments (a simple scanner aware of string and template literals).
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PACKAGES = ("common", "ingestion", "detection", "tracking", "verification", "export", "pipeline", "infra", "api",
            "evaluation")


def tracked(*paths: str) -> list[Path]:
    out = subprocess.run(["git", "ls-files", *paths], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / p for p in out.splitlines() if p]


def py_counts(text: str) -> tuple[int, int]:
    lines = text.splitlines()
    code: set[int] = set()
    prev = tokenize.INDENT
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        kind = tok.type
        if kind in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                    tokenize.ENDMARKER):
            if kind in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
                prev = kind
            continue
        if kind == tokenize.STRING and prev in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
            prev = kind                     # a statement that is only a string: docstring
            continue
        prev = kind
        code.update(range(tok.start[0], tok.end[0] + 1))
    return len(lines), len(code)


def js_strip_comments(src: str) -> str:
    out, i, n, quote = [], 0, len(src), None
    while i < n:
        c = src[i]
        if quote:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
        elif c in "'\"`":
            quote = c
            out.append(c)
            i += 1
        elif src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            seg = src[i:n if j < 0 else j + 2]
            out.append("\n" * seg.count("\n"))
            i = n if j < 0 else j + 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def js_counts(src: str) -> tuple[int, int]:
    return len(src.splitlines()), sum(1 for line in js_strip_comments(src).splitlines() if line.strip())


SCRIPT = re.compile(r"<script\b(?![^>]*\bsrc=)[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE)


def main() -> None:
    res: dict = {"python_packages": {}, "tests": {}, "web_js": {}}
    for pkg in PACKAGES:
        files = [p for p in tracked(pkg) if p.suffix == ".py"]
        lc = [py_counts(p.read_text(encoding="utf-8")) for p in files]
        res["python_packages"][pkg] = {"files": len(files), "lines": sum(a for a, _ in lc), "code": sum(b for _, b in lc)}
    tests = [p for p in tracked("tests") if p.suffix == ".py"]
    lc = [py_counts(p.read_text(encoding="utf-8")) for p in tests]
    res["tests"] = {"files": len(tests), "lines": sum(a for a, _ in lc), "code": sum(b for _, b in lc)}
    for p in tracked("web/static"):
        if "vendor" in p.relative_to(ROOT).parts:
            continue
        if p.suffix == ".js":
            a, b = js_counts(p.read_text(encoding="utf-8"))
        elif p.suffix == ".html":
            blocks = SCRIPT.findall(p.read_text(encoding="utf-8"))
            counts = [js_counts(s.strip("\n")) for s in blocks]
            a, b = sum(x for x, _ in counts), sum(y for _, y in counts)
            if not blocks:
                continue
        else:
            continue
        res["web_js"][p.relative_to(ROOT).as_posix()] = {"lines": a, "code": b}
    tot = lambda d: {k: sum(v[k] for v in d.values()) for k in ("lines", "code")}
    res["totals"] = {"python_packages": tot(res["python_packages"]), "web_js": tot(res["web_js"]),
                     "tests": {k: res["tests"][k] for k in ("lines", "code")}}
    res["commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                   text=True, check=True).stdout.strip()
    out = Path(__file__).with_name("sizes.json")
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res["totals"], indent=1))
    for k, v in res["python_packages"].items():
        print(f"{k:13s} {v['files']:3d} files {v['lines']:6d} lines {v['code']:6d} code")
    for k, v in res["web_js"].items():
        print(f"{k:32s} {v['lines']:6d} lines {v['code']:6d} code")
    print(f"tests {res['tests']}")
    print(f"result: {out}")


if __name__ == "__main__":
    main()
