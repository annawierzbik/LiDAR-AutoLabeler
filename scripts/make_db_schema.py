"""Diagram of the database schema (ERD) for the thesis: figures/thesis/db_schema.pdf.

    python -m scripts.make_db_schema                  # figures/thesis/db_schema.pdf
    python -m scripts.make_db_schema --out x.pdf      # another file (.png also works, for a preview)

Drawn from the SQLAlchemy models (infra.db.Base.metadata): tables, columns with their PostgreSQL
types, primary keys, foreign keys and unique columns. The migrations create exactly these tables
(tests/test_infra checks that the two agree); the Alembic head revision is printed under the diagram.
No database is needed. Technical columns (timestamps, progress and heartbeat fields of a job) are
left out, listed in OMIT and named under the diagram. Vector PDF, DejaVu Sans, 16 cm wide.
Only the layout (which table goes where) is fixed here; columns and relations come from the models.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy.dialects import postgresql

from infra.db import Base

OUT = PROJECT_ROOT / "figures" / "thesis" / "db_schema.pdf"
FONT = "DejaVu Sans"
INK, MUTED, GRID, KEY = "#1f2937", "#6b7280", "#d1d5db", "#2a78d6"
HEAD_BG, ROW_BG, KEY_BG = "#1f2937", "#ffffff", "#eef4fc"

# technical columns left out of the diagram (named in the note under it)
OMIT = {
    "*": {"created_at", "updated_at"},
    "jobs": {"title", "progress", "message", "attempts", "cancel_requested", "heartbeat_at", "worker"},
    "sessions": {"locked_at"},
}
# layout: the tables of each column, top to bottom (cm; y grows upwards, 0 at the top of the drawing)
COLUMNS = [["tabs", "jobs"], ["users", "sequences"], ["sessions"],
           ["session_frames", "session_history", "session_events"]]
LAYOUT = {name: ci for ci, names in enumerate(COLUMNS) for name in names}
COLS = len(COLUMNS)
WIDTH_CM, MARGIN, MARGIN_R, GAP, VGAP = 16.0, 0.42, 0.04, 0.62, 0.5
ROW, HEAD = 0.40, 0.48
FS_HEAD, FS_ROW, FS_NOTE = 7.2, 6.4, 6.2


def short_type(col) -> str:
    t = col.type.compile(dialect=postgresql.dialect()).lower()
    return {"integer": "int", "timestamp with time zone": "timestamptz", "double precision": "double",
            "boolean": "bool"}.get(t, t)


def table_rows(table) -> list[dict]:
    omit = OMIT["*"] | OMIT.get(table.name, set())
    unique = {c.name for c in table.columns if c.unique}
    for idx in table.indexes:                         # a unique index on one column (not partial)
        if idx.unique and len(idx.columns) == 1 and idx.dialect_options["postgresql"].get("where") is None:
            unique |= {c.name for c in idx.columns}
    rows = []
    for c in table.columns:
        if c.name in omit:
            continue
        marks = (["PK"] if c.primary_key else []) + (["FK"] if c.foreign_keys else []) + \
                (["UQ"] if c.name in unique and not c.primary_key else [])
        rows.append({"name": c.name, "type": short_type(c), "marks": " ".join(marks), "key": bool(marks),
                     "null": c.nullable and not c.primary_key})
    return rows


def alembic_head() -> str:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    return ScriptDirectory.from_config(cfg).get_current_head()


def notes() -> list[str]:
    import textwrap

    per = "; ".join(f"{t}: {', '.join(sorted(c))}" for t, c in OMIT.items() if t != "*")
    paragraphs = [
        ("PK – klucz główny, FK – klucz obcy, UQ – wartość unikalna, * – NOT NULL. Strzałka: od klucza obcego "
        "do klucza głównego (wiele do jednego); linia przerywana: ON DELETE CASCADE."),
        f"Pominięto kolumny techniczne: {', '.join(sorted(OMIT['*']))} (wszystkie tabele); {per}.",
        f"Źródło: modele SQLAlchemy (infra/db.py), zgodne z migracjami Alembic (wersja {alembic_head()}).",
    ]
    return [line for p in paragraphs for line in textwrap.wrap(p, 134)]


def draw(out: Path) -> None:
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT], "pdf.fonttype": 42,
                         "text.color": INK})
    tables = {t.name: t for t in Base.metadata.sorted_tables}
    missing = set(tables) ^ set(LAYOUT)
    assert not missing, f"tables without a place in LAYOUT (or gone from the models): {missing}"

    col_w = (WIDTH_CM - MARGIN - MARGIN_R - (COLS - 1) * GAP) / COLS
    boxes, rows_y = {}, {}                             # table -> (x0, x1, y_top, y_bottom); (table, col) -> y
    rows = {name: table_rows(t) for name, t in tables.items()}
    for ci, names in enumerate(COLUMNS):
        top = 0.0
        for name in names:
            x0 = MARGIN + ci * (col_w + GAP)
            bottom = top - HEAD - ROW * len(rows[name])
            boxes[name] = (x0, x0 + col_w, top, bottom)
            for i, r in enumerate(rows[name]):
                rows_y[(name, r["name"])] = top - HEAD - ROW * (i + 0.5)
            top = bottom - VGAP
    y_min = min(b[3] for b in boxes.values())
    note_lines = notes()
    note_h = 0.3 + 0.34 * len(note_lines)
    lo, hi = y_min - note_h, 0.12
    height_cm = hi - lo

    fig = plt.figure(figsize=(WIDTH_CM / 2.54, height_cm / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH_CM)
    ax.set_ylim(lo, hi)
    ax.set_axis_off()

    # relations first, so the tables are drawn over the line ends
    edges = []
    for name, t in tables.items():
        for fk in sorted(t.foreign_keys, key=lambda f: f.parent.name):
            edges.append((name, fk.parent.name, fk.column.table.name, fk.column.name,
                          fk.ondelete == "CASCADE"))
    lane: dict[tuple, int] = {}
    for src, scol, dst, dcol, cascade in edges:
        sx0, sx1, *_ = boxes[src]
        dx0, dx1, *_ = boxes[dst]
        ys, yd = rows_y[(src, scol)], rows_y[(dst, dcol)]
        if sx0 == dx0:                                 # same column: out and back in on the left
            gap_key = (LAYOUT[src] - 1,)
            k = lane.setdefault(gap_key, 0)
            lane[gap_key] += 1
            xr = sx0 - 0.14 - 0.13 * k
            pts = [(sx0, ys), (xr, ys), (xr, yd), (sx0, yd)]
        else:
            right = dx0 > sx0                          # target to the right of the source
            xs = sx1 if right else sx0
            xd = dx0 if right else dx1
            gap_key = (min(LAYOUT[src], LAYOUT[dst]),)
            k = lane.setdefault(gap_key, 0)
            lane[gap_key] += 1
            gap_left = (sx1 if right else dx1)
            xm = gap_left + 0.14 + 0.13 * k
            pts = [(xs, ys), (xm, ys), (xm, yd), (xd, yd)]
        xs_, ys_ = zip(*pts)
        ax.plot(xs_, ys_, color=MUTED, lw=0.7, solid_joinstyle="miter", zorder=1,
                ls=(0, (2.2, 1.4)) if cascade else "-")
        # many end: a small fork at the foreign key; one end: an arrow at the primary key
        fx, fy = pts[0]
        d = 1 if pts[1][0] > fx else -1
        for dy in (-0.07, 0.0, 0.07):
            ax.plot([fx + d * 0.13, fx], [fy, fy + dy], color=MUTED, lw=0.7, zorder=1)
        ex, ey = pts[-1]
        ax.annotate("", xy=(ex, ey), xytext=(pts[-2][0], ey),
                    arrowprops={"arrowstyle": "-|>,head_length=0.32,head_width=0.16", "color": MUTED, "lw": 0.7,
                                "shrinkA": 0, "shrinkB": 0}, zorder=1)

    for name, (x0, x1, top, bottom) in boxes.items():
        w = x1 - x0
        ax.add_patch(Rectangle((x0, bottom), w, top - bottom, facecolor=ROW_BG, edgecolor=MUTED, lw=0.6, zorder=2))
        ax.add_patch(FancyBboxPatch((x0, top - HEAD), w, HEAD, boxstyle="square,pad=0", facecolor=HEAD_BG,
                                    edgecolor=HEAD_BG, lw=0.6, zorder=3))
        ax.text(x0 + 0.1, top - HEAD / 2, name, color="white", fontsize=FS_HEAD, fontweight="bold", va="center",
                ha="left", zorder=4)
        for i, r in enumerate(rows[name]):
            y = top - HEAD - ROW * (i + 0.5)
            if r["key"]:
                ax.add_patch(Rectangle((x0, y - ROW / 2), w, ROW, facecolor=KEY_BG, edgecolor="none", zorder=2.5))
            if i:
                ax.plot([x0, x1], [y + ROW / 2] * 2, color=GRID, lw=0.4, zorder=2.6)
            ax.text(x0 + 0.06, y, r["marks"], fontsize=FS_ROW - 1.9, color=KEY, fontweight="bold", va="center",
                    ha="left", zorder=4)
            ax.text(x0 + 0.74, y, r["name"], fontsize=FS_ROW, va="center", ha="left", zorder=4,
                    fontweight="bold" if "PK" in r["marks"] else "normal")
            ax.text(x1 - 0.07, y, r["type"] + ("" if r["null"] else "*"), fontsize=FS_ROW - 1.1, color=MUTED,
                    va="center", ha="right", zorder=4)

    for i, line in enumerate(note_lines):
        ax.text(MARGIN, y_min - 0.42 - 0.34 * i, line, fontsize=FS_NOTE, color=MUTED, va="center", ha="left")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200 if out.suffix == ".png" else None, metadata={"CreationDate": None} if out.suffix ==
                ".pdf" else None)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    draw(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
