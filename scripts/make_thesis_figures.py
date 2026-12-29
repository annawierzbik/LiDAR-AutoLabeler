"""Figures of the thesis (Polish labels) from the committed result files: figures/thesis/*.pdf + README.md.

    python -m scripts.make_thesis_figures                    # all figures
    python -m scripts.make_thesis_figures --only e6 e8      # names starting with these prefixes
    python -m scripts.make_thesis_figures --results <dir>   # another results/ folder (default: <repo>/results)

Reads only result files (JSON in results/E*/ and results/TEST/), CPU only, no model, no GPU, no cache.
The original figures of the notebooks (figures/*.pdf) are not touched: everything goes to
figures/thesis/. One style for all figures: vector PDF, DejaVu Sans (also for formulas, embedded as
TrueType), decimal comma, width 15 cm (A4 text column). Colours follow the entity (model, effort model,
smoothing variant) and never its rank; lines also differ by marker so that a print in grey stays legible.
figures/thesis/README.md is written by this script: what each figure shows and which result files it reads.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "figures" / "thesis"
WIDTH = 15.0 / 2.54                      # inch; A4 text column
FONT = "DejaVu Sans"

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
CLASSES = ("Car", "Pedestrian", "Cyclist")
MODEL_COLORS = {"clean_666": "#2a78d6", "clean_1": "#8fb8ea", "full_666": "#eb6834", "zoo": "#1baf7a",
                "second": "#8a5cd6", "pv_rcnn": "#c2417a", "voxel_rcnn_car": "#6b7280"}
MODEL_LABELS = {"clean_666": "PointPillars czysty (ziarno 666)", "clean_1": "PointPillars czysty (ziarno 1)",
                "full_666": "PointPillars pełny (ziarno 666)", "zoo": "PointPillars (zoo)",
                "second": "SECOND (zoo)", "pv_rcnn": "PV-RCNN (zoo)", "voxel_rcnn_car": "Voxel R-CNN, tylko Car (zoo)"}
MODEL_MARKERS = {"clean_666": "o", "clean_1": "o", "full_666": "s", "zoo": "s", "second": "^", "pv_rcnn": "D",
                 "voxel_rcnn_car": "v"}
EFFORT_COLORS = {"v1": "#6b7280", "v2": "#2a78d6", "v2.1": "#eb6834"}
EFFORT_MARKERS = {"v1": "s", "v2": "o", "v2.1": "^"}
TAU_FIX = "τ" + r"$_{\mathrm{fix}}$"           # upright τ (regular face, as all text)
AP40 = r"AP$_{40}$"


# ---------------------------------------------------------------- style and number format
def apply_style() -> None:
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [FONT], "mathtext.fontset": "dejavusans",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 4.5,
        "legend.frameon": False, "axes.unicode_minus": True,
        "pdf.fonttype": 42, "savefig.dpi": 300,
    })


def num(v: float, nd: int = 2, sign: bool = False) -> str:
    """Number with a decimal comma and a typographic minus: num(-0.5, 1) -> '−0,5'."""
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def thr(v: float) -> str:
    """Threshold or shift without trailing zeros: 0.6 -> '0,6', 0.05 -> '0,05'."""
    return f"{v:g}".replace(".", ",").replace("-", "−")


class _CommaFormatter(mticker.ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def comma_axes(fig) -> None:
    """Decimal comma on every numeric axis (categorical tick labels are left alone)."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is mticker.ScalarFormatter:
                axis.set_major_formatter(_CommaFormatter())


def figure(height_cm: float, nrows: int = 1, ncols: int = 1, **kw):
    return plt.subplots(nrows, ncols, figsize=(WIDTH, height_cm / 2.54), layout="constrained", **kw)


def pct(v: float) -> float:
    return 100.0 * v


def dist_label(b: str) -> str:
    return {"0-20": "0–20 m", "20-40": "20–40 m", "40+": "> 40 m"}.get(b, b)


# ---------------------------------------------------------------- result files
class Results:
    """Reads result files and remembers which ones each figure used (for the README)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.used: list[Path] = []

    def _read(self, path: Path) -> dict:
        if not path.is_file():
            raise FileNotFoundError(path)
        self.used.append(path)
        return json.loads(path.read_text(encoding="utf-8"))

    def run(self, experiment: str, run_id: str) -> dict:
        return self._read(self.root / experiment / f"{run_id}.json")

    def glob(self, experiment: str, pattern: str) -> list[dict]:
        """Result records (not start records) matching the pattern, oldest first."""
        paths = [p for p in sorted((self.root / experiment).glob(pattern)) if not p.name.endswith(".start.json")]
        if not paths:
            raise FileNotFoundError(f"{self.root / experiment}/{pattern}")
        return [self._read(p) for p in paths]

    def peek(self, experiment: str, pattern: str) -> list[tuple[Path, dict]]:
        """Like glob, without recording: for choosing files by their content first."""
        return [(p, json.loads(p.read_text(encoding="utf-8"))) for p in sorted((self.root / experiment).glob(pattern))
                if not p.name.endswith(".start.json")]

    def use(self, path: Path) -> None:
        self.used.append(path)


@dataclass
class Fig:
    name: str
    title: str
    description: str
    make: Callable[[Results], object]
    sources: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- figures from the notebooks (Polish versions)
E0_RUNS = {
    "val": {"clean_666": "20261029-021254_val_clean_666_1b274f", "full_666": "20261029-021601_val_full_666_7136c1",
            "clean_1": "20261206-050422_val_clean_1_c3236b"},
    "over14": {"clean_666": "20261205-143423_tracking_clean_666_61dde3", "full_666": "20261205-143257_tracking_full_666_78db33",
               "clean_1": "20261206-050720_tracking_clean_1_28ae45"},
    "clean7": {"clean_666": "20261228-175015_tracking_clean_666_2c8d2e", "full_666": "20261228-175041_tracking_full_666_b0c1a7",
               "clean_1": "20261228-175105_tracking_clean_1_d40617"},
}
E1_VAL = {"clean_666": "20261205-160657_detection_val_clean_666_d23a49", "clean_1": "20261206-051327_detection_val_clean_1_77d6e6"}
E1_DEV = {"clean_666": "20261228-175133_tracking_clean_666_a38636", "clean_1": "20261228-175202_tracking_clean_1_1356fb"}
E3_SWEEP_ID = "20261228-181231_e3_sweep_5e5d4c"
E3_GRID = "20261228-192725_e3_joint_grid_selection_4debfa"
E5_RUN = "20261205-162355_timing_clean_666_aea19d"
FINAL = "20261206-145141_final_test_d6bcdd"
POSTHOC = "20261206-160807_posthoc_analysis_7067e8"
# dev curve of configuration a after the scan-label pairing fix (ADR 0043): E3 grid reduced to 0.6/3/5 with the
# tau_fix curve of the test plan; its grid run 9955e1 is identical to ecbfb4
E3_DEV_CURVE_A = "20261229-165003_e3_joint_grid_selection_791efb"
E3_GRID_A = "20261228-183746_e3_grid_thr0.6_mh3_ma5_ecbfb4"
E8_RUN = "20261229-003501_e8_smoothing_stage1_0b3c24"   # ADR 0043 recomputation; the first run: 20261209-194121_..._65ff48


def e0_leakage_vs_seed_car(R: Results):
    runs = {s: {m: R.run("E0", rid) for m, rid in ids.items()} for s, ids in E0_RUNS.items()}
    car_track = lambda r: pct(r["metrics"]["pooled_detection"]["Car"]["AP40"])
    car_val = lambda r: r["metrics"]["R40"]["Car"]["3d"]["moderate"]
    sets = [("14 sekwencji\nnakładających się", "over14", car_track), ("7 czystych\nsekwencji", "clean7", car_track),
            ("KITTI val\n(poziom średni)", "val", car_val)]
    gap = [f(runs[k]["full_666"]) - f(runs[k]["clean_666"]) for _, k, f in sets]
    seed = [f(runs[k]["clean_1"]) - f(runs[k]["clean_666"]) for _, k, f in sets]
    fig, ax = figure(6.5)
    x = np.arange(len(sets))
    for dx, vals, color, label in ((-0.2, gap, MODEL_COLORS["full_666"], "pełny − czysty (ziarno 666)"),
                                    (0.2, seed, MODEL_COLORS["clean_666"], "ziarno 1 − ziarno 666 (czysty)")):
        ax.bar(x + dx, vals, 0.36, color=color, label=label)
        for xi, v in zip(x + dx, vals):
            ax.text(xi, v + (0.4 if v >= 0 else -0.4), num(v, 2, sign=True), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=7.5)
    ax.axhline(0, color=MUTED, linewidth=0.6)
    ax.set_xticks(x, [s[0] for s in sets])
    ax.set_ylabel(f"Różnica {AP40} samochodów [p.p.]")
    ax.legend(loc="upper right")
    return fig


def e1_car_ap40_distance(R: Results):
    runs = {m: R.run("E1", rid) for m, rid in E1_VAL.items()}
    bins = list(runs["clean_666"]["metrics"]["car_distance_bins"]["3d"])
    fig, axes = figure(6.5, 1, 2, sharey=True)
    w = 0.38
    for ax, kind in zip(axes, ("3d", "bev")):
        for k, (m, r) in enumerate(runs.items()):
            vals = [r["metrics"]["car_distance_bins"][kind][b]["AP40"] for b in bins]   # stored in percent
            x = np.arange(len(bins)) + (k - 0.5) * w
            ax.bar(x, vals, w - 0.04, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
            for xi, v in zip(x, vals):
                ax.text(xi, v + 1, num(v, 1), ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(bins)), [dist_label(b) for b in bins])
        ax.set_title(f"{AP40} 3D" if kind == "3d" else f"{AP40} BEV")
        ax.set_xlabel("odległość od LiDAR-u")
    axes[0].set_ylabel(f"{AP40} samochodów [%]")
    axes[0].set_ylim(0, 100)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2)
    return fig


def e1_dev_mota_per_sequence(R: Results):
    dev = {m: R.run("E1", rid)["metrics"] for m, rid in E1_DEV.items()}
    seqs = dev["clean_666"]["sequences"]
    fig, ax = figure(6.5)
    x = np.arange(len(seqs))
    ax.bar(x, [pct(dev["clean_666"]["per_sequence"][s]["tracking"]["MOTA"]) for s in seqs], 0.6,
           color=MODEL_COLORS["clean_666"], label=MODEL_LABELS["clean_666"])
    ax.plot(x, [pct(dev["clean_1"]["per_sequence"][s]["tracking"]["MOTA"]) for s in seqs], "o", color=INK,
            markersize=4, label=MODEL_LABELS["clean_1"])
    ax.axhline(0, color=MUTED, linewidth=0.6)
    ax.set_xticks(x, seqs)
    ax.set_xlabel("sekwencja (dev)")
    ax.set_ylabel("MOTA [%]")
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(MODEL_LABELS["clean_666"]), lab.index(MODEL_LABELS["clean_1"])]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="outside upper center", ncol=2)
    return fig


def _e3_sweep(R: Results) -> list[dict]:
    picked = [(p, r) for p, r in R.peek("E3", "*_e3_*.json")
              if r.get("metrics", {}).get("sweep_id") == E3_SWEEP_ID and "score_threshold" in r["metrics"]]
    if not picked:
        raise FileNotFoundError(f"no E3 sweep {E3_SWEEP_ID} in {R.root / 'E3'}")
    for p, _ in picked:
        R.use(p)
    return sorted((r for _, r in picked), key=lambda r: r["metrics"]["score_threshold"])


def e3_threshold_effort_models(R: Results):
    runs = [r for r in _e3_sweep(R) if r["metrics"]["score_threshold"] >= 0.2 - 1e-9]   # 0.1: MOTA −57,7, poza skalą
    t = [r["metrics"]["score_threshold"] for r in runs]
    keys = {"v1": "pooled_effort", "v2": "pooled_effort_v2", "v2.1": "pooled_effort_v21"}
    fig, axes = figure(6.5, 1, 2)
    for name, key in keys.items():
        y = [r["metrics"][key]["effort_ratio"] for r in runs]
        axes[0].plot(t, y, marker=EFFORT_MARKERS[name], color=EFFORT_COLORS[name], label=name)
        i = int(np.argmin(y))
        axes[0].plot(t[i], y[i], marker="o", ms=10, mfc="none", mec=EFFORT_COLORS[name], mew=1.3)
    axes[0].set_ylabel("stosunek wysiłku")
    axes[0].set_title("Wysiłek (kółko = minimum)")
    axes[0].legend(loc="upper right", title="model wysiłku", title_fontsize=8)
    axes[1].plot(t, [pct(r["metrics"]["pooled_tracking"]["MOTA"]) for r in runs], marker="o", color=INK)
    axes[1].set_ylabel("MOTA [%]")
    axes[1].set_title("MOTA")
    for ax in axes:
        ax.set_xlabel("próg pewności detekcji")
    return fig


def e3_effort_vs_tau_fix(R: Results):
    curve = R.run("E3", E3_GRID)["metrics"]["tau_fix_curve"]
    x = [c["tau_fix_shift"] for c in curve]
    fig, axes = figure(6.5, 1, 2)
    axes[0].plot(x, [c["manual_keys"] for c in curve], marker="s", color=INK, ls="--", label="ręcznie")
    axes[0].plot(x, [c["assisted_cost_v2"] for c in curve], marker="o", color=EFFORT_COLORS["v2"], label="z systemem, v2")
    axes[0].plot(x, [c["assisted_cost_v21"] for c in curve], marker="^", color=EFFORT_COLORS["v2.1"], label="z systemem, v2.1")
    axes[0].set_ylabel("liczba operacji")
    axes[0].set_title("Koszt (dev, 11 sekwencji)")
    axes[0].legend(loc="upper left")
    axes[1].plot(x, [c["ratio_v2"] for c in curve], marker="o", color=EFFORT_COLORS["v2"], label="v2")
    axes[1].plot(x, [c["ratio_v21"] for c in curve], marker="^", color=EFFORT_COLORS["v2.1"], label="v2.1")
    axes[1].axhline(1.0, color=MUTED, lw=0.8)
    axes[1].text(x[0], 1.02, "system = ręcznie", fontsize=7, color=MUTED, va="bottom")
    axes[1].set_ylabel("stosunek wysiłku")
    axes[1].set_title("Stosunek")
    axes[1].legend(loc="center left")
    for ax in axes:
        ax.set_xlabel(f"przesunięcie {TAU_FIX}")
        ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    return fig


def e3_joint_grid(R: Results):
    G = R.run("E3", E3_GRID)["metrics"]
    best = G["minimum_v21"]
    limit = (1 + G["selection_rule"]["tolerance_relative"]) * best
    key = lambda r: (r["score_threshold"], r["min_hits"], r["max_age"])
    chosen = next(r for r in G["rows"] if key(r) == key(G["chosen"]))
    xs = [r["v21_effort_ratio"] for r in G["rows"]] + [best, limit]
    ys = [pct(r["MOTA"]) for r in G["rows"]]
    assert len(G["rows"]) == 24
    fig, ax = figure(7.5)
    # axis ranges from the data with a margin, so that all 24 configurations (and the chosen one) are inside
    xpad, ypad = 0.08 * (max(xs) - min(xs)), 0.08 * (max(ys) - min(ys))
    ax.set_xlim(min(xs) - xpad, max(xs) + xpad)
    ax.set_ylim(min(ys) - ypad, max(ys) + 2.5 * ypad)
    ax.axvspan(best, limit, color=GRID, alpha=0.8, lw=0, zorder=0)
    ax.text(limit, min(ys) - 0.6 * ypad, " tolerancja 2 %", fontsize=7, color=MUTED, ha="left", va="center")
    for t, col, mk in zip((0.5, 0.6, 0.7, 0.8), ("#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6"), ("o", "s", "^", "D")):
        pts = [r for r in G["rows"] if abs(r["score_threshold"] - t) < 1e-9]
        ax.scatter([r["v21_effort_ratio"] for r in pts], [pct(r["MOTA"]) for r in pts], s=26, marker=mk, color=col,
                   edgecolor="white", linewidth=0.8, label=f"próg {thr(t)}", zorder=3)
    cx, cy = chosen["v21_effort_ratio"], pct(chosen["MOTA"])
    ax.scatter([cx], [cy], s=170, facecolor="none", edgecolor=INK, linewidth=1.8, zorder=4)
    ax.annotate(f"wybrana {thr(chosen['score_threshold'])}/{chosen['min_hits']}/{chosen['max_age']}\n"
                f"MOTA {num(cy, 2)} %, v2.1 {num(cx, 3)}",
                (cx, cy), xytext=(28, 14), textcoords="offset points", fontsize=7.5, fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.9}, zorder=5)
    ax.set_xlabel("stosunek wysiłku v2.1 (mniej = lepiej)")
    ax.set_ylabel("MOTA [%]")
    ax.legend(loc="center right", ncol=2)
    return fig


def e4_threshold_sweep(R: Results):
    order = ["clean_666", "zoo", "second", "pv_rcnn", "voxel_rcnn_car"]
    sweep = {}
    for p, r in R.peek("E4", "*_threshold_sweep_*.json"):     # oldest first, the last one per model wins
        if r.get("model") in order:
            sweep[r["model"]] = (p, r)
    for m in order:
        R.use(sweep[m][0])
    panels = [("MOTA", "MOTA, wszystkie klasy"), ("effort_v21", "Wysiłek v2.1, wszystkie klasy"),
              ("MOTA_car", "MOTA, tylko Car"), ("effort_v21_car", "Wysiłek v2.1, tylko Car")]
    fig, axes = figure(12.0, 2, 2, sharex=True)
    for ax, (key, title) in zip(axes.flat, panels):
        is_mota = key.startswith("MOTA")
        for m in order:
            pts = sweep[m][1]["metrics"]["points"]
            ax.plot([p["threshold"] for p in pts], [pct(p[key]) if is_mota else p[key] for p in pts],
                    marker=MODEL_MARKERS[m], ms=3.5, lw=1.4, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
            o = sweep[m][1]["metrics"]["oracle_points"][key]
            ax.plot(o["threshold"], pct(o[key]) if is_mota else o[key], marker="o", ms=9, mfc="none",
                    mec=MODEL_COLORS[m], mew=1.2)
        ax.set_title(title)
        ax.set_ylabel("MOTA [%]" if is_mota else "stosunek wysiłku")
    for ax in axes[1]:
        ax.set_xlabel("próg pewności detekcji")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3)
    return fig


def e5_warm_steps(R: Results):
    w = R.run("E5", E5_RUN)["metrics"]["warm_per_frame"]
    steps = ["read", "detect", "track", "export"]
    labels = {"read": "odczyt", "detect": "detekcja", "track": "śledzenie", "export": "eksport"}
    med = [w[s]["median_ms"] for s in steps]
    lo = [w[s]["median_ms"] - w[s]["q25_ms"] for s in steps]
    hi = [w[s]["q75_ms"] - w[s]["median_ms"] for s in steps]
    fig, ax = figure(5.5)
    y = np.arange(len(steps))[::-1]
    ax.barh(y, med, 0.55, color=MODEL_COLORS["clean_666"], xerr=[lo, hi], error_kw={"elinewidth": 0.8, "ecolor": INK})
    for yi, v, s in zip(y, med, steps):
        ax.text(w[s]["q75_ms"] + 0.3, yi, f"{num(v, 2)} ms", va="center", fontsize=7.5)
    ax.set_xlim(0, 22)
    ax.set_yticks(y, [labels[s] for s in steps])
    ax.set_xlabel("mediana na klatkę [ms] (wąsy: kwartyle Q1–Q3)")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    return fig


def test_effort_vs_tau_fix(R: Results):
    C = {"test": R.run("TEST", FINAL)["metrics"]["tau_fix_curve"]["test"],          # test: unchanged
         "dev": R.run("E3", E3_DEV_CURVE_A)["metrics"]["tau_fix_curve"]}         # dev: recomputed (ADR 0043)
    g = R.run("E3", E3_GRID_A)["metrics"]
    c0 = next(c for c in C["dev"] if c["tau_fix_shift"] == 0)
    assert (c0["ratio_v2"], c0["ratio_v21"], c0["manual_keys"]) == (g["pooled_effort_v2"]["effort_ratio"],
        g["pooled_effort_v21"]["effort_ratio"], g["pooled_effort_v21"]["n_manual_keys"]), "dev curve != ecbfb4"
    fig, axes = figure(7.5, 1, 2)
    for part, ls, mfc in (("test", "-", None), ("dev", "--", "white")):
        x = [c["tau_fix_shift"] for c in C[part]]
        for name, key in (("v2", "ratio_v2"), ("v2.1", "ratio_v21")):
            axes[0].plot(x, [c[key] for c in C[part]], ls=ls, marker=EFFORT_MARKERS[name], ms=3.5, mfc=mfc,
                         color=EFFORT_COLORS[name], label=f"{name}, {part}")
        m0 = next(c["manual_keys"] for c in C[part] if c["tau_fix_shift"] == 0)
        axes[1].plot(x, [c["manual_keys"] / m0 for c in C[part]], ls=ls, marker="s", ms=3.5, mfc=mfc, color=INK,
                     label=f"ręcznie, {part}")
        axes[1].plot(x, [c["assisted_cost_v21"] / m0 for c in C[part]], ls=ls, marker="^", ms=3.5, mfc=mfc,
                     color=EFFORT_COLORS["v2.1"], label=f"z systemem v2.1, {part}")
    axes[0].axhline(1.0, color=MUTED, lw=0.8)
    axes[0].set_ylabel("stosunek wysiłku")
    axes[0].set_title("Stosunek")
    axes[0].legend(loc="upper left", fontsize=7)
    axes[1].set_ylabel("koszt względem kosztu\nręcznego przy przesunięciu 0")
    axes[1].set_title("Koszt względny")
    for ax in axes:
        ax.set_xlabel(f"przesunięcie {TAU_FIX}")
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2, fontsize=7)
    return fig


def posthoc_test_a_vs_c(R: Results):
    P = R.run("TEST", POSTHOC)["metrics"]
    rows = P["per_sequence_a_vs_c"]
    seqs = [r["sequence"] for r in rows]
    y = np.arange(len(seqs))
    fig, axes = figure(7.0, 1, 2, sharey=True)
    for ax, d, title in ((axes[0], [r["effort_v21_c"] - r["effort_v21_a"] for r in rows], "wysiłek v2.1: c − a"),
                         (axes[1], [pct(r["MOTA_a"] - r["MOTA_c"]) for r in rows], "MOTA: a − c [p.p.]")):
        ax.barh(y, d, color=["#2a78d6" if v > 0 else "#eb6834" for v in d], height=0.6)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(title)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, seqs)
    axes[0].set_ylabel("sekwencja (test)")
    axes[0].invert_yaxis()
    fig.supxlabel("niebieski = lepsza konfiguracja a, pomarańczowy = lepsza c (analiza po teście, nieużywana do wyboru)",
                  fontsize=7.5, color=MUTED)
    return fig


# ---------------------------------------------------------------- new figures: E6, E7, E8
def _e6_runs(R: Results) -> dict[str, dict]:
    runs = {}
    for r in R.glob("E6", "*_e6_nuscenes_detection_*.json"):
        runs[r["model"]] = r                                    # oldest first; one model per process
    return runs


def e6_car_bev_ap40_distance(R: Results):
    order = ["clean_666", "clean_1", "zoo", "second", "pv_rcnn", "voxel_rcnn_car"]
    runs = _e6_runs(R)
    car = {m: runs[m]["metrics"]["results"][m]["aligned"]["front"]["bev"]["Car"] for m in order}
    bins = list(car["clean_666"]["by_distance"])
    gt = [car["clean_666"]["by_distance"][b]["num_gt"] for b in bins]
    assert all([car[m]["by_distance"][b]["num_gt"] for b in bins] == gt for m in order)
    fig, ax = figure(7.0)
    w = 0.8 / len(order)
    x = np.arange(len(bins))
    for k, m in enumerate(order):
        vals = [pct(car[m]["by_distance"][b]["AP40"]) for b in bins]
        xs = x + (k - (len(order) - 1) / 2) * w
        ax.bar(xs, vals, w - 0.02, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.8, num(v, 1), ha="center", va="bottom", fontsize=6, rotation=90)
    ax.set_xticks(x, [f"{dist_label(b)}\n(GT: {n})" for b, n in zip(bins, gt)])
    ax.set_xlabel("odległość od LiDAR-u")
    ax.set_ylabel(f"{AP40} BEV samochodów [%]")
    ax.set_ylim(0, 85)
    ax.legend(loc="upper right", ncol=2, fontsize=7)
    return fig


def e7_car_distance_effort_mota(R: Results):
    (run,) = R.glob("E7", "*_e7_nuscenes_tracking_*.json")
    res = run["metrics"]["results"]
    models = ["clean_666", "second", "pv_rcnn"]
    subsets = ["Car 0-20", "Car 20-40", "Car 40+"]
    confs = {"a_chosen": ("-", None, "a: 0,6/3/5"), "c_default": ("--", "white", "c: 0,5/3/3")}
    x = np.arange(len(subsets))
    fig, axes = figure(7.5, 1, 2)
    for m in models:
        for conf, (ls, mfc, clabel) in confs.items():
            h = [res[m][conf]["subsets"][s]["headline"] for s in subsets]
            lab = f"{MODEL_LABELS[m]}, {clabel}"
            axes[0].plot(x, [v["effort_v21_ratio"] for v in h], ls=ls, marker=MODEL_MARKERS[m], mfc=mfc,
                         color=MODEL_COLORS[m], label=lab)
            axes[1].plot(x, [pct(v["MOTA"]) for v in h], ls=ls, marker=MODEL_MARKERS[m], mfc=mfc,
                         color=MODEL_COLORS[m], label=lab)
    axes[0].axhline(1.0, color=MUTED, lw=0.8)
    axes[0].text(x[-1], 0.995, "system = ręcznie", fontsize=7, color=MUTED, ha="right", va="top")
    axes[0].set_ylabel("stosunek wysiłku v2.1")
    axes[0].set_title("Wysiłek v2.1 (klatki kluczowe 2 Hz)")
    axes[1].axhline(0.0, color=MUTED, lw=0.6)
    axes[1].set_ylabel("MOTA [%]")
    axes[1].set_title("MOTA")
    for ax in axes:
        ax.set_xticks(x, [dist_label(s.split(" ")[1]) for s in subsets])
        ax.set_xlabel("odległość samochodu od LiDAR-u")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2, fontsize=7)
    return fig


E8_VARIANTS = {"none": ("bez wygładzania", INK, "s"), "rts": ("RTS (pozycja, kąt)", "#2a78d6", "o"),
               "median_size": ("mediana rozmiaru", "#eb6834", "^"), "rts_median_size": ("RTS + mediana rozmiaru", "#1baf7a", "D")}


def e8_effort_vs_tau_fix_smoothing(R: Results):
    run = R.run("E8", E8_RUN)
    res = run["metrics"]["kitti_dev"]["results"]
    shifts = [("-0.10", -0.1), ("default", 0.0), ("+0.10", 0.1)]
    confs = {"a_chosen": "konfiguracja a (0,6/3/5)", "c_default": "konfiguracja c (0,5/3/3)"}
    fig, axes = figure(11.0, 2, 2, sharex=True)
    for j, (conf, title) in enumerate(confs.items()):
        ref = [res[conf]["none"]["headline"]["v21"][k]["effort_ratio"] for k, _ in shifts]
        for v, (label, color, mk) in E8_VARIANTS.items():
            y = [res[conf][v]["headline"]["v21"][k]["effort_ratio"] for k, _ in shifts]
            xs = [s for _, s in shifts]
            axes[0, j].plot(xs, y, marker=mk, color=color, label=label, lw=1.3)
            axes[1, j].plot(xs, [pct(a / b - 1.0) for a, b in zip(y, ref)], marker=mk, color=color, label=label, lw=1.3)
        axes[0, j].set_title(title)
        axes[1, j].axhline(0.0, color=MUTED, lw=0.8)
        axes[1, j].set_xlabel(f"przesunięcie {TAU_FIX}")
        axes[1, j].set_xticks([s for _, s in shifts], [thr(s) for _, s in shifts])
    axes[1, 0].axhline(-2.0, color=MUTED, lw=0.8, ls=":")
    axes[1, 0].text(0.1, -2.08, "reguła wyboru: −2 %", fontsize=7, color=MUTED, ha="right", va="top")
    axes[0, 0].set_ylabel("stosunek wysiłku v2.1")
    axes[1, 0].set_ylabel("zmiana względem\nbez wygładzania [%]")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4, fontsize=7)
    return fig


FIGURES = [
    Fig("e0_leakage_vs_seed_car", "Przeciek danych a rozrzut ziaren losowania (samochody)",
        "Różnica AP40 samochodów między PointPillars trenowanym na pełnym zbiorze treningowym i na czystym (bez "
        "przejazdów z sekwencji śledzenia; ziarno 666), obok różnicy dwóch ziaren modelu czystego (1 − 666), na 14 "
        "sekwencjach śledzenia, których przejazdy są w pełnym zbiorze treningowym, na 7 czystych sekwencjach i na KITTI "
        "val (AP R40 3D, poziom średni, oficjalny skrypt ewaluacji OpenPCDet). Na sekwencjach śledzenia: metryka "
        "repozytorium (AP40 bez filtra trudności, przycięcie do pola widzenia kamery). Odpowiednik "
        "`figures/e0_leakage_vs_seed_car.pdf` (notebook `99_results_overview`).", e0_leakage_vs_seed_car),
    Fig("e1_car_ap40_distance", "AP samochodów wg odległości na KITTI val (E1)",
        "AP40 3D i BEV samochodów w przedziałach odległości od LiDAR-u (0–20, 20–40, > 40 m), PointPillars czysty, "
        "ziarno 666 i ziarno 1, moduł detekcji systemu z przycięciem do pola widzenia kamery, metryka repozytorium. "
        "Odpowiednik `figures/e1_car_ap40_distance.pdf` (notebook `10_detectors`).", e1_car_ap40_distance),
    Fig("e1_dev_mota_per_sequence", "MOTA na sekwencjach dev (E1)",
        "MOTA na każdej z 11 sekwencji dev, detektor PointPillars czysty (słupki: ziarno 666, punkty: ziarno 1), "
        "próg 0,5, tracker z pierwotnymi parametrami (max_age 3). Odpowiednik `figures/e1_dev_mota_per_sequence.pdf` "
        "(notebook `20_tracking`).", e1_dev_mota_per_sequence),
    Fig("e3_threshold_effort_models", "Próg pewności a wysiłek i MOTA (E3)",
        "Stosunek wysiłku według modeli v1, v2, v2.1 i MOTA w funkcji progu pewności detekcji (dev, tracker wyjściowy "
        "0,5/3/3); kółko = minimum. Próg 0,1 pominięty (MOTA −50,0 %, poza skalą). Odpowiednik "
        "`figures/e3_threshold_effort_models.pdf` (notebook `30_effort`).", e3_threshold_effort_models),
    Fig("e3_effort_vs_tau_fix", "Wysiłek a próg poprawki τ_fix (E3)",
        "Konfiguracja c (0,5/3/3: próg, min_hits, max_age) na dev: liczba operacji ręcznie i z systemem (v2, v2.1) oraz "
        "ich stosunek w funkcji przesunięcia τ_fix wszystkich klas naraz (wartości wyjściowe: Car 0,7, Pedestrian i "
        "Cyclist 0,5). Odpowiednik `figures/e3_effort_vs_tau_fix.pdf` (notebook `30_effort`).", e3_effort_vs_tau_fix),
    Fig("e3_joint_grid", "Wspólna siatka próg × min_hits × max_age (E3)",
        "24 konfiguracje na dev: stosunek wysiłku v2.1 a MOTA, kolor i znacznik = próg pewności; szare pole = "
        "tolerancja 2 % od minimum v2.1 z reguły wyboru; obwiedziona i podpisana = konfiguracja wybrana 0,6/3/5. "
        "Zakresy osi z danych, widoczne wszystkie 24 punkty. Odpowiednik `figures/e3_joint_grid.pdf` "
        "(notebook `30_effort`).", e3_joint_grid),
    Fig("e4_threshold_sweep", "Przegląd progów pewności dla pięciu detektorów (E4)",
        "MOTA i stosunek wysiłku v2.1 (wszystkie klasy i tylko Car) w funkcji progu pewności na 7 czystych "
        "sekwencjach śledzenia, tracker wyjściowy; kółko = najlepszy punkt krzywej (wyrocznia wybrana na danych "
        "ewaluacyjnych, z sekwencją 0019 z podziału testowego; opisowo, nieużywane do wyboru). Odpowiednik "
        "`figures/e4_threshold_sweep.pdf` (notebook `10_detectors`).", e4_threshold_sweep),
    Fig("e5_warm_steps", "Czas kroków potoku na klatkę (E5)",
        "Mediana czasu na klatkę w ciepłym procesie (dev, PointPillars czysty, RTX 4070) dla kroków odczyt, detekcja, "
        "śledzenie, eksport; wąsy = kwartyle Q1–Q3. Odpowiednik `figures/e5_warm_steps.pdf` (notebook "
        "`99_results_overview`).", e5_warm_steps),
    Fig("test_effort_vs_tau_fix", "Wysiłek a τ_fix na teście i dev (konfiguracja a)",
        "Jedyny przebieg na podziale testowym (plan zamrożony przed testem), konfiguracja a (0,6/3/5): stosunek "
        "wysiłku v2 i v2.1 oraz koszt względny (ręcznie i z systemem v2.1, względem kosztu ręcznego przy przesunięciu "
        "0) w funkcji przesunięcia τ_fix; linia ciągła = test (bez zmian), przerywana = dev. Dev: przeliczony przebieg "
        "siatki E3 po poprawce parowania skanów z etykietami (0,6/3/5, PointPillars czysty, ziarno 666; punkt przy "
        "przesunięciu 0 równy przebiegowi siatki tej konfiguracji), nie część dev przebiegu testowego. Odpowiednik "
        "`figures/test_effort_vs_tau_fix.pdf` (notebook `30_effort`, tam dev nadal z przebiegu testowego).",
        test_effort_vs_tau_fix),
    Fig("posthoc_test_a_vs_c", "Analiza po teście (nieużywana do wyboru): konfiguracje a i c na sekwencjach testu",
        "Analiza po teście (nieużywana do wyboru): różnica wysiłku v2.1 (c − a) i MOTA (a − c) na każdej z 10 "
        "sekwencji testu; niebieski = lepsza a, pomarańczowy = lepsza c. Odpowiednik "
        "`figures/posthoc_test_a_vs_c.pdf` (notebook `99_results_overview`).", posthoc_test_a_vs_c),
    Fig("e6_car_bev_ap40_distance", "AP BEV samochodów wg odległości na nuScenes mini (E6)",
        "AP40 BEV samochodów w przedziałach odległości od LiDAR-u dla wszystkich sześciu detektorów trenowanych na "
        "KITTI, bez strojenia, na klatkach kluczowych nuScenes v1.0-mini: punkty dopasowane do układu KITTI, klin "
        "przedni ±39,75°, metryka repozytorium (IoU 0,7). Pod przedziałem liczba obiektów GT (ta sama dla wszystkich "
        "modeli). Nowy wykres.", e6_car_bev_ap40_distance),
    Fig("e7_car_distance_effort_mota", "Wysiłek v2.1 i MOTA samochodów wg odległości na nuScenes mini (E7)",
        "Stosunek wysiłku v2.1 i MOTA dla samochodów w przedziałach odległości (0–20, 20–40, > 40 m) na nuScenes "
        "v1.0-mini (klin przedni, punkty dopasowane do układu KITTI), PointPillars czysty (ziarno 666), SECOND i "
        "PV-RCNN, konfiguracje a (0,6/3/5, linia ciągła) i c (0,5/3/3, przerywana). Śledzenie na wszystkich klatkach "
        "10 Hz, CLEAR MOT i wysiłek na klatkach kluczowych 2 Hz: wysiłek nie jest wprost porównywalny z KITTI. "
        "Opisowo, bez wyboru. Nowy wykres.", e7_car_distance_effort_mota),
    Fig("e8_effort_vs_tau_fix_smoothing",
        "Analiza po teście (nieużywana do wyboru): wysiłek v2.1 a τ_fix dla wariantów wygładzania (E8)",
        "Analiza po teście (nieużywana do wyboru). KITTI dev, detekcje PointPillars czysty (ziarno 666), konfiguracje "
        "a i c: stosunek wysiłku v2.1 przy przesunięciu τ_fix −0,1 / 0 / +0,1 dla czterech wariantów wygładzania "
        "śladów (etap 1); dolny rząd: zmiana względem wariantu bez wygładzania; kropkowana linia = próg −2 % reguły "
        "wyboru (dotyczy tylko konfiguracji a). Po poprawce parowania skanów z etykietami regułę spełniają mediana "
        "rozmiaru i RTS + mediana rozmiaru, wybrany byłby RTS + mediana rozmiaru; E8 zamknięty po etapie 1 (decyzja "
        "z 2026-12-10, podjęta na wyniku sprzed poprawki, gdy żaden wariant nie spełniał reguły), test "
        "nieuruchamiany. Nowy wykres.", e8_effort_vs_tau_fix_smoothing),
]


# ---------------------------------------------------------------- main
def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def write_readme(figs: list[Fig]) -> Path:
    lines = [
        "# Wykresy do pracy (wersje polskie)",
        "",
        "Generuje je wyłącznie `python -m scripts.make_thesis_figures` z plików wyników w `results/` (CPU, bez GPU,",
        "bez cache detekcji); ten plik też. Oryginalne wykresy notebooków w `figures/` nie są zmieniane.",
        "Wspólny styl: PDF wektorowy, jedna czcionka (DejaVu Sans, osadzona, także w indeksach), przecinek dziesiętny,",
        "szerokość 15 cm (kolumna tekstu A4). Kolor należy do modelu / modelu wysiłku / wariantu i jest stały we",
        "wszystkich wykresach; linie różnią się też znacznikiem (czytelne w druku w skali szarości).",
        "",
    ]
    for f in figs:
        lines += [f"## `{f.name}.pdf` – {f.title}", "", f.description, "", "Pliki wyników:"]
        lines += [f"* `{s}`" for s in f.sources]
        lines.append("")
    path = OUT / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=PROJECT_ROOT / "results", help="results/ folder to read")
    ap.add_argument("--only", nargs="*", default=None, help="figure name prefixes (default: all)")
    args = ap.parse_args(argv)
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    figs = [f for f in FIGURES if not args.only or any(f.name.startswith(p) for p in args.only)]
    for f in figs:
        R = Results(args.results)
        fig = f.make(R)
        comma_axes(fig)
        path = OUT / f"{f.name}.pdf"
        fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})   # same bytes for the same data
        plt.close(fig)
        f.sources = sorted({_rel(p) for p in R.used})
        print(f"{_rel(path)}  <-  {len(f.sources)} result file(s)")
    if not args.only:
        print(_rel(write_readme(figs)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
