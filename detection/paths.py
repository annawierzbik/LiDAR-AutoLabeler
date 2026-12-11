"""Default detector config and weights (no torch import, so cheap to use anywhere)."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPENPCDET_ROOT = PROJECT_ROOT / "OpenPCDet"
DEFAULT_CFG = OPENPCDET_ROOT / "tools" / "cfgs" / "kitti_models" / "pointpillar.yaml"
DEFAULT_CKPT = PROJECT_ROOT / "checkpoints" / "pointpillar_7728.pth"
# score threshold of the CLI and of the default model: chosen on dev by the E3 joint grid and confirmed on
# the test split (docs/adr/0034, results/TEST, docs/adr/0037); the application reads it per model from detection/registry.yaml (ADR 0040)
DEFAULT_SCORE_THRESHOLD = 0.6
