"""共用原始 Stage 設定與低門檻候選框篩選。"""

import importlib.util
import json
import math
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD_REPORT = ROOT / "audits" / "threshold_optimization" / "thresholds.json"


def stage_root(stage):
    return ROOT / "submission" / f"Team07_Stage{stage}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stage_config(stage):
    return read_json(stage_root(stage) / "config.json")


@cache
def stage_module(stage, module):
    # 各 Stage 都有 model.py，因此以獨立名稱載入，且不修改 sys.path。
    path = stage_root(stage) / "src" / f"{module}.py"
    spec = importlib.util.spec_from_file_location(f"factoryvision_stage{stage}_{module}", path)
    loaded = importlib.util.module_from_spec(spec)
    source = compile(path.read_bytes(), str(path), "exec")
    exec(source, loaded.__dict__)
    return loaded


def filter_detections(predictions, thresholds):
    return [p for p in predictions if p["confidence"] >= thresholds[p["class_id"]]]


def validate_thresholds(thresholds, class_order, minimum=0.0):
    if len(thresholds) != len(class_order) or any(
        not math.isfinite(value) or not minimum <= value <= 1.0 for value in thresholds
    ):
        raise ValueError("門檻須依類別索引排列，數值須介於候選框信心值下限與 1 之間。")
    return thresholds
