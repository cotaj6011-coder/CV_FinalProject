"""Stage 3 推論與信心值設定。"""

from dataclasses import dataclass
from threading import RLock
from time import perf_counter

import numpy as np
import torch

from demo.utils.device import resolve_device, synchronize
from tools.factoryvision_common import (
    THRESHOLD_REPORT, read_json, stage_config, stage_module, validate_thresholds,
)


@dataclass
class Detector:
    model: object
    config: dict
    device: torch.device
    lock: RLock


def load_detector(device="cpu"):
    device = resolve_device(device)
    config = stage_config(3)
    model = stage_module(3, "model").load_final_model()
    names = config["class_order"]
    if model.names != dict(enumerate(names)):
        raise ValueError("YOLO checkpoint 類別索引和 Stage 3 設定不一致。")
    return Detector(model, config, device, RLock())


@torch.inference_mode()
def detect(detector, image):
    config = detector.config
    evaluation = config["evaluation"]
    with detector.lock:
        synchronize(detector.device)
        started = perf_counter()
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        result = detector.model.predict(
            source=bgr, device=str(detector.device), batch=1, imgsz=config["input_size"],
            conf=evaluation["ap_min_confidence"], iou=config["nms_iou_threshold"],
            max_det=evaluation["max_detections"], half=False, verbose=False, save=False,
        )[0]
        boxes = result.boxes.data.cpu().tolist()
        synchronize(detector.device)
        elapsed = (perf_counter() - started) * 1000
    names = config["class_order"]
    predictions = [
        {"class_id": int(class_id), "class_name": names[int(class_id)],
         "confidence": confidence, "bbox": [x1, y1, x2, y2]}
        for x1, y1, x2, y2, confidence, class_id in boxes
    ]
    return {"predictions": predictions, "device": str(detector.device), "elapsed_ms": elapsed,
            "candidate_floor": evaluation["ap_min_confidence"], "bbox_format": config["bbox_format"]}


def detection_thresholds(mode, manual=None):
    config = stage_config(3)
    names = config["class_order"]
    if mode == "fixed":
        values = [config["confidence_threshold"]] * len(names)
    elif mode == "manual" and manual is not None:
        values = [manual] * len(names)
    elif mode in ("T2", "T3"):
        report = read_json(THRESHOLD_REPORT)
        if report["class_order"] != names:
            raise ValueError("門檻報告與 YOLO 的類別順序不一致。")
        values = [report["full_data"][mode][name] for name in names]
    else:
        raise ValueError(f"不支援的偵測門檻模式：{mode}")
    return validate_thresholds(values, names, config["evaluation"]["ap_min_confidence"])
