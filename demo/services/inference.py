"""協調單張分析，候選框推論與門檻篩選可獨立使用。"""

from demo.services.classifier import classify, load_classifier
from demo.services.detector import detect, load_detector
from demo.services.explainability import gradcam
from demo.utils.device import run_with_cpu_fallback
from tools.factoryvision_common import filter_detections, stage_config


def load_model(stage, device):
    return load_detector(device) if stage == 3 else load_classifier(stage, device)


def analyze(image, device, model_provider=load_model):
    classes = tuple(stage_config(3)["class_order"])

    def classification(stage, actual):
        classifier = model_provider(stage, actual)
        if classifier.class_order != classes:
            raise ValueError(f"Stage {stage} 與 YOLO 的類別順序不一致。")
        return classify(classifier, image)

    return {
        "classifications": {
            f"stage{stage}": run_with_cpu_fallback(device, lambda actual: classification(stage, actual))
            for stage in (1, 2)
        },
        "detection": run_with_cpu_fallback(device, lambda actual: detect(model_provider(3, actual), image)),
        "requested_device": device,
    }


def explain(image, class_id, device, model_provider=load_model):
    return {
        f"stage{stage}": run_with_cpu_fallback(
            device, lambda actual: gradcam(model_provider(stage, actual), image, class_id)
        ) for stage in (1, 2)
    }


def results_at_threshold(analysis, mode, thresholds):
    detection = analysis["detection"]
    classes = stage_config(3)["class_order"]
    return {
        "requested_device": analysis["requested_device"],
        "classifications": analysis["classifications"],
        "detection": {**detection, "mode": mode, "thresholds": dict(zip(classes, thresholds)),
                      "candidate_count": len(detection["predictions"]),
                      "predictions": filter_detections(detection["predictions"], thresholds)},
    }
