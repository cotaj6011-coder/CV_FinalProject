"""使用提交版分類器、前處理與類別設定。"""

from dataclasses import dataclass
from threading import RLock
from time import perf_counter

import torch
from torchvision import transforms

from demo.utils.device import resolve_device, synchronize
from tools.factoryvision_common import stage_config, stage_module, stage_root


@dataclass
class Classifier:
    model: torch.nn.Module
    transform: transforms.Compose
    class_order: tuple[str, ...]
    image_mode: str
    device: torch.device
    lock: RLock

    def prepare(self, image):
        return self.transform(image.convert(self.image_mode)).unsqueeze(0).to(self.device)


def load_classifier(stage, device="cpu"):
    if stage not in (1, 2):
        raise ValueError(f"無效的分類階段：{stage}")
    config = stage_config(stage)
    device = resolve_device(device)
    original = stage_module(stage, "model")
    model, checkpoint = original.load_checkpoint(stage_root(stage) / config["checkpoint_file"], device)
    names = tuple(config["class_order"])
    if tuple(checkpoint["class_order"]) != names:
        raise ValueError(f"Stage {stage} checkpoint 類別順序和設定不一致。")
    if stage == 2 and (tuple(original.CLASS_ORDER) != names
                       or checkpoint["architecture"] != config["architecture"]
                       or checkpoint["strategy"] != config["strategy"]):
        raise ValueError("Stage 2 checkpoint 和原始架構設定不一致。")
    for key in ("input_size", "normalization_mean", "normalization_std"):
        if checkpoint[key] != config[key]:
            raise ValueError(f"Stage {stage} checkpoint 的 {key} 和設定不一致。")
    size = config["input_size"]
    size = (size, size) if isinstance(size, int) else tuple(size)
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(config["normalization_mean"], config["normalization_std"]),
    ])
    model.requires_grad_(False)
    return Classifier(model, transform, names, "L" if stage == 1 else "RGB", device, RLock())


@torch.inference_mode()
def classify(classifier, image):
    with classifier.lock:
        synchronize(classifier.device)
        started = perf_counter()
        probabilities = classifier.model(classifier.prepare(image)).softmax(dim=1)[0].cpu().tolist()
        synchronize(classifier.device)
        elapsed = (perf_counter() - started) * 1000
    index = max(range(len(probabilities)), key=probabilities.__getitem__)
    return {
        "class_id": index,
        "class_name": classifier.class_order[index],
        "confidence": probabilities[index],
        "probabilities": dict(zip(classifier.class_order, probabilities)),
        "elapsed_ms": elapsed,
        "device": str(classifier.device),
    }
