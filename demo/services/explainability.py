"""分類 logit 的 Grad-CAM，適用於凍結的特徵抽取模型。"""

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image
from torch import nn


def target_layer(model):
    features = model.features
    # SurfaceCNN 的卷積直接位於 features；MobileNet 的末端卷積區塊保留空間維度。
    for name, layer in reversed(list(features.named_children())):
        if any(isinstance(module, nn.Conv2d) for module in layer.modules()):
            return f"features.{name}", layer
    raise ValueError("模型特徵抽取器缺少卷積層。")


def gradcam(classifier, image, class_id):
    if not 0 <= class_id < len(classifier.class_order):
        raise ValueError(f"無效的解釋目標類別：{class_id}")
    name, layer = target_layer(classifier.model)
    activation = []

    def capture(_layer, _inputs, output):
        activation.append(output)

    with classifier.lock, torch.inference_mode(False), torch.enable_grad():
        # 即使所有參數已凍結，對輸入啟用梯度仍可沿 backbone 求指定 logit 的梯度。
        tensor = classifier.prepare(image).requires_grad_(True)
        hook = layer.register_forward_hook(capture)
        try:
            logits = classifier.model(tensor)
        finally:
            hook.remove()
        if len(activation) != 1 or activation[0].ndim != 4:
            raise RuntimeError(f"Grad-CAM 目標層 {name} 未產生單一空間特徵圖。")
        features = activation[0]
        gradient, = torch.autograd.grad(logits[0, class_id], features)
        with torch.no_grad():
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = (weights * features).sum(dim=1)[0].relu().cpu().numpy()
    if not np.isfinite(cam).all():
        raise RuntimeError(f"Grad-CAM 目標層 {name} 產生非有限數值。")
    minimum, maximum = float(cam.min()), float(cam.max())
    flat = maximum == minimum
    normalized = np.zeros_like(cam) if flat else (cam - minimum) / (maximum - minimum)
    resized = Image.fromarray(normalized).resize(image.size, Image.Resampling.BILINEAR)
    heatmap = Image.fromarray(colormaps["inferno"](np.asarray(resized), bytes=True)[..., :3])
    overlay = image.convert("RGB") if flat else Image.blend(image.convert("RGB"), heatmap, 0.45)
    return {"target_layer": name, "feature_shape": list(cam.shape), "flat": flat,
            "heatmap": heatmap, "overlay": overlay, "device": str(classifier.device)}
