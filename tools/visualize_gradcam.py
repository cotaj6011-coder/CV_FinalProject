"""用既有分類 checkpoint 比較同一張影像、同一目標類別的 Grad-CAM。"""

import argparse
import csv
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image, ImageDraw

from demo.services.classifier import classify, load_classifier
from demo.services.explainability import gradcam
from demo.utils.device import resolve_device, run_with_cpu_fallback
from tools.factoryvision_common import ROOT, stage_config

OUTPUT = ROOT / "audits" / "gradcam"
STAGES = (1, 2)
STRATIFIED_COUNT = 5


def samples_by_class(root, names, seed):
    rng = random.Random(seed)
    samples, selected = [], []
    for class_id, name in enumerate(names):
        files = sorted((root / name).glob("*.png"))
        if len(files) < STRATIFIED_COUNT:
            raise ValueError(f"{root / name} 至少須有 {STRATIFIED_COUNT} 張原始 PNG。")
        samples.extend((path, class_id) for path in files)
        selected.extend(sorted(rng.sample(files, STRATIFIED_COUNT)))
    return samples, selected


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_grid(rows, destination, names):
    tile = (230, 154)
    figure = Image.new("RGB", (tile[0] * 5, tile[1] * len(names)), "#ecedf0")
    draw = ImageDraw.Draw(figure)
    for i, (image_path, label, images) in enumerate(rows):
        x, y = i % 5 * tile[0], i // 5 * tile[1]
        draw.text((x + 6, y + 6), names[label], fill="#172333")
        draw.text((x + 6, y + 24), image_path.name, fill="#172333")
        for column, (image, caption) in enumerate(zip(images, ("Original", "Stage 1", "Stage 2"))):
            left = x + 6 + 74 * column
            picture = image.copy()
            picture.thumbnail((70, 82))
            figure.paste(picture, (left, y + 45))
            draw.text((left, y + 129), caption, fill="#172333")
    figure.save(destination)


def run(data_root, device, seed, failure_limit, output=OUTPUT):
    validation = data_root / "classification" / "validation"
    names = tuple(stage_config(1)["class_order"])
    samples, selected = samples_by_class(validation, names, seed)
    resolve_device(device)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    classifiers = {}

    def with_model(stage, operation):
        def actual(name):
            key = (stage, name)
            if key not in classifiers:
                classifiers[key] = load_classifier(stage, name)
                if classifiers[key].class_order != names:
                    raise ValueError("兩個分類器的類別索引不一致。")
            return operation(classifiers[key])

        return run_with_cpu_fallback(device, actual)

    predicted, rows, failures = {}, [], {stage: [] for stage in STAGES}
    for path, label in samples:
        with Image.open(path) as source:
            image = source.convert("RGB")
        for stage in STAGES:
            result = with_model(stage, lambda model: classify(model, image))
            predicted[path, stage] = result
            correct = result["class_id"] == label
            if not correct:
                failures[stage].append((result["confidence"], path, label, result["class_id"]))
            rows.append({"image": path.relative_to(validation).as_posix(), "stage": stage,
                         "true_class": names[label], "predicted_class": result["class_name"],
                         "confidence": result["confidence"], "correct": correct,
                         "device": result["device"], **result["probabilities"]})

    output.mkdir(parents=True, exist_ok=True)
    for directory in ("stage1", "stage2", "failure_cases"):
        (output / directory).mkdir(exist_ok=True)
    write_csv(output / "predictions.csv", rows)
    manifest = []

    def render(path, label, target, purpose):
        with Image.open(path) as source:
            image = source.convert("RGB")
        overlays = []
        for stage in STAGES:
            result = with_model(stage, lambda model: gradcam(model, image, target))
            directory = output / (f"stage{stage}" if purpose == "sample" else "failure_cases")
            prefix = "_".join((purpose, f"s{stage}", names[label], path.stem, names[target]))
            files = {kind: directory / f"{prefix}_{kind}.png" for kind in ("original", "heatmap", "overlay")}
            for kind, destination in files.items():
                (image if kind == "original" else result[kind]).save(destination)
            overlays.append(result["overlay"])
            manifest.append({
                "purpose": purpose, "image": path.relative_to(validation).as_posix(),
                "true_class": names[label], "target_class": names[target], "stage": stage,
                "predicted_class": predicted[path, stage]["class_name"],
                "target_layer": result["target_layer"], "feature_shape": "x".join(map(str, result["feature_shape"])),
                "flat": result["flat"], "device": result["device"], "seed": seed,
                **{kind: destination.relative_to(output).as_posix() for kind, destination in files.items()},
            })
        return image, *overlays

    labels = dict(samples)
    grid = [(path, labels[path], render(path, labels[path], labels[path], "sample")) for path in selected]
    for stage, errors in failures.items():
        for _, path, label, wrong in sorted(errors, key=lambda row: (-row[0], row[1]))[:failure_limit]:
            render(path, label, label, f"stage{stage}_error_true_target")
            render(path, label, wrong, f"stage{stage}_error_wrong_target")
    save_grid(grid, output / "comparison_grid.png", names)
    write_csv(output / "sample_manifest.csv", manifest)
    report = [
        "# Grad-CAM 實測摘要", "",
        f"共 {len(samples)} 張驗證圖，種子 {seed}，各類抽 {STRATIFIED_COUNT} 張，兩階段各分析至多 {failure_limit} 個錯分案例。", "",
        "| 模型 | 正確 | 錯誤 | 樣本熱力圖無空間變化 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for stage in STAGES:
        flat = sum(r["flat"] for r in manifest if r["stage"] == stage and r["purpose"] == "sample")
        report.append(f"| Stage {stage} | {len(samples) - len(failures[stage])} | {len(failures[stage])} | {flat} |")
    report += ["", "錯分聚焦真值與錯誤預測兩個目標，可用清單追溯同圖同目標的兩模型輸出。",
               "熱力圖屬各張影像內的相對強度，請搭配資料來源與裁切重疊的稽核解讀。", ""]
    (output / "run_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"已輸出 {len(manifest)} 筆熱力圖紀錄至 {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "STUDENT_PUBLIC")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--failure-limit", type=int, default=5)
    args = parser.parse_args()
    if args.failure_limit < 0:
        parser.error("--failure-limit 必須大於或等於 0")
    try:
        run(args.data_root, args.device, args.seed, args.failure_limit)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
