"""重用 Stage 3 驗證 predictions 與原始一對一 IoU 配對。"""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .factoryvision_common import ROOT, read_json, stage_config, stage_module, stage_root
else:
    from factoryvision_common import ROOT, read_json, stage_config, stage_module, stage_root

SOURCE = stage_root(3) / "experiments" / "validation_predictions.json"
OVERLAPS = ROOT / "audits" / "stage2_validation_audit.json"
OUTPUT = ROOT / "audits" / "threshold_optimization"
GRID = np.arange(1, 91) / 100
MODES = ("T0", "T1", "T2", "T3")
KEYS = ("tp", "fp", "fn", "precision", "recall", "f1", "f2")


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def source_groups(records, manifest=None):
    images = {row["image"] for row in records}
    if manifest is not None:
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            pairs = list(csv.DictReader(stream))
        groups = {row["image"]: row["group"] for row in pairs}
        if groups.keys() != images or len(groups) != len(pairs) or not all(groups.values()):
            raise ValueError("群組 CSV 須以 image,group 完整覆蓋影像 ID，每張一列且群組不得留白。")
        return groups, "external_group_manifest"
    if not OVERLAPS.exists():
        return {image: image for image in images}, "image_kfold"

    # 若同一訓練裁切與兩張驗證影像重疊，將兩張驗證影像納入同一連通群。
    parent = {image: image for image in images}

    def leader(node):
        while node != parent[node]:
            node = parent[node]
        return node

    for pair in read_json(OVERLAPS)["confirmed_pairs"]:
        image = Path(pair["validation"]).name
        if image in images and pair["overlap_rgb_exact"]:
            anchor = pair["train"]
            parent.setdefault(anchor, anchor)
            left, right = sorted((leader(image), leader(anchor)))
            parent[right] = left
    groups = {image: leader(image) for image in images}
    mode = "confirmed_overlap_groups" if len(set(groups.values())) < len(images) else "image_kfold"
    return groups, mode


def five_folds(group_ids, seed):
    members = defaultdict(list)
    for index, group in enumerate(group_ids):
        members[group].append(index)
    if len(members) < 5:
        raise ValueError("五折保留評估至少需要五個來源群組。")

    def priority(group):
        # 固定同大小群組的次序，避免套件版本或檔名中的類別順序改變分折。
        tie = hashlib.sha256(f"{seed}:{group}".encode("utf-8")).digest()
        return -len(members[group]), tie, group

    folds = [[] for _ in range(5)]
    for group in sorted(members, key=priority):
        smallest = min(range(len(folds)), key=lambda i: (len(folds[i]), i))
        folds[smallest].extend(members[group])
    all_indices = set(range(len(group_ids)))
    for test in folds:
        yield sorted(all_indices.difference(test)), sorted(test)


def validate_records(records, config):
    images = set()
    n_classes = len(config["class_order"])
    if not records:
        raise ValueError("預測 JSON 沒有影像紀錄。")
    for record in records:
        if record["image"] in images or record["bbox_format"] != config["bbox_format"]:
            raise ValueError(f"影像重複或座標格式錯誤：{record['image']}")
        images.add(record["image"])
        for box in record["ground_truth"] + record["predictions"]:
            x1, y1, x2, y2 = box["bbox"]
            if (type(box["class_id"]) is not int or not 0 <= box["class_id"] < n_classes
                    or not all(map(math.isfinite, (x1, y1, x2, y2)))
                    or x1 > x2 or y1 > y2):
                raise ValueError(f"無效的類別索引或座標：{record['image']}")
        if any(not 0 <= p["confidence"] <= 1 for p in record["predictions"]):
            raise ValueError(f"無效的信心值：{record['image']}")


def image_sweep(records, class_count, iou):
    match = stage_module(3, "metrics").match_image
    counts = np.zeros((len(records), len(GRID), class_count, 3), dtype=int)
    for index, record in enumerate(records):
        for gt in record["ground_truth"]:
            counts[index, :, gt["class_id"], 2] += 1
        detail = match(record, GRID[0], iou)
        # 同類同影像由高至低配對。提高門檻只移除排序尾端，已配對的前綴不變。
        for result in detail["matches"]:
            pred = result["prediction"]
            grid = GRID <= pred["confidence"]
            counts[index, grid, pred["class_id"], 0] += 1
            counts[index, grid, pred["class_id"], 2] -= 1
        for pred in detail["false_positives"]:
            counts[index, GRID <= pred["confidence"], pred["class_id"], 1] += 1
    return counts


def scores(counts):
    tp, fp, fn = map(int, counts)
    result = stage_module(3, "metrics").precision_recall(tp, fp, fn)
    denominator = 5 * tp + 4 * fn + fp
    return {**result, "f2": 5 * tp / denominator if denominator else 0.0}


def best_index(counts, objective, baseline_index):
    candidates = [scores(row)[objective] for row in counts]
    return max(range(len(GRID)), key=lambda i: (candidates[i], -abs(i - baseline_index), i))


def select_thresholds(counts, baseline_index):
    n_classes = counts.shape[1]
    global_index = best_index(counts.sum(axis=1), "f1", baseline_index)
    return {
        "T0": [baseline_index] * n_classes,
        "T1": [global_index] * n_classes,
        "T2": [best_index(counts[:, c], "f1", baseline_index) for c in range(n_classes)],
        "T3": [best_index(counts[:, c], "f2", baseline_index) for c in range(n_classes)],
    }


def describe(counts, names, thresholds):
    by_class = [scores(row) for row in counts]
    yield "micro", "", scores(counts.sum(axis=0))
    macro = {key: math.fsum(row[key] for row in by_class) / len(names) for key in KEYS[3:]}
    yield "macro", "", dict.fromkeys(KEYS[:3], "") | macro
    for name, threshold, metrics in zip(names, thresholds, by_class):
        yield name, threshold, metrics


def figures(output, comparison, sweep, names):
    def save(figure, name):
        figure.tight_layout()
        figure.savefig(output / f"{name}.png", dpi=150)
        plt.close(figure)

    fig, ax = plt.subplots()
    for name in ["micro", *names]:
        rows = [row for row in sweep if row["class_name"] == name]
        ax.plot([r["recall"] for r in rows], [r["precision"] for r in rows], label=name)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
           title="Validation operating points (IoU ≥ 0.50)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    save(fig, "precision_recall_curve")

    titles = {"full_data": "Full validation set", "out_of_fold": "Held-out folds"}
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for ax, scope in zip(axes, titles):
        for index, mode in enumerate(MODES):
            rows = {r["class_name"]: r for r in comparison if r["scope"] == scope and r["mode"] == mode}
            ax.bar(np.arange(len(names)) + (index - 1.5) * 0.19,
                   [rows[name]["recall"] for name in names], width=0.18, label=mode)
        ax.set(title=titles[scope], ylabel="Recall", ylim=(0, 1.15), yticks=np.arange(0, 1.01, 0.2))
        ax.legend(ncol=4)
    axes[-1].set_xticks(range(len(names)), names)
    save(fig, "per_class_recall")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, scope in zip(axes, titles):
        rows = [r for r in comparison if r["scope"] == scope and r["class_name"] == "micro"]
        x = np.arange(len(rows))
        ax.bar(x - 0.18, [r["fn"] for r in rows], width=0.35, label="FN")
        ax.bar(x + 0.18, [r["fp"] for r in rows], width=0.35, label="FP")
        ax.set(xticks=x, xticklabels=[r["mode"] for r in rows], title=titles[scope])
        ax.legend()
    axes[0].set_ylabel("Boxes")
    save(fig, "failure_comparison")


def run(manifest):
    config = stage_config(3)
    names = config["class_order"]
    iou = config["evaluation"]["matching_iou_threshold"]
    baseline = config["confidence_threshold"]
    baseline_index = list(GRID).index(baseline)
    records = sorted(read_json(SOURCE), key=lambda row: row["image"])
    validate_records(records, config)
    groups, split = source_groups(records, manifest)
    group_ids = [groups[row["image"]] for row in records]
    seed = config["seed"]
    folds = five_folds(group_ids, seed)

    images = image_sweep(records, len(names), iou)
    totals = images.sum(axis=0)
    baseline_summary = read_json(SOURCE.with_name("summary.json"))["fixed_threshold_metrics"]
    reference = stage_module(3, "metrics").evaluate_threshold(records, baseline, names, iou)[0]
    if reference != baseline_summary:
        raise RuntimeError("原始 metrics.py 重算與 Stage 3 基準紀錄不一致。")
    direct = np.asarray([[row[key] for key in KEYS[:3]] for row in reference["per_class"]])
    if not np.array_equal(totals[baseline_index], direct):
        raise RuntimeError("門檻搜尋的基準計數與原始配對不一致。")

    def metric_rows(base, counts, thresholds):
        return [{**base, "class_name": name, "threshold": threshold, **result}
                for name, threshold, result in describe(counts, names, thresholds)]

    sweep = [row for i, threshold in enumerate(GRID)
             for row in metric_rows({"global_threshold": threshold}, totals[i], [threshold] * len(names))]
    comparison, fold_results, assignments, fold_thresholds = [], [], [], []
    full = select_thresholds(totals, baseline_index)
    class_ids = np.arange(len(names))
    pooled = dict.fromkeys(MODES)
    for fold, (fit, test) in enumerate(folds, 1):
        thresholds = select_thresholds(images[fit].sum(axis=0), baseline_index)
        test_counts = images[test].sum(axis=0)
        fold_thresholds.append({"fold": fold, "fit_images": len(fit), "held_out_images": len(test),
                                "modes": {mode: GRID[idx].tolist() for mode, idx in thresholds.items()}})
        for mode, idx in thresholds.items():
            counts = test_counts[idx, class_ids]
            pooled[mode] = counts if pooled[mode] is None else pooled[mode] + counts
            fold_results.extend(metric_rows({"fold": fold, "mode": mode}, counts, GRID[idx]))
        assignments.extend({"fold": fold, "image": records[i]["image"], "group": group_ids[i]} for i in test)
    if not np.array_equal(pooled["T0"], direct):
        raise RuntimeError("五折合計的基準計數不一致。")
    for scope in ("full_data", "out_of_fold"):
        for mode, idx in full.items():
            counts = totals[idx, class_ids] if scope == "full_data" else pooled[mode]
            thresholds = GRID[idx] if scope == "full_data" else [""] * len(names)
            comparison.extend(metric_rows({"scope": scope, "mode": mode}, counts, thresholds))

    multiplicities = Counter(group_ids)
    metadata = {
        "source": str(SOURCE.relative_to(ROOT)),
        "predictions_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "class_order": names, "matching_iou": iou, "baseline_verified": True,
        "search_grid": {"start": 0.01, "stop": 0.90, "step": 0.01},
        "split": split, "split_seed": seed, "images": len(records),
        "split_order": "largest groups first; SHA-256(seed:group); smallest fold then fold number",
        "groups": len(multiplicities), "multi_image_groups": sum(n > 1 for n in multiplicities.values()),
        "full_data": {mode: dict(zip(names, GRID[idx].tolist())) for mode, idx in full.items()},
        "folds": fold_thresholds,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "thresholds.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for name, rows in (("comparison", comparison), ("threshold_sweep", sweep),
                       ("fold_results", fold_results), ("fold_assignments", assignments)):
        save_csv(OUTPUT / f"{name}.csv", rows)
    figures(OUTPUT, comparison, sweep, names)
    print(f"基準已核對，{len(records)} 張、{len(multiplicities)} 群、五折結果寫入 {OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=Path, help="可選來源群組 CSV，欄位 image,group。")
    run(parser.parse_args().groups)
