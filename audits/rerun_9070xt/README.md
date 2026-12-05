# AMD RX 9070 XT 重跑結果

兩部分都只是補充，`submission/` 下的模型、config、報告完全沒有修改。

1. **重新評估**（[`reevaluation/`](reevaluation/)）：用提交的三個 checkpoint 在 9070 XT 上重算 Validation 指標。Stage 1、2 與報告完全一致，Stage 3 只差 1 個 FP。
2. **去重疊重訓**（[`dedup_retrain/`](dedup_retrain/)）：Train 移除 190 張與 Validation 重疊的影像後，重訓 Stage 2 四組，Validation 準確率仍為 99.26%～100%。

## 環境

| | 正式實驗 | 本次重跑 |
| --- | --- | --- |
| GPU | NVIDIA GeForce RTX 3060 | AMD Radeon RX 9070 XT |
| Python | 3.11.9 | 3.12.10 |
| torch | 2.6.0+cu124 | 2.15.0+rocm10.2.0 |
| torchvision | 0.21.0 | 0.29.2+rocm10.2.0 |
| ultralytics | 8.3.238 | 8.3.238 |

AMD 官方沒有給 9070 XT（gfx1201）用的 torch 2.6，因此 torch 版本不同。其餘套件依各 Stage 的 `requirements.txt`。

## 1. 重新評估

| Stage | 指標 | 報告 | 9070 XT 重算 |
| --- | --- | --- | --- |
| 1（E2 SurfaceCNN） | Accuracy／Macro F1 | 97.78%／97.76% | 97.78%／97.76% |
| 2（MobileNetV3 FE） | Accuracy／Macro F1 | 100%／100% | 100%／100% |
| 3（YOLO11n） | mAP@0.5 | 73.35% | 73.36% |
| 3 | mAP@0.5:0.95 | 42.87% | 42.87% |
| 3 | conf=0.25 TP／FP／FN | 446／185／195 | 446／186／195 |
| 3 | conf=0.25 Micro P／R | 70.68%／69.58% | 70.57%／69.58% |
| 3 | 官方 max-F1 點 Macro P／R | 68.64%／69.77% | 68.56%／70.02% |

Stage 3 的小差異應來自 GPU 與 torch 版本不同：浮點誤差讓 1 個分數接近 0.25 的框跨過門檻。推論時間在不同硬體上量測，不與報告比較。

執行方式（各 Stage 根目錄；`<STUDENT_PUBLIC>` 為課程資料根目錄）：

```powershell
# Stage 1
python src/evaluate.py --data-root "<STUDENT_PUBLIC>/classification" --device cuda --output-dir "<輸出資料夾>"
# Stage 2
python src/evaluate.py --data "<STUDENT_PUBLIC>/classification" --device cuda --output "<輸出資料夾>"
# Stage 3：evaluate.py 會寫入 Stage 內的 experiments/，因此先複製整個 Stage 3 資料夾再執行
python src/evaluate.py --data-root "<STUDENT_PUBLIC>" --device 0
```

| 資料夾 | 內容 |
| --- | --- |
| `reevaluation/stage1/` | `metrics.json`、`predictions.json`、`failure_cases.json`、Confusion Matrix |
| `reevaluation/stage2/` | `metrics.json`、`predictions.json`、Confusion Matrix |
| `reevaluation/stage3/` | `summary.json`、`threshold_sweep.json`、`failure_cases.json`、各類 AP、門檻掃描、PR 曲線、Confusion Matrix |

## 2. 去重疊重訓

詳見 [`dedup_retrain/README.md`](dedup_retrain/README.md)；重現腳本為 [`tools/stage2_dedup_experiment.py`](../../tools/stage2_dedup_experiment.py)。

| 組別 | 原本 Val Acc | 去重疊後 Val Acc |
| --- | --- | --- |
| MobileNetV3 FE（正式提交） | 100% | 99.63% |
| MobileNetV3 FT | 100% | 99.63% |
| ResNet18 FE | 99.26% | 99.26% |
| ResNet18 FT | 100% | 100% |

限制：單一 seed、訓練資料同時少了 15%、硬體不同、Validation 同時用於選模，重疊數量只是已確認的下限。
