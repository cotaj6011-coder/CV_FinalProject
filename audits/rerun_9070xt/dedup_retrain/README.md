# Stage 2 去重疊補充實驗

**結論：** Train 移除 190 張與 Validation 重疊的影像後重訓，四組 Validation 準確率仍為 99.26%～100%，與原本相比最多多錯 1 張。重疊不是 Stage 2 取得 100% 的主要原因。

本實驗只作補充，正式提交的 `submission/Team07_Stage2`（模型、config、報告）完全沒有修改。

## 背景

各 Stage 報告只寫「一組完全相同影像」（TRN_0504 與 VAL_0101）。[`../../stage2_validation_audit.json`](../../stage2_validation_audit.json) 的複核則確認 Validation 至少 148／270 張與 Train 有裁切重疊（至少 25% 面積像素完全相同），共 217 對。

## 做法

1. Train：移除 audit `confirmed_pairs[].train` 列出的 190 張不重複影像，1,260 → 1,070 張。
2. Validation：270 張不動。
3. 用原本的 `src/train.py` 在 Stage 2 的複本上重訓 2×2 四組；seed=42、15 epochs、batch=32、AdamW、224×224，設定與正式實驗相同。
4. 環境：AMD Radeon RX 9070 XT，torch 2.15.0+rocm10.2.0（正式實驗為 RTX 3060，torch 2.6.0+cu124）。

重現：

```powershell
python tools/stage2_dedup_experiment.py --data "<classification 資料夾>" --workdir "<空資料夾>" --device cuda
```

腳本只在 `--workdir` 內建立資料與 Stage 2 的複本，不改動原始資料或 `submission/`。

## 結果

| 組別 | 原本 Val Acc | 去重疊後 Val Acc | 去重疊後錯分 |
| --- | --- | --- | --- |
| MobileNetV3 FE（正式提交） | 100%（270/270） | 99.63%（269/270） | VAL_0238：scratches → inclusion |
| MobileNetV3 FT | 100% | 99.63% | VAL_0228：scratches → inclusion |
| ResNet18 FE | 99.26% | 99.26% | VAL_0083、VAL_0228（與原本相同兩張） |
| ResNet18 FT | 100% | 100% | 無 |

各組的 `metrics.json`、`history.csv`、學習曲線與 Confusion Matrix 在同名子資料夾；彙整與錯分清單見 [`summary.json`](summary.json)。checkpoint 未納入。

## 限制

- 只跑一次、單一 seed，差 1 張可能只是隨機波動。
- Train 同時少了 15%，分數變化不能全部歸因於去除重疊。
- 硬體與 torch 版本和正式實驗不同。
- Validation 仍是同一批，且用於選模型與 epoch，分數偏樂觀。
- 190 張是已確認的下限，不代表其餘 Train 影像都沒有重疊。
