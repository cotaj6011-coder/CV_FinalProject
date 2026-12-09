# FactoryVision 延伸開發說明

## 研究動機

原 YOLO 固定門檻下，Crazing 只配對到 102 個真值框中的 24 個。門檻可能改善漏檢，但誤檢會增加人工複檢量。延伸功能量化這項權衡、以相同影像與目標 logit 比較分類模型的響應區域，並提供可在單張影像切換門檻的展示介面。

## 原始架構與資料盤點

以 Git 基準 `6501b84f6d4419726052b495e8af985c03bd2209` 的正式 checkpoint、`config.json`、各 Stage README 及評估原始碼為準。

| 階段 | 現有模型與權重格式 | 前處理與驗證證據 |
| --- | --- | --- |
| Stage 1 | 原專題比較 PCA+SVM 與四組 SurfaceCNN。正式模型為 E2，epoch 37，`stage1_model.pth` 含 FP32 `state_dict`、類別、前處理和架構設定。SurfaceCNN 有三個卷積 ReLU／MaxPool 區塊、4×4 AdaptiveAvgPool 與兩層全連接。 | 轉灰階、Resize 128×128、ToTensor、mean/std 皆為 0.5。沿用最終 checkpoint 載入器。原驗證預測在 `evaluation/predictions.json`。 |
| Stage 2 | 原專題以 ResNet18、MobileNetV3-Small 各比較 Feature Extraction 與 Full Fine-tuning。正式模型為 MobileNetV3-Small Feature Extraction，epoch 2。 `stage2_model.pth` 含 FP32 `state_dict`、architecture、strategy、類別與前處理；原載入器建六類分類頭後載入，無需網路下載 ImageNet 權重。 | RGB、Resize 224×224、ToTensor、ImageNet mean/std。原驗證預測在 `evaluation/predictions.json`，獨立複核與資料重疊證據在 `audits/stage2_validation_audit.json`。 |
| Stage 3 | COCO 預訓練的 YOLO11n，正式權重選自第 49 個 epoch。 `stage3_model.pt` 是由訓練快照匯出的 Ultralytics 模型，儲存 FP16 權重，分析使用 FP32。 | Ultralytics letterbox 至推論尺寸 320、NMS IoU 0.70、候選信心值下限 0.001、最多 300 框。預測 JSON 為影像記錄列表，含影像 ID、尺寸、真值及預測；兩者座標皆為原像素 `xyxy_pixel`，預測另外含 confidence。原 `src/metrics.py` 使用同類、IoU ≥ 0.50、信心值降序的一對一配對。 |

三個 config 與 checkpoint 的六類索引依序為 `crazing`、`inclusion`、`patches`、`pitted_surface`、`rolled_in_scale`、`scratches`。分類路徑為 `data/STUDENT_PUBLIC/classification/{train,validation}/<class>/*.png`。偵測對應 `detection/{train,validation}/{images,labels_yolo,annotations_voc}/`。兩項任務各有 1,260 張訓練和 270 張驗證影像。原始提交環境詳見 [environment.json](../environment.json) 及各 Stage 的 requirements，主要為 Python 3.11.9、PyTorch 2.6.0+cu124、Torchvision 0.21.0、Ultralytics 8.3.238。Demo 另列支援 Apple Silicon 的相依版本範圍。

## 系統架構

```text
Streamlit 上傳與操作 → 單張推論協調
  ├─ Stage 1、2 分類服務 → 六類機率、預測與計時
  ├─ Stage 3 偵測服務 → 低門檻候選框 → 快取 → 門檻篩選和繪框
  └─ 共同目標類別 → 按需執行 Stage 1、2 Grad-CAM
                             ↓
                     畫面結果與 JSON 匯出

原始 validation_predictions.json → 原始匹配規則 → 門檻掃描與五折保留評估
```

Streamlit 管理 UI 與快取；服務層管理模型載入、原始前處理、推論與視覺化。原本重名的 `model.py` 用各 Stage 專屬模組名從唯讀來源載入。普通推論使用 `torch.inference_mode()`。Grad-CAM 只為指定 logit 對末端卷積特徵圖求梯度，透過輸入保留梯度路徑；模型參數持續凍結。固定門檻、逐類門檻與手動門檻共用每次分析的候選框。

## 真實實驗結果

| 五折保留評估 | Micro F1 | Micro F2 | Crazing Recall | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| T0 固定 0.25 | 70.13% | 69.80% | 23.53% | 185 | 195 |
| T1 全類共用門檻，最佳化 Micro F1 | 70.03% | 70.88% | 28.43% | 209 | 183 |
| T2 各類別 F1 | 70.22% | 70.67% | 39.22% | 200 | 186 |
| T3 各類別 F2 | 63.26% | 72.44% | 60.78% | 470 | 127 |

T2 在全資料上的 Micro F1 為 71.32%，五折保留結果為 70.22%。T3 在保留折將 Crazing 漏檢由 78 框降至 40 框，整體少漏檢 68 框、增加 285 個誤檢。T0 的整體及逐類別結果已與原 Stage 3 基準完全核對。各類門檻、逐折結果、全資料操作點與圖表見 [門檻實驗報告](../audits/threshold_optimization/README.md)。

## 操作與驗收

依 [Demo 安裝手冊](../demo/README.md) 建立 Python 3.11 環境後，從專案根目錄執行：

```sh
python tools/optimize_threshold.py
python tools/visualize_gradcam.py --data-root data/STUDENT_PUBLIC --device cpu --failure-limit 270
streamlit run demo/app.py
python -m compileall -q demo tests tools
python -m unittest discover -s tests -v
git diff --check origin/main...HEAD
git diff --exit-code origin/main...HEAD -- submission/ audits/rerun_9070xt/
```

- Linux x86_64、Python 3.11.18 CPU 環境的 13 項單元測試已通過，涵蓋基準、類別索引、門檻邊界、五折分組、真實 checkpoint 載入與推論、凍結模型 Grad-CAM、上傳格式及 MPS 例外回退。另用暫存測試素材驗證 Grad-CAM 指令會產生依相同類別成對比較的完整檔案。
- Streamlit 通過 HTTP 健康檢查與 headless Chromium 操作測試，包括上傳、三個模型推論、分類、固定／T2／手動門檻切換、Grad-CAM 與 JSON 匯出。測試由相同候選框計時與相同分類結果確認調整門檻未再次推論。
- Mac M1 8GB 預設 CPU／batch 1，Grad-CAM 依需要執行。桌機可按可用裝置切換 MPS／CUDA。已解析 macOS ARM64／Python 3.11 的二進位套件相依。兩個 GPU 後端的執行與效能需在各自硬體上驗收。

## 研究限制及交付狀態

- 已交付四種門檻策略、實際五折數據、Grad-CAM 程式及真實 checkpoint 煙霧測試、Streamlit 與操作手冊。整個分支沿用原 checkpoint。
- 已使用提供的 270 張課程分類驗證影像生成每類五張的配對 Grad-CAM，並逐張檢視 Stage 1 的全部六個錯分案例。Stage 2 在同一驗證集無錯分。見 [Grad-CAM 報告](../audits/gradcam/README.md)。
- 原驗證集已用於選 checkpoint，分折只能檢驗門檻的相對表現。來源群組由既有重疊證據推得，缺完整鋼捲及批次資料，無法確保隱含同源影像全被隔離。分類驗證集已確認至少 148 張與訓練集有面積 ≥25% 的相同像素區域。Grad-CAM 只提供局部響應的視覺化。
- 指標基於既有 YOLO 預測與 NMS 上限，僅衡量操作點。原 mAP@0.5 為 73.35%，延伸沒有重算 mAP。上傳影像上的 softmax 及 YOLO 信心值未經獨立產線驗證，定位結果不能直接判定產品合格。
- `submission/` 的已追蹤內容經 Git 差異核對。本次基準版本未包含 `audits/rerun_9070xt/`，分支未觸碰該路徑。
