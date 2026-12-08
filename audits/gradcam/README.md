# 分類模型的 Grad-CAM 比較

目前工作區沒有原始課程資料集。原 Stage 1 及 Stage 2 的真實 checkpoint 已在 Linux CPU 載入，使用測試影像確認可對凍結參數的模型求梯度、產生有限數值且輸出與原圖同尺寸。測試影像僅用於驗收程式。原提交的驗證預測記錄 Stage 1 有 6 張錯分、Stage 2 有 0 張錯分，本次尚無對應的 Grad-CAM 圖與影像內容分析。

## 產生驗證集結果

取得課程提供的 `FactoryVision_DataSet.zip`，參照 [資料盤點](../../dataset_audit.json) 核對來源，解壓後把 `STUDENT_PUBLIC` 放在 `data/`。程式讀取 `STUDENT_PUBLIC/classification/validation/<class>/*.png`，六類均須包含至少五張。安裝方式見 [Demo 說明](../../demo/README.md)。

```sh
python tools/visualize_gradcam.py --data-root data/STUDENT_PUBLIC --device cpu
# Apple Silicon 可用 --device mps，NVIDIA 可用 --device cuda:0
```

程式逐張分類，預設 seed 42 從每類抽五張，同一張圖以真值類別為目標比較兩個模型。再依錯分時的 softmax 信心值排序，每個模型最多取五個案例，分別以真值與錯誤預測為目標，看兩個模型在同一條件下的響應。兩個模型沿用各自的灰階／RGB、尺寸、正規化設定。程式在前向時擷取 SurfaceCNN 末端卷積與 MobileNetV3-Small 末端卷積區塊的空間特徵圖，用指定類別 logit 的空間平均梯度當作通道權重。經 ReLU 和圖內正規化後，將熱力圖縮放至原圖尺寸並疊合。若整張圖沒有空間變化，清單中的 `flat` 會標示，原圖保留原色。

有完整資料時會產生 `predictions.csv`（全部驗證樣本、兩個模型）、`sample_manifest.csv`、`comparison_grid.png`、`run_report.md`、`stage1/`、`stage2/` 與 `failure_cases/`，最後三個目錄存原圖、熱力圖及疊圖。若模型在這批驗證樣本全對，該模型沒有錯分案例可輸出。分析只依清單中列出的當次結果。

## 解讀限制

深淺是同一熱力圖內的相對值，兩個模型的原始特徵圖解析度不同。視覺化可協助檢查分類時較敏感的區域，無法單獨證明統計泛化能力或排除資料洩漏。原分類資料已確認有跨 Train／Validation 的裁切重疊，另見 [資料稽核](../stage2_validation_audit.json)。
